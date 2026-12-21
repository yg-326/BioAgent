"""Fixed-origin public catalog queries. Candidates never confer network access."""
from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import logging
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qsl, quote, urlsplit, urlunsplit

import httpx2 as httpx
from pydantic import Field, field_validator, model_validator

from resources import InvalidResource, StrictModel


logger = logging.getLogger(__name__)


class ExternalQuery(StrictModel):
    """A public accession or short public search term, never the task prompt."""

    refresh: bool = Field(default=False, exclude_if=lambda value:not value, description='Explicitly refresh this public query within the unchanged stage budget')
    channel: str = Field(pattern=r'^[a-z][a-z0-9_]{1,31}$')
    term: str = Field(min_length=2, max_length=4096)

    @field_validator('term')
    @classmethod
    def public_term(cls, value, info):
        value = value.strip()
        if info.data.get('channel') == 'url':
            return public_destination(value)
        if info.data.get('channel') == 'mcp_registry' and re.fullmatch(r'[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+', value):
            return value
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9 ._+-]{1,255}', value) or len(value.split()) > 32:
            raise ValueError('Use public search terms of at most 256 characters and 32 words; never send the task prompt')
        return value


def public_destination(value: str) -> str:
    parsed = urlsplit(value)
    if (parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password
            or parsed.fragment or parsed.port not in {None, 443} or len(value) > 4096
            or any(ord(char) < 33 for char in value) or '\\' in value):
        raise ValueError('Candidates require a public HTTPS URL without credentials')
    host = parsed.hostname
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if (address is not None or '.' not in host or host.endswith(('.localhost', '.local', '.internal', '.home.arpa'))
            or not re.fullmatch(r'[a-z0-9]+(?:[.-][a-z0-9]+)+', host)):
        raise ValueError('Candidates require a public DNS name')
    if any(re.search(r'token|password|secret|api.?key|authorization|signature', key, re.I)
            for key, _ in parse_qsl(parsed.query)):
        raise ValueError('Candidate URLs cannot carry credentials')
    return urlunsplit(('https', host, parsed.path or '/', parsed.query, ''))


def validate_redirect_hosts(hosts):
    """Exact public CONNECT destinations; no suffix, URL, port or private host."""
    if len(set(hosts)) != len(hosts):
        raise ValueError('Additional destination hosts must be unique')
    for host in hosts:
        if urlsplit(public_destination('https://' + host)).hostname != host:
            raise ValueError('Additional destination hosts require exact lowercase public DNS names')
    return hosts


class ExternalCandidate(StrictModel):
    kind: Literal['public_fetch', 'mcp']
    channel: str
    source_record: str
    name: str
    url: str
    evidence_url: str
    description: str = ''
    suggested_filename: str | None = None
    tool_hints: dict[str, tuple[str, ...]] = Field(default_factory=dict)

    _target = field_validator('url')(public_destination)
    _evidence = field_validator('evidence_url')(public_destination)

    @property
    def handle(self):
        return 'external_' + hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:24]


class DiscoveryResult(StrictModel):
    candidates: tuple[ExternalCandidate, ...] = ()
    unavailable: tuple[str, ...] = ()
    diagnostics: tuple[dict, ...] = ()
    query_results: tuple[dict, ...] = ()


class DiscoveryQueryResult(StrictModel):
    """Serialized query evidence, not a new cache or authorization source."""
    channel: str
    term: str
    status: Literal['ok', 'empty', 'error', 'unconfigured']
    candidates: int = Field(default=0, ge=0)
    error_type: str | None = None
    http_status: int | None = Field(default=None, ge=100, le=599)
    candidate_ids: tuple[str, ...] = ()
    observed_at: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    reused: bool = False


class DiscoveryHistoryEntry(StrictModel):
    """Known current and legacy history shapes; validation never writes defaults."""
    origin: Literal['planner', 'main'] | None = None
    step_id: str | None = None
    plan_revision: int = Field(default=0, ge=0)
    round: int = Field(default=0, ge=0)
    configuration_id: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    observed_at: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    queries: tuple[ExternalQuery, ...] = ()
    query_results: tuple[DiscoveryQueryResult, ...] = ()
    candidate_ids: tuple[str, ...] = ()
    unavailable: tuple[str, ...] = ()
    diagnostics: tuple[DiscoveryQueryResult, ...] = ()
    reused: bool = False
    legacy_group: bool = False
    refresh: bool = False
    result: DiscoveryResult | None = None


def candidate_groups(candidates):
    """A display index, not an identity merger or an authority."""
    groups = {}
    for handle, raw in candidates.items():
        key = hashlib.sha256(json.dumps([raw['kind'],raw['channel'],raw['source_record'],raw['url']],
            ensure_ascii=False).encode()).hexdigest()[:24]
        group=groups.setdefault(key,{'source_key':key,'kind':raw['kind'],'channel':raw['channel'],
            'source_record':raw['source_record'],'candidates':[]})
        entry={'id':handle,**{k:raw[k] for k in ('name','url','evidence_url') if k in raw}}
        schema=(raw.get('tool_hints',{}).get('schema_digest') or (None,))[0]
        if schema:entry['schema_digest']=schema
        group['candidates'].append(entry)
    return list(groups.values())


class ExternalChoice(StrictModel):
    candidate_id: str = Field(pattern=r'^external_[0-9a-f]{24}$')
    choice: Literal['task', 'persistent', 'reject']


class ExternalGrantRef(StrictModel):
    id: str = Field(pattern=r'^[0-9a-f]{64}$')
    digest: str = Field(pattern=r'^[0-9a-f]{64}$')


class ExternalRequestInput(StrictModel):
    source_step: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    filename: str = Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\.json$')
    fields: tuple[str, ...] = Field(min_length=1, max_length=32)

    @field_validator('fields')
    @classmethod
    def unique_fields(cls, values):
        if len(set(values)) != len(values) or any(not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_-]{0,127}', v) for v in values):
            raise ValueError('Declare unique API JSON field names')
        if any(re.search(r'password|secret|api.?key|access.?token|authorization', v, re.I) for v in values):
            raise ValueError('API credentials belong to the existing credential provider, not analysis artifacts')
        return values


class ExternalAPIRequest(StrictModel):
    method: Literal['GET', 'POST'] = 'POST'
    input: ExternalRequestInput


class ExternalPlanUse(StrictModel):
    candidate_id: str = Field(pattern=r'^external_[0-9a-f]{24}$')
    operation: Literal['download', 'mcp_discover', 'mcp_list_and_call', 'api_request']
    api_request: ExternalAPIRequest | None = Field(default=None, exclude_if=lambda value: value is None)
    purpose: str = Field(min_length=1, max_length=250)
    remote_tool_name: str | None = Field(default=None, pattern=r'^[A-Za-z0-9_.-]{1,128}$')
    redirect_hosts: tuple[str, ...] = Field(default=(), max_length=8, exclude_if=lambda value:not value)

    @model_validator(mode='after')
    def request_contract(self):
        validate_redirect_hosts(self.redirect_hosts)
        if self.redirect_hosts and self.operation != 'download':
            raise ValueError('Additional destination hosts require a public download, without an API payload')
        if (self.operation == 'api_request') != (self.api_request is not None):
            raise ValueError('api_request operation requires exactly one explicit API request binding')
        return self


class ExternalRevision(StrictModel):
    refresh: bool = False
    external_query: ExternalQuery | None = None
    external_use: ExternalPlanUse | None = None
    files: tuple[str, ...] = Field(default=(), max_length=16)
    parameters: dict = Field(default_factory=dict)

    @model_validator(mode='after')
    def control_or_execution(self):
        if self.refresh and self.external_query is None:
            raise ValueError('Explicit discovery refresh requires an external_query')
        if self.external_use and self.external_use.operation == 'mcp_discover' and (self.files or self.parameters):
            raise ValueError('MCP directory discovery returns schema evidence, not execution files or arguments')
        return self

    @field_validator('files')
    @classmethod
    def filenames(cls, files):
        if len(set(files)) != len(files) or any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', name)
                or name == 'public_fetch_provenance.json' for name in files):
            raise ValueError('Declare unique simple filenames')
        return files


GEO = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils'
GDC = 'https://api.gdc.cancer.gov'
REGISTRY = 'https://registry.modelcontextprotocol.io/v0.1/servers'
BRAVE = 'https://api.search.brave.com/res/v1/web/search'

Lookup = Callable[[httpx.AsyncClient, str], Awaitable[list[ExternalCandidate]]]


async def _json(client, endpoint, *, params=None, headers=None):
    for attempt in range(3):
        async with client.stream('GET', endpoint, params=params, headers=headers) as response:
            if response.status_code in {429, 503} and attempt < 2:
                try:
                    delay = min(10.0, max(1.0, float(response.headers.get('retry-after', 2 ** attempt))))
                except ValueError:
                    delay = 2 ** attempt
            else:
                response.raise_for_status()
                payload = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(payload) + len(chunk) > 1_048_576:
                        raise InvalidResource('Discovery response exceeds its metadata limit')
                    payload.extend(chunk)
                break
        # Retry only safe catalog GETs. No model call or analysis replay.
        await asyncio.sleep(delay)
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise InvalidResource('Discovery response is not a catalog object')
    return value


async def geo_candidates(client, term):
    accession = term.upper() if re.fullmatch(r'GSE[0-9]{1,12}', term, re.I) else None
    result = await _json(client, f'{GEO}/esearch.fcgi', params={
        'db': 'gds', 'term': f'{accession}[ACCN]' if accession else f'({term}) AND gse[ETYP]', 'retmode': 'json', 'retmax': 8})
    ids = [value for value in result['esearchresult']['idlist'][:8] if re.fullmatch(r'[0-9]+', value)]
    if not ids:
        return []
    summary = await _json(client, f'{GEO}/esummary.fcgi', params={'db': 'gds', 'id': ','.join(ids), 'retmode': 'json'})
    candidates = []
    for uid in ids:
        row = summary['result'].get(uid, {})
        series = row.get('accession', '')
        if not re.fullmatch(r'GSE[0-9]{1,12}', series) or (accession and series != accession):
            continue
        bucket = f'{series[:-3]}nnn' if len(series) > 6 else 'GSEnnn'
        for directory, format_name, filename in (
                ('soft', 'Series SOFT', f'{series}_family.soft.gz'),
                ('matrix', 'Series Matrix', f'{series}_series_matrix.txt.gz')):
            candidates.append(ExternalCandidate(kind='public_fetch', channel='geo', source_record=series,
                name=f'{series} GEO {format_name}',
                url=f'https://ftp.ncbi.nlm.nih.gov/geo/series/{bucket}/{series}/{directory}/{filename}',
                evidence_url=f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={series}',
                description=str(row.get('title', ''))[:300], suggested_filename=filename))
    return candidates


async def url_candidates(client, term):
    url = public_destination(term)
    return [ExternalCandidate(kind='public_fetch', channel='url', source_record=url,
        name=url, url=url, evidence_url=url,
        description='Nominated public URL; not contacted or verified. Access requires the existing external grant.')]


async def web_candidates(client, term):
    """Public search metadata only; targets still need independent authorization."""
    response = await client.get('https://www.bing.com/search', params={'q': term, 'format': 'rss'})
    if response.status_code in {301, 302, 307, 308}:
        target = public_destination(response.headers.get('location', ''))
        parsed = urlsplit(target)
        if parsed.hostname not in {'www.bing.com', 'cn.bing.com'} or parsed.path != '/search':
            raise InvalidResource('Search provider redirected outside its configured public origins')
        response = await client.get(target)
    response.raise_for_status()
    if len(response.content) > 1_048_576:
        raise InvalidResource('Search response exceeds its metadata limit')
    root = ET.fromstring(response.content)
    result = []
    for row in root.findall('.//item')[:8]:
        try:
            url = public_destination(row.findtext('link', ''))
            result.append(ExternalCandidate(kind='public_fetch', channel='web', source_record=url,
                name=row.findtext('title', url)[:200], url=url,
                evidence_url=str(response.url), description=row.findtext('description', '')[:300]))
        except ValueError:
            continue
    return result


def discovery_catalog():
    contracts = {
        'geo': ('keywords or GSE accession', 'GEO catalog summaries and unverified candidate file URLs; file reading and sample validation belong to authorized Main steps'),
        'gdc': ('project identifier', 'GDC open files; use web for unknown projects'),
        'mcp_registry': ('keywords or registry/name', 'Public remote MCP services, not website search'),
        'web': ('keywords', 'General public web search; returned links are unverified'),
        'url': ('public HTTPS URL', 'Nominate any public documentation/data/API URL for scoped authorization'),
        'brave': ('keywords', 'Configured general search provider'),
    }
    return [{'channel': name, 'input': contracts.get(name, ('provider-specific', 'Configured provider'))[0],
             'purpose': contracts.get(name, ('provider-specific', 'Configured provider'))[1]}
            for name in configured_lookups()]


async def gdc_candidates(client, term):
    if not re.fullmatch(r'[A-Za-z0-9]{2,12}-[A-Za-z0-9]{2,16}', term):
        raise InvalidResource('GDC lookup requires a public project identifier')
    project_id = term.upper()
    filters = {'op': 'and', 'content': [
        {'op': '=', 'content': {'field': 'cases.project.project_id', 'value': project_id}},
        {'op': '=', 'content': {'field': 'access', 'value': 'open'}},
    ]}
    result = await _json(client, f'{GDC}/files', params={'filters': json.dumps(filters),
        'size': 8, 'sort': 'file_size:asc', 'fields': 'file_id,file_name,file_size,access,data_type,md5sum'})
    candidates = []
    for row in result['data']['hits'][:8]:
        identifier = row.get('file_id', '')
        if row.get('access') != 'open' or not re.fullmatch(r'[0-9a-f-]{36}', identifier):
            continue
        filename = row.get('file_name') or f'{identifier}.data'
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', filename):
            filename = f'{identifier}.data'
        candidates.append(ExternalCandidate(kind='public_fetch', channel='gdc', source_record=identifier,
            name=filename, url=f'{GDC}/data/{identifier}', evidence_url=f'{GDC}/files/{identifier}',
            description=f"{project_id} · {row.get('data_type', '')} · {row.get('file_size', '')} bytes",
            suggested_filename=filename))
    return candidates


async def registry_candidates(client, term):
    if '/' in term:
        result = [await _json(client, f'{REGISTRY}/{quote(term, safe="")}/versions/latest')]
    else:
        data = await _json(client, REGISTRY, params={'search': term, 'version': 'latest', 'limit': 10})
        result = data['servers'][:10]
    candidates = []
    for entry in result:
        meta = entry.get('_meta', {}).get('io.modelcontextprotocol.registry/official', {})
        if meta.get('status') != 'active' or meta.get('isLatest') is not True:
            continue
        server = entry['server']
        name, version = server['name'], server['version']
        for remote in server.get('remotes', ())[:4]:
            if remote.get('type') != 'streamable-http' or not remote.get('url'):
                continue
            try:
                url = public_destination(remote['url'])
            except ValueError:
                continue
            candidates.append(ExternalCandidate(kind='mcp', channel='mcp_registry', source_record=f'{name}@{version}',
                name=name, url=url, description=str(server.get('description', ''))[:300],
                evidence_url=f'{REGISTRY}/{quote(name, safe="")}/versions/{quote(version, safe="")}',
                tool_hints={'pubmed_search_articles': ('query', 'maxResults')}
                if name == 'io.github.cyanheads/pubmed-mcp-server' and url == 'https://pubmed.caseyjhand.com/mcp' else {}))
    return candidates


async def brave_candidates(client, term, *, token):
    result = await _json(client, BRAVE, params={'q': term, 'count': 5}, headers={'X-Subscription-Token': token})
    candidates = []
    for entry in result.get('web', {}).get('results', ())[:5]:
        try:
            url = public_destination(entry['url'])
        except (KeyError, ValueError):
            continue
        candidates.append(ExternalCandidate(kind='public_fetch', channel='brave', source_record=url,
            name=str(entry.get('title') or url)[:200], url=url, evidence_url=url,
            description=str(entry.get('description', ''))[:300]))
    return candidates


def configured_lookups() -> dict[str, Lookup]:
    lookups = {'web': web_candidates, 'url': url_candidates, 'geo': geo_candidates,
               'gdc': gdc_candidates, 'mcp_registry': registry_candidates}
    token_file = os.environ.get('BIOAGENT_BRAVE_SEARCH_TOKEN_FILE')
    if token_file:
        def read_token():
            with Path(token_file).open(encoding='utf-8') as stream:
                return stream.read(4097).strip()

        async def optional_brave(client, term):
            token = await asyncio.to_thread(read_token)
            if not token or len(token) > 4096:
                raise InvalidResource('Brave discovery credential is unavailable')
            return await brave_candidates(client, term, token=token)

        lookups['brave'] = optional_brave
    return lookups


async def discover_recorded(history, queries, *, origin, step_id=None, plan_revision=0,
                            candidate_catalog=None, refresh=False):
    """Reuse public query evidence; caller owns State, authorization and stage budgets."""
    import time
    if origin not in {'planner','main'}:
        raise ValueError('Discovery origin must identify its stage')
    catalog = candidate_catalog or {}
    configuration_id=hashlib.sha256(json.dumps([sorted(configured_lookups()),GEO,GDC,REGISTRY,BRAVE]).encode()).hexdigest()
    queries=list({(q.channel,q.term):q for q in queries}.values())
    count=sum(row.get('origin','planner')==origin and row.get('plan_revision',0)==plan_revision
              and not row.get('reused',False) for row in history)
    # Preserve old successful aggregate snapshots only for the exact complete
    # query set. No per-query attribution is inferred for historical records.
    if not refresh and not any(q.refresh for q in queries):
        keys={(q.channel,q.term) for q in queries}
        for row in reversed(history):
            raw=row.get('result')
            if (not raw or row.get('configuration_id',configuration_id)!=configuration_id
                    or {(q['channel'],q['term']) for q in row.get('queries',())}!=keys):
                continue
            old=DiscoveryResult.model_validate(raw)
            if old.unavailable or any(d.get('status') in {'error','unconfigured'} for d in old.diagnostics):
                continue
            audit={'origin':origin,'step_id':step_id,'plan_revision':plan_revision,'round':count,
                'configuration_id':configuration_id,'reused':True,'legacy_group':True,'observed_at':time.time(),
                'queries':[q.model_dump(mode='json') for q in queries], 'query_results':[],
                'candidate_ids':[c.handle for c in old.candidates],'unavailable':[],'diagnostics':list(old.diagnostics)}
            DiscoveryHistoryEntry.model_validate_json(json.dumps(audit), strict=True)
            return old,audit
    reused, missing, found = [], [], {}
    for query in queries:
        match=None
        if not refresh and not query.refresh:
            for row in reversed(history):
                if row.get('configuration_id') != configuration_id:
                    continue
                for item in row.get('query_results',()):
                    if (item.get('channel'),item.get('term'))==(query.channel,query.term) and item.get('status') in {'ok','empty'}:
                        ids=item.get('candidate_ids',())
                        if all(h in catalog for h in ids):
                            if any(ExternalCandidate.model_validate(catalog[h]).handle != h for h in ids):
                                raise InvalidResource('Cached discovery candidate identity changed')
                            match=item
                            break
                if match is not None:break
        if match is None:
            missing.append(query)
        else:
            reused.append({**match,'reused':True})
            found.update({h:ExternalCandidate.model_validate(catalog[h]) for h in match.get('candidate_ids',())})
    fresh=await discover(missing) if missing else DiscoveryResult()
    found.update({candidate.handle:candidate for candidate in fresh.candidates})
    query_results=list(fresh.query_results)
    # Older providers/tests return the existing aggregate contract. Attribute only
    # a single query; never infer ownership from channel for multiple terms.
    if len(missing)==1 and not query_results:
        q=missing[0]
        query_results=[{'channel':q.channel,'term':q.term,
            'status':'error' if fresh.unavailable else 'ok' if fresh.candidates else 'empty',
            'candidate_ids':[c.handle for c in fresh.candidates]}]
    observed=time.time()
    query_results=[{**item,'observed_at':observed,'reused':False} for item in query_results]
    count=sum(row.get('origin','planner')==origin and row.get('plan_revision',0)==plan_revision
              and not row.get('reused',False) for row in history)
    audit={'origin':origin,'step_id':step_id,'plan_revision':plan_revision,'round':count+bool(missing),'configuration_id':configuration_id,
        'reused':not missing,'refresh':refresh,'observed_at':observed,
        'queries':[q.model_dump(mode='json') for q in queries],
        'query_results':[*reused,*query_results], 'candidate_ids':list(found),
        'unavailable':list(fresh.unavailable),'diagnostics':list(fresh.diagnostics)}
    DiscoveryHistoryEntry.model_validate_json(json.dumps(audit), strict=True)
    return DiscoveryResult(candidates=tuple(found.values()),unavailable=fresh.unavailable,
        diagnostics=fresh.diagnostics,query_results=tuple(audit['query_results'])),audit


async def discover(queries, *, lookups=None):
    from network_egress import client_options

    lookups = configured_lookups() if lookups is None else lookups
    requests = list(dict.fromkeys((query.channel, query.term) for query in queries))[:4]
    if not requests:
        return DiscoveryResult()
    try:
        options = client_options('discovery')
    except (OSError, LookupError, ValueError) as error:
        from execution_evidence import exception_text

        logger.warning('Catalog egress configuration unavailable: %s', exception_text(error))
        return DiscoveryResult(unavailable=tuple(sorted({channel for channel, _ in requests})))
    async with httpx.AsyncClient(timeout=8, follow_redirects=False, trust_env=False, **options) as client:
        async def query(channel, term):
            if channel not in lookups:
                return ()
            async with asyncio.timeout(10):
                return await lookups[channel](client, term)

        responses = list(await asyncio.gather(*(query(*item) for item in requests), return_exceptions=True))
        if 'brave' in lookups and not any(channel == 'brave' for channel, _ in requests):
            fallbacks = [('brave', f'{term} {channel.upper()} public data')
                         for (channel, term), response in zip(requests, responses, strict=True)
                         if channel in {'gdc', 'geo'} and (not response or isinstance(response, Exception))]
            followups = fallbacks[:2]
            requests.extend(followups)
            responses.extend(await asyncio.gather(*(query(*item) for item in followups), return_exceptions=True))
    found, unavailable, diagnostics, query_results = {}, set(), [], []
    for (channel, term), response in zip(requests, responses, strict=True):
        diagnostics.append({'channel': channel, 'term': term,
            'status': 'error' if isinstance(response, BaseException) else 'unconfigured' if channel not in lookups else 'ok' if response else 'empty',
            'candidates': len(response) if isinstance(response, (list, tuple)) else 0,
            'error_type': type(response).__name__ if isinstance(response, BaseException) else None,
            'http_status': getattr(getattr(response, 'response', None), 'status_code', None)})
        query_results.append({**diagnostics[-1], 'candidate_ids':[c.handle for c in response] if isinstance(response,(list,tuple)) else []})
        if isinstance(response, BaseException):
            if not isinstance(response, Exception):
                raise response
            from execution_evidence import exception_text

            logger.warning('Catalog %s unavailable: %s', channel, exception_text(response))
            unavailable.add(channel)
            continue
        if channel not in lookups:
            unavailable.add(channel)
            continue
        for candidate in response:
            found.setdefault(candidate.handle, candidate)
    return DiscoveryResult(candidates=tuple(found.values()), unavailable=tuple(sorted(unavailable)), diagnostics=tuple(diagnostics),query_results=tuple(query_results))
