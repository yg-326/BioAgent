"""Public-download execution contracts and projections, using direct Squid egress.

No HTTP client, broker, database-specific downloader, or package manager lives
here. HTTPS CONNECT ACLs constrain destinations, not encrypted request content.
"""
from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import os
import re
import time
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qsl, urlsplit
from uuid import uuid4

from pydantic import ConfigDict, Field, model_validator
from resources import InvalidResource, StrictModel
from external_discovery import ExternalAPIRequest, validate_redirect_hosts


def digest(value):
    if hasattr(value, 'model_dump'):
        value = value.model_dump(mode='json')
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class PublicFetchSpec(StrictModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    policy_id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    dataset: str = Field(pattern=r'^[A-Za-z0-9_.-]{1,128}$')
    urls: tuple[str, ...] = Field(min_length=1, max_length=16)
    release: str | None = Field(default=None, max_length=128)
    max_age_seconds: int = Field(default=86400, ge=0, le=31536000)
    expected_sha256: dict[str, str] = Field(default_factory=dict)
    api_request: ExternalAPIRequest | None = Field(default=None, exclude_if=lambda value: value is None)
    redirect_hosts: tuple[str, ...] = Field(default=(), max_length=8, exclude_if=lambda value:not value)

    @model_validator(mode='after')
    def public_urls(self):
        validate_redirect_hosts(self.redirect_hosts)
        if self.redirect_hosts and self.api_request:
            raise ValueError('Additional destination hosts cannot expand an API payload scope')
        for url in self.urls:
            parsed = urlsplit(url)
            if (parsed.scheme not in {'http','https'} or not parsed.hostname or parsed.username or parsed.password
                    or parsed.fragment or parsed.port not in {None,80,443}
                    or any(ord(c) < 33 for c in url) or len(url)>4096):
                raise ValueError('Public download URLs require HTTP(S), no credentials or fragments')
            try:
                if not ipaddress.ip_address(parsed.hostname).is_global:
                    raise ValueError('Public data cannot target a private address')
            except ValueError as error:
                if 'private address' in str(error): raise
            if any(re.search(r'token|password|secret|api.?key|authorization', k, re.I) for k,v in parse_qsl(parsed.query)):
                raise ValueError('Credential-bearing API queries belong to separately authorized MCP services')
        for name, sha in self.expected_sha256.items():
            if Path(name).name != name or not re.fullmatch(r'[a-f0-9]{64}', sha):
                raise ValueError('Expected checksums require a filename and SHA256')
        return self


class PublicFetchPolicy(StrictModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    revision: int = Field(default=1, ge=1)
    allowed_hosts: tuple[str, ...] = Field(max_length=128)
    dynamic: bool = Field(default=False, exclude_if=lambda value: not value)
    network: str = Field(pattern=r'^[A-Za-z0-9_-]{1,128}$')
    subnet: str
    proxy_url: str

    @model_validator(mode='after')
    def isolated_egress(self):
        if self.dynamic == bool(self.allowed_hosts):
            raise ValueError('Use a static host list or a dynamic authorization network')
        net = ipaddress.ip_network(self.subnet)
        proxy = urlsplit(self.proxy_url)
        if (net.version != 4 or not net.is_private or proxy.scheme!='http' or proxy.username or proxy.password
                or not proxy.port or proxy.path not in {'','/'} or proxy.query or proxy.fragment
                or ipaddress.ip_address(proxy.hostname) not in net):
            raise ValueError('Public downloads require a credential-free Squid IP on a dedicated internal IPv4 network')
        if self.network in {'host','none','bridge'}:
            raise ValueError('Public downloads require a dedicated operator network')
        for host in self.allowed_hosts:
            if not re.fullmatch(r'[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?',host) or host in {'localhost','egress'}:
                raise ValueError('Public source hosts must be exact lowercase public DNS names')
            try:
                if not ipaddress.ip_address(host).is_global: raise ValueError('Private source host')
            except ValueError as error:
                if str(error)=='Private source host': raise
        return self


class PublicFetchNeed(StrictModel):
    public_fetch: PublicFetchSpec
    files: tuple[str,...] = Field(min_length=1,max_length=32)

    @model_validator(mode='after')
    def filenames(self):
        if len(set(self.files)) != len(self.files) or any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',n)
                or n=='public_fetch_provenance.json' for n in self.files):
            raise ValueError('Public download outputs need unique simple filenames')
        return self


class PublicFetchGrant(StrictModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    protocol: Literal['public-fetch/v1'] = 'public-fetch/v1'
    policy: PublicFetchPolicy
    spec: PublicFetchSpec

    @model_validator(mode='after')
    def allowed_sources(self):
        if self.spec.policy_id != self.policy.id or (not self.policy.dynamic and
                any(host not in self.policy.allowed_hosts for host in
                    (*[urlsplit(url).hostname for url in self.spec.urls], *self.spec.redirect_hosts))):
            raise ValueError('Public source is outside the operator-approved policy')
        return self


def validate_step(step):
    if step.execution_domain == 'offline':
        if step.public_fetch is not None: raise InvalidResource('Offline steps cannot request public egress')
        return
    api = step.public_fetch.api_request if step.public_fetch else None
    if api:
        binding = api.input
        if (tuple(step.inputs) != (binding.source_step,) or tuple(step.depends_on) != (binding.source_step,)
                or step.upstream_outputs != {binding.source_step: (binding.filename,)}):
            raise InvalidResource('API requests must select exactly the approved upstream JSON payload artifact')
    if (step.public_fetch is None or (not api and (step.inputs or step.depends_on)) or step.input_refs or step.parameters
            or step.skill_ids or step.tool_calls or step.knowledge_refs or step.memory_requirements):
        raise InvalidResource('Public fetch steps require a public spec and no private inputs, dependencies, parameters, Skills, Tools or memory')
    if not step.outputs or any((o.filename or o.name)=='public_fetch_provenance.json' for o in step.outputs):
        raise InvalidResource('Declare download outputs; public_fetch_provenance.json is executor-owned')


def validate_api_payload(text, binding):
    """Validate the dedicated outbound artifact, never read arbitrary task files."""
    from parameter_contracts import strict_json
    if len(text.encode('utf-8')) > 1_048_576:
        raise InvalidResource('API payload exceeds its explicit transfer limit')
    value = strict_json(text)
    if not isinstance(value, dict) or set(value) != set(binding.fields):
        raise InvalidResource('API payload fields differ from the authorized outbound fields')
    return value


def compile_grant(step, policies):
    validate_step(step)
    if step.execution_domain != 'public_fetch': return None
    policy = next((p for p in policies if p.id == step.public_fetch.policy_id), None)
    if policy is None: raise InvalidResource('Public fetch policy is unavailable on this executor')
    if set(step.public_fetch.expected_sha256) - {o.filename or o.name for o in step.outputs}:
        raise InvalidResource('Expected checksums must name declared download outputs')
    return PublicFetchGrant(policy=policy, spec=step.public_fetch)


def request_grant(request):
    from capability_contracts import FinalCapabilityScope
    scope = FinalCapabilityScope.model_validate(request.capability_scope)
    grant = scope.grant(request.step_id)
    if request.execution_domain != grant.execution_domain:
        raise InvalidResource('Execution domain differs from SQL step authorization')
    if request.execution_domain != 'public_fetch': return None
    api = grant.public_fetch.spec.api_request if grant.public_fetch else None
    if (grant.public_fetch is None or grant.data_refs or grant.tool_refs or grant.service_refs or grant.skill_refs
            or (not api and grant.upstream_steps) or grant.artifact_refs or request.parameters
            or request.step_context is None or (not api and request.step_context.inputs) or request.step_context.recovery_inputs):
        raise InvalidResource('Public fetch request contains private inputs or non-public capabilities')
    if api:
        if tuple(grant.upstream_steps) != (api.input.source_step,) or set(request.step_context.inputs) != {api.input.source_step}:
            raise InvalidResource('API input binding differs from its approved source step')
        artifacts = request.step_context.inputs[api.input.source_step]
        if len(artifacts) != 1 or artifacts[0].original.filename != api.input.filename:
            raise InvalidResource('API input must contain exactly its selected committed payload')
    if grant.public_fetch.policy.dynamic and grant.external_grant is None:
        raise InvalidResource('Dynamic public downloads need an active external authority')
    return grant.public_fetch


async def verified_policy(executor, request):
    grant = request_grant(request)
    if grant is None: return None
    current = next((p for p in executor.public_fetch_policies if p.id==grant.policy.id),None)
    if current != grant.policy: raise InvalidResource('Public egress policy changed after approval')
    _, raw, _ = await executor._cli('network','inspect',current.network)
    info = json.loads(raw)[0]
    subnets = {v.get('Subnet') for v in info.get('IPAM',{}).get('Config',[])}
    if (info.get('Name') != current.network or not info.get('Internal') or info.get('Driver') != 'bridge'
            or current.subnet not in subnets or info.get('EnableIPv6')
            or info.get('Options',{}).get('com.docker.network.bridge.gateway_mode_ipv4') != 'isolated'):
        raise InvalidResource('Public egress network must be an internal IPv4 bridge with the approved subnet')
    proxy_ip=urlsplit(current.proxy_url).hostname
    found_proxy=False
    for cid, peer in info.get('Containers',{}).items():
        if peer.get('IPv4Address','').split('/')[0] == proxy_ip:
            found_proxy=True
            continue
        _, raw_peer, _ = await executor._cli('inspect',cid)
        labels=json.loads(raw_peer)[0]['Config'].get('Labels') or {}
        if labels.get('bioagent.execution_domain') != 'public_fetch':
            raise InvalidResource('Public network contains a private or unapproved peer')
    if not found_proxy:
        raise InvalidResource('Approved Squid endpoint is absent from the public network')
    return grant


async def run_public_transfer(executor, request, observation, command):
    """Publish one short-lived proxy ACL for the verified Docker peer."""
    import sys

    grant = request_grant(request)
    if not grant or not grant.policy.dynamic:
        return await command()
    from capability_contracts import FinalCapabilityScope
    from external_authorization import validate_public_use, verify_grant

    scope = FinalCapabilityScope.model_validate(request.capability_scope)
    ref = scope.grant(request.step_id).external_grant
    peers = observation['inspect']['NetworkSettings']['Networks']
    address = ipaddress.IPv4Address(peers[grant.policy.network]['IPAddress'])
    if address not in ipaddress.IPv4Network(grant.policy.subnet):
        raise InvalidResource('Public execution address is outside its verified subnet')
    _, raw, _ = await executor._cli('network', 'inspect', grant.policy.network)
    attached = json.loads(raw)[0].get('Containers', {})
    proxy_ip = urlsplit(grant.policy.proxy_url).hostname
    addresses = {value['IPv4Address'].split('/')[0] for value in attached.values()}
    if observation['container_id'] not in attached or len(attached) != 2 or addresses != {str(address), proxy_ip}:
        raise InvalidResource('Dynamic public execution requires an exclusive proxy network')
    path = executor.root / 'public-egress' / str(address)
    if not path.parent.is_dir():
        raise InvalidResource('Dynamic public proxy authorization directory is unavailable')
    deadline = time.monotonic() + request.timeout_seconds

    def publish(host, expires):
        temporary = path.with_name(f'.{path.name}.{uuid4().hex}')
        try:
            descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(descriptor, 'w', encoding='ascii') as stream:
                stream.write(f'{host} {expires}\n')
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    async def renew():
        use = await verify_grant(executor.store, request.owner_id, request.task_id, ref)
        validate_public_use(use, grant)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Public execution authorization expired')
        await asyncio.to_thread(publish, ','.join(dict.fromkeys((urlsplit(use.candidate.url).hostname,
                                  *grant.spec.redirect_hosts))),
                                int(time.time() + min(remaining, 3)) + 1)

    await renew()
    observation['public_transfer_started_at'] = time.time()
    operation = asyncio.create_task(command())
    try:
        while True:
            done, _ = await asyncio.wait({operation}, timeout=0.5)
            if done:
                result = operation.result()
                await verify_grant(executor.store, request.owner_id, request.task_id, ref)
                try:
                    observation['public_proxy_evidence'] = await proxy_access_evidence(
                        executor, request, observation, observation['public_transfer_started_at'], time.time())
                except (OSError, ValueError, InvalidResource, TimeoutError) as error:
                    from execution_evidence import record_cleanup_failure
                    record_cleanup_failure(None, error, source='public proxy evidence')
                    observation['public_proxy_evidence_error'] = type(error).__name__
                return result
            await renew()
    finally:
        primary = sys.exception()
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            if primary is None:
                raise
            from execution_evidence import record_cleanup_failure

            record_cleanup_failure(primary, error, source='public proxy lease cleanup')
        finally:
            if not operation.done():
                operation.cancel()
            await asyncio.gather(operation, return_exceptions=True)


async def proxy_access_evidence(executor, request, observation, started, finished):
    """Read trusted proxy CONNECT facts for this exclusive peer and interval.

    HTTPS hides Location/path/method. A denied host is a requested destination,
    never proof of its full redirect URL or of a target-server HTTP response.
    """
    grant = request_grant(request)
    peer = observation['inspect']['NetworkSettings']['Networks'][grant.policy.network]['IPAddress']
    code, raw, error = await executor._cli('network', 'inspect', grant.policy.network, check=False)
    if code:
        raise OSError('Proxy network observation unavailable: ' + error[:200])
    containers = json.loads(raw)[0].get('Containers', {})
    proxy = [key for key,value in containers.items()
             if value['IPv4Address'].split('/')[0] == urlsplit(grant.policy.proxy_url).hostname]
    if len(proxy) != 1:
        raise InvalidResource('Original proxy identity cannot be resolved')
    code, out, err = await executor._cli('logs', '--since', str(int(started)), '--until',
        str(int(finished) + 1), proxy[0], timeout=10, check=False)
    if code:
        raise OSError('Proxy access evidence unavailable')
    return parse_proxy_access(out + '\n' + err, peer=peer, started=started, finished=finished,
        authorized_hosts=(urlsplit(grant.spec.urls[0]).hostname, *grant.spec.redirect_hosts))


def parse_proxy_access(text, *, peer, started, finished, authorized_hosts):
    lines, denied, policy_denials = [], set(), set()
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 7 or parts[2] != peer or parts[5] != 'CONNECT':
            continue
        try:
            timestamp = float(parts[0])
        except ValueError:
            continue
        if not started <= timestamp <= finished:
            continue
        lines.append(line)
        host, separator, port = parts[6].rpartition(':')
        if parts[3] != 'TCP_DENIED/403' or not separator:
            continue
        policy_denials.add(parts[6])
        if port != '443' or host in authorized_hosts:
            continue
        try:
            validate_redirect_hosts((host,))
        except ValueError:
            continue
        denied.add(host)
    return {'protocol':'public-proxy-evidence/v1', 'peer':peer, 'started':started, 'finished':finished,
        'authorized_hosts':list(authorized_hosts), 'denied_hosts':sorted(denied), 'connect_log':lines,
        'policy_denials':sorted(policy_denials),
        'redirect_url_known':False, 'target_http_status_known':False}


def container_arguments(args, grant):
    """Keep sandbox/mount/quotas; only the separate fetch domain gets this network."""
    if grant is None: return args
    result = list(args)
    result[result.index('--network=none')] = '--network='+grant.policy.network
    options = ['--dns=127.0.0.1','--label=bioagent.execution_domain=public_fetch']
    for key in ('HTTP_PROXY','HTTPS_PROXY','http_proxy','https_proxy'):
        options += ['--env='+key+'='+grant.policy.proxy_url]
    for key in ('NO_PROXY','no_proxy','ALL_PROXY','all_proxy'):
        options += ['--env='+key+'=']
    result[result.index('--entrypoint=sleep'):result.index('--entrypoint=sleep')] = options
    return result


def inspect_network(info, grant):
    expected = grant.policy.network if grant else 'none'
    if info['HostConfig']['NetworkMode'] != expected:
        raise InvalidResource('Actual execution network differs from the approved domain')
    if grant:
        if set(info['NetworkSettings']['Networks']) != {expected} or info['HostConfig'].get('Dns') != ['127.0.0.1']:
            raise InvalidResource('Public fetch may use only its dedicated egress network; external DNS is disabled')
        env = dict(v.split('=',1) for v in info['Config']['Env'] if '=' in v)
        for key in ('HTTP_PROXY','HTTPS_PROXY','http_proxy','https_proxy'):
            if env.get(key) != grant.policy.proxy_url: raise InvalidResource('Public fetch proxy changed')
        if any(env.get(key) for key in ('NO_PROXY','no_proxy','ALL_PROXY','all_proxy')):
            raise InvalidResource('Unapproved proxy bypass')
        for key in env:
            if re.search(r'password|secret|credential|api.?key|access.?token',key,re.I):
                raise InvalidResource('Sensitive environment variables cannot enter public fetch')


def public_prompt(step, environment):
    """A fresh Main call: no raw query, history, RAG, DATA catalog or private plan."""
    from prompts import CODEACT_EXCEPTION_SEMANTICS, CODEACT_STEP_CONTRACT
    outputs = [o.filename or o.name for o in step.outputs]
    execution_instructions = (
        'Use only environment.languages; general Python/R/Bash support never adds a permitted language. '
        'Return exactly one <execute>source</execute> or <solution>evidence</solution> block. '
        'Python source has no marker; R starts with #!R and Bash with #!BASH. '
        'Write declared outputs in /workspace. No variables persist between analysis executions. '
        "Reuse explicitly supplied same-attempt files through inputs['previous'][filename] or R inputs$previous[[filename]]; "
        'older attempt paths are unavailable unless explicitly mapped as recovery inputs. '
        'public_fetch_provenance.json is backend-owned; do not create it or claim its source facts were attested by the proxy. '
        'The approved public domain grants no Tool/MCP, arbitrary destination or package installation capability. '
        'Execution receipts do not commit a Step; request Step Check only after all required work and outputs are ready.\n'
    )
    if step.public_fetch.api_request:
        return (execution_instructions + 'You are Main CodeAct for one authorized external API request. No raw task, history, RAG or data catalog is available. '
            'Only the selected upstream JSON artifact is an authorized outbound payload. Read it through Python inputs[source_step][filename] or R inputs$source_step[[filename]], using the declared source_step and filename. '
            'Use the declared method and URL via the injected proxy; GET uses params, POST uses JSON. '
            'Parse the payload with an available standard JSON parser and serialize the request with the HTTP client; preserve field names and JSON types. '
            'Send exactly the declared fields, do not add files, credentials, headers, other destinations or extra data. '
            'Prefer available approved environment capabilities; avoid observed_unavailable_commands. '
            'Do not install packages. Save the actual response to declared outputs and record HTTP status. '
            'An HTTP failure is not a screening result. Return one <execute> or a receipt-backed <solution>.\n' +
            CODEACT_EXCEPTION_SEMANTICS+'\n'+CODEACT_STEP_CONTRACT+'\n'+
            json.dumps({'request': step.public_fetch.model_dump(mode='json'), 'outputs': outputs, 'environment': environment}))
    return (execution_instructions + 'You are the Main CodeAct for an independent PUBLIC DATA DOWNLOAD step. '
        'Write the complete program in an approved language, or request Step Check after actual successful receipts. '
        'Ordinary HTTP clients use the injected Squid proxy. Do not install packages. '
        'Prefer available approved environment capabilities; avoid observed_unavailable_commands. '
        'No private task data, credentials, user queries or computation inputs are available. '
        'Download the public URLs; retain version and source facts in stdout. '
        'Write declared outputs in /workspace. Existing successful files from this same download attempt '
        'are available through inputs.previous in the ordinary execution input bindings; reuse them rather than downloading again. '
        'HTTPS proxy ACLs constrain destinations, not request content.\n'
        +CODEACT_EXCEPTION_SEMANTICS+'\n'+CODEACT_STEP_CONTRACT+'\n'+json.dumps({'public_download':step.public_fetch.model_dump(mode='json'),'outputs':outputs,
            'environment':environment},ensure_ascii=False))


async def record_provenance(executor, request, snapshot):
    """Backend hashes; source paths/version are declarations, not HTTPS attestation."""
    grant = request_grant(request)
    if grant is None: return
    from capability_authorization import approved_plan_view
    from execution import approved_previous_artifacts
    from runtime_store import scope_key
    key=scope_key(request.owner_id,request.task_id,request.run_id)
    view = await approved_plan_view(executor.store,key)
    step = next(s for s in view.plan.draft.steps if s.id==request.step_id)
    previous = await approved_previous_artifacts(executor.store,await executor.store.load(key),request,step)
    entries=[]
    for output in step.outputs:
        name=output.filename or output.name
        candidate=snapshot/name
        path=candidate.resolve()
        if not path.is_relative_to(snapshot.resolve()) or candidate.is_symlink():
            raise InvalidResource('Public download output must be a regular file inside its snapshot')
        if path.is_file():
            with path.open('rb') as stream:
                sha=hashlib.file_digest(stream,'sha256').hexdigest()
            size=path.stat().st_size
            execution_id=request.execution_id
        elif name in previous:
            artifact=previous[name]
            await executor.artifacts.verify(artifact,owner_id=request.owner_id,task_id=request.task_id,run_id=request.run_id)
            sha=artifact.original.sha256
            size=artifact.original.size_bytes
            execution_id=artifact.execution_id
        else:
            continue
        if size == 0 or (name in grant.spec.expected_sha256 and sha != grant.spec.expected_sha256[name]):
            raise InvalidResource('Public download is empty or differs from the expected SHA256')
        entries.append({'filename':name,'sha256':sha,'size_bytes':size,'execution_id':execution_id})
    missing=sorted({o.filename or o.name for o in step.outputs}-{f['filename'] for f in entries})
    missing_required = sorted(set(missing) & {o.filename or o.name for o in step.outputs if o.required})
    from agent_types import utcnow
    data={'protocol':'public-data/v1','dataset':grant.spec.dataset,'declared_urls':list(grant.spec.urls),
        'declared_release':grant.spec.release,'retrieved_at':utcnow().isoformat(),
        'max_age_seconds':grant.spec.max_age_seconds,'policy_digest':digest(grant.policy),
        'execution_id':request.execution_id,'environment_binding_digest':request.environment_binding_digest,
        'code_digest':hashlib.sha256(request.code.encode()).hexdigest(),'files':entries,
        'missing_files':missing,'complete':not missing_required,
        'source_verification':'declared_by_download_program; HTTPS paths and response bytes are not attested by Squid',
        'content_verification':'backend_sha256'}
    (snapshot/'public_fetch_provenance.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))


async def publish_data(agent, artifacts, spec):
    """Register immutable DATA for future tasks; never change this task's binding."""
    from resources import DataDefinition, ResourceNotFound
    from sqlalchemy.exc import IntegrityError
    provenance=next((a for a in artifacts if (a.title or a.original.filename)=='public_fetch_provenance.json'),None)
    if provenance is None: raise InvalidResource('Public data publication needs backend provenance')
    path=await agent.storage.verify(provenance.original,owner_id=agent.context.user_id)
    meta=json.loads(path.read_text())
    if not meta.get('complete'): raise InvalidResource('Public data publication requires all declared outputs')
    expected={f['filename']:f['sha256'] for f in meta['files']}
    if meta['dataset'] != spec.dataset or meta['declared_urls'] != list(spec.urls):
        raise InvalidResource('Public provenance differs from approved dataset')
    verified = {}
    for artifact in artifacts:
        name=artifact.title or artifact.original.filename
        if name not in expected: continue
        if artifact.original.sha256 != expected[name]: raise InvalidResource('Published data hash differs from provenance')
        if name in verified: raise InvalidResource('Public dataset contains duplicate artifact paths')
        await agent.storage.verify(artifact.original,owner_id=agent.context.user_id)
        verified[name] = artifact
    if set(expected) != verified.keys():
        raise InvalidResource('Public dataset is incomplete')
    published=[]
    for name, artifact in verified.items():
        definition=DataDefinition(name=(spec.dataset+'.'+name)[:128],description='Public science download; source/version claims and backend content hashes are in the provenance artifact.',
            artifact=artifact.original,purpose='analysis',format=Path(name).suffix.lstrip('.') or 'binary',
            version=spec.release or meta['retrieved_at'],source=spec.urls[0][:256],public_data=provenance.original)
        identifier=digest({'owner':agent.context.user_id,'provenance':provenance.original.sha256,'file':name})
        try:
            prior=await agent.repository.get(agent.context,identifier)
        except ResourceNotFound:
            try:
                prior=await agent.repository.create(agent.context,definition,resource_id=identifier)
            except IntegrityError:
                prior=await agent.repository.get(agent.context,identifier)
        if prior.definition != definition: raise InvalidResource('Existing public DATA publication differs')
        published.append(prior.id)
    return published
