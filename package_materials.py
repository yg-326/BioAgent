"""Persistent package material cache shared by automatic and manual preparation.

Installers keep dependency resolution. This broker owns remote transfers, range
recovery, network deadlines and retries; installed libraries remain immutable.
No package contents are imported or executed by this module.
"""
from __future__ import annotations

import asyncio
import hashlib
import html
import json
import os
import re
import shutil
import tarfile
import time
import zipfile
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from email.parser import Parser
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urldefrag, urljoin, urlsplit
from uuid import uuid4

import httpx

from capability_types import DependencyPreparationBlocked
from resources import ConcurrentUpdate
from dependency_diagnostics import redact
from runtime_store import scope_key

# The local Docker test configuration uses this JSON-safe value to turn off
# the aggregate download capacity check while retaining integer settings.
UNLIMITED_MATERIAL_CACHE = 2**53 - 1


def digest_file(path, limit=None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        remaining=limit
        while chunk:=stream.read(1024*1024 if remaining is None else min(1024*1024,remaining)):
            digest.update(chunk)
            if remaining is not None:remaining-=len(chunk)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


@asynccontextmanager
async def material_lease(store, key, progress=None):
    """Wait for an existing worker; only an acquisition conflict is retried."""
    stack = AsyncExitStack()
    while True:
        try:
            await stack.enter_async_context(store.lease(scope_key("@package-material", key)))
            break
        except ConcurrentUpdate:
            if progress:
                await progress.emit(force=False, stage="waiting", message="等待另一项准备任务释放同一安装包")
            await asyncio.sleep(0.5)
    async with stack:
        yield


def inspect_package(path, filename, ecosystem):
    """Read archive metadata without extracting executable files."""
    name, version = None, None
    if ecosystem == "python" and filename.endswith(".whl"):
        with zipfile.ZipFile(path) as archive:
            validate_archive_names(archive.namelist())
            members = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
            if len(members) != 1:
                raise ValueError("Wheel must contain exactly one distribution METADATA")
            metadata = Parser().parsestr(archive.read(members[0]).decode("utf-8"))
            name, version = metadata["Name"], metadata["Version"]
    elif ecosystem == "r" and filename.endswith((".tar.gz", ".tgz", ".zip")):
        if filename.endswith(".zip"):
            with zipfile.ZipFile(path) as archive:
                validate_archive_names(archive.namelist())
                members = [n for n in archive.namelist() if n.count("/") == 1 and n.endswith("/DESCRIPTION")]
                if len(members) != 1:
                    raise ValueError("R package must contain one top-level DESCRIPTION")
                text = archive.read(members[0]).decode("utf-8")
        else:
            with tarfile.open(path, "r:gz") as archive:
                validate_archive_names([m.name for m in archive.getmembers()])
                if any(m.issym() or m.islnk() for m in archive.getmembers()):
                    raise ValueError("Package archives cannot contain symbolic links")
                members = [n for n in archive if n.name.count("/") == 1 and n.name.endswith("/DESCRIPTION") and n.isfile()]
                if len(members) != 1:
                    raise ValueError("R package must contain one top-level DESCRIPTION")
                with archive.extractfile(members[0]) as stream:
                    text = stream.read().decode("utf-8")
        fields = Parser().parsestr(text)
        name, version = fields["Package"], fields["Version"]
    elif ecosystem == "tool" and filename.endswith(".py"):
        import ast
        ast.parse(Path(path).read_text(encoding="utf-8-sig"))
        name, version = Path(filename).stem, "1"
    else:
        raise ValueError("Use a Python .whl, R .tar.gz/.tgz/.zip, or Tool .py file")
    from capability_types import PackageRequirement
    PackageRequirement(ecosystem=ecosystem, name=name, version=version)
    info = {"ecosystem": ecosystem, "name": name, "version": version, "filename": filename,
            "sha256": digest_file(path), "bytes": Path(path).stat().st_size}
    return info


def validate_archive_names(names):
    for name in names:
        if name.startswith(("/", "\\")) or "\\" in name or ":" in name or ".." in name.split("/"):
            raise ValueError("Package archive contains an unsafe path")


from network_egress import DEFAULT_PACKAGE_HOSTS, OFFICIAL_R_HOSTS


def retry_after_seconds(response, attempt):
    value = response.headers.get('Retry-After', '')
    try:
        delay = int(value) if value.isdecimal() else parsedate_to_datetime(value).timestamp() - time.time()
    except (TypeError, ValueError, OverflowError):
        delay = 0
    return max(delay, 5 * 2 ** min(attempt - 1, 5))


class PackageMaterials:
    def __init__(self, root, store, policy, progress, *, allowed_hosts=None):
        self.root, self.store, self.policy, self.progress = Path(root), store, policy, progress
        self.root.mkdir(parents=True, exist_ok=True)
        self.previous_roots = ()
        self.allow_user_imports = False
        self.selected_artifacts = None
        self.reused_transfers = {}
        self.allowed_hosts = allowed_hosts if allowed_hosts is not None else set(DEFAULT_PACKAGE_HOSTS)
        if allowed_hosts is None and policy.r_official_sources_only:
            self.allowed_hosts = OFFICIAL_R_HOSTS | {'pypi.org', 'files.pythonhosted.org'} | {
                urlsplit(source).hostname for source in (policy.python_repository, *policy.python_fallback_repositories)
            }

    def validate_url(self, url):
        if self.allow_user_imports and re.fullmatch(r'material:sha256:[a-f0-9]{64}/[A-Za-z0-9_][A-Za-z0-9_.+-]{0,255}', url):
            return
        parsed = urlsplit(url)
        if self.policy.r_official_sources_only and parsed.query:
            raise DependencyPreparationBlocked('Official package source contains an unapproved query')
        if (self.policy.r_official_sources_only and parsed.hostname == 'mirrors.tuna.tsinghua.edu.cn'
                and not parsed.path.startswith(('/pypi/web/', '/anaconda/cloud/'))):
            raise DependencyPreparationBlocked('Package download redirected outside approved repository hosts')
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in self.allowed_hosts or parsed.username or parsed.password:
            raise DependencyPreparationBlocked("Package download redirected outside approved repository hosts")
        if parsed.scheme != "https" and parsed.hostname not in {"localhost", "127.0.0.1"}:
            raise DependencyPreparationBlocked("Package repositories require HTTPS")

    async def imported(self, filename, expected=None, *, source=None):
        for record in sorted((self.root / "imports").glob("*.json")):
            info = json.loads(record.read_text(encoding="utf-8"))
            if info.get('equivalence_sha256'):
                origin = self.root/'origins'/(info['sha256']+'.json')
                try:
                    value = json.loads(origin.read_text())
                    proof = value['equivalence']
                    actual = hashlib.sha256(json.dumps(proof,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                    if (actual != info['equivalence_sha256'] or actual != value['equivalence_sha256']
                            or proof['sha256'] != info['sha256']
                            or proof['official_artifact']['url'] not in value['sources']
                            or proof['transport_is_official_direct'] is not False):
                        raise ValueError('Changed equivalence binding')
                except (OSError, KeyError, ValueError, TypeError) as error:
                    raise DependencyPreparationBlocked('Material equivalence evidence changed') from error
            if self.policy.r_official_sources_only and info['ecosystem']=='r':
                origin=self.root/'origins'/(info['sha256']+'.json')
                if not origin.is_file():
                    continue
                sources=json.loads(origin.read_text()).get('sources',[])
                if not sources or 'manual' in sources:
                    continue
                try:
                    for source in sources:
                        self.validate_url(source)
                        if urlsplit(source).hostname not in OFFICIAL_R_HOSTS:
                            raise DependencyPreparationBlocked('R material origin is not official')
                except DependencyPreparationBlocked:
                    continue
            if info["filename"] == filename and (not expected or info["sha256"] == expected):
                if source and (not expected or (self.policy.r_official_sources_only and info['ecosystem'] == 'r')):
                    origin = self.root / 'origins' / (info['sha256'] + '.json')
                    if not origin.is_file() or source not in json.loads(origin.read_text()).get('sources', []):
                        continue
                path = self.root / "objects" / info["sha256"] / filename
                if path.is_file() and await asyncio.to_thread(digest_file, path) == info["sha256"]:
                    return path
        return None

    async def register(self, path, filename, ecosystem, *, source=None):
        info = await asyncio.to_thread(inspect_package, path, filename, ecosystem)
        target = self.root / "objects" / info["sha256"] / filename
        async with material_lease(self.store, str(target)):
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(target.suffix + ".tmp")
                try:
                    await asyncio.to_thread(os.link, path, temporary)
                except OSError:
                    await asyncio.to_thread(shutil.copyfile, path, temporary)
                os.replace(temporary, target)
            await asyncio.to_thread(save_json, self.root / "imports" / (info["sha256"] + ".json"), info)
            origins=self.root/'origins'/(info['sha256']+'.json')
            prior=json.loads(origins.read_text()) if origins.exists() else {'sources':[]}
            prior['sources']=sorted(set([*prior['sources'],source or 'manual']))
            await asyncio.to_thread(save_json,origins,prior)
        return info

    async def register_equivalent(self, path, *, owner, approval, source_plan, filename):
        # Register an immutable private snapshot, never a hard link to a user's
        # potentially resumed download. Originals and aria2 state remain intact.
        from tempfile import TemporaryDirectory
        if Path(path).stat().st_size > getattr(self, 'max_cache_bytes', 2*1024**3):
            raise DependencyPreparationBlocked('Equivalent input exceeds material budget')
        with TemporaryDirectory(prefix='equivalent-input-', dir=self.root) as temporary:
            snapshot = Path(temporary)/'payload'
            await asyncio.to_thread(shutil.copyfile, path, snapshot)
            return await self._register_equivalent(snapshot, owner=owner, approval=approval,
                                                    source_plan=source_plan, filename=filename)

    async def _register_equivalent(self, path, *, owner, approval, source_plan, filename):
        """Operator-supplied, exact-file equivalence approval; never an HTTP origin claim.

        This entry is not exposed through the user upload API. The caller must
        pin the operator approval and source-plan digests in its recipe.
        """
        import gzip
        if approval.get('kind') != 'approved-r-material-equivalence/v1' or approval.get('owner') != owner:
            raise DependencyPreparationBlocked('Material equivalence owner/approval differs')
        if approval.get('source_plan_sha256') != hashlib.sha256(source_plan).hexdigest():
            raise DependencyPreparationBlocked('Equivalence official source plan changed')
        matches = [r for r in approval.get('materials', ()) if r.get('filename') == filename]
        plan = json.loads(source_plan)
        if len(matches) != 1:
            raise DependencyPreparationBlocked('Material is outside exact equivalence approval')
        row = matches[0]
        sources = [r for r in plan['materials'] if r['url'].rsplit('/', 1)[-1] == filename]
        if len(sources) != 1 or sources[0] != row['official_artifact']:
            raise DependencyPreparationBlocked('Equivalence official identity changed')
        source = sources[0]
        self.validate_url(source['url'])
        if urlsplit(source['url']).hostname not in {'cloud.r-project.org', 'bioconductor.org'}:
            raise DependencyPreparationBlocked('Equivalence needs an approved official identity')
        def check():
            info = inspect_package(path, filename, 'r')
            if (info['name'], info['version'], info['sha256']) != (source['name'], source['version'], row['sha256']):
                raise DependencyPreparationBlocked('Equivalent material identity/SHA256 differs')
            if not source.get('md5') or not row.get('delivery'):
                raise DependencyPreparationBlocked('Equivalence lacks official checksum/delivery evidence')
            h = hashlib.md5(usedforsecurity=False)
            with Path(path).open('rb') as stream:
                while chunk := stream.read(1024**2): h.update(chunk)
            if h.hexdigest() != source['md5']:
                raise DependencyPreparationBlocked('Equivalent official MD5 differs')
            with gzip.open(path, 'rb') as stream:
                size = 0
                while chunk := stream.read(1024**2):
                    size += len(chunk)
                    if size > getattr(self, 'max_cache_bytes', 2*1024**3):
                        raise DependencyPreparationBlocked('Equivalent expanded material exceeds budget')
            with tarfile.open(path) as archive:
                text = archive.extractfile(source['name']+'/DESCRIPTION').read().decode('utf-8')
                if Parser().parsestr(text).get('Built'):
                    raise DependencyPreparationBlocked('Equivalent material must be Linux R source')
            return info
        verified = await asyncio.to_thread(check)
        proof = {'kind': 'verified-r-material-equivalence/v1', 'owner': owner,
                 'approval': approval, 'official_artifact': source, 'sha256': verified['sha256'],
                 'delivery': row['delivery'], 'transport_is_official_direct': False}
        # An official artifact identity is distinct from the retained delivery origin.
        info = await self.register(path, filename, 'r', source=source['url'])
        if info != verified:
            raise DependencyPreparationBlocked('Equivalent material changed during registration')
        origin = self.root/'origins'/(info['sha256']+'.json')
        async with material_lease(self.store, str(origin)):
            record = json.loads(origin.read_text())
            record['equivalence'] = proof
            record['equivalence_sha256'] = hashlib.sha256(json.dumps(proof,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            await asyncio.to_thread(save_json, origin, record)
            info['equivalence_sha256'] = record['equivalence_sha256']
            await asyncio.to_thread(save_json, self.root/'imports'/(info['sha256']+'.json'), info)
        return {**info, 'equivalence': proof}

    async def collection(self, ecosystem, destination):
        destination.mkdir(parents=True, exist_ok=True)
        records = []
        for record in sorted((self.root / "imports").glob("*.json")):
            info = json.loads(record.read_text(encoding="utf-8"))
            if info["ecosystem"] != ecosystem:
                continue
            if self.selected_artifacts is not None and (info['filename'], info['sha256']) not in self.selected_artifacts:
                continue
            if self.policy.r_official_sources_only and ecosystem == 'r':
                origin=self.root/'origins'/(info['sha256']+'.json')
                if not origin.is_file():
                    continue
                sources=json.loads(origin.read_text()).get('sources',[])
                if not sources or 'manual' in sources:
                    continue
                try:
                    for source in sources:
                        self.validate_url(source)
                        if urlsplit(source).hostname not in OFFICIAL_R_HOSTS:
                            raise DependencyPreparationBlocked('R material origin is not official')
                except DependencyPreparationBlocked:
                    continue
            path = await self.imported(info["filename"], info["sha256"])
            if path:
                local = destination / info["filename"]
                # Archives are immutable; hard links avoid copying a 100 MB
                # annotation archive for each new environment. Unlink an old
                # collection alias before replacing it, never overwrite its inode.
                local.unlink(missing_ok=True)
                try:
                    await asyncio.to_thread(os.link, path, local)
                except OSError:
                    await asyncio.to_thread(shutil.copyfile, path, local)
                records.append(info)
        return records

    async def preflight(self, sources, *, range_bytes=1024**2, cached_only=False):
        """Fetch and verify a resolved Linux R source set; never install it.

        The existing resolver supplies exact versions/URLs, not package names to
        resolve here. This result is material evidence, not a PreparedReceipt.
        """
        records=[];seen=set()
        for source in sources:
            name,version,url=(source[k] for k in ('name','version','url'))
            if source.get('ecosystem','r')!='r' or not re.fullmatch(r'[A-Za-z][A-Za-z0-9.]*',name):
                raise DependencyPreparationBlocked('Material preflight requires resolved R source packages')
            self.validate_url(url)
            official_hosts=None
            if self.policy.r_official_sources_only:
                if urlsplit(url).hostname not in {'cloud.r-project.org','bioconductor.org'}:
                    raise DependencyPreparationBlocked('R material preflight requires the approved CRAN/Bioconductor origin')
                official_hosts={'cloud.r-project.org','cran.r-project.org','bioconductor.org',
                                'mghp.osn.xsede.org','bioconductor-packages.s3.amazonaws.com'}
            filename=Path(unquote(urlsplit(url).path)).name
            if filename!=f'{name}_{version}.tar.gz' or urlsplit(url).fragment:
                raise DependencyPreparationBlocked('Material preflight source filename/version differs')
            if name in seen:
                raise DependencyPreparationBlocked('Duplicate resolved package in material preflight')
            seen.add(name)
            expected=source.get('sha256')
            if expected and not re.fullmatch('[a-f0-9]{64}',expected):
                raise DependencyPreparationBlocked('Material preflight has an invalid SHA256')
            if not expected and not source.get('md5'):
                raise DependencyPreparationBlocked('Material preflight requires an approved SHA256 or official index MD5')
            path=await self.fetch(url+('#sha256='+expected if expected else ''),range_bytes=range_bytes,
                                  cached_only=cached_only,source_hosts=official_hosts)
            try:
                info=await asyncio.to_thread(inspect_package,path,filename,'r')
            except (ValueError,OSError,tarfile.TarError) as error:
                raise DependencyPreparationBlocked(f'Material archive validation failed: {name}: {error}') from error
            if info['name']!=name or info['version']!=version or (expected and info['sha256']!=expected):
                raise DependencyPreparationBlocked(f'Material preflight identity differs: {name} {version}')
            def check_description():
                with tarfile.open(path) as archive:
                    text=archive.extractfile(name+'/DESCRIPTION').read().decode('utf-8')
                if Parser().parsestr(text).get('Built'):
                    raise DependencyPreparationBlocked('Linux material preflight rejects prebuilt R packages')
                md5=source.get('md5')
                if md5:
                    if not re.fullmatch('[a-fA-F0-9]{32}',md5):
                        raise DependencyPreparationBlocked('Official source MD5 is invalid')
                    h=hashlib.md5(usedforsecurity=False)
                    with path.open('rb') as stream:
                        for chunk in iter(lambda:stream.read(1024**2),b''):h.update(chunk)
                    if h.hexdigest()!=md5.lower():
                        raise DependencyPreparationBlocked(f'Official source MD5 differs: {name}')
            await asyncio.to_thread(check_description)
            records.append({**info,'url':url,'path':str(path),'official_md5':source.get('md5'),
                            'expected_sha256':expected})
            await self.progress.emit(stage='material_verified',package=name,downloaded_bytes=info['bytes'])
        if not records:
            raise DependencyPreparationBlocked('Material preflight source set is empty')
        digest=hashlib.sha256(json.dumps(records,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        return {'kind':'package-material-preflight','status':'ready','materials':records,'sha256':digest}

    async def fetch(self, url, *, index=False, range_bytes=None, cached_only=False, source_hosts=None):
        if range_bytes is not None and (index or not isinstance(range_bytes,int) or not 16384<=range_bytes<=4*1024**2):
            raise ValueError('Bounded package ranges require 16 KiB to 4 MiB')
        if url.startswith('material:'):
            self.validate_url(url.split('#',1)[0])
            match = re.fullmatch(r'material:sha256:([a-f0-9]{64})/([A-Za-z0-9_][A-Za-z0-9_.+-]{0,255})(?:#sha256=([a-f0-9]{64}))?',url)
            if not self.allow_user_imports or not match or (match[3] and match[1] != match[3]):
                raise DependencyPreparationBlocked('Private material identity is not approved')
            path = await self.imported(match[2],match[1])
            if path is None:
                raise DependencyPreparationBlocked("Restore the owner's exact uploaded package bytes")
            return path
        url, fragment = urldefrag(url)
        ceiling = getattr(self, 'max_cache_bytes', None)
        if ceiling == UNLIMITED_MATERIAL_CACHE:
            ceiling = None
        self.validate_url(url)
        if source_hosts is not None and urlsplit(url).hostname not in source_hosts:
            raise DependencyPreparationBlocked('Package source is outside the approved ecosystem origins')
        expected = parse_qs(fragment).get("sha256", [None])[0]
        filename = Path(unquote(urlsplit(url).path)).name or "index.html"
        # Only explicitly imported package archives can satisfy a repository URL.
        if expected and not re.fullmatch(r'[a-f0-9]{64}', expected):
            raise DependencyPreparationBlocked('Package URL has an invalid SHA256')
        imported = await self.imported(filename, expected, source=url) if not index else None
        if imported:
            await self.progress.emit(cache_hit=True, resumed=False, download_file=filename,
                                     downloaded_bytes=imported.stat().st_size, total_bytes=imported.stat().st_size,
                                     repository=urlsplit(url).hostname,
                                     message="复用已校验的安装包", log=f'Verified material cache hit: {url}')
            return imported
        key = hashlib.sha256(url.encode()).hexdigest()
        directory = self.root / "transfers" / key
        directory.mkdir(parents=True, exist_ok=True)
        part, target, record = directory / "payload.part", directory / "payload", directory / "state.json"
        async with material_lease(self.store, str(directory), self.progress), AsyncExitStack() as capacity:
            state = json.loads(record.read_text()) if record.exists() else {}
            if state and state.get('url')!=url:
                raise DependencyPreparationBlocked('Package transfer URL identity changed; retained for inspection')
            if part.exists() and not cached_only:
                if state.get('partial_sha256'):
                    verified=state.get('partial_bytes')
                    if (not isinstance(verified,int) or verified<0 or part.stat().st_size<verified or
                            await asyncio.to_thread(digest_file,part,verified)!=state['partial_sha256']):
                        raise DependencyPreparationBlocked('Package partial checkpoint changed; retained for inspection')
                    # An abrupt controller death may leave an uncommitted tail.
                    # Retain only the prefix whose digest was durably recorded.
                    if part.stat().st_size>verified:
                        with part.open('r+b') as stream:stream.truncate(verified)
                else:
                    # Legacy partials have no verifiable local checkpoint. Never
                    # silently bless them as bytes from a new official transfer.
                    legacy=await asyncio.to_thread(digest_file,part)
                    part.replace(directory/('payload.legacy-'+legacy+'.part'))
                    if record.exists():
                        old_state=hashlib.sha256(record.read_bytes()).hexdigest()
                        shutil.copyfile(record,directory/('state.legacy-'+old_state+'.json'))
                    state={}
            async def checkpoint():
                if part.is_file():
                    state.update(url=url,partial_bytes=part.stat().st_size,
                                 partial_sha256=await asyncio.to_thread(digest_file,part))
                    await asyncio.to_thread(save_json,record,state)
            if target.exists() and state.get("sha256") and (not index or time.time() - state.get("completed_at", 0) < 300):
                if source_hosts is not None and urlsplit(state.get('final_url', url)).hostname not in source_hosts:
                    raise DependencyPreparationBlocked('Cached redirect is outside approved R origins/CDNs')
                actual = await asyncio.to_thread(digest_file, target)
                if actual==state['sha256'] and expected and expected!=actual:
                    raise DependencyPreparationBlocked('Pinned package SHA256 conflicts with verified cache')
                if actual == state["sha256"] and (state.get('total_bytes') is None or target.stat().st_size==state['total_bytes']):
                    await self.progress.emit(cache_hit=True, resumed=False, download_file=filename,
                        downloaded_bytes=target.stat().st_size, total_bytes=target.stat().st_size, bytes_per_second=None, eta_seconds=0,
                        active_downloads=0, message="复用已校验的安装包或索引")
                    return target
                if not cached_only:
                    await self.progress.emit(log=f'Cached material length or SHA256 changed; fetching only {filename}')
                    target.unlink()
            if not index and filename.endswith(('.whl', '.zip', '.tar.gz', '.tgz')):
                for previous_root in self.previous_roots:
                    previous = previous_root / 'transfers' / key
                    payload = previous / 'payload'
                    try:
                        transfer = json.loads((previous / 'state.json').read_text(encoding='utf-8'))
                        digest = transfer['sha256']
                        if (transfer['url'] != url or not transfer.get('completed_at')
                                or not re.fullmatch('[a-f0-9]{64}', digest)
                                or (expected and expected != digest)):
                            continue
                        final_url = transfer.get('final_url', url)
                        self.validate_url(final_url)
                        if source_hosts is not None and urlsplit(final_url).hostname not in source_hosts:
                            continue
                        info = json.loads((previous_root / 'imports' / (digest + '.json')).read_text(encoding='utf-8'))
                        size = payload.stat().st_size
                        if (info['filename'] != filename or info['sha256'] != digest or info['bytes'] != size
                                or transfer.get('total_bytes') not in (None, size)
                                or await asyncio.to_thread(digest_file, payload) != digest):
                            continue
                    except (OSError, ValueError, KeyError, AttributeError, TypeError, DependencyPreparationBlocked):
                        continue
                    self.reused_transfers[key] = {**transfer, 'reused_from_namespace': previous_root.name}
                    await self.progress.emit(cache_hit=True, resumed=False, download_file=filename,
                        downloaded_bytes=size, total_bytes=size, bytes_per_second=None, eta_seconds=0,
                        active_downloads=0, message="复用旧构建缓存中已校验的安装包",
                        log=f'Verified material cache hit: {url} from {previous_root.name}')
                    return payload
            if cached_only:
                raise DependencyPreparationBlocked(f'Complete verified package material missing or changed: {filename}')
            if ceiling is not None:
                capacity_root = getattr(self, 'capacity_root', self.root)
                # Hold the shared capacity lease for the transfer. The part file's
                # current length accounts for the bytes owned by this lease, even
                # when a retry truncates it or starts at a verified offset.
                await capacity.enter_async_context(material_lease(self.store, str(capacity_root) + ':capacity'))
                own_files = {part.absolute(), record.absolute()}
                other_bytes = await asyncio.to_thread(lambda: sum(
                    path.stat().st_size for path in capacity_root.absolute().rglob('*')
                    if path not in own_files and path.is_file()))
            last_error = ""
            last_exception = None
            timeout = httpx.Timeout(connect=self.policy.connection_timeout_seconds,
                read=self.policy.index_timeout_seconds if index else self.policy.download_timeout_seconds,
                write=self.policy.connection_timeout_seconds, pool=self.policy.connection_timeout_seconds)
            # No total transfer deadline. Read timeout measures actual network inactivity.
            from network_egress import client_options
            async with httpx.AsyncClient(timeout=timeout, trust_env=False, **client_options('packages')) as client:
                attempt=1
                while attempt<=self.policy.download_attempts:
                    offset = part.stat().st_size if part.exists() else 0
                    validator = state.get("etag")
                    if not validator or validator.startswith('W/'):
                        validator=state.get('last_modified')
                    if offset and not validator:
                        offset = 0  # Cannot safely append bytes from an unidentifiable entity.
                    headers = {"Accept-Encoding": "identity"}
                    if range_bytes:
                        headers['Range']=f'bytes={offset}-{offset+range_bytes-1}'
                    elif offset:
                        headers['Range']=f'bytes={offset}-'
                    if offset:
                        headers['If-Range']=validator
                    response=None
                    try:
                        remote = url
                        redirects=[]
                        async with AsyncExitStack() as stack:
                            await stack.enter_async_context(asyncio.timeout(self.policy.index_timeout_seconds if index else None))
                            # Check each redirect before following it (including CDN redirects).
                            for _ in range(10):
                                self.validate_url(remote)
                                if source_hosts is not None and urlsplit(remote).hostname not in source_hosts:
                                    raise DependencyPreparationBlocked('Package redirect is outside approved R origins/CDNs')
                                response = await stack.enter_async_context(client.stream("GET", remote, headers=headers))
                                if response.is_redirect:
                                    target_url=urljoin(remote, response.headers["location"])
                                    redirects.append({'url':remote,'status':response.status_code,'location':target_url})
                                    remote = target_url
                                    continue
                                break
                            else:
                                raise ValueError("Repository redirect loop")
                            if response.status_code == 416 and offset:
                                # Re-request from zero rather than trusting a partial file as complete.
                                part.unlink(missing_ok=True)
                                state = {}
                                raise ValueError("Remote range changed; restarting this file")
                            response.raise_for_status()
                            if response.headers.get("content-encoding", "identity") != "identity":
                                raise ValueError("Repository ignored identity transfer encoding")
                            resumed = response.status_code == 206 and offset > 0
                            current_validator = response.headers.get("etag")
                            if not current_validator or current_validator.startswith('W/'):
                                current_validator=response.headers.get('last-modified')
                            end=None
                            if response.status_code == 206:
                                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", response.headers.get("content-range", ""))
                                if (not match or match[3]=='*' or int(match[1])!=offset
                                        or not offset<=int(match[2])<int(match[3])
                                        or (range_bytes and int(match[2])>=offset+range_bytes)
                                        or (offset and (not validator or current_validator!=validator))
                                        or (offset and state.get('total_bytes') is not None and int(match[3])!=state['total_bytes'])):
                                    raise ValueError("Repository returned an incompatible range")
                                total=int(match[3]);end=int(match[2])
                                if int(response.headers.get('content-length',end-offset+1))!=end-offset+1:
                                    raise ValueError('Repository range length disagrees with Content-Range')
                                if end+1<total and not current_validator:
                                    raise ValueError('Segmented transfer requires an entity validator')
                            else:
                                offset = 0
                                total = int(response.headers["content-length"]) if "content-length" in response.headers else None
                            prefix={k:state[k] for k in ('partial_sha256','partial_bytes','segments_completed','range_history') if resumed and k in state}
                            next_state = {**prefix,'failures':state.get('failures',[]),"url": url, "etag": response.headers.get("etag"),
                                "last_modified": response.headers.get("last-modified"), "total_bytes": total,
                                'final_url':remote,'http_status':response.status_code,'redirects':redirects,
                                'tls_verification':'httpx-default'}
                            available = None
                            if ceiling is not None:
                                state_bytes = len(json.dumps(next_state, ensure_ascii=False).encode('utf-8'))
                                available = ceiling - other_bytes - state_bytes
                                if total is not None and total > available:
                                    raise DependencyPreparationBlocked(f'Package {filename} needs {total} bytes; material budget remaining={max(0,available-offset)}; approval is required before downloading')
                            state = next_state
                            await asyncio.to_thread(save_json, record, state)
                            started, received = time.monotonic(), offset
                            await self.progress.emit(stage="downloading", repository=urlsplit(url).netloc,
                                download_file=filename, downloaded_bytes=offset, total_bytes=total, retry_attempt=attempt,
                                cache_hit=False, resumed=resumed, bytes_per_second=None, eta_seconds=None,
                                active_downloads=1,
                                message="正在续传安装包" if resumed else "正在下载依赖文件")
                            with part.open("ab" if resumed else "wb") as stream:
                                async for chunk in response.aiter_raw():
                                    if received+len(chunk)>(end+1 if end is not None else total or float('inf')):
                                        raise ValueError('Repository sent more bytes than its declared range/length')
                                    if available is not None and received + len(chunk) > available:
                                        raise DependencyPreparationBlocked('Package material cache capacity exhausted')
                                    await asyncio.to_thread(stream.write, chunk)
                                    await asyncio.to_thread(stream.flush)
                                    received += len(chunk)
                                    rate = (received - offset) / max(time.monotonic() - started, 0.001)
                                    await self.progress.emit(force=False, downloaded_bytes=received, total_bytes=total,
                                        bytes_per_second=round(rate), eta_seconds=round((total - received) / rate) if total and rate else None)
                            if end is not None and received!=end+1:
                                raise ValueError('Incomplete package range')
                            if end is not None:
                                state['segments_completed']=state.get('segments_completed',0)+1
                                state['range_history']=(state.get('range_history',[])+[{'requested':headers.get('Range'),
                                    'content_range':response.headers['content-range'],'etag':response.headers.get('etag'),
                                    'bytes':received-offset}])[-64:]
                            if end is not None and received<total:
                                await checkpoint()
                                # Successful segments do not consume the finite
                                # whole-transfer failure/retry budget.
                                continue
                            if total is not None and received != total:
                                raise ValueError("Incomplete package response")
                            actual = await asyncio.to_thread(digest_file, part)
                            if expected and actual != expected:
                                part.unlink(missing_ok=True)
                                state = {}
                                raise ValueError("Repository SHA256 verification failed")
                            os.replace(part, target)
                            state.update(sha256=actual, completed_at=time.time())
                            state.pop('partial_sha256',None);state.pop('partial_bytes',None)
                            await asyncio.to_thread(save_json, record, state)
                            # Register valid archives so offline imports and automatic downloads share one collection.
                            ecosystem = "python" if filename.endswith(".whl") else "r"
                            if filename.endswith((".whl", ".zip", ".tar.gz", ".tgz")) and not index:
                                await self.register(target, filename, ecosystem, source=url)
                            await self.progress.emit(downloaded_bytes=received, total_bytes=total, eta_seconds=0, active_downloads=0)
                            return target
                    except (asyncio.CancelledError, DependencyPreparationBlocked):
                        await checkpoint()
                        raise
                    except (httpx.HTTPError, ValueError, OSError, TimeoutError) as error:
                        await checkpoint()
                        last_exception = error
                        phase = 'repository index' if index else 'package download'
                        last_error = redact(phase + ': ' + type(error).__name__ + ": " + str(error) + ' url=' + url + ' final=' + remote)
                        state.setdefault('url',url)
                        state['last_failure']={'attempt':attempt,'type':type(error).__name__,
                            'reason':last_error,'http_status':response.status_code if response is not None else None,
                            'requested_range':headers.get('Range')}
                        state['failures']=(state.get('failures',[])+[state['last_failure']])[-64:]
                        await asyncio.to_thread(save_json,record,state)
                        permanent = isinstance(error, httpx.HTTPStatusError) and error.response.status_code in {400, 401, 403, 404, 410}
                        if permanent or attempt == self.policy.download_attempts:
                            break
                        rate_limited = response is not None and response.status_code == 429
                        delay = retry_after_seconds(response, attempt) if rate_limited else min(attempt, 3)
                        if delay >= self.policy.timeout_seconds:
                            break
                        await self.progress.emit(stage="retrying", retry_attempt=attempt + 1,
                            repository=urlsplit(remote).hostname, download_file=filename,
                            message=f'仓库限流，等待 {delay:g} 秒后重试' if rate_limited else
                            '连接中断或长时间无数据，保留已下载部分后重试', log=last_error)
                        await asyncio.sleep(delay)
                        attempt+=1
            await self.progress.emit(stage="blocked", manual_import_available=True,
                message="仓库下载未完成，已保留安装包；可重试或手动导入本地包", log=last_error)
            raise DependencyPreparationBlocked("Package transfer failed; partial files retained. " + last_error) from last_exception


class IndexLinks(HTMLParser):
    def __init__(self, broker, remote):
        super().__init__(convert_charrefs=False)
        self.broker, self.remote, self.output = broker, remote, []

    def handle_starttag(self, tag, attrs):
        rewritten = []
        for key, value in attrs:
            if tag == "a" and key == "href" and value:
                remote = urljoin(self.remote, value)
                local = self.broker.file_url(remote)
                value = local + ("#" + urlsplit(remote).fragment if urlsplit(remote).fragment else "")
            rewritten.append(key if value is None else f'{key}="{html.escape(value, quote=True)}"')
        self.output.append("<" + tag + (" " + " ".join(rewritten) if rewritten else "") + ">")

    def handle_endtag(self, tag): self.output.append(f"</{tag}>")
    def handle_data(self, data): self.output.append(data)
    def handle_entityref(self, name): self.output.append("&" + name + ";")
    def handle_charref(self, name): self.output.append("&#" + name + ";")


class DownloadBroker:
    """Ephemeral, loopback-only transport bridge for pip and R's resolvers."""
    def __init__(self, materials, *, listen_host="127.0.0.1", advertise_host=None, unix_socket=None):
        self.materials, self.files, self.sources = materials, {}, {}
        self.listen_host, self.advertise_host = listen_host, advertise_host or listen_host
        self.unix_socket = unix_socket
        self.token, self.tasks, self.errors = uuid4().hex, set(), []
        self.error_records=[]

    async def __aenter__(self):
        if self.unix_socket is not None:
            self.server = await asyncio.start_unix_server(self.handle, self.unix_socket)
            # The containing host directory is private. Docker mounts only this socket.
            self.unix_socket.chmod(0o666)
            port = 18762
        else:
            self.server = await asyncio.start_server(self.handle, self.listen_host, 0)
            port = self.server.sockets[0].getsockname()[1]
        self.base = f"http://{self.advertise_host}:{port}/{self.token}"
        return self

    async def __aexit__(self, *exc):
        self.server.close()
        tasks = tuple(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.server.wait_closed()

    def index_url(self, source):
        key = str(len(self.sources))
        self.sources[key] = source.rstrip("/")
        return self.base + "/index/" + key

    def file_url(self, url):
        clean, _ = urldefrag(url)
        self.materials.validate_url(clean)
        key = hashlib.sha256(url.encode()).hexdigest()
        self.files[key] = url
        return self.base + "/file/" + key + "/" + quote(Path(urlsplit(clean).path).name)

    async def handle(self, reader, writer):
        task = asyncio.current_task()
        self.tasks.add(task)
        try:
            request = (await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 30)).decode("latin-1")
            method, raw, _ = request.split("\r\n", 1)[0].split(" ", 2)
            path = urlsplit(raw).path
            prefix = "/" + self.token + "/"
            if method not in {"GET", "HEAD"} or not path.startswith(prefix):
                raise ValueError("Unknown private download route")
            route = path[len(prefix):]
            if route.startswith("index/"):
                _, source, suffix = (route + "/").split("/", 2)
                suffix = suffix.rstrip("/") + "/"
                if ".." in unquote(suffix).split("/"):
                    raise ValueError("Invalid index path")
                remote = self.sources[source] + "/" + suffix
                file = await self.materials.fetch(remote, index=True)
                parser = IndexLinks(self, remote)
                parser.feed(await asyncio.to_thread(file.read_text, encoding="utf-8"))
                body = "".join(parser.output).encode()
                writer.write(f"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode())
                if method == "GET":
                    writer.write(body)
                await writer.drain()
            else:
                source_hosts = None
                if route.startswith("fetch"):
                    remote = parse_qs(urlsplit(raw).query)["url"][0]
                    if self.materials.policy.r_official_sources_only:
                        source_hosts = OFFICIAL_R_HOSTS
                else:
                    _, key, name = route.split("/", 2)
                    remote = self.files[key]
                    if name.endswith(".metadata"):
                        parsed, _ = urldefrag(remote)
                        remote = parsed + ".metadata"
                file = await self.materials.fetch(remote, source_hosts=source_hosts,
                    index=not urlsplit(remote).path.endswith((".whl", ".zip", ".tar.gz", ".tgz")))
                writer.write(f"HTTP/1.1 200 OK\r\nContent-Length: {file.stat().st_size}\r\nConnection: close\r\n\r\n".encode())
                if method == "GET":
                    with file.open("rb") as stream:
                        while chunk := await asyncio.to_thread(stream.read, 256 * 1024):
                            writer.write(chunk)
                            await writer.drain()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            from execution_evidence import exception_text, exception_facts, record_cleanup_failure
            record_cleanup_failure(None, error, source='package material bridge')
            self.errors.append(exception_text(error))
            with suppress(Exception):
                upstream = error if isinstance(error, httpx.HTTPStatusError) else error.__cause__
                status = upstream.response.status_code if isinstance(upstream, httpx.HTTPStatusError) else 502
                self.error_records.append({'url':redact(locals().get('remote','')),'http_status':
                    upstream.response.status_code if isinstance(upstream,httpx.HTTPStatusError) else None,
                    'bridge_status':status,'type':type(error).__name__,'reason':redact(str(error)),
                    'exception':exception_facts(error)})
                writer.write(f"HTTP/1.1 {status} Upstream Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode("ascii"))
                await writer.drain()
        finally:
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()
            self.tasks.discard(task)


R_DOWNLOAD_BRIDGE = r'''
.bioagent_original_download <- utils::download.file
.bioagent_download <- function(url, destfile, method, quiet=FALSE, mode="w", cacheOK=TRUE, ...) {
  statuses <- integer(length(url))
  for (i in seq_along(url)) {
    statuses[i] <- tryCatch({
      if (!grepl("^https?://", url[i])) {
        .bioagent_original_download(url[i], destfile[i], quiet=quiet, mode=mode, cacheOK=cacheOK, ...)
      } else {
        address <- paste0("__BROKER__/fetch?url=", utils::URLencode(url[i], reserved=TRUE))
        .bioagent_original_download(address, destfile[i], method="libcurl", quiet=quiet,
          mode=mode, cacheOK=cacheOK, ...)
      }
    }, error=function(e) {
      if (length(url) == 1L) stop(e)
      warning(conditionMessage(e), call.=FALSE)
      1L
    })
  }
  if (length(url) == 1L) return(invisible(statuses[1]))
  if (!any(statuses == 0L)) stop("Dependency transfer failed; downloaded material retained")
  # R's download.packages() selects successful bulk downloads from this
  # attribute; a bare 0 silently discards every downloaded package.
  invisible(structure(0L, retvals=statuses))
}
assignInNamespace("download.file", .bioagent_download, ns="utils")
download.file <- .bioagent_download
'''
