"""Controlled package preparation and immutable image publication.

EnvironmentManager owns selection and approval; this backend materializes its exact locks.
PackageInstaller owns installer commands and PackageMaterials owns transfers.
No analysis container installs packages or receives this adapter's network/mounts.
"""
from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, suppress
import json
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from uuid import uuid4

from pydantic import Field, model_validator

from capability_types import EnvironmentPolicy, DependencyPreparationBlocked
from package_installation import PackageInstaller, tree_manifest, dependency_cache_key, DOCKER_IMAGE_PROBE, PYTHON_PROBE, R_PROBE
from package_materials import DownloadBroker, material_lease
from planning import fingerprint
from resources import StrictModel
from agent_types import AgentNotConfigured
from dependency_diagnostics import classify_failure, redact, save_private
from r_dependency_support import validate_runtime


async def prepare_locked_packages(manager, agent, backend, requirements, *, policy, artifacts, progress=None, force_reinstall=()):
    """Install an already resolved exact set through the controlled Docker backend.

    This is an internal build step: no template choice, Tool catalog, version
    relaxation or independent environment management is performed here.
    """
    from capability_types import validate_package_requirements
    from package_installation import DependencyProgress, DependencyVerificationIncomplete
    from package_materials import save_json

    packages = validate_package_requirements(requirements)
    if any(p.ecosystem not in {'python', 'r'} or p.version is None for p in packages):
        raise DependencyPreparationBlocked('The Docker builder requires exact resolved package versions')
    backend.owner = agent.context.user_id
    backend.materials = manager.materials(backend.owner, backend.identity, DependencyProgress(progress))
    backend.materials.max_cache_bytes = backend.build.max_material_bytes
    backend.materials.allow_user_imports = getattr(backend, 'allow_user_imports', False)
    backend.materials.selected_artifacts = {(a.filename, a.sha256) for a in artifacts}
    backend.offline = True
    source = backend.cache_source_identity()
    key = dependency_cache_key(backend.owner, backend.identity, packages, source)
    target = manager.root / key
    published = False
    async with material_lease(manager.store, 'environment-build:' + key, backend.progress):
        stage = manager.root / (key + '-staging-' + uuid4().hex)
        try:
            if (target / 'ready.json').is_file():
                receipt = json.loads((target / 'ready.json').read_text())
                if (receipt.get('owner'), receipt.get('backend'), receipt.get('requirements')) != (
                    backend.owner, backend.identity, [p.model_dump(mode='json') for p in packages]
                ) or tree_manifest(target, policy.max_environment_bytes) != receipt.get('manifest'):
                    raise DependencyPreparationBlocked('Prepared cache identity or bytes changed')
                stage.mkdir(parents=True)
                versions = await backend.probe(packages, stage, policy, target)
            else:
                if target.exists():
                    raise DependencyPreparationBlocked('Incomplete environment publication requires reconciliation')
                stage.mkdir(parents=True)
                versions = await backend.probe(packages, stage, policy)
                unresolved = {k:v for k,v in versions.items() if isinstance(v, dict)}
                if unresolved:
                    raise DependencyVerificationIncomplete(unresolved)
                missing = [p for p in packages if p.ecosystem+':'+p.name in force_reinstall or not p.matches_version(versions.get(p.ecosystem + ':' + p.name))]
                if missing:
                    if not policy.allow_install:
                        raise DependencyPreparationBlocked('Controlled installation is disabled')
                    if not policy.allow_unlisted_packages and any(
                        p.name not in getattr(policy, 'allowed_' + p.ecosystem + '_packages') for p in missing
                    ):
                        raise DependencyPreparationBlocked('Resolved package is outside the installation catalog')
                    await backend.install(missing, stage, policy)
                    versions = await backend.probe(packages, stage, policy, stage)
                if any(not p.matches_version(versions.get(p.ecosystem + ':' + p.name)) for p in packages):
                    raise DependencyPreparationBlocked('Actual package versions differ from the resolved lock')
                receipt = {'status':'ready', 'key':key, 'owner':backend.owner,
                    'backend':backend.identity, 'requirements':[p.model_dump(mode='json') for p in packages],
                    'versions':versions, 'libraries':{}, 'resources':[]}
                receipt.update(backend.receipt_metadata(stage))
                receipt['manifest'] = tree_manifest(stage, policy.max_environment_bytes)
                save_json(stage / 'ready.json', receipt)
                stage.rename(target)
            if any(not p.matches_version(versions.get(p.ecosystem + ':' + p.name)) for p in packages):
                raise DependencyPreparationBlocked('Actual package versions differ from the resolved lock')
            if versions != receipt['versions']:
                raise DependencyPreparationBlocked('Prepared image inventory changed')
            published = True
            return receipt
        finally:
            await backend.finish_preparation(published=published)
            if stage.exists() and stage.resolve().is_relative_to(manager.root):
                shutil.rmtree(stage)

RECIPE_DIGEST=fingerprint([Path(__file__).with_name(name).read_text(encoding='utf-8') for name in (
    'docker_dependencies.py','docker_dependency_worker.py','package_installation.py',
    'r_dependency_support.py','dependency_diagnostics.py','package_materials.py','network_egress.py')])


class DockerPreparationSettings(StrictModel):
    root: Path
    # Operator-owned system preparation receipt; never a user-provided image tag.
    system_preparation: Path | None = None
    max_images: int = Field(default=12, ge=1, le=100)
    max_receipts: int = Field(default=256, ge=1)
    max_failures: int = Field(default=64, ge=1)
    max_cache_bytes: int = Field(default=8*1024**3, ge=128*1024**2)
    max_material_bytes: int = Field(default=2*1024**3, ge=1024)
    memory_bytes: int | None = Field(default=2*1024**3, ge=128*1024**2)
    cpus: float = Field(default=2, gt=0)
    pids: int = Field(default=128, ge=16)

    @model_validator(mode='after')
    def safe_root(self):
        if not self.root.is_absolute() or ',' in str(self.root) or os.name != 'posix':
            raise ValueError('Linux preparation requires an absolute private cache root')
        return self


class _BuildProcess:
    def __init__(self):
        self.settings = SimpleNamespace(python=Path('python'), rscript=Path('Rscript'), library=Path('/usr/local/lib/R/site-library'))
        self.config_hash = 'docker-preparation-adapter/v1'
        self._slots = asyncio.Semaphore(1)

    def _child_environment(self, directory):
        # Only Docker CLI control runs here. No user package executes in the API.
        return {'PATH':os.environ.get('PATH',os.defpath),'HOME':str(Path.home()),'LANG':'C.UTF-8'}


class DockerPreparedPackageBackend(PackageInstaller):
    external_environment = True
    can_prepare = True

    def __init__(self, executor, *, progress=None):
        super().__init__(_BuildProcess(), progress=progress)
        self.compute = executor
        self.config = executor.environments[executor.default_environment]
        self.base = executor.image_identities.get(self.config.id)
        if not self.config.image_dependencies or not self.base:
            raise DependencyPreparationBlocked('Verify the fixed Linux base before preparing dependencies')
        self.build = DockerPreparationSettings.model_validate(executor.dependency_preparation)
        self.stack = AsyncExitStack()
        self.created = None
        self.binding = None
        self.requested = ()
        self.owner = None
        self.source_identity=[]
        self.configure_policy(getattr(executor,'environment_policy',EnvironmentPolicy()))

    def configure_policy(self, policy):
        self.policy = policy
        self.system_preparation=self._system_preparation()
        from urllib.parse import urlsplit
        sources={name:getattr(policy,name) for name in ('python_repository','python_fallback_repositories',
            'cran_repository','cran_fallback_repositories','bioconductor_mirrors')}
        for values in sources.values():
            for source in (values if isinstance(values,tuple) else (values,)):
                parsed=urlsplit(source)
                if parsed.username or parsed.password or parsed.query or parsed.fragment:
                    raise DependencyPreparationBlocked('Credentialed or parameterized package sources are not supported by this image recipe')
        self.identity = fingerprint({'protocol':'docker-prepared-dependencies/v1','base':self.base,
            'sources':sources,'recipe':fingerprint([DOCKER_IMAGE_PROBE,PYTHON_PROBE,R_PROBE,RECIPE_DIGEST]),
            'build_memory_bytes':self.build.memory_bytes,
            'r_version':policy.required_r_version,'bioconductor_target':policy.bioconductor_version,
            'official_only':policy.r_official_sources_only,
            'system_preparation':self.system_preparation,
            'system_packages_added':self.system_preparation['packages'] if self.system_preparation else []})

    def _system_preparation(self):
        path=self.build.system_preparation
        if path is None:
            return None
        return self._read_system_preparation(path,depth=0)

    def _read_system_preparation(self,path,*,depth):
        try:
            if depth>2:
                raise ValueError('Only the approved three-stage system preparation chain is supported')
            if not path.is_absolute():
                raise ValueError('System evidence requires an operator-owned absolute path')
            packet=json.loads(path.read_text(encoding='utf-8'))
            def read_evidence(item):
                target=(path.parent/item['path']).resolve()
                if not target.is_relative_to(path.parent.resolve()):
                    raise ValueError('System evidence escapes its directory')
                payload=target.read_bytes()
                if hashlib.sha256(payload).hexdigest()!=item['sha256']:
                    raise ValueError('System evidence bytes changed')
                return target,payload
            parent=None
            if packet.get('parent_evidence'):
                target,_=read_evidence(packet['parent_evidence'])
                parent=self._read_system_preparation(target,depth=depth+1)
            expected_parent=parent['image_id'] if parent else self.base['image_id']
            records={}
            for name in ('closure','installation','install_stdout','runtime'):
                item=packet['evidence'][name]
                _,payload=read_evidence(item)
                records[name]=payload
            plan=json.loads(records['closure'])
            installed=json.loads(records['installation'])
            runtime=json.loads(records['runtime'])
            observed=json.loads(records['install_stdout'].decode().splitlines()[-1])
            closure=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            if (closure!=packet['closure_sha256'] or plan.get('base_image',plan.get('toolchain_parent',plan.get('parent_image')))!=expected_parent
                    or installed['base_image']!=expected_parent or installed['image_id']!=packet['image_id']
                    or installed['installer_exit_code']!=0 or installed['recipe_sha256']!=packet['recipe_sha256']
                    or observed['verified_closure']!=plan['packages'] or observed['base_packages_unchanged'] is not True
                    or runtime['status']!='passed' or runtime['image_unchanged'] is not True
                    or runtime['image_id']!=packet['image_id']
                    or not runtime['profiles']
                    or any(p['status']!='passed' or p['exit_code']!=0 for p in runtime['profiles'].values())):
                raise ValueError('System install/runtime proof does not match approved parent')
            stopped=installed['after_stop']
            if stopped['Running'] or stopped['Pid']!=0 or stopped['OOMKilled']:
                raise ValueError('System preparation did not safely stop')
            packages=(parent['packages'] if parent else [])+plan['packages']
            if len({p['Package'] for p in packages})!=len(packages):
                raise ValueError('System preparation would replace a parent package')
            result={'image_id':packet['image_id'],'closure_sha256':closure,
                    'recipe_sha256':packet['recipe_sha256'],'evidence':packet['evidence'],
                    'packages':packages}
            if parent:
                result.update(parent=parent,parent_evidence=packet['parent_evidence'])
            return result
        except (OSError,ValueError,KeyError,TypeError) as error:
            raise DependencyPreparationBlocked('System preparation evidence invalid: '+str(error)) from error

    async def _build_parent(self):
        proof=self.system_preparation
        if proof is None:
            return self.base['image_id']
        if self._system_preparation()!=proof:
            raise DependencyPreparationBlocked('System preparation changed after authorization')
        stages=[];stage=proof
        while stage:
            stages.append(stage);stage=stage.get('parent')
        _,text,_=await self.compute._cli('image','inspect',*(s['image_id'] for s in stages),self.base['image_id'])
        images=json.loads(text)
        for stage,current,parent in zip(stages,images,images[1:]):
            layers=parent['RootFS']['Layers']
            if (current['Id']!=stage['image_id'] or current['Os']!='linux' or current['Architecture']!='amd64'
                    or current['RootFS']['Layers'][:len(layers)]!=layers
                    or (current['Config'].get('Labels') or {}).get('org.bioagent.system-recipe')!=stage['recipe_sha256']):
                raise DependencyPreparationBlocked('System build parent identity/provenance changed')
        inventories=[]
        for image in (self.base['image_id'],proof['image_id']):
            _,text,_=await self.compute._cli('run','--rm','--pull=never','--network=none','--read-only',
                '--cap-drop=ALL','--security-opt=no-new-privileges','--security-opt=seccomp=builtin',
                '--user',self.config.user,'--cpus=1','--memory=134217728','--memory-swap=134217728',
                '--pids-limit=32','--entrypoint=dpkg-query',image,'-W','-f=${Package}\t${Version}\t${Architecture}\t${Status}\n',timeout=30)
            inventories.append({r.split('\t')[0]:r.split('\t')[1:3] for r in text.splitlines() if r.endswith('install ok installed')})
        before,after=inventories
        added={p['Package']:[p['Version'],p['Architecture']] for p in proof['packages']}
        if set(before)&set(added) or after!={**before,**added}:
            raise DependencyPreparationBlocked('System parent package inventory differs from approved closure or base')
        return proof['image_id']

    def cache_source_identity(self):
        selected=[]
        seen={}
        for path in sorted((self.materials.root/'imports').glob('*.json')):
            info=json.loads(path.read_text())
            if self.materials.selected_artifacts is not None and (info['filename'],info['sha256']) not in self.materials.selected_artifacts:
                continue
            name=(info['ecosystem'],info['name'].lower().replace('-','_'),info['version'])
            if name in seen and seen[name]!=info['sha256']:
                raise DependencyPreparationBlocked('Conflicting same-version package materials; explicit source reconciliation is required')
            seen[name]=info['sha256']
            origin=self.materials.root/'origins'/(info['sha256']+'.json')
            if self.materials.selected_artifacts is not None or not origin.exists() or 'manual' in json.loads(origin.read_text())['sources']:
                selected.append({k:info[k] for k in ('ecosystem','name','version','sha256','filename')})
        self.source_identity=selected
        return selected

    def dependency_environment_id(self, ecosystem):
        return self.compute.dependency_environment_id(ecosystem)

    def download_broker(self):
        self.last_broker=DownloadBroker(self.materials,unix_socket=self.broker_socket)
        return self.last_broker

    async def _run_installer(self, policy):
        names = ('stdout', 'stderr')
        log_directory = self._installer_log_directory(policy)
        self.installer_log_directory = log_directory
        paths = {f'{kind}-{name}': log_directory/f'{kind}-{name}.log'
                 for kind in ('build', 'installer') for name in names}
        for path in paths.values():
            save_private(path, '')
        process=await asyncio.create_subprocess_exec(self.compute.docker,'exec',self.container,
            'python','-I','/control/install.py',stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
        self.installer_exit_code=None
        self.log_truncated=False
        remaining = policy.max_log_bytes
        first_packet = last_packet = None
        tails = dict.fromkeys(names, b'')

        def append(path, value):
            with path.open('a', encoding='utf-8', newline='') as log:
                log.write(value)

        async def collect(stream, name):
            nonlocal remaining, first_packet, last_packet
            pending = bytearray()
            native_pending = {stream_name: [] for stream_name in names}
            while True:
                chunk = await stream.read(65536)
                tails[name] = (tails[name] + chunk)[-2000:]
                boundary = chunk.rfind(b'\n') + 1
                end = len(pending) + boundary if boundary else 0
                pending.extend(chunk)
                if not chunk:
                    end = len(pending)
                complete = bytes(pending[:end])
                del pending[:end]
                logs = {}
                retained = complete
                if remaining is not None:
                    if len(complete) > remaining:
                        self.log_truncated = True
                        retained = complete[:remaining]
                        retained = retained[:retained.rfind(b'\n') + 1]
                    remaining = max(0, remaining - len(complete))
                if retained:
                    logs[f'build-{name}'] = [redact(retained.decode(errors='replace'))]
                if name == 'stdout':
                    parsed_bytes = 0
                    for line in complete.split(b'\n'):
                        parsed_bytes += len(line)
                        keep_native = parsed_bytes <= len(retained)
                        parsed_bytes += 1
                        if not line:
                            continue
                        try:
                            packet = json.loads(line)
                        except (ValueError, UnicodeDecodeError):
                            continue
                        if not isinstance(packet, dict):
                            continue
                        if 'runtime_isolation' in packet:
                            first_packet = line
                        if 'prepared_libraries' in packet:
                            last_packet = line
                        if packet.get('build_failure'):
                            self.worker_failure = packet['build_failure']
                        if packet.get('r_resolution'):
                            await asyncio.to_thread(save_private, self.directory/'r-resolution.json', packet['r_resolution'])
                        progress = packet.get('installer_progress')
                        if isinstance(progress, dict) and progress.get('stage') in ('installing', 'verifying'):
                            await self._report_installer_progress(progress)
                        native = packet.get('build_stream')
                        value = packet.get('text')
                        if not keep_native or native not in names or not isinstance(value, str):
                            continue
                        boundary = value.rfind('\n') + 1
                        if boundary:
                            native_pending[native].append(value[:boundary])
                            logs.setdefault(f'installer-{native}', []).append(redact(''.join(native_pending[native])))
                            native_pending[native].clear()
                        native_pending[native].append(value[boundary:])
                    if not chunk:
                        for native, parts in native_pending.items():
                            if parts:
                                logs.setdefault(f'installer-{native}', []).append(redact(''.join(parts)))
                for stream_name, parts in logs.items():
                    await asyncio.to_thread(append, paths[stream_name], ''.join(parts))
                if not chunk:
                    return

        tasks = [asyncio.create_task(collect(getattr(process, name), name)) for name in names]
        readers = asyncio.gather(*tasks)
        try:
            async with asyncio.timeout(policy.timeout_seconds+30):
                await asyncio.shield(readers)
                self.installer_exit_code=await process.wait()
                output = (b'\n'.join(packet for packet in (first_packet, last_packet) if packet)
                          if not self.installer_exit_code else tails['stdout'])
                return self.installer_exit_code, output.decode(errors='replace'), tails['stderr'].decode(errors='replace')
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
            await asyncio.gather(*tasks,return_exceptions=True)
            if readers.done() and not readers.cancelled():
                readers.exception()
            await process.communicate()
            self.installer_exit_code=process.returncode

    async def _report_installer_progress(self, progress):
        current = self.progress.packet
        stage = progress['stage']
        if stage == 'installing' and current.get('active_downloads'):
            return
        package = redact(progress['package'])[:400] if progress.get('package') else None
        message = '正在编译或安装依赖' if stage == 'installing' else '正在核验已安装依赖'
        if stage == 'installing' and package and ',' not in package:
            message += ' · ' + package
        if progress.get('message'):
            message += ' · ' + redact(progress['message'])[:400]
        updates = dict(
            stage=stage, message=message,
            package=package,
            repository=redact(progress['repository'])[:400] if progress.get('repository') else None,
            active_downloads=0,
            download_file=None, downloaded_bytes=None, total_bytes=None,
            bytes_per_second=None, eta_seconds=None, retry_attempt=None, cache_hit=None, resumed=None)
        if any(current.get(key) != value for key, value in updates.items()):
            await self.progress.emit(**updates)

    def _installer_log_directory(self, policy):
        if policy.max_log_bytes is None:
            # Diagnostics use the existing private log area and do not count
            # toward the size of the prepared environment's manifest.
            return self.directory.parent / '_logs' / self.directory.name
        return self.directory

    async def _failure_evidence(self, error):
        """Observe cgroup and the original Docker state before cleanup."""
        cgroup={}; before={}; after={}
        try:
            code,text,_=await self.compute._cli('inspect',self.container,check=False)
            if code==0:
                before=json.loads(text)[0]['State']
                if before.get('Running'):
                    probe="import pathlib,json; print(json.dumps({n:pathlib.Path('/sys/fs/cgroup/'+n).read_text() for n in ['memory.events','memory.peak','memory.current','memory.max','cpu.max','pids.max']}))"
                    rc,out,_=await self.compute._cli('exec',self.container,'python','-I','-c',probe,check=False,timeout=10)
                    if rc==0:
                        cgroup=json.loads(out)
                    await self.compute._cli('stop','--time','2',self.container,check=False,timeout=15)
                rc,text,_=await self.compute._cli('inspect',self.container,check=False)
                if rc==0:
                    after=json.loads(text)[0]['State']
        except (Exception, asyncio.CancelledError) as observation_error:
            cgroup['observation_error']=type(observation_error).__name__
        reason=redact(str(error))
        log_directory = getattr(self, 'installer_log_directory', self.directory)
        paths = [log_directory/name for name in (
            'build-stdout.log','build-stderr.log','installer-stdout.log','installer-stderr.log')]
        paths.append(self.directory/'r-resolution.json')
        paths = [path for path in paths if path.is_file()]

        def log_lines():
            for path in paths:
                with path.open(encoding='utf-8') as stream:
                    yield from stream

        kind = await asyncio.to_thread(classify_failure, reason, state=before, cgroup=cgroup, lines=log_lines())
        failure={'owner':self.owner,'backend':self.identity,'base':self.base,
            'requirements':[p.model_dump(mode='json') for p in self.requested],
            'error':reason,'failure_kind':kind,
            'stage':getattr(self,'failure_stage','build'),'exit_code':getattr(self,'installer_exit_code',None),
            'worker':getattr(self,'worker_failure',None),'log_truncated':getattr(self,'log_truncated',False),
            'transfers':getattr(getattr(self,'last_broker',None),'error_records',[]),
            'container':self.container,'state_before_stop':before,'state_after_stop':after,'cgroup':cgroup,
            'stop_confirmed':after.get('Running') is False and after.get('Pid')==0,'observed_at':time.time()}
        identifier=uuid4().hex
        folder=self.build.root/'failures'/identifier
        if paths:
            folder.mkdir(parents=True, mode=0o700)
            for path in paths:
                await asyncio.to_thread(shutil.move, path, folder/path.name)
        save_private(self.build.root/'failures'/(identifier+'.json'),failure)
        self.failure=failure

    def receipt_metadata(self, directory):
        binding=json.loads((Path(directory)/'image-environment.json').read_text())
        key=dependency_cache_key(self.owner,self.identity,self.requested,self.source_identity)
        folder=self.build.root/'receipts'
        folder.mkdir(parents=True,exist_ok=True)
        target=folder/(key+'-'+fingerprint(binding))
        if not target.exists() and len(list(folder.iterdir()))>=self.build.max_receipts:
            raise DependencyPreparationBlocked('Receipt cache is full; referenced evidence will not be evicted')
        from package_materials import save_json
        save_json(target,{'binding':binding,'manifest':tree_manifest(Path(directory),None)})
        return {'image_binding':binding,'source_identity':self.source_identity}

    async def _facts(self, image, requirements):
        config = self.config.model_copy(update={'image':image['reference']})
        return await self.compute.image_probe(config, requirements, expected=image)

    async def probe(self, requirements, directory, policy, library=None):
        await self._build_parent()
        self.requested = tuple(requirements)
        directory = Path(directory)
        self.directory = directory
        directory.mkdir(parents=True,exist_ok=True)
        cached = Path(library)/'image-environment.json' if library else None
        if cached and cached.is_file():
            binding=json.loads(cached.read_text())
            await self._verify_image(binding)
        else:
            binding=self.binding or {'base':self.base,'image':self.base,'backend':self.identity,
                'system_preparation':self.system_preparation,
                'owner':self.owner,'requirements':[p.model_dump(mode='json') for p in requirements],
                'source_identity':self.source_identity,'preparation':None}
        facts=await self._facts(binding['image'],requirements)
        if any(p.ecosystem=='r' for p in requirements):
            binding['r_environment']=validate_runtime(facts['runtime'],policy,requirements)
        binding={**binding,'runtime':facts['runtime']}
        self.binding=binding
        (directory/'image-environment.json').write_text(json.dumps(binding,sort_keys=True))
        return facts['versions']

    async def _verify_image(self, binding):
        if binding['base']!=self.base or binding['backend']!=self.identity:
            raise DependencyPreparationBlocked('Prepared base/platform/source policy changed')
        if binding.get('system_preparation')!=self.system_preparation:
            raise DependencyPreparationBlocked('Prepared system parent evidence changed')
        parent=await self._build_parent()
        image=binding['image']
        try:
            actual=await self.compute.inspect_image(self.config.model_copy(update={'image':image['reference']}))
        except AgentNotConfigured as error:
            raise DependencyPreparationBlocked('Prepared immutable image is missing or cannot be verified') from error
        if actual!=image:
            raise DependencyPreparationBlocked('Prepared image identity changed')
        if image!=self.base:
            _, text, _=await self.compute._cli('image','inspect',image['image_id'])
            info=json.loads(text)[0]
            labels=info['Config'].get('Labels') or {}
            expected=fingerprint({k:binding[k] for k in ('owner','backend','requirements','source_identity')})
            if binding.get('preparation')!=expected or labels.get('org.bioagent.preparation')!=expected:
                raise DependencyPreparationBlocked('Prepared image provenance changed')
            _, text, _=await self.compute._cli('image','inspect',parent)
            layers=json.loads(text)[0]['RootFS']['Layers']
            if info['RootFS']['Layers'][:len(layers)]!=layers:
                raise DependencyPreparationBlocked('Image is not derived from the approved base')

    async def validate_receipt(self, receipt, *, owner_id):
        from capability_types import validate_package_requirements
        requirements=validate_package_requirements(receipt.get('requirements',()))
        key=dependency_cache_key(owner_id,self.identity,requirements,receipt.get('source_identity'))
        binding=receipt.get('image_binding',{})
        if (receipt.get('owner')!=owner_id or receipt.get('backend')!=self.identity or receipt.get('key')!=key
                or receipt.get('libraries')!={} or receipt.get('status')!='ready'
                or binding.get('source_identity')!=receipt.get('source_identity')
                or binding.get('owner')!=owner_id or binding.get('requirements')!=[p.model_dump(mode='json') for p in requirements]):
            raise DependencyPreparationBlocked('Prepared image receipt identity changed')
        await self._verify_image(binding)
        facts=await self._facts(binding['image'],requirements)
        if facts['runtime']!=binding.get('runtime') or facts['versions']!=receipt.get('versions'):
            raise DependencyPreparationBlocked('Prepared image versions/ABI changed')
        if any(not p.matches_version(facts['versions'].get(p.ecosystem+':'+p.name)) for p in requirements):
            raise DependencyPreparationBlocked('Prepared image does not satisfy approved dependencies')
        # The manager validates the complete on-disk manifest, including inventory and source receipts.
        cache=self.build.root/'receipts'/(key+'-'+fingerprint(binding))
        if not cache.is_file():
            raise DependencyPreparationBlocked('Prepared image publication evidence missing')
        published=json.loads(cache.read_text())
        if published.get('binding')!=binding or published.get('manifest')!=receipt.get('manifest'):
            raise DependencyPreparationBlocked('Prepared image publication/manifest changed')
        return binding['image']

    async def validate_material(self, path, filename, ecosystem):
        if ecosystem=='r':
            if filename.endswith(('.zip','.tgz')):
                raise DependencyPreparationBlocked('Linux R requires a source .tar.gz, not a Windows/macOS binary')
            import tarfile
            with tarfile.open(path) as archive:
                for member in archive:
                    if member.name.endswith('/DESCRIPTION'):
                        text=archive.extractfile(member).read().decode()
                        if 'Built:' in text:
                            raise DependencyPreparationBlocked('Prebuilt R libraries cannot stand in for Linux source material')
                        break
        elif ecosystem=='python':
            checker="from packaging.utils import parse_wheel_filename; from packaging.tags import sys_tags; import sys; print(int(bool(parse_wheel_filename(sys.argv[1])[3].intersection(set(sys_tags())))))"
            _,accepted,_=await self.compute._cli('run','--rm','--pull=never','--network=none','--read-only',
                '--cap-drop=ALL','--security-opt=no-new-privileges','--security-opt=seccomp=builtin',
                '--user',self.config.user,'--memory=134217728','--memory-swap=134217728','--cpus=1','--pids-limit=32',
                '--entrypoint=python',self.base['image_id'],'-I','-c',checker,filename,timeout=15)
            if accepted.strip()!='1':
                raise DependencyPreparationBlocked('Wheel platform/architecture/Python ABI is incompatible with Linux')

    async def install(self, requirements, directory, policy):
        if not policy.enforce_limits:
            raise DependencyPreparationBlocked('Docker preparation requires finite installation budgets')
        build_parent=await self._build_parent()
        self.directory=Path(directory).resolve()
        self.build.root.mkdir(parents=True,exist_ok=True)
        await self.stack.enter_async_context(material_lease(self.compute.store,'docker-image-cache:'+str(self.build.root),self.progress))
        if len(list((self.build.root/'failures').glob('*.json')))>=self.build.max_failures:
            raise DependencyPreparationBlocked('Failure evidence quota reached; archive audit records before further preparation')
        # Only terminated builders owned by this cache. Published images are retained as audit references.
        _, stale, _=await self.compute._cli('ps','-aq','--filter','status=exited',
            '--filter','label=org.bioagent.build-root='+fingerprint(str(self.build.root)))
        for container in stale.split():
            _, state, _=await self.compute._cli('inspect',container)
            if json.loads(state)[0]['State']['Pid']==0:
                await self.compute._cli('rm',container)
        _, text, _=await self.compute._cli('image','ls','-q','--filter','label=org.bioagent.preparation',
            '--filter','label=org.bioagent.cache-root='+fingerprint(str(self.build.root)))
        images=set(text.split())
        total=0
        for image in images:
            _, size, _=await self.compute._cli('image','inspect',image,'--format','{{.Size}}')
            total+=int(size)
        if len(images)>=self.build.max_images or total+policy.max_environment_bytes>self.build.max_cache_bytes:
            raise DependencyPreparationBlocked('Prepared image capacity exhausted; retained receipts prohibit blind pruning')
        self.materials.max_cache_bytes=self.build.max_material_bytes
        self.materials.capacity_root=self.materials.root.parent
        material_input=self.directory/'material-inputs'
        material_records=[]
        # Validate uploaded/cached archives before any installer is allowed to consume them.
        for language in ('python','r'):
            collection=material_input/language
            for item in await self.materials.collection(language,collection):
                if any(p.ecosystem==language and p.name.lower().replace('-','_')==item['name'].lower().replace('-','_') for p in requirements):
                    await self.validate_material(collection/item['filename'],item['filename'],language)
                material_records.append(item)
        preparation=fingerprint({'owner':self.owner,'backend':self.identity,
            'requirements':[p.model_dump(mode='json') for p in self.requested],'source_identity':self.source_identity})
        self.container='bioagent-prepare-'+preparation[:40]
        code, previous, _=await self.compute._cli('inspect',self.container,check=False)
        if code==0 and json.loads(previous)[0]['State']['Running']:
            raise DependencyPreparationBlocked('Original preparation domain is still running; reconcile it before rebuilding')
        transport=TemporaryDirectory(prefix='bioagent-download-',dir='/tmp')
        self.broker_socket=Path(transport.name)/'broker.sock'
        control=self.directory/'build-control'
        source=control/'source'
        source.mkdir(parents=True)
        project=Path(__file__).parent
        for path in project.glob('*.py'):
            shutil.copyfile(path,source/path.name)
        shutil.copyfile(project/'docker_dependency_worker.py',control/'install.py')
        self.failure=None
        self.failure_stage='build_start'
        try:
            async with self.download_broker() as broker:
                packet={'policy':policy.model_dump(mode='json'),'requirements':[p.model_dump(mode='json') for p in requirements],
                    'offline':self.offline,'materials':material_records,'broker_base':broker.base,
                    'indexes':{s:broker.index_url(s) for s in (policy.python_repository,*policy.python_fallback_repositories)}}
                (control/'request.json').write_text(json.dumps(packet))
                uid,gid=self.config.user.split(':')
                # Private mount namespace; allow the capability-free publisher to read verified bytes.
                # Operator-approved executable scratch for configure/compiler tests;
                # all other tmpfs and formal execution policies stay unchanged.
                build_tmpfs=f'rw,nosuid,nodev,exec,size={policy.max_environment_bytes},nr_inodes=100064,uid={uid},gid={gid},mode=0755'
                socket_mount=[] if self.offline else ['--mount',f'type=bind,source={self.broker_socket},target=/downloads.sock,readonly,bind-propagation=rprivate']
                memory_bytes = self.build.memory_bytes
                memory_flags = () if memory_bytes is None else (
                    '--memory', str(memory_bytes), '--memory-swap', str(memory_bytes))
                await self.compute._cli('run','-d','--pull=never','--name',self.container,'--network=none',
                '--label','org.bioagent.build-root='+fingerprint(str(self.build.root)),
                '--cap-drop=ALL','--security-opt=no-new-privileges','--security-opt=seccomp=builtin',
                '--dns=127.0.0.1',
                '--user',self.config.user,'--cpus',str(self.build.cpus),*memory_flags,'--pids-limit',str(self.build.pids),
                '--ulimit',f'fsize={policy.max_environment_bytes}:{policy.max_environment_bytes}',
                '--tmpfs','/build:'+build_tmpfs,
                '--tmpfs',f'/tmp:rw,nosuid,nodev,size={min(policy.max_environment_bytes,1024**3)},mode=1777',
                '--tmpfs','/var/tmp:rw,nosuid,nodev,size=67108864,mode=1777',
                '--tmpfs','/run:rw,nosuid,nodev,size=67108864,mode=1777',
                '--tmpfs','/home:rw,nosuid,nodev,size=67108864,mode=1777',
                '--tmpfs','/workspace:rw,nosuid,nodev,size=67108864,mode=1777',
                '--mount',f'type=bind,source={control},target=/control,readonly,bind-recursive=readonly,bind-propagation=rprivate',
                '--mount',f'type=bind,source={material_input},target=/materials,readonly,bind-recursive=readonly,bind-propagation=rprivate',
                *socket_mount,'--env=HOME=/tmp','--env=TMPDIR=/tmp','--workdir=/build','--entrypoint=sleep',build_parent,str(int(policy.timeout_seconds+60)))
                self.failure_stage='installer'
                code,output,error=await self._run_installer(policy)
                if code:
                    installer_reason = error or output
                    kind = classify_failure(installer_reason)
                    # A failed mirror probe can precede a successful fallback and
                    # must not hide the final toolchain, compiler or version error.
                    reason = (broker.errors[-1] if broker.errors and kind in {'unknown', 'source_unavailable'}
                              else installer_reason[-2000:])
                    reason=reason.replace(broker.base,'[download-broker]')
                    raise DependencyPreparationBlocked('Controlled Linux installer failed: '+reason)
                try:
                    lines=output.splitlines()
                    runtime=json.loads(lines[0])['runtime_isolation']
                    built=json.loads(lines[-1])
                    limits=runtime['cgroup']
                    security=runtime['status']
                    quota, period=map(int,limits['cpu.max'].split())
                    expected_memory = 'max' if memory_bytes is None else str(memory_bytes)
                    if (security['Uid'].split()!=[uid]*4 or int(security['CapEff'],16)!=0
                            or security['NoNewPrivs']!='1' or security['Seccomp']!='2'
                            or limits['memory.max']!=expected_memory or int(limits['pids.max'])!=self.build.pids
                            or abs(quota/period-self.build.cpus)>0.001
                            or runtime['external_connect_blocked'] is not True or runtime['writable_base_scan']!='passed'
                            or not policy.max_environment_bytes<=runtime['build_capacity_bytes']<policy.max_environment_bytes+4096
                            or not 0<built['prepared_libraries']['bytes']<=policy.max_environment_bytes
                            or any(not p.matches_version(built['versions'].get(p.ecosystem+':'+p.name)) for p in requirements)):
                        raise ValueError('Unexpected runtime limits or installer evidence')
                except (KeyError,ValueError,TypeError,IndexError) as error:
                    raise DependencyPreparationBlocked('Could not verify controlled Linux installation evidence') from error
            original_sources=self.source_identity
            if self.cache_source_identity()!=original_sources:
                raise DependencyPreparationBlocked('Package materials changed during preparation; reauthorize the current source set')
            # No package code runs as root. This fixed copier publishes only validated private libraries.
            self.failure_stage='publish'
            code, output, error = await self.compute._cli('exec','--user','0:0',self.container,'python','-I','-S',
                '/control/install.py','publish',json.dumps(built['prepared_libraries']),timeout=30,check=False)
            if code:
                raise DependencyPreparationBlocked('Controlled Linux publication rejected: ' + (error or output)[-2000:])
            await self.compute._cli('stop','--time','2',self.container)
            _,text,_=await self.compute._cli('inspect',self.container)
            inspected=json.loads(text)[0]
            stopped=inspected['State']
            if stopped['Running'] or stopped['Pid']!=0:
                raise DependencyPreparationBlocked('Preparation domain has not stopped')
            host=inspected['HostConfig']
            mounts=inspected['Mounts']
            if (host.get('Privileged') or host['Memory']!=(memory_bytes or 0)
                    or host['MemorySwap']!=(memory_bytes or 0) or host['PidsLimit']!=self.build.pids
                    or host['NanoCpus']!=int(self.build.cpus*10**9) or 'ALL' not in host.get('CapDrop',())
                    or host['NetworkMode']!='none'
                    or host['Tmpfs'].get('/build')!=build_tmpfs
                    or inspected['Config']['User']!=self.config.user
                    or {m['Destination'] for m in mounts}!=({'/control','/materials'} if self.offline else {'/control','/materials','/downloads.sock'})
                    or any(m['RW'] or m.get('Propagation')!='rprivate' or m.get('Type')!='bind' for m in mounts)):
                raise DependencyPreparationBlocked('Preparation limits or private mount did not take effect')
            tag='bioagent-prepared:'+uuid4().hex
            _,text,_=await self.compute._cli('commit','--change',f'LABEL org.bioagent.preparation={preparation}',
                '--change','LABEL org.bioagent.cache-root='+fingerprint(str(self.build.root)),self.container,tag,timeout=90)
            self.created=text.strip()
            _, size, _=await self.compute._cli('image','inspect',self.created,'--format','{{.Size}}')
            if total+int(size)>self.build.max_cache_bytes:
                raise DependencyPreparationBlocked('Derived image exceeds cache capacity')
            image=await self.compute.inspect_image(self.config.model_copy(update={'image':self.created}))
            self.binding={'base':self.base,'image':image,'backend':self.identity,'owner':self.owner,
                'system_preparation':self.system_preparation,
                'r_environment':self.binding.get('r_environment'),
                'requirements':[p.model_dump(mode='json') for p in self.requested],'source_identity':self.source_identity,'preparation':preparation,
                'build_stop':stopped,'build_domain':{'container_id':inspected['Id'],'host_config':host,'mounts':mounts,
                    'download_transport':'offline' if self.offline else 'unix-broker','runtime_isolation':runtime,
                    'prepared_libraries':built['prepared_libraries']}}
            facts=await self._facts(image,self.requested)
            if any(not p.matches_version(facts['versions'].get(p.ecosystem+':'+p.name)) for p in self.requested):
                raise DependencyPreparationBlocked('Derived image version verification failed')
            self.binding['runtime']=facts['runtime']
            inventory_script='''import importlib.metadata as m,json,subprocess
r=json.loads(subprocess.check_output(['Rscript','--vanilla','-e','p<-installed.packages(); cat(jsonlite::toJSON(as.list(setNames(p[,"Version"],p[,"Package"])),auto_unbox=TRUE))'],text=True))
print(json.dumps({'python':{d.metadata['Name']:d.version for d in m.distributions()},'r':r},sort_keys=True))
'''
            _,inventory,_=await self.compute._cli('run','--rm','--pull=never','--network=none','--read-only',
                '--cap-drop=ALL','--security-opt=no-new-privileges','--security-opt=seccomp=builtin',
                '--user',self.config.user,'--memory=536870912','--memory-swap=536870912','--cpus=1','--pids-limit=64',
                '--tmpfs','/tmp:rw,nosuid,nodev,size=67108864','--entrypoint=python',self.created,'-I','-c',inventory_script,timeout=40)
            (self.directory/'installed-packages.json').write_text(json.dumps(json.loads(inventory),sort_keys=True))
            materials=list(self.materials.reused_transfers.values())
            for path in self.materials.root.rglob('state.json'):
                record=json.loads(path.read_text())
                if record.get('sha256'):
                    materials.append(record)
            (self.directory/'build-sources.json').write_text(json.dumps({'materials':materials,
                'imports':[json.loads(p.read_text()) for p in (self.materials.root/'imports').glob('*.json')],
                'controller_sources':{p.name:__import__('hashlib').sha256(p.read_bytes()).hexdigest() for p in source.glob('*.py')},
                'policy':policy.model_dump(mode='json'),'system_preparation':self.system_preparation,
                'system_packages_added':self.system_preparation['packages'] if self.system_preparation else []},sort_keys=True))
            for language in ('python','r'):
                shutil.rmtree(self.directory/language,ignore_errors=True)
            # Existing manager manifest covers this immutable image binding.
            (self.directory/'image-environment.json').write_text(json.dumps(self.binding,sort_keys=True))
        except BaseException as error:
            await self._failure_evidence(error)
            raise
        finally:
            await self.compute._cli('rm','-f',self.container,check=False)
            transport.cleanup()
            shutil.rmtree(control,ignore_errors=True)
            shutil.rmtree(material_input,ignore_errors=True)

    async def finish_preparation(self, *, published):
        try:
            if not published and self.created:
                await self.compute._cli('image','rm',self.created,check=False)
        finally:
            await self.stack.aclose()
