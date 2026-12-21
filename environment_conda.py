"""Opt-in Conda adapter: original broker/SQL leases/Docker limits, one fixed prefix.

Only operator-provisioned templates are admitted. The controller downloads bytes
and metadata; micromamba and all package scripts run in bounded nonroot Docker.
No shell activation, host installation, or pip/native-R modification of the prefix.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from capability_contracts import digest
from capability_types import DependencyPreparationBlocked
from network_egress import CONDA_TOOL_HOSTS
from docker_dependencies import DockerPreparationSettings
from environment_backend import adapter_recipe_digest, python_facts, runtime_from_facts
from environment_builds import material_evidence_digest, verify_manifest
from environment_contracts import (
    Artifact,
    EnvironmentBinding,
    EnvironmentManifest,
    ImageIdentity,
    LockedPackage,
    ObservedPackage,
    PackagePolicy,
    Template,
)
from environment_resolution import MicromambaResolver, SolverResponse
from package_materials import PackageMaterials, digest_file, material_lease, save_json

PREFIX = "/opt/bioagent/env"
MAMBA = "/usr/local/lib/bioagent/micromamba"
MAMBA_VERSION = "2.9.0"
MAMBA_SHA = "366cd9cd8be14df1ab8ed50352a82111082a36686b2d389fdb79a92c3fafb3e3"
MAMBA_URL = "https://github.com/mamba-org/micromamba-releases/releases/download/2.9.0-0/micromamba-linux-64"
CONDA_OFFICIAL = "https://conda.anaconda.org"
CONDA_TSINGHUA = "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud"
PLATFORM_MODULES = (
    "execution_bindings.py",
    "parameter_contracts.py",
    "tool_adapter.py",
    "resources.py",
    "storage.py",
    "mcp_adapter.py",
    "mcp_network.py",
    "network_egress.py",
    "capability_contracts.py",
    "public_fetch.py",
    "environment_contracts.py",
    "agent_types.py",
    "memory_types.py",
    "rag_types.py",
    "know_how_types.py",
)
PLATFORM_ADDITIONAL_MODULES = ("external_discovery.py",)
PLATFORM_REQUIREMENTS = (
    "pydantic>=2.14,<3",
    "jsonschema==4.26.0",
    "langchain-core>=1.6,<2",
    "fastmcp>=4.1,<5",
    "referencing>=0.37,<1",
    "packaging>=26,<27",
)


def platform_bundle_digest():
    return digest({name: digest_file(Path(__file__).with_name(name))
                   for name in (*PLATFORM_MODULES, *PLATFORM_ADDITIONAL_MODULES)})


async def micromamba_material(materials, executor=None):
    # Provisioning tools have their own operator allowlist, separate from package channels.
    if executor is not None:
        target = materials.root / "operator-tools" / "verified-template" / MAMBA_SHA / "micromamba"
        async with material_lease(materials.store, "operator-tool:" + str(target)):
            if target.exists():
                if digest_file(target) != MAMBA_SHA:
                    raise DependencyPreparationBlocked("Pinned template solver bytes changed")
                return target
            target.parent.mkdir(parents=True, exist_ok=True)
            carrier = "bioagent-template-tool-" + uuid4().hex
            base = executor.image_identities[executor.default_environment]["image_id"]
            try:
                await executor._cli(
                    "create", "--name", carrier, "--network=none", "--entrypoint=sleep", base, "1"
                )
                code, _, _ = await executor._cli("cp", carrier + ":" + MAMBA, str(target), check=False)
                if code == 0:
                    if digest_file(target) != MAMBA_SHA:
                        raise DependencyPreparationBlocked("Template solver does not match operator SHA256")
                    target.chmod(0o444)
                    save_json(
                        target.with_suffix(".json"),
                        {"image": base, "path": MAMBA, "sha256": MAMBA_SHA, "official_source": MAMBA_URL},
                    )
                    return target
            finally:
                await executor._cli("rm", "-f", carrier, check=False)
    tools = PackageMaterials(
        materials.root / "operator-tools",
        materials.store,
        materials.policy,
        materials.progress,
        allowed_hosts=CONDA_TOOL_HOSTS,
    )
    tools.max_cache_bytes = getattr(materials, "max_cache_bytes", 2 * 1024**3)
    return await tools.fetch(MAMBA_URL + "#sha256=" + MAMBA_SHA)


SOLVE = r"""import json,subprocess,os
from pathlib import Path
p=json.loads(Path('/control/request.json').read_text())
env={'PATH':os.environ['PATH'],'HOME':'/tmp','TMPDIR':'/tmp'}
def call(args):
 r=subprocess.run(args,env=env,capture_output=True,text=True)
 try:value=json.loads(r.stdout)
 except ValueError:
  events=Path('/sys/fs/cgroup/memory.events').read_text()
  oom=any(line.startswith('oom_kill ') and int(line.split()[1])>0 for line in events.splitlines())
  value={'success':False,'native_failure_kind':'capacity' if oom else 'metadata',
   'native_exit_code':r.returncode,'native_stderr':r.stderr[-2000:],'memory_events':events}
 if r.returncode:value['_tool_exit']=r.returncode;value['_tool_stderr']=r.stderr[-6000:]
 return value
info=call(['/control/micromamba','--no-rc','info','--json'])
installed=[]
if p.get('installed'):
 import shutil
 target=Path('/build/current/conda-meta');target.mkdir(parents=True)
 for file in Path('/opt/bioagent/env/conda-meta').glob('*'):
  if file.is_file():
   shutil.copyfile(file,target/file.name)
   if file.suffix=='.json':installed.append(json.loads(file.read_text()))
report=call(p['argv'])
if report.get('success'):
 report.setdefault('actions',{}).setdefault('LINK',[])
 report['installed']=installed
report['verified_virtual_packages']=info['virtual packages']
if report.get('success'):
 groups={}
 from urllib.parse import urlsplit
 for item in report['actions']['LINK']:
  path=urlsplit(item['url']).path
  if not path.startswith('/control/channels/'):raise RuntimeError('Solver escaped snapshot channel')
  channel,subdir,filename=path.split('/')[-3:]
  if filename in {'.','..'} or '\\' in filename:raise RuntimeError('Invalid artifact filename')
  groups.setdefault((channel,subdir),[]).append((filename,item))
 for (channel,subdir),items in groups.items():
  metadata=json.loads(Path('/control/channels',channel,subdir,'repodata.json').read_text())
  for filename,item in items:
   expected=metadata.get('packages',{}).get(filename) or metadata.get('packages.conda',{}).get(filename)
   if not expected or any(item.get(k)!=expected.get(k) for k in ('name','version','sha256','build')):
    raise RuntimeError('Native solve differs from sealed repository metadata')
   import hashlib
   item['repository_record_sha256']=hashlib.sha256(json.dumps(expected,sort_keys=True,separators=(',',':')).encode()).hexdigest()
   item.update(url='https://conda.anaconda.org/'+channel+'/'+subdir+'/'+filename,
     channel='https://conda.anaconda.org/'+channel,subdir=subdir,fn=filename)
  del metadata
print(json.dumps(report))"""


async def _solve(executor, materials, requirements, channels, *, architecture="amd64", full=False, template=None,
                 external_seed=None):
    installed = template is not None or external_seed is not None
    solver_source = SOLVE.replace(PREFIX, EXTERNAL_PREFIX) if external_seed else SOLVE
    if architecture != "amd64":
        raise DependencyPreparationBlocked("Only the pinned linux-64 micromamba tool is provisioned")
    resolution_identity = {
        "protocol": "conda-snapshot-solve/v1",
        "requirements": requirements,
        "channels": channels,
        "base": executor.image_identities[executor.default_environment]["image_id"],
        "architecture": architecture,
        "solver": MAMBA_SHA,
        "adapter": solver_source,
        "full": full,
    }
    if template is not None:
        resolution_identity["installed_template"] = template.digest
    if external_seed:
        resolution_identity["external_seed"] = external_seed
    allowed_hosts = getattr(materials, 'allowed_hosts', {'conda.anaconda.org'})
    repositories = []
    if 'mirrors.tuna.tsinghua.edu.cn' in allowed_hosts:
        repositories.append(CONDA_TSINGHUA)
        resolution_identity['repositories'] = repositories
    if 'conda.anaconda.org' in allowed_hosts:
        repositories.append(CONDA_OFFICIAL)
    if not repositories:
        raise DependencyPreparationBlocked('No approved Conda repository supports the requested channels')
    resolution_key = digest(resolution_identity)
    cached = materials.root / "resolutions" / (resolution_key + ".json")
    if cached.exists():
        value = json.loads(cached.read_text())
        if digest(value["report"]) != value["digest"]:
            raise DependencyPreparationBlocked("Cached Conda native report changed")
        return value["report"]
    # A verified full-snapshot solve already answers this exact request. Do not
    # require a new current-repodata transfer before reusing that result.
    full_cache = materials.root / "resolutions" / (digest({**resolution_identity, "full": True}) + ".json")
    if not full and full_cache.exists():
        return await _solve(executor, materials, requirements, channels, architecture=architecture, full=True,
                            template=template, external_seed=external_seed)
    tool = await micromamba_material(materials, executor)
    snapshots = {}
    selected_repositories = {}
    with TemporaryDirectory(prefix="bioagent-conda-solve-", dir="/tmp") as temporary:
        root = Path(temporary)
        root.chmod(0o755)
        shutil.copyfile(tool, root / "micromamba")
        (root / "micromamba").chmod(0o555)
        argv = [
            "/control/micromamba",
            "--no-rc",
            "--root-prefix",
            "/build/root",
            "install" if installed else "create",
            "--dry-run",
            "--json",
            "--offline",
            "--override-channels",
            "--strict-channel-priority",
            "--platform",
            "linux-64",
            "--prefix",
            "/build/current" if installed else PREFIX,
        ]
        for channel in channels:
            if channel not in {"conda-forge", "bioconda"}:
                raise DependencyPreparationBlocked("Unapproved Conda channel")
            argv += ["--channel", "file:///control/channels/" + channel]
            for repository in repositories:
                try:
                    indexes = {}
                    for subdir in ('linux-64', 'noarch'):
                        url = f'{repository}/{channel}/{subdir}' + (
                            '/repodata.json.zst' if full else '/current_repodata.json')
                        indexes[subdir] = (url, await materials.fetch(url, index=True))
                except DependencyPreparationBlocked as error:
                    # Only a failed remote transfer can select a different index.
                    if repository == repositories[-1] or not str(error).startswith('Package transfer failed;'):
                        raise
                    await materials.progress.emit(stage='retrying', repository=repository,
                        message=f'{channel} 索引不可用，尝试下一个已授权源')
                else:
                    selected_repositories[channel] = repository
                    break
            for subdir, (url, path) in indexes.items():
                snapshots[url] = await asyncio.to_thread(digest_file, path)
                folder = root / "channels" / channel / subdir
                folder.mkdir(parents=True, mode=0o755)
                if full:
                    from compression import zstd

                    def expand_snapshot():
                        count = 0
                        with zstd.open(path, "rb") as source, (folder / "repodata.json").open("wb") as target:
                            while chunk := source.read(256 * 1024):
                                count += len(chunk)
                                if count > getattr(materials, "max_cache_bytes", 2 * 1024**3):
                                    raise DependencyPreparationBlocked(
                                        "Expanded Conda metadata exceeds operator budget"
                                    )
                                target.write(chunk)
                    await asyncio.to_thread(expand_snapshot)
                else:
                    await asyncio.to_thread(shutil.copyfile, path, folder / "repodata.json")
        argv += list(requirements)
        (root / "request.json").write_text(json.dumps({"argv": argv, "installed": installed}))
        (root / "solve.py").write_text(solver_source)
        name = "bioagent-conda-solve-" + uuid4().hex
        config = executor.environments[executor.default_environment]
        limits = DockerPreparationSettings.model_validate(executor.dependency_preparation)
        try:
            rc, output, stderr = await executor._cli(
                "run",
                "--name",
                name,
                "--pull=never",
                "--network=none",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--user",
                config.user,
                "--cpus=1",
                "--memory=" + str(limits.memory_bytes),
                "--memory-swap=" + str(limits.memory_bytes),
                "--pids-limit=64",
                "--tmpfs=/tmp:rw,nosuid,nodev,size=134217728,mode=1777",
                f"--tmpfs=/build:rw,nosuid,nodev,size={min(materials.policy.max_environment_bytes, 2147483648)},mode=1777",
                *([] if installed else [f"--tmpfs={PREFIX}:rw,nosuid,nodev,size=67108864,mode=1777"]),
                "--env=HOME=/tmp",
                "--mount",
                f"type=bind,source={root},target=/control,readonly",
                "--entrypoint=python",
                external_seed or executor.image_identities[config.id]["image_id"],
                "-I",
                "/control/solve.py",
                timeout=180,
                check=False,
            )
            if rc:
                _, inspected, _ = await executor._cli("inspect", name)
                observation = json.loads(inspected)[0]
                save_json(
                    materials.root / "last-solver-container.json",
                    {"state": observation["State"], "image": observation["Image"], "stderr": stderr[-4000:]},
                )
                from environment_contracts import EnvironmentError, FailureKind

                raise EnvironmentError(
                    FailureKind.CAPACITY if observation["State"].get("OOMKilled") else FailureKind.METADATA,
                    "Controlled Conda solver did not finish; retained container diagnostics: "
                    + stderr[-1800:],
                )
        finally:
            await executor._cli("rm", "-f", name, check=False)
        report = json.loads(output)
        save_json(materials.root / "last-solve.json", report)
        save_json(materials.root / ("last-full-solve.json" if full else "last-current-solve.json"), report)
        if report.get("success") is not True:
            if not full and report.get("solver_problems"):
                return await _solve(
                    executor, materials, requirements, channels, architecture=architecture, full=True, template=template,
                    external_seed=external_seed
                )
            from environment_contracts import EnvironmentError, FailureKind

            kind = FailureKind.UNSAT if report.get("solver_problems") else FailureKind.METADATA
            if "No space left on device" in output or report.get("native_failure_kind") == "capacity":
                kind = FailureKind.CAPACITY
            raise EnvironmentError(
                kind,
                "Conda full snapshot solve failed: "
                + str(
                    report.get("solver_problems")
                    or report.get("native_failure_kind")
                    or report.get("log_history", [])[-1:]
                )
                + "; full evidence: "
                + str(materials.root / "last-solve.json"),
            )
    virtual = report.get("verified_virtual_packages")
    if not isinstance(virtual, list) or not all(isinstance(v, str) and v.startswith("__") for v in virtual):
        raise DependencyPreparationBlocked("Unsupported micromamba virtual-package report")
    report["verified_virtual_packages"] = {v.split("=")[0]: v for v in virtual}
    for item in report["actions"]["LINK"]:
        channel = item['channel'].rsplit('/', 1)[-1]
        repository = selected_repositories[channel]
        item['channel'] = f'{repository}/{channel}'
        item['url'] = f"{item['channel']}/{item['subdir']}/{item['fn']}"
        materials.validate_url(item["url"])
    report["repository_snapshots"] = snapshots
    save_json(cached, {"report": report, "digest": digest(report)})
    return report


class CondaSolverPort:
    def __init__(self, executor, materials, template, spec):
        self.executor, self.materials, self.template, self.spec = executor, materials, template, spec

    async def resolve(self, request):
        from environment_resolution import conda_matchspecs

        requirements = conda_matchspecs(self.spec, self.template)
        channels = [c for c in ("conda-forge", "bioconda") if c in self.spec.source_policy.allowed_channels]
        report = await _solve(
            self.executor, self.materials, requirements, channels, architecture=self.spec.architecture, template=self.template
        )
        output = json.dumps(report)
        return SolverResponse(
            request_digest=request.digest,
            tool_version=MAMBA_VERSION,
            metadata_snapshot_digest=digest(report["repository_snapshots"]),
            report_json=output,
        )


async def resolve_conda(executor, materials, template, spec):
    if (template.solver_sha256, template.solver_version, template.solver_executable) != (
        MAMBA_SHA,
        MAMBA_VERSION,
        MAMBA,
    ):
        raise DependencyPreparationBlocked("Restore the operator-pinned micromamba tool")
    if template.recipe_sha256 != conda_template_recipe_digest():
        raise DependencyPreparationBlocked(
            "Provision a template matching the current fixed-prefix preparation recipe"
        )
    from environment_selection import installed_solution
    existing = installed_solution(spec,template)
    if existing is not None:
        return existing
    return await MicromambaResolver(CondaSolverPort(executor, materials, template, spec)).resolve(
        spec, template
    )


INSTALL = r"""import json,subprocess,shutil,os
from pathlib import Path
p=json.loads(Path('/control/install.json').read_text())
prefix=Path('/opt/bioagent/env')
if p['base']:
 import tarfile
 with tarfile.open('/materials/base.tar') as t:t.extractall(prefix,filter='data')
r=subprocess.run(['/control/micromamba','--no-rc','--root-prefix','/build/root',
 'install' if p['base'] else 'create','--offline','--yes','--json','--prefix',str(prefix),
 '--file','/control/explicit.txt'],env={'PATH':os.environ['PATH'],'HOME':'/tmp','TMPDIR':'/tmp'},capture_output=True,text=True)
if r.returncode:raise RuntimeError((r.stdout+r.stderr)[-6000:])
# Regenerate only the scientific kernel; the control Python stays in the approved base.
r=subprocess.run([str(prefix/'bin/python'),'-I','-m','ipykernel','install','--prefix',str(prefix),
 '--name','python3'],capture_output=True,text=True)
if r.returncode:raise RuntimeError(r.stderr[-2000:])
kernel=prefix/'share/jupyter/kernels/python3/kernel.json'
data=json.loads(kernel.read_text())
data['env']={'PATH':str(prefix/'bin')+':/usr/local/bin:/usr/bin:/bin',
 'CONDA_PREFIX':str(prefix),'PYTHONNOUSERSITE':'1'}
kernel.write_text(json.dumps(data,sort_keys=True))
print(json.dumps({'installed':True}))"""


PUBLISH = r"""import tarfile,json,posixpath,shutil
from pathlib import Path
prefix=Path('/opt/bioagent/env');prefix.mkdir(parents=True,exist_ok=True)
packet=json.loads(Path('/publication/layout.json').read_text())
reserved='lib/'+packet['python_directory']+'/site-packages/bioagent_platform_runtime.pth'
def safe(member,path):
 if member.name.startswith('/') or '..' in member.name.split('/') or '\\' in member.name:
  raise ValueError('Unsafe prefix archive path')
 if posixpath.normpath(member.name)==reserved:return None
 if member.islnk():raise ValueError('Hardlinks forbidden in prefix publication')
 if member.issym() and member.linkname.startswith('/opt/bioagent/env/'):
  member.linkname=posixpath.relpath(member.linkname[len('/opt/bioagent/env/'):],posixpath.dirname(member.name) or '.')
 member=tarfile.data_filter(member,path)
 if member is None:return None
 if not (member.isfile() or member.isdir() or member.issym()):raise ValueError('Special prefix file')
 if not member.issym():member.mode=0o755 if member.isdir() or (member.mode or 0) & 0o111 else 0o644
 member.uid=member.gid=0;member.uname=member.gname='root'
 return member
with tarfile.open('/publication/prefix.tar') as t:t.extractall(prefix,filter=safe)
dest=Path('/usr/local/share/jupyter/kernels/python3');dest.mkdir(parents=True,exist_ok=True)
shutil.copyfile(prefix/'share/jupyter/kernels/python3/kernel.json',dest/'kernel.json')
tool=Path('/usr/local/lib/bioagent/micromamba');tool.parent.mkdir(parents=True,exist_ok=True)
if tool.exists():
 import hashlib
 if hashlib.sha256(tool.read_bytes()).digest()!=hashlib.sha256(Path('/publication/micromamba').read_bytes()).digest():
  raise ValueError('Immutable template solver changed')
else:
 shutil.copyfile('/publication/micromamba',tool);tool.chmod(0o555)
runtime=Path('/opt/bioagent/runtime');runtime.mkdir(parents=True,exist_ok=True)
for source in Path('/publication/runtime').glob('*.py'):
 target=runtime/source.name
 if target.exists():target.unlink()
 shutil.copyfile(source,target);target.chmod(0o444)
import sysconfig
packet=json.loads(Path('/publication/layout.json').read_text())
site=prefix/'lib'/packet['python_directory']/'site-packages'
site.mkdir(parents=True,exist_ok=True)
pth=site/'bioagent_platform_runtime.pth'
relative=pth.relative_to(prefix).as_posix()
if any(relative in json.loads(p.read_text()).get('files',[]) for p in (prefix/'conda-meta').glob('*.json')):
 raise ValueError('Platform bootstrap would overwrite a Conda-owned file')
if pth.exists():pth.unlink()
pth.write_text('/opt/bioagent/runtime\n');pth.chmod(0o444)
print(json.dumps({'published':True}))"""


def conda_template_recipe_digest():
    return digest({"install": INSTALL, "publish": PUBLISH, "platform": platform_bundle_digest()})


EXPORT = r"""import os,sys,tarfile
from pathlib import Path
others=[]
for p in Path('/proc').iterdir():
 if p.name.isdigit() and int(p.name) not in {1,os.getpid()}:
  try:
   state=(p/'stat').read_text().rsplit(')',1)[1].split()[0]
   if state!='Z':others.append((p.name,state,(p/'cmdline').read_bytes()[:200].decode(errors='replace')))
  except FileNotFoundError:pass
if others:raise RuntimeError('Installer descendants still alive; cannot export prefix: '+repr(others))
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as archive:
 archive.add('/opt/bioagent/env',arcname='.')"""


async def _archive(executor, container, destination, limit, *, live=False, prefix=PREFIX):
    """Stream Docker's archive; bounded bytes, never extract package files on host."""
    args = (
        ("exec", container, "python", "-I", "-c", EXPORT.replace(PREFIX, prefix))
        if live
        else ("cp", container + ":" + prefix + "/.", "-")
    )
    process = await asyncio.create_subprocess_exec(
        executor.docker, *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    count = 0
    try:
        async with asyncio.timeout(90):
            with destination.open("wb") as stream:
                while chunk := await process.stdout.read(256 * 1024):
                    count += len(chunk)
                    if count > limit:
                        raise DependencyPreparationBlocked("Conda prefix archive exceeds budget")
                    stream.write(chunk)
            error = await process.stderr.read()
            if await process.wait():
                raise DependencyPreparationBlocked(error.decode(errors="replace")[-2000:])
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


async def _prefix_image(executor, materials, artifacts, *, identity, base_prefix=False, external=None, parent_image=None, seed_image=None):
    """Nonroot tmpfs installer -> stopped builder -> capability-free fixed copier."""
    settings = DockerPreparationSettings.model_validate(executor.dependency_preparation)
    config = executor.environments[executor.default_environment]
    base = executor.image_identities[config.id]["image_id"]
    base = parent_image or base
    prefix = EXTERNAL_PREFIX if external is not None else PREFIX
    root = settings.root / "conda" / identity
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    async with material_lease(executor.store, "docker-image-cache:" + str(settings.root)):
        receipt_path = root / "publication.json"
        if receipt_path.exists():
            publication = json.loads(receipt_path.read_text())
            image = await executor.inspect_image(
                config.model_copy(update={"image": publication["image"]["image_id"]})
            )
            if image["image_id"] != publication["image"]["image_id"]:
                raise DependencyPreparationBlocked("Conda cached image changed")
            return publication
        failures = settings.root / "failures"
        if len(list(failures.glob("*.json"))) >= settings.max_failures:
            raise DependencyPreparationBlocked(
                "Preparation failure evidence quota reached; retain and review existing records"
            )
        _, listed, _ = await executor._cli(
            "image", "ls", "-q", "--filter", "label=org.bioagent.cache-root=" + digest(str(settings.root))
        )
        images = set(listed.split())
        total = 0
        for image in images:
            _, size, _ = await executor._cli("image", "inspect", image, "--format", "{{.Size}}")
            total += int(size)
        # Capacity and archive IO can take longer than a lease on a Windows
        # mount. Keep the existing SQL/RunControl renewals on the event loop.
        disk_bytes = await asyncio.to_thread(lambda: sum(p.stat().st_size for p in settings.root.rglob("*") if p.is_file()))
        if (
            len(images) >= settings.max_images
            or total + disk_bytes + materials.policy.max_environment_bytes > settings.max_cache_bytes
        ):
            raise DependencyPreparationBlocked("Image cache capacity reached; evidence is retained")
        if len(list((settings.root / "conda").glob("*/publication.json"))) >= settings.max_receipts:
            raise DependencyPreparationBlocked("Conda receipt capacity reached")
        with TemporaryDirectory(prefix="bioagent-conda-build-", dir="/tmp") as temporary:
            transport = Path(temporary)
            transport.chmod(0o755)
            control = transport / "control"
            inputs = transport / "materials"
            publication = transport / "publication"
            for path in (control, inputs, publication):
                path.mkdir(mode=0o755)
            tool = await micromamba_material(materials, executor)
            shutil.copyfile(tool, control / "micromamba")
            (control / "micromamba").chmod(0o555)
            shutil.copyfile(tool, publication / "micromamba")
            runtime = publication / "runtime"
            runtime.mkdir(mode=0o755)
            for module in (*PLATFORM_MODULES, *PLATFORM_ADDITIONAL_MODULES) if external is None else ():
                shutil.copyfile(Path(__file__).with_name(module), runtime / module)
            # Conda Python metadata fixes the prefix layout before installation.
            (publication / "layout.json").write_text(
                json.dumps({"commands": external} if external is not None else 
                    {
                        "python_directory": "python"
                        + ".".join(
                            next(a["version"] for a in artifacts if a.get("name") == "python").split(".")[:2]
                        )
                        if not base_prefix
                        else "python"
                        + ".".join(
                            (await python_facts(executor, base, PREFIX + "/bin/python"))["version"].split(
                                "."
                            )[:2]
                        )
                    }
                )
            )
            lines = ["@EXPLICIT"]
            for artifact in artifacts:
                Artifact(
                    filename=artifact["fn"],
                    url=artifact["url"],
                    sha256=artifact["sha256"],
                    channel="conda-forge",
                    kind="conda",
                    metadata_sha256=digest(artifact),
                )
                path = await materials.fetch(artifact["url"] + "#sha256=" + artifact["sha256"])
                target = inputs / artifact["fn"]
                await asyncio.to_thread(shutil.copyfile, path, target)
                target.chmod(0o444)
                lines.append("file:///materials/" + target.name + "#" + artifact["sha256"])
            (control / "explicit.txt").write_text("\n".join(lines) + "\n")
            (control / "install.json").write_text(json.dumps({"base": base_prefix}))
            (control / "install.py").write_text(EXTERNAL_INSTALL if external is not None else INSTALL)
            (publication / "publish.py").write_text(EXTERNAL_PUBLISH if external is not None else PUBLISH)
            builder = "bioagent-conda-build-" + uuid4().hex
            publisher = "bioagent-conda-publish-" + uuid4().hex
            uid, gid = config.user.split(":")
            limit = materials.policy.max_environment_bytes
            try:
                if base_prefix:
                    snapshot = "bioagent-conda-base-" + uuid4().hex
                    try:
                        await executor._cli("create", "--name", snapshot, "--entrypoint=sleep", seed_image or base, "1")
                        await _archive(executor, snapshot, inputs / "base.tar", limit + 16 * 1024**2, prefix=prefix)
                    finally:
                        await executor._cli("rm", "-f", snapshot, check=False)
                await executor._cli(
                    "run",
                    "-d",
                    "--name",
                    builder,
                    "--pull=never",
                    "--network=none",
                    "--read-only",
                    "--cap-drop=ALL",
                    "--security-opt=no-new-privileges",
                    "--user",
                    config.user,
                    "--cpus",
                    str(settings.cpus),
                    "--memory",
                    str(settings.memory_bytes),
                    "--memory-swap",
                    str(settings.memory_bytes),
                    "--pids-limit",
                    str(settings.pids),
                    "--tmpfs",
                    prefix
                    + f":rw,nosuid,nodev,exec,size={limit},nr_inodes=100064,uid={uid},gid={gid},mode=0755",
                    "--tmpfs=/build:rw,nosuid,nodev,size=536870912,mode=1777",
                    "--tmpfs=/tmp:rw,nosuid,nodev,size=134217728,mode=1777",
                    "--env=HOME=/tmp",
                    "--mount",
                    f"type=bind,source={control},target=/control,readonly",
                    "--mount",
                    f"type=bind,source={inputs},target=/materials,readonly",
                    "--entrypoint=sleep",
                    base,
                    str(int(materials.policy.timeout_seconds + 60)),
                )
                _, out, err = await executor._cli(
                    "exec",
                    builder,
                    "python",
                    "-I",
                    "/control/install.py",
                    timeout=materials.policy.timeout_seconds,
                )
                (root / "install.log").write_text(out + "\n" + err)
                # Archive while tmpfs exists, then confirm the installer domain is stopped.
                await _archive(executor, builder, root / "prefix.tar", limit + 16 * 1024**2, live=True, prefix=prefix)
                import tarfile

                def archive_names():
                    with tarfile.open(root / "prefix.tar") as archive:
                        return archive.getnames()
                names = await asyncio.to_thread(archive_names)
                save_json(
                    root / "archive-inventory.json",
                    {
                        "count": len(names),
                        "first": names[:12],
                        "kernels": [n for n in names if n.endswith("kernel.json")],
                    },
                )
                if external is None and (
                    "share/jupyter/kernels/python3/kernel.json" not in names
                    and "./share/jupyter/kernels/python3/kernel.json" not in names
                ):
                    raise DependencyPreparationBlocked(
                        "Prefix archive root mismatch: "
                        + str(names[:6])
                        + "; kernels: "
                        + str([n for n in names if n.endswith("kernel.json")])
                    )
                await asyncio.to_thread(shutil.copyfile, root / "prefix.tar", publication / "prefix.tar")
                await executor._cli("stop", "--time", "2", builder)
                _, observed, _ = await executor._cli("inspect", builder)
                state = json.loads(observed)[0]["State"]
                if state["Running"] or state["Pid"] != 0:
                    raise DependencyPreparationBlocked("Builder not stopped")
                await executor._cli(
                    "run",
                    "--name",
                    publisher,
                    "--pull=never",
                    "--network=none",
                    "--cap-drop=ALL",
                    "--security-opt=no-new-privileges",
                    "--user=0:0",
                    "--cpus=1",
                    "--memory=536870912",
                    "--memory-swap=536870912",
                    "--pids-limit=32",
                    "--mount",
                    f"type=bind,source={publication},target=/publication,readonly",
                    "--entrypoint=python",
                    base,
                    "-I",
                    "/publication/publish.py",
                    timeout=120,
                )
                _, observed, _ = await executor._cli("inspect", publisher)
                publisher_state = json.loads(observed)[0]["State"]
                if (
                    publisher_state["Running"]
                    or publisher_state["Pid"] != 0
                    or publisher_state["ExitCode"] != 0
                ):
                    raise DependencyPreparationBlocked("Publisher not stopped successfully")
                _, image_id, _ = await executor._cli(
                    "commit",
                    "--change",
                    "LABEL org.bioagent.preparation=" + identity,
                    "--change",
                    "LABEL org.bioagent.cache-root=" + digest(str(settings.root)),
                    publisher,
                    timeout=60,
                )
                image = await executor.inspect_image(config.model_copy(update={"image": image_id.strip()}))
                if (
                    total
                    + int(
                        (await executor._cli("image", "inspect", image["image_id"], "--format", "{{.Size}}"))[
                            1
                        ]
                    )
                    > settings.max_cache_bytes
                ):
                    raise DependencyPreparationBlocked(
                        "Published image exceeds cache capacity; retained for review"
                    )
                evidence = {
                    "image": image,
                    "base": base,
                    "builder": state,
                    "publisher": publisher_state,
                    "prefix_archive_sha256": await asyncio.to_thread(digest_file, publication / "prefix.tar"),
                    "identity": identity,
                }
                save_json(receipt_path, evidence)
                return evidence
            except (Exception, asyncio.CancelledError) as error:
                from dependency_diagnostics import redact

                save_json(
                    failures / (identity + "-" + uuid4().hex + ".json"),
                    {
                        "protocol": "conda-preparation-failure/v1",
                        "identity": identity,
                        "base": base,
                        "builder": builder,
                        "publisher": publisher,
                        "error": redact(str(error))[-4000:],
                        "evidence_directory": str(root),
                    },
                )
                raise
            finally:
                await executor._cli("rm", "-f", builder, publisher, check=False)


INVENTORY = """import json;from pathlib import Path
print(json.dumps([json.loads(p.read_text()) for p in Path('/opt/bioagent/env/conda-meta').glob('*.json')]))"""

PLATFORM_PROBE = """import hashlib,json,importlib,sys
from pathlib import Path
files={}
for name in json.loads(sys.argv[1]):
 module=importlib.import_module(name[:-3]);path=Path(module.__file__).resolve()
 if path!=Path('/opt/bioagent/runtime')/name:raise RuntimeError('Platform module ownership overlap')
 files[name]=hashlib.sha256(path.read_bytes()).hexdigest()
print(json.dumps(files))"""


async def verify_conda_platform(executor, image, *, receipt_modules=None):
    _, out, _ = await executor._cli(
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user",
        executor.environments[executor.default_environment].user,
        "--cpus=1",
        "--memory=536870912",
        "--memory-swap=536870912",
        "--pids-limit=64",
        "--tmpfs=/tmp:rw,nosuid,nodev,size=67108864",
        "--env=HOME=/tmp",
        "--entrypoint=" + PREFIX + "/bin/python",
        image,
        "-I",
        "-c",
        PLATFORM_PROBE,
        json.dumps(receipt_modules if receipt_modules is not None else (*PLATFORM_MODULES, *PLATFORM_ADDITIONAL_MODULES)),
        timeout=40,
    )
    facts = json.loads(out)
    if receipt_modules is None and digest(facts) != platform_bundle_digest():
        raise DependencyPreparationBlocked(
            "Restore the template matching the current platform binding contracts"
        )
    return facts


async def refresh_conda_platform(executor, template):
    """Publish current controller contracts over a pinned template, preserving its scientific environment."""
    config = executor.environments[template.id]
    original = await executor.inspect_image(config.model_copy(update={'image': template.image.image_id}))
    if original['image_id'] != template.image.image_id:
        raise DependencyPreparationBlocked('Template image must be immutable before refreshing its platform')
    before_python = await python_facts(executor, template.image.image_id, PREFIX + '/bin/python')
    before_packages = await conda_inventory(executor, template.image.image_id)
    identifier = platform_bundle_digest()
    # BuildKit needs a named local reference. Retain it because removing the only
    # tag also unregisters images that historical runs address by digest alone.
    base_tag = 'bioagent-platform-retained:' + template.image.image_id.split(':', 1)[1]
    await executor._cli('image', 'tag', template.image.image_id, base_tag)
    with TemporaryDirectory(prefix='bioagent-platform-') as work:
        context = Path(work)
        runtime = context / 'runtime'
        runtime.mkdir()
        for module in (*PLATFORM_MODULES, *PLATFORM_ADDITIONAL_MODULES):
            shutil.copyfile(Path(__file__).with_name(module), runtime / module)
        (context / 'Dockerfile').write_text(f'FROM {base_tag}\n'
            'COPY --chmod=0444 runtime/ /opt/bioagent/runtime/\n'
            f'LABEL org.bioagent.platform={identifier}\n', encoding='utf-8')
        image_file = context / 'image-id'
        await executor._cli('build', '--pull=false', '--network=none', '--iidfile', str(image_file),
                            str(context), timeout=300)
        image = image_file.read_text(encoding='ascii').strip()
    await verify_conda_platform(executor, image)
    after_python = await python_facts(executor, image, PREFIX + '/bin/python')
    after_packages = await conda_inventory(executor, image)
    if before_python != after_python or before_packages != after_packages:
        raise DependencyPreparationBlocked('Platform refresh changed the interpreter, kernel or scientific packages')
    return template.model_copy(update={'id': template.id[:45] + '-' + identifier[:12],
        'image': template.image.model_copy(update={'image_id': image}),
        'recipe_sha256': conda_template_recipe_digest()})


async def conda_inventory(executor, image, *, prefix=PREFIX):
    _, out, _ = await executor._cli(
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user",
        executor.environments[executor.default_environment].user,
        "--cpus=1",
        "--memory=134217728",
        "--memory-swap=134217728",
        "--pids-limit=32",
        "--entrypoint=python",
        image,
        "-I",
        "-c",
        INVENTORY.replace(PREFIX, prefix),
        timeout=25,
    )
    return json.loads(out)


async def verify_conda_inventory(executor, image, lock):
    actual = await conda_inventory(executor, image)
    expected = {
        p.name: (p.version, p.build, p.artifact.sha256 if p.artifact else None) for p in lock.packages
    }
    if len(actual) != len(expected) or any(
        r["name"] not in expected
        or (r["version"], r["build"]) != expected[r["name"]][:2]
        or expected[r["name"]][2]
        and r.get("sha256") != expected[r["name"]][2]
        for r in actual
    ):
        raise DependencyPreparationBlocked("Conda inventory/build/artifact differs from SQL lock")


def conda_package_policy(inventory):
    # Executable/kernel/platform components are explicit. The native solver owns
    # the actual dependency ranges of their remaining installed dependencies.
    names = {'python','python_abi','ipykernel','jupyter_client'}
    import re
    names.update(re.split(r'[<>=! ]',r,1)[0] for r in PLATFORM_REQUIREMENTS)
    return PackagePolicy(fixed_packages=tuple(sorted('conda:'+r['name'] for r in inventory if r['name'] in names)))


async def provision_conda_template(executor, materials, *, template_id, python_version):
    """Operator-only catalog provisioning. It grants no user execution capability."""
    report = await _solve(
        executor,
        materials,
        ["python=" + python_version, "ipykernel", *PLATFORM_REQUIREMENTS],
        ["conda-forge"],
    )
    artifacts = report["actions"]["LINK"]
    identity = digest(
        {
            "protocol": "conda-template/v1",
            "base": executor.image_identities,
            "report": report,
            "installer": INSTALL,
            "publisher": PUBLISH,
            "tool": MAMBA_SHA,
            "platform": platform_bundle_digest(),
        }
    )
    publication = await _prefix_image(executor, materials, artifacts, identity=identity)
    image = publication["image"]["image_id"]
    await verify_conda_platform(executor, image)
    facts = await python_facts(executor, image, PREFIX + "/bin/python")
    inventory = await conda_inventory(executor, image)
    expected = {
        (r["name"], r["version"], r.get("build_string", r.get("build")), r["sha256"]) for r in artifacts
    }
    if {(r["name"], r["version"], r["build"], r["sha256"]) for r in inventory} != expected:
        raise DependencyPreparationBlocked("Provisioned Conda template differs from explicit lock")
    template = Template(
        runtime_contract="isolated-runtime/v3",
        id=template_id,
        family="conda",
        image=ImageIdentity(image_id=image, architecture="amd64"),
        runtimes=(runtime_from_facts(facts),),
        base_packages=tuple(
            LockedPackage(
                ecosystem="conda",
                name=r["name"],
                version=r["version"],
                build=r["build"],
                manager="conda",
                base=True,
                dependencies=tuple(
                    sorted(
                        {
                            "conda:" + d.split()[0]
                            for d in r.get("depends", ())
                            if not d.split()[0].startswith("__")
                        }
                    )
                ),
            )
            for r in sorted(inventory, key=lambda r: r["name"])
        ),
        package_policy=conda_package_policy(inventory),
        system_inventory_digest=digest({"base": publication["base"]}),
        recipe_sha256=conda_template_recipe_digest(),
        solver_executable=MAMBA,
        solver_version=MAMBA_VERSION,
        solver_sha256=MAMBA_SHA,
    )
    return template, {"resolution": report, "publication": publication, "facts": facts}


async def prepare_conda(manager, agent, executor, spec, template, lock, *, progress=None):
    owner = agent.context.user_id
    await verify_conda_platform(executor, template.image.image_id)
    _, materials = manager.material_context(executor, owner)
    materials.allowed_hosts = set(spec.source_policy.allowed_hosts)
    artifacts = [
        {"fn": p.artifact.filename, "url": p.artifact.url, "sha256": p.artifact.sha256}
        for p in lock.packages
        if p.artifact
    ]
    identity = digest(
        {
            "protocol": "conda-preparation/v1",
            "owner": owner,
            "lock": lock.digest,
            "template": template.digest,
            "install": INSTALL,
            "publish": PUBLISH,
            "tool": MAMBA_SHA,
            "adapter": adapter_recipe_digest(),
        }
    )
    if artifacts:
        publication = await _prefix_image(executor, materials, artifacts, identity=identity, base_prefix=True)
    else:
        publication = {'image':{'image_id':template.image.image_id,'architecture':template.image.architecture}}

    image = publication["image"]["image_id"]
    await verify_conda_inventory(executor, image, lock)
    platform = await verify_conda_platform(executor, image)
    facts = await python_facts(executor, image, PREFIX + "/bin/python")
    if runtime_from_facts(facts) != template.runtimes[0]:
        raise DependencyPreparationBlocked("Conda installation changed interpreter/ABI/kernel")
    manifest = EnvironmentManifest(
        lock_digest=lock.digest,
        template_digest=template.digest,
        runtimes=lock.runtimes,
        packages=tuple(
            ObservedPackage(
                ecosystem=p.ecosystem,
                name=p.name,
                version=p.version,
                manager=p.manager,
                build=p.build,
                artifact_sha256=p.artifact.sha256 if p.artifact else None,
            )
            for p in lock.packages
        ),
        system_inventory_digest=lock.expected_system_inventory_digest,
        source_evidence_digest=material_evidence_digest(lock),
        validation_evidence_digest=digest({"python": facts, "platform": platform}),
        build_output_digests=(publication["prefix_archive_sha256"],) if artifacts else (),
        abi_verified=True,
        kernels_verified=True,
        build_stopped=True,
        isolation_verified=True,
    )
    verify_manifest(lock, template, manifest)
    binding = EnvironmentBinding(
        runtime_contract=template.runtime_contract,
        spec_digest=spec.digest,
        lock_digest=lock.digest,
        template_digest=template.digest,
        manifest_digest=manifest.digest,
        image=ImageIdentity(image_id=image, architecture=template.image.architecture),
        recipe_digest=identity,
    )
    return {
        "status": "ready",
        "owner": owner,
        "key": identity,
        "backend": identity,
        "libraries": {},
        "resources": [],
        "requirements": [],
        "versions": {p.key: p.version for p in lock.packages},
        "environment": {
            "family": "conda",
            "platform_modules": [*PLATFORM_MODULES, *PLATFORM_ADDITIONAL_MODULES],
            "lock": lock.model_dump(mode="json"),
            "manifest": manifest.model_dump(mode="json"),
            "binding": binding.model_dump(mode="json"),
            "publication": publication,
        },
    }


# External programs share the image, but never join the native interpreter PATH
# as an entire Conda prefix. Only the declared, verified commands are exposed.
EXTERNAL_PREFIX = "/opt/bioagent/external"
EXTERNAL_INSTALL = INSTALL.split("# Regenerate only", 1)[0].replace(PREFIX, EXTERNAL_PREFIX)
EXTERNAL_PUBLISH = (PUBLISH.split("dest=Path(", 1)[0]
    .replace(PREFIX, EXTERNAL_PREFIX)
    .replace("prefix.mkdir(parents=True,exist_ok=True)", "prefix.mkdir(parents=True,exist_ok=False)")
    .replace("reserved='lib/'+packet['python_directory']+'/site-packages/bioagent_platform_runtime.pth'", "reserved=None"))
EXTERNAL_PUBLISH += r"""
import os,re
metadata=[json.loads(p.read_text()) for p in (prefix/'conda-meta').glob('*.json')]
for name, filename in packet['commands'].items():
 if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.+-]{0,127}',name):
  raise ValueError('Invalid external command name')
 target=prefix/'bin'/name
 if not any(row.get('fn')==filename and 'bin/'+name in row.get('files',()) for row in metadata):
  raise ValueError('Command is not owned by the declared artifact: '+name)
 if not target.resolve(strict=True).is_relative_to(prefix) or not target.is_file() or not os.access(target,os.X_OK):
  raise ValueError('External executable escapes its prefix or is unavailable: '+name)
 public=Path('/usr/local/bin')/name
 if any(os.path.lexists(Path(directory)/name) for directory in os.get_exec_path()+['/usr/local/bin','/usr/bin','/bin']):
  raise ValueError('External executable would shadow an existing command: '+name)
 public.symlink_to(target)
print(json.dumps({'published':True}))
"""

EXTERNAL_PROBE = r"""
import hashlib,json,os,shutil,sys
from pathlib import Path
prefix=Path('/opt/bioagent/external')
evidence={}
for name in json.loads(sys.argv[1]):
 link=Path('/usr/local/bin')/name
 target=prefix/'bin'/name
 if shutil.which(name)!=str(link) or not link.is_symlink() or link.readlink()!=target:
  raise ValueError('External executable discovery changed: '+name)
 executable=target.resolve(strict=True)
 if not executable.is_relative_to(prefix) or not executable.is_file() or not os.access(executable,os.X_OK):
  raise ValueError('External executable is unavailable: '+name)
 with executable.open('rb') as f:evidence[name]=hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps(evidence,sort_keys=True))
"""


def external_conda_recipe_digest():
    return digest({"solver": SOLVE, "tool": MAMBA_SHA, "install": EXTERNAL_INSTALL,
                   "publish": EXTERNAL_PUBLISH, "probe": EXTERNAL_PROBE})


async def resolve_external_conda(executor, materials, template, spec, native_lock, requirements, seed=None):
    from environment_selection import manager_package_name, verify_solution
    from environment_contracts import EnvironmentLockfile
    if template.external_conda_recipe != external_conda_recipe_digest():
        raise DependencyPreparationBlocked("Restore the verified external Conda recipe")
    channels = [c for c in ("conda-forge", "bioconda") if c in spec.source_policy.allowed_channels]
    requests = sorted({manager_package_name(template, r) + r.constraint.render() for r in requirements})
    seed_image = seed["environment"]["binding"]["image"]["image_id"] if seed else None
    report = await _solve(executor, materials, requests, channels, architecture=spec.architecture,
                          external_seed=seed_image)
    packages = MicromambaResolver(None).packages(report, spec, template.model_copy(update={"runtimes": ()}))
    if seed:
        from environment_selection import logical_package_name
        from environment_contracts import package_key
        removed = {package_key(*logical_package_name(template, row["name"]))
                   for row in report["actions"].get("UNLINK", ())}
        retain = EnvironmentLockfile.model_validate(seed["environment"]["lock"])
        present = {p.key for p in packages}
        packages += tuple(p for p in retain.packages if p.manager == "conda"
                          and p.key not in removed and p.key not in present)
    lock = EnvironmentLockfile.model_validate({
        **native_lock.model_dump(mode="json"),
        "packages": native_lock.packages + packages,
        "external_solver_digest": digest({"source": seed_image, "report": report}),
        "external_commands": {r.name: r.key for r in requirements},
    })
    verify_solution(spec, template, lock)
    return lock


async def external_command_facts(executor, image, lock):
    packages = {p.artifact.filename: p for p in lock.packages if p.manager == "conda" and p.artifact}
    inventory = await conda_inventory(executor, image, prefix=EXTERNAL_PREFIX)
    if len(inventory) != len(packages) or any(
            row.get("fn") not in packages or
            (row.get("version"), row.get("build"), row.get("sha256")) !=
            (packages[row["fn"]].version, packages[row["fn"]].build, packages[row["fn"]].artifact.sha256)
            for row in inventory):
        raise DependencyPreparationBlocked("External Conda prefix differs from the locked inventory")
    _, stdout, _ = await executor._cli(
        "run", "--rm", "--pull=never", "--network=none", "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--cpus=1", "--memory=128m", "--pids-limit=32",
        "--user", executor.environments[executor.default_environment].user, "--entrypoint=python", image,
        "-I", "-c", EXTERNAL_PROBE, json.dumps(lock.external_commands), timeout=30,
    )
    return json.loads(stdout)


async def prepare_external_conda(executor, materials, template, spec, lock, native_receipt, seed=None):
    from environment_contracts import EnvironmentBinding, EnvironmentManifest, ImageIdentity, ObservedPackage
    from environment_builds import material_evidence_digest, verify_manifest
    from environment_native_r import verify_native_r
    if template.external_conda_recipe != external_conda_recipe_digest():
        raise DependencyPreparationBlocked("Restore the verified external Conda recipe")
    packages = {p.key: p for p in lock.packages if p.manager == "conda"}
    commands = {name: packages[key].artifact.filename for name, key in lock.external_commands.items()}
    env = native_receipt["environment"]
    parent = env["binding"]["image"]["image_id"]
    identity = digest({"recipe": template.external_conda_recipe, "owner": native_receipt["owner"],
                       "parent": parent, "lock": lock.digest})
    prior = {}
    seed_image = None
    if seed:
        from environment_contracts import EnvironmentLockfile
        seed_image = seed["environment"]["binding"]["image"]["image_id"]
        previous_lock = EnvironmentLockfile.model_validate(seed["environment"]["lock"])
        prior = {p.key: p for p in previous_lock.packages if p.manager == "conda"}
        if not prior.keys() <= packages.keys():
            raise DependencyPreparationBlocked("Incremental external preparation cannot remove a retained package")
    artifacts = [{"fn": p.artifact.filename, "url": p.artifact.url, "sha256": p.artifact.sha256}
                 for p in packages.values() if prior.get(p.key) != p]
    publication = await _prefix_image(executor, materials, artifacts, identity=identity, external=commands,
                                      parent_image=parent, base_prefix=bool(seed), seed_image=seed_image)
    image = publication["image"]
    native_binding = {**env["binding"], "image": ImageIdentity(image_id=image["image_id"],
                      architecture=image["architecture"]).model_dump(mode="json")}
    await verify_native_r(executor, {**native_receipt, "environment": {**env, "binding": native_binding}})
    facts = await external_command_facts(executor, image["image_id"], lock)
    manifest = EnvironmentManifest.model_validate({
        **env["manifest"], "lock_digest": lock.digest,
        "packages": tuple(ObservedPackage(ecosystem=p.ecosystem, name=p.name, version=p.version,
                          manager=p.manager, build=p.build, artifact_sha256=p.artifact.sha256 if p.artifact else None)
                          for p in lock.packages),
        "source_evidence_digest": material_evidence_digest(lock),
        "external_commands": facts,
        "build_output_digests": (*env["manifest"]["build_output_digests"], publication["prefix_archive_sha256"]),
    })
    verify_manifest(lock, template, manifest)
    binding = EnvironmentBinding.model_validate({
        **native_binding, "spec_digest": spec.digest, "lock_digest": lock.digest,
        "manifest_digest": manifest.digest, "recipe_digest": identity,
    })
    return {**native_receipt, "backend": identity, "key": identity,
            "image_binding": {**native_receipt["image_binding"], "image": image},
            "environment": {**env, "lock": lock.model_dump(mode="json"),
            "manifest": manifest.model_dump(mode="json"), "binding": binding.model_dump(mode="json")}}
