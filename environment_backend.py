"""Controlled Python preparation using the original material/installer/image backend.

The original material/installer backend is wrapped with the complete Lock.
Published image identities and historical receipt keys remain immutable.
"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from capability_contracts import digest
from capability_types import DependencyPreparationBlocked
from package_installation import DependencyProgress
from docker_dependencies import DockerPreparedPackageBackend, prepare_locked_packages
from environment_contracts import (
    EnvironmentBinding,
    EnvironmentLockfile,
    EnvironmentManifest,
    ImageIdentity,
    LockedPackage,
    ObservedPackage,
    Runtime,
    Template,
)
from environment_resolution import SolverResponse
from package_materials import DownloadBroker, save_json
from planning import fingerprint


def adapter_recipe_digest():
    """Bind the current controlled adapter source to immutable prepared output."""
    return digest(
        {
            name: Path(__file__).with_name(name).read_text(encoding="utf-8")
            for name in (
                "environment_contracts.py",
                "environment_selection.py",
                "environment_resolution.py",
                "environment_builds.py",
                "environment_authorization.py",
                "environment_manager.py",
                "environment_backend.py",
                "environment_conda.py",
            )
        }
    )


PROBE = r"""import sys,sysconfig,json,hashlib,shutil,importlib.metadata as m
from pathlib import Path
from jupyter_client.kernelspec import KernelSpecManager
from packaging.markers import default_environment
from packaging.utils import canonicalize_name
dists={}
for d in m.distributions(): dists.setdefault(canonicalize_name(d.metadata['Name']),d)
k=KernelSpecManager().get_kernel_spec('python3')
exe=str(Path(sys.executable).resolve())
kargv=list(k.argv);kargv[0]=str(Path(shutil.which(kargv[0]) or kargv[0]).resolve())
if kargv[0]!=exe: raise RuntimeError('Kernelspec launches another interpreter')
print(json.dumps({'version':sys.version.split()[0],'executable':exe,
 'sha256':hashlib.sha256(Path(exe).read_bytes()).hexdigest(),'abi':sysconfig.get_config_var('SOABI'),
 'kernel_argv':kargv,'kernel_sha256':hashlib.sha256(json.dumps(k.to_dict(),sort_keys=True).encode()).hexdigest(),
 'packages':{d.metadata['Name']:d.version for d in dists.values()},
 'requires_dist':{d.metadata['Name']:list(d.requires or ()) for d in dists.values()},'marker_environment':default_environment()}))"""


async def python_facts(executor, image_id, executable="python", *, include_metadata=False):
    _, stdout, _ = await executor._cli(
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
        "--entrypoint=" + executable,
        image_id,
        "-I",
        "-c",
        PROBE,
        timeout=40,
    )
    facts = json.loads(stdout)
    if not include_metadata:
        # Preserve historical Manifest evidence exactly. Metadata-enriched
        # inventory is requested only by the current template publication probe.
        facts.pop('requires_dist',None)
        facts.pop('marker_environment',None)
    return facts


def runtime_from_facts(facts):
    return Runtime(
        language="python",
        version=facts["version"],
        executable=facts["executable"],
        executable_sha256=facts["sha256"],
        abi=facts["abi"],
        kernel_argv=tuple(facts["kernel_argv"]),
        kernel_spec_sha256=facts["kernel_sha256"],
    )


async def shell_runtime(executor, image_id):
    """Observe the already installed shell; it is not a Jupyter kernel."""
    probe = """import hashlib,json,re,subprocess,shutil,os
from pathlib import Path
exe=os.path.realpath(shutil.which('bash'))
version=subprocess.check_output([exe,'--version'],text=True).splitlines()[0]
print(json.dumps({'executable':exe,'sha256':hashlib.sha256(Path(exe).read_bytes()).hexdigest(),
'version':re.search(r'version ([0-9.]+)',version).group(1)}))"""
    config=executor.environments[executor.default_environment]
    _,out,_=await executor._cli('run','--rm','--pull=never','--network=none','--read-only',
        '--cap-drop=ALL','--security-opt=no-new-privileges','--user',config.user,
        '--cpus=1','--memory=134217728','--pids-limit=32','--entrypoint=python',image_id,'-I','-c',probe,timeout=20)
    facts=json.loads(out)
    return Runtime(language='bash',version=facts['version'],executable=facts['executable'],
        executable_sha256=facts['sha256'],abi='posix-shell',kernel_argv=(facts['executable'],),
        kernel_spec_sha256=digest({'protocol':'bash-subprocess/v1','executable':facts['executable']}))


def python_inventory(facts):
    from environment_contracts import PackageDependency, PackagePolicy
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    inventory = {canonicalize_name(n):v for n,v in facts['packages'].items()}
    metadata = {canonicalize_name(n):rows for n,rows in facts.get('requires_dist',{}).items()}
    # Templates are probed inside the target interpreter; marker context must
    # come from that interpreter, never the API host.
    context = facts.get('marker_environment')
    if context is None:
        raise DependencyPreparationBlocked('Python inventory needs target marker metadata')
    extras = {name:set() for name in inventory}
    changed = True
    while changed:
        changed = False
        for name,rows in metadata.items():
            for raw in rows:
                req = Requirement(raw)
                if req.marker and not any(req.marker.evaluate({**context,'extra':extra})
                        for extra in {'',*extras.get(name,())}): continue
                key = canonicalize_name(req.name)
                if key in extras and not set(req.extras) <= extras[key]:
                    extras[key].update(req.extras);changed=True
    result = []
    for name,version in sorted(inventory.items()):
        deps = []
        for raw in metadata.get(name,()):
            req = Requirement(raw)
            if req.marker and not any(req.marker.evaluate({**context,'extra':extra}) for extra in {'',*extras[name]}): continue
            if req.url:
                raise DependencyPreparationBlocked('Installed dependency needs explicit extras/source policy: '+raw)
            key = 'python:'+canonicalize_name(req.name)
            if canonicalize_name(req.name) not in inventory:
                raise DependencyPreparationBlocked('Installed Python closure is incomplete: '+raw)
            deps.append(PackageDependency(key=key,constraint=str(req.specifier)))
        result.append(LockedPackage(ecosystem='python',name=name,version=version,manager='pip',base=True,
            dependencies=tuple(sorted({d.key for d in deps})),dependency_constraints=tuple(deps)))
    fixed = {'python:'+n for n in ('bioagent1','pip','ipykernel','jupyter-client','bashlex') if n in inventory}
    # Retained platform metadata contributes real version requirements; its
    # dependencies are not converted wholesale into extra exact pins.
    return tuple(result),PackagePolicy(fixed_packages=tuple(sorted(fixed)))


async def python_template(executor, *, template_id="python", solver_version=None):
    config = executor.environments[executor.default_environment]
    image = await executor.inspect_image(config)
    facts = await python_facts(executor, image["image_id"],include_metadata=True)
    # Derive target tags in the target image, never from the Windows/API interpreter.
    _, output, _ = await executor._cli(
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user",
        config.user,
        "--cpus=1",
        "--memory=134217728",
        "--memory-swap=134217728",
        "--pids-limit=32",
        "--entrypoint=python",
        image["image_id"],
        "-I",
        "-c",
        "import json; from packaging.tags import sys_tags; print(json.dumps([str(t) for t in sys_tags()]))",
        timeout=20,
    )
    tags = tuple(json.loads(output))
    return Template(
        runtime_contract="isolated-runtime/v3",
        id=template_id,
        family="python",
        image=ImageIdentity(image_id=image["image_id"], architecture=image["architecture"]),
        runtimes=(runtime_from_facts(facts),),
        base_packages=python_inventory(facts)[0],
        package_policy=python_inventory(facts)[1],
        system_inventory_digest=digest({"base": image["image_id"]}),
        recipe_sha256=fingerprint(PROBE),
        solver_executable=facts["executable"],
        solver_version=solver_version or facts["packages"]["pip"],
        solver_sha256=facts["sha256"],
        wheel_tags=tags,
    )


SOLVER_WORKER = r"""import asyncio,json,subprocess,os
from pathlib import Path
import sys
sys.path.insert(0,'/control/source')
from docker_dependency_worker import forward_download
async def main():
 packet=json.loads(Path('/control/request.json').read_text())
 server=await asyncio.start_server(forward_download,'127.0.0.1',18762,limit=16384)
 try:
  process=await asyncio.create_subprocess_exec(*packet['argv'],env={'PATH':os.environ['PATH'],'HOME':'/tmp','TMPDIR':'/tmp'},stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
  out,err=await process.communicate()
  if process.returncode: raise RuntimeError(err.decode(errors='replace')[-3000:])
  print(Path('/build/pip-report.json').read_text())
 finally: server.close();await server.wait_closed()
asyncio.run(main())"""


class DockerSolverPort:
    def __init__(self, executor, materials, template, source_policy):
        self.executor, self.materials, self.template = executor, materials, template
        self.source_policy = source_policy

    async def resolve(self, request):
        if request.strategy != "pip":
            raise DependencyPreparationBlocked("This controlled solver port supports pip only")
        from urllib.parse import urlsplit
        from capability_types import PYPI_OFFICIAL

        policy = self.materials.policy
        sources = (policy.python_repository, *policy.python_fallback_repositories)
        repository = next((url for url in sources if self.source_policy.permits(
            url, 'pypi', url == PYPI_OFFICIAL)), None)
        if repository is None:
            raise DependencyPreparationBlocked('No configured PyPI index is approved by the environment source policy')
        config = self.executor.environments[self.executor.default_environment]
        with TemporaryDirectory(prefix="bioagent-env-solve-", dir="/tmp") as temporary:
            root = Path(temporary)
            root.chmod(0o755)
            socket = root / "broker.sock"
            control = root / "control"
            control.mkdir(mode=0o755)
            source = control / "source"
            source.mkdir(mode=0o755)
            local_files = {}
            local_names = set()
            if self.materials.allow_user_imports:
                for item in await self.materials.collection('python', control / 'wheels'):
                    from packaging.utils import canonicalize_name
                    local_names.add(canonicalize_name(item['name']))
                    local_files[item['filename']] = 'material:sha256:' + item['sha256'] + '/' + item['filename']
            import shutil

            shutil.copyfile(
                Path(__file__).with_name("docker_dependency_worker.py"),
                source / "docker_dependency_worker.py",
            )
            async with DownloadBroker(self.materials, unix_socket=socket) as broker:
                argv = list(request.argv)
                argv[argv.index("--index-url") + 1] = broker.index_url(repository)
                if local_files:
                    argv += ['--find-links', '/control/wheels']
                    from packaging.requirements import Requirement as PipRequirement
                    roots = {canonicalize_name(PipRequirement(v).name) for v in request.argv[request.argv.index('/control/base-constraints.txt')+1:]}
                    if roots <= local_names | {canonicalize_name(p.name) for p in self.template.base_packages}:
                        i = argv.index('--index-url')
                        del argv[i:i+2]
                        argv += ['--no-index']
                        if '--ignore-installed' in argv: argv.remove('--ignore-installed')
                (control / "request.json").write_text(json.dumps({"argv": argv}))
                (control / "solver.py").write_text(SOLVER_WORKER)
                for item in request.files:
                    (control / item.name).write_text(item.text)
                name = "bioagent-env-solve-" + uuid4().hex
                try:
                    _, output, _ = await self.executor._cli(
                        "run",
                        "--name",
                        name,
                        "--rm",
                        "--pull=never",
                        "--network=none",
                        "--read-only",
                        "--cap-drop=ALL",
                        "--security-opt=no-new-privileges",
                        "--user",
                        config.user,
                        "--cpus=1",
                        "--memory=1073741824",
                        "--memory-swap=1073741824",
                        "--pids-limit=64",
                        "--tmpfs=/build:rw,nosuid,nodev,size=67108864,mode=1777",
                        "--tmpfs=/tmp:rw,nosuid,nodev,size=134217728,mode=1777",
                        "--mount",
                        f"type=bind,source={socket},target=/downloads.sock,readonly",
                        "--mount",
                        f"type=bind,source={control},target=/control,readonly",
                        "--entrypoint=python",
                        self.template.image.image_id,
                        "-I",
                        "/control/solver.py",
                        timeout=180,
                    )
                finally:
                    await self.executor._cli("rm", "-f", name, check=False, timeout=20)
                report = json.loads(output)
                for record in report["install"]:
                    local = record["download_info"]["url"]
                    if local.startswith('file:///control/wheels/'):
                        filename = Path(local).name
                        if filename not in local_files:
                            raise DependencyPreparationBlocked('Solver selected an unregistered private wheel')
                        record['download_info']['url'] = local_files[filename]
                        continue
                    prefix = broker.base + "/file/"
                    if not local.startswith(prefix):
                        raise DependencyPreparationBlocked("Solver bypassed the approved artifact broker")
                    key = local[len(prefix) :].split("/", 1)[0]
                    from urllib.parse import urldefrag

                    remote = urldefrag(broker.files[key])[0]
                    if not self.source_policy.permits(remote, 'pypi', urlsplit(remote).hostname == 'files.pythonhosted.org'):
                        raise DependencyPreparationBlocked('Pip artifact origin is outside the approved environment source policy')
                    record["download_info"]["url"] = remote
                report['repository_index'] = repository
        output = json.dumps(report)
        save_json(self.materials.root / "reports" / (digest(report) + ".json"), report)
        return SolverResponse(
            request_digest=request.digest,
            tool_version=report["pip_version"],
            metadata_snapshot_digest=digest(report),
            report_json=output,
        )


async def prepare_python(manager, agent, executor, spec, template, lock, *, progress=None):
    """Offline install exact locked wheels through ORIGINAL backend; new identity only."""
    policy = manager.policy.model_copy(update={"required_r_version": None, "bioconductor_version": None})
    reporter = DependencyProgress(progress)
    backend = DockerPreparedPackageBackend(executor, progress=reporter)
    backend.configure_policy(policy)
    backend.identity = fingerprint(
        {
            "protocol": "environment-package-recipe/v1",
            "legacy_recipe": backend.identity,
            "template": template.digest,
            "lock": lock.digest,
            "adapter": adapter_recipe_digest(),
        }
    )
    key = backend.identity
    # Keep the existing owner/backend material namespace and leases.
    manager.material_roots[key] = backend.build.root / "materials"
    materials = manager.materials(agent.context.user_id, key, reporter)
    materials.max_cache_bytes = backend.build.max_material_bytes
    materials.allow_user_imports = 'user-upload' in spec.source_policy.allowed_channels and not spec.source_policy.official_only
    backend.allow_user_imports = materials.allow_user_imports
    from environment_resolution import PipResolver

    report_path = materials.root / 'reports' / (lock.metadata_snapshot_digest + '.json')
    solve_packages = lock.packages
    if report_path.exists():
        report = json.loads(report_path.read_text())
        adapter = PipResolver()
        if (
            digest(report) != lock.metadata_snapshot_digest
            or digest({"request": adapter.request(spec, template).digest, "report": report})
            != lock.native_solver_digest
        ):
            raise DependencyPreparationBlocked("Pip native solver evidence changed")
        solve_packages = adapter.packages(report, spec, template)
    elif any(not p.base for p in lock.packages):
        raise DependencyPreparationBlocked("Restore the approved pip native report before preparing")
    delta = {p.key for p in lock.packages if not p.base}
    for package in solve_packages:
        if package.key in delta and package.artifact is not None and not package.base:
            a = package.artifact
            if not spec.source_policy.permits(a.url, a.channel, a.official):
                raise DependencyPreparationBlocked("Pip build material is outside approved source policy")
            path = await materials.fetch(a.url + "#sha256=" + a.sha256)
            await materials.register(path, a.filename, package.ecosystem, source=a.url)
    requirements = [
        {"ecosystem": p.ecosystem, "name": p.name, "version": p.version}
        for p in lock.packages
        if not p.base
    ]
    if requirements:
        receipt = await prepare_locked_packages(manager, agent, backend, requirements, policy=policy, artifacts=[p.artifact for p in lock.packages if not p.base], progress=progress)
    else:
        # A runtime-only environment reuses the immutable verified template.
        receipt = {
            "status": "ready",
            "owner": agent.context.user_id,
            "key": backend.identity,
            "backend": backend.identity,
            "resources": [],
            "libraries": {},
            "requirements": [],
            "versions": {},
            "image_binding": {"image": backend.base},
        }
    image = receipt["image_binding"]["image"]
    facts = await python_facts(executor, image["image_id"])
    from packaging.utils import canonicalize_name

    expected = {p.name: p.version for p in lock.packages}
    if {canonicalize_name(name): version for name, version in facts["packages"].items()} != {
        canonicalize_name(name): version for name, version in expected.items()
    }:
        raise DependencyPreparationBlocked("Actual Python inventory differs from the complete lock")
    if runtime_from_facts(facts) != template.runtimes[0]:
        raise DependencyPreparationBlocked("Installed environment changed interpreter/ABI/kernel identity")
    from environment_builds import material_evidence_digest, verify_manifest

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
        validation_evidence_digest=digest(facts),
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
        manifest_digest=manifest.digest,
        template_digest=template.digest,
        image=ImageIdentity(image_id=image["image_id"], architecture=image["architecture"]),
        recipe_digest=backend.identity,
        parser_sha256=None,
    )
    return {
        **receipt,
        "verification": {
            key: {
                "status": "ready",
                "version": version,
                "reason": "Verified by the original prepared-package backend",
            }
            for key, version in receipt.get("versions", {}).items()
        },
        "environment": {
            "lock": lock.model_dump(mode="json"),
            "manifest": manifest.model_dump(mode="json"),
            "binding": binding.model_dump(mode="json"),
        },
    }


async def verify_prepared_image(executor, receipt):
    binding = EnvironmentBinding.model_validate(receipt["environment"]["binding"])
    lock = EnvironmentLockfile.model_validate(receipt["environment"]["lock"])
    manifest = EnvironmentManifest.model_validate(receipt["environment"]["manifest"])
    from environment_builds import verify_manifest
    verify_manifest(lock,None,manifest)
    if binding.template_digest != lock.template_digest or binding.lock_digest != lock.digest or binding.manifest_digest != manifest.digest:
        raise DependencyPreparationBlocked("Prepared lock or manifest changed")
    if receipt.get("backend") != binding.recipe_digest:
        raise DependencyPreparationBlocked("Prepared adapter recipe identity changed")
    legacy_image = receipt.get("image_binding", {}).get("image", {})
    if legacy_image and legacy_image.get("image_id") != binding.image.image_id:
        raise DependencyPreparationBlocked(
            "Legacy image projection differs from canonical environment binding"
        )
    config = executor.environments[receipt["environment"]["template_id"]]
    base = executor.image_identities.get(config.id, {})
    if (base.get("image_id"), base.get("architecture")) != (lock.base.image_id, lock.base.architecture):
        raise DependencyPreparationBlocked("Restore the SQL-approved template base before resuming")
    actual = await executor.inspect_image(config.model_copy(update={"image": binding.image.image_id}))
    if actual["image_id"] != binding.image.image_id or actual["architecture"] != binding.image.architecture:
        raise DependencyPreparationBlocked("Prepared immutable image identity changed")
    _, base_info, _ = await executor._cli("image", "inspect", lock.base.image_id)
    _, image_info, _ = await executor._cli("image", "inspect", binding.image.image_id)
    base_layers = json.loads(base_info)[0]["RootFS"]["Layers"]
    info = json.loads(image_info)[0]
    if info["RootFS"]["Layers"][: len(base_layers)] != base_layers:
        raise DependencyPreparationBlocked("Prepared image does not extend the approved template")
    if receipt['environment'].get('family') == 'native-bioc':
        from environment_native_r import verify_native_r

        await verify_native_r(executor, receipt)
        if lock.external_commands:
            from environment_conda import external_command_facts
            if (info["Config"].get("Labels", {}).get("org.bioagent.preparation") != binding.recipe_digest
                    or await external_command_facts(executor, binding.image.image_id, lock)
                    != manifest.external_commands):
                raise DependencyPreparationBlocked("External executable evidence changed")
        return binding
    if receipt["environment"].get("family") == "conda" and binding.image.image_id != lock.base.image_id and (
        info["Config"].get("Labels", {}).get("org.bioagent.preparation") != binding.recipe_digest
    ):
        raise DependencyPreparationBlocked("Conda image publication recipe changed")
    facts = await python_facts(executor, binding.image.image_id, lock.runtimes[0].executable)
    if runtime_from_facts(facts) != lock.runtimes[0]:
        raise DependencyPreparationBlocked("Actual interpreter/ABI/kernel differs from SQL lock")
    if receipt["environment"].get("family") == "conda":
        from environment_conda import PLATFORM_MODULES, verify_conda_inventory, verify_conda_platform

        await verify_conda_inventory(executor, binding.image.image_id, lock)
        platform = await verify_conda_platform(executor, binding.image.image_id,
            receipt_modules=receipt['environment'].get('platform_modules', PLATFORM_MODULES))
        if manifest.validation_evidence_digest != digest({"python": facts, "platform": platform}):
            raise DependencyPreparationBlocked("Actual platform/runtime verification evidence changed")
    else:
        from packaging.utils import canonicalize_name

        if {canonicalize_name(n): v for n, v in facts["packages"].items()} != {
            canonicalize_name(p.name): p.version for p in lock.packages
        }:
            raise DependencyPreparationBlocked("Actual installed inventory changed")
    return binding
