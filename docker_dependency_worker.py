"""Operator-owned container entry for the ORIGINAL PackageInstaller installer.

All installer filesystem operations occur on bounded /build tmpfs. Only validated
archive inputs and code are mounted read-only. This file is not a dependency manager.
"""
from __future__ import annotations
import asyncio
from contextlib import AsyncExitStack, suppress
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import stat
import sys
import sysconfig
from types import SimpleNamespace

R_INSTALL_PACKAGE = re.compile(r"^\* installing \*source\* package [‘']([A-Za-z][A-Za-z0-9.]*)[’']")


async def main():
    sys.path.insert(0,'/control/source')
    from capability_types import EnvironmentPolicy,validate_package_requirements
    from package_installation import PackageInstaller,DependencyProgress,tree_manifest
    packet=json.loads(Path('/control/request.json').read_text())
    policy=EnvironmentPolicy.model_validate(packet['policy'])
    requested=validate_package_requirements(packet['requirements'])
    skipped=('/proc','/sys','/dev','/build','/tmp','/var/tmp','/run','/home','/workspace','/control','/materials')
    for directory,folders,files in os.walk('/',topdown=True,followlinks=False):
        folders[:]=[name for name in folders if not any(str(Path(directory)/name)==s for s in skipped)]
        if os.access(directory,os.W_OK):
            raise RuntimeError('Writable base directory outside bounded build volumes: '+directory)
        for name in files:
            path=str(Path(directory)/name)
            if path=='/downloads.sock' and not packet['offline'] and stat.S_ISSOCK(os.lstat(path).st_mode):
                continue
            if os.access(path,os.W_OK):
                raise RuntimeError('Writable base file outside bounded build volumes: '+path)
    blocked=True
    try:
        connection=socket.create_connection(('1.1.1.1',443),timeout=1)
        connection.close();blocked=False
    except OSError:
        pass
    if not blocked:raise RuntimeError('Preparation has uncontrolled external connectivity')
    status=dict(row.split(':',1) for row in Path('/proc/self/status').read_text().splitlines() if ':' in row)
    volume=os.statvfs('/build')
    print(json.dumps({'runtime_isolation':{'status':{k:status[k].strip() for k in ('Uid','CapEff','NoNewPrivs','Seccomp')},
        'cgroup':{k:Path('/sys/fs/cgroup/'+k).read_text().strip() for k in ('memory.max','pids.max','cpu.max')},
        'external_connect_blocked':blocked,'writable_base_scan':'passed',
        'build_capacity_bytes':volume.f_blocks*volume.f_frsize}}),flush=True)
    class Process:
        settings=SimpleNamespace(python=Path(sys.executable),rscript=Path('/usr/bin/Rscript'),library=Path('/usr/local/lib/R/site-library'))
        config_hash='controlled-linux-installer/v1'
        _slots=asyncio.Semaphore(1)
        def _child_environment(self,directory):
            return {'PATH':os.environ['PATH'],'HOME':'/tmp','TMPDIR':'/build/work/tmp','LANG':'C.UTF-8',
                'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    class Materials:
        async def collection(self,ecosystem,destination):
            destination.mkdir(parents=True,exist_ok=True)
            selected=[]
            for item in packet['materials']:
                if item['ecosystem']!=ecosystem:continue
                source=Path('/materials')/ecosystem/item['filename']
                with source.open('rb') as stream:
                    if hashlib.file_digest(stream,'sha256').hexdigest()!=item['sha256']:
                        raise RuntimeError('Approved archive bytes changed')
                shutil.copyfile(source,destination/item['filename'])
                selected.append(item)
            return selected
    class Broker:
        base=packet['broker_base']
        errors=[]
        def index_url(self,source):return packet['indexes'][source]
        async def __aenter__(self):return self
        async def __aexit__(self,*args):pass
    class Installer(PackageInstaller):
        # Resolve and check the R source toolchain before downloading Python wheels.
        material_install_order = ('r', 'python')
        def download_broker(self):return Broker()
    async def progress(value):
        fields={k:value.get(k) for k in ('stage','package','repository','message')}
        print(json.dumps({'installer_progress':fields},ensure_ascii=False),flush=True)
    installer=Installer(Process(),progress=DependencyProgress(progress))
    stderr_line = ''
    async def observe(stream,text):
        nonlocal stderr_line
        print(json.dumps({'build_stream':stream,'text':text}),flush=True)
        if stream == 'stderr':
            lines = (stderr_line + text).split('\n')
            stderr_line = lines.pop()[:256]
            for line in lines:
                if package := R_INSTALL_PACKAGE.match(line):
                    await installer.progress.emit(stage='installing', package=package[1])
    installer.output_observer=observe
    installer.materials=Materials()
    installer.offline=packet['offline']
    work=Path('/build/work')
    work.mkdir()
    temporary=work/'tmp'
    temporary.mkdir(mode=0o700)
    if temporary.stat().st_uid!=os.getuid() or not os.access(temporary,os.W_OK|os.X_OK):
        raise RuntimeError('Private executable build temporary directory is unavailable')
    async with AsyncExitStack() as stack:
        await stack.enter_async_context(asyncio.timeout(policy.timeout_seconds))
        if not packet['offline']:
            if not stat.S_ISSOCK(os.lstat('/downloads.sock').st_mode):
                raise RuntimeError('Private package download socket is unavailable')
            await stack.enter_async_context(await asyncio.start_server(forward_download,'127.0.0.1',18762,limit=16384))
        installer.retain_stdout = False
        await installer.install(requested,work,policy)
        installer.retain_stdout = True
        await installer.progress.emit(stage='verifying', message=None, package=None, repository=None)
        versions=await installer.probe(requested,work,policy,work)
        if any(not p.matches_version(versions.get(p.ecosystem+':'+p.name)) for p in requested):
            raise RuntimeError('Installed private library verification failed')
        publication=Path('/build/publish')
        publication.mkdir()
        for language in ('python','r'):
            library=work/language
            if library.exists():
                library.rename(publication/language)
        manifest=tree_manifest(publication,policy.max_environment_bytes)
    resolution=work/'r-resolution.json'
    print(json.dumps({'prepared_libraries':manifest,'versions':versions,
        'r_resolution':json.loads(resolution.read_text()) if resolution.is_file() else None}),flush=True)


async def forward_download(reader, writer):
    upstream=None
    try:
        request=await asyncio.wait_for(reader.readuntil(b'\r\n\r\n'),5)
        response,upstream=await asyncio.open_unix_connection('/downloads.sock')
        upstream.write(request)
        await upstream.drain()
        while chunk:=await response.read(65536):
            writer.write(chunk)
            await writer.drain()
    except (OSError,ValueError,asyncio.LimitOverrunError,asyncio.IncompleteReadError):
        pass
    finally:
        for connection in (upstream,writer):
            if connection is not None:
                connection.close()
                with suppress(OSError):
                    await connection.wait_closed()


def publish(expected):
    """Copy verified bytes to the image layer without following builder links."""
    from importlib.metadata import distributions
    import re

    destinations={'python':Path(sysconfig.get_paths()['purelib']), 'r':Path('/usr/local/lib/R/site-library')}
    def versions(path):
        result = {}
        for dist in distributions(path=[str(path)]):
            name = dist.metadata['Name']
            if name:
                result.setdefault(re.sub(r'[-_.]+', '-', name).lower(), set()).add(dist.version)
        return result

    base = versions(destinations['python'])
    for name, staged in versions('/build/publish/python').items():
        if len(staged) != 1 or (name in base and base[name] != staged):
            raise RuntimeError(f'Cannot replace base Python distribution {name}: '
                               f'{sorted(base.get(name, ()))} -> {sorted(staged)}')
    files={}
    total=0
    for directory,folders,names,descriptor in os.fwalk('/build/publish',follow_symlinks=False):
        rel=Path(directory).relative_to('/build/publish')
        if not rel.parts:
            if names or set(folders)-destinations.keys():
                raise RuntimeError('Unexpected preparation library layout')
            continue
        destination=destinations[rel.parts[0]].joinpath(*rel.parts[1:])
        if destination.resolve()!=destination:
            raise RuntimeError('Preparation destination contains a symbolic link')
        destination.mkdir(exist_ok=True,parents=True)
        for name in names:
            source=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=descriptor)
            with os.fdopen(source,'rb') as stream:
                info=os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or total+info.st_size>expected['bytes']:
                    raise RuntimeError('Invalid library file or preparation size changed')
                target=destination/name
                if rel.parts[0] == 'python' and (target.exists() or target.is_symlink()):
                    if target.is_symlink() or not target.is_file():
                        raise RuntimeError('Cannot replace base Python file: ' + (rel/name).as_posix())
                    checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
                    # pip may regenerate RECORD for a transitive reinstall of the same version.
                    # Preserve the original metadata and verify all colliding module/data bytes.
                    if not (name == 'RECORD' and len(rel.parts) == 2 and rel.name.endswith('.dist-info')):
                        with target.open('rb') as existing:
                            if hashlib.file_digest(existing, 'sha256').hexdigest() != checksum:
                                raise RuntimeError('Cannot replace base Python file: ' + (rel/name).as_posix())
                    total += info.st_size
                    files[(rel/name).as_posix()] = checksum
                    continue
                target.unlink(missing_ok=True)
                checksum=hashlib.sha256()
                with target.open('xb') as out:
                    remaining=info.st_size
                    while remaining:
                        chunk=stream.read(min(remaining,1024*1024))
                        if not chunk:
                            raise RuntimeError('Preparation file truncated during publication')
                        checksum.update(chunk)
                        out.write(chunk)
                        remaining-=len(chunk)
                    if stream.read(1):
                        raise RuntimeError('Preparation file grew during publication')
                target.chmod(0o755 if info.st_mode&0o111 else 0o644)
                total+=info.st_size
                files[(rel/name).as_posix()]=checksum.hexdigest()
    digest=hashlib.sha256(json.dumps(files,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    if total!=expected['bytes'] or digest!=expected['digest']:
        raise RuntimeError('Prepared library bytes changed before publication')


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='publish':
        publish(json.loads(sys.argv[2]))
    else:
        try:
            asyncio.run(main())
        except BaseException as error:
            resolution=Path('/build/work/r-resolution.json')
            print(json.dumps({'build_failure':{'type':type(error).__name__,'error':str(error)},
                'r_resolution':json.loads(resolution.read_text()) if resolution.is_file() else None}),flush=True)
            raise
