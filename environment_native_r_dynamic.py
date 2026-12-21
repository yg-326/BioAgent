"""Thin official-repository adapter to the existing R_INSTALL preflight.

The legacy R tools own dependency expansion/version checks. The broker owns all
network access and materials; the native adapter only translates their evidence.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from capability_contracts import digest
from capability_types import DependencyPreparationBlocked
from agent_types import AgentNotConfigured
from environment_contracts import Artifact, EnvironmentLockfile, LockedPackage
from environment_selection import fixed_package_keys, verify_solution
from package_materials import DownloadBroker, R_DOWNLOAD_BRIDGE, save_json, redact
from r_dependency_support import R_INSTALL, validate_runtime


WORKER = r'''import asyncio,json,os
from pathlib import Path
import sys
sys.path.insert(0,'/control/source')
from docker_dependency_worker import forward_download
async def main():
 server=await asyncio.start_server(forward_download,'127.0.0.1',18762,limit=16384)
 try:
  Path('/build/r').mkdir()
  p=await asyncio.create_subprocess_exec(*json.loads(Path('/control/argv.json').read_text()),
   env={'PATH':os.environ['PATH'],'HOME':'/tmp','TMPDIR':'/tmp'},stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
  out,err=await p.communicate()
  report=Path('/build/r-resolution.json')
  print(json.dumps({'exit_code':p.returncode,'stdout':out.decode(errors='replace')[-16384:],
   'stderr':err.decode(errors='replace')[-16384:],'resolution':json.loads(report.read_text()) if report.is_file() else None}))
 finally: server.close();await server.wait_closed()
asyncio.run(main())'''


def repository_identity(url):
    from urllib.parse import urlsplit
    from package_materials import OFFICIAL_R_HOSTS

    parsed = urlsplit(url)
    channel = 'CRAN' if parsed.hostname in {'cloud.r-project.org', 'cran.r-project.org'} or (
        parsed.hostname == 'mirrors.tuna.tsinghua.edu.cn'
        and (parsed.path == '/CRAN' or parsed.path.startswith('/CRAN/'))) else 'Bioconductor'
    return channel, parsed.hostname in OFFICIAL_R_HOSTS


def repository_arguments(roots, *, prefer_suggestions):
    pins = {}
    for requirement in sorted(roots, key=lambda item: item.strength != 'hard'):
        if requirement.strength == 'hard' or prefer_suggestions:
            version = next((term.version for term in requirement.constraint.terms if term.op == '=='), None)
            if version is not None:
                pins.setdefault(requirement.name, version)
    return [name + ('@' + pins[name] if name in pins else '') for name in sorted({item.name for item in roots})]


def r_dependencies(row):
    import re
    from environment_contracts import PackageDependency
    result = []
    for field in ('r_dependency','imports','linking_to'):
        value = row.get(field) or ''
        for raw in value.split(','):
            if not raw.strip(): continue
            match = re.fullmatch(r'\s*([A-Za-z][A-Za-z0-9.]*)\s*(?:\(([^)]+)\))?\s*',raw)
            if not match:
                raise DependencyPreparationBlocked('Unparsed R dependency metadata: '+raw)
            if match[1] != 'R':
                result.append(PackageDependency(key='r:'+match[1],constraint=match[2] or ''))
    return tuple(result)


def r_constraints(spec,template):
    rows = [{'name':r.name,'terms':[t.model_dump(mode='json') for t in r.constraint.terms]}
        for r in spec.requirements if r.ecosystem=='r' and r.strength=='hard']
    rows += [{'name':p.name,'terms':[{'op':'==','version':p.version}]} for p in template.base_packages
             if p.ecosystem=='r' and p.key in fixed_package_keys(template)]
    return rows


async def repository_resolution(executor, materials, template, spec, policy, *, prefer_suggestions=True):
    """Resolve metadata only: no package installation and no host R execution."""
    version=next(r.version for r in template.runtimes if r.language=='r')
    policy=policy.model_copy(update={'required_r_version':version,'bioconductor_version':template.bioconductor})
    validate_runtime({'r':version},policy)
    roots=[r for r in spec.requirements if r.strength=='hard' or r.steps]
    if any(r.ecosystem!='r' for r in roots):
        raise DependencyPreparationBlocked('Native R management domain differs')
    if spec.bioconductor not in (None,template.bioconductor):
        raise DependencyPreparationBlocked('BIOAGENT_ERROR version_conflict Bioconductor template differs')
    # The operator's existing policy remains authoritative, additionally narrowed
    # by the approved EnvironmentSpec. No mirror allowlist expansion here.
    def approved(repositories):
        result = [url for url in repositories if spec.source_policy.permits(url, *repository_identity(url))]
        for url in result:
            materials.validate_url(url)
        return result

    cran = approved((policy.cran_repository, *policy.cran_fallback_repositories))
    bioconductor = approved(policy.bioconductor_mirrors)
    if not cran or not bioconductor:
        raise DependencyPreparationBlocked('No configured CRAN or Bioconductor repository is approved by the environment source policy')
    with TemporaryDirectory(prefix='native-r-metadata-',dir='/tmp') as temporary:
        root=Path(temporary);root.chmod(0o755)
        control=root/'control';control.mkdir(mode=0o755)
        source=control/'source';source.mkdir(mode=0o755)
        shutil.copyfile(Path(__file__).with_name('docker_dependency_worker.py'),source/'docker_dependency_worker.py')
        name='bioagent-r-resolve-'+uuid4().hex
        async with DownloadBroker(materials,unix_socket=root/'broker.sock') as broker:
            (control/'resolve.R').write_text(R_DOWNLOAD_BRIDGE.replace('__BROKER__',broker.base)+R_INSTALL)
            (control/'worker.py').write_text(WORKER)
            (control/'constraints.json').write_text(json.dumps(r_constraints(spec,template)))
            argv=['Rscript','--vanilla','/control/resolve.R','/build/r',
                  '|'.join(cran),
                  'unlimited','unlimited','1','|'.join(bioconductor),
                  '--preflight-only','--prefer-installed','--constraints=/control/constraints.json',
                  *(['--retain-installed'] if template.package_policy is not None else []),'--r-version='+version,
                  '--bioconductor='+template.bioconductor,'--sha-python=/usr/local/bin/python',
                  *repository_arguments(roots, prefer_suggestions=prefer_suggestions)]
            (control/'argv.json').write_text(json.dumps(argv))
            try:
                _,out,_=await executor._cli('run','--name',name,'--rm','--pull=never',
                    '--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges',
                    '--security-opt=seccomp=builtin','--user',executor.environments[executor.default_environment].user,
                    '--cpus=1','--memory=1073741824','--memory-swap=1073741824','--pids-limit=64',
                    '--tmpfs=/build:rw,nosuid,nodev,size=67108864,mode=1777',
                    '--tmpfs=/tmp:rw,nosuid,nodev,size=134217728,mode=1777',
                    '--mount',f'type=bind,source={root / "broker.sock"},target=/downloads.sock,readonly',
                    '--mount',f'type=bind,source={control},target=/control,readonly',
                    '--entrypoint=python',template.image.image_id,'-I','/control/worker.py',
                    timeout=min(180,policy.timeout_seconds))
            except (TimeoutError, OSError, AgentNotConfigured) as error:
                failure={'stage':'native-r-repository-resolution','type':type(error).__name__,
                         'reason':redact(str(error)),'downloads':broker.error_records}
                save_json(materials.root/'reports'/(digest(failure)+'.json'),failure)
                raise DependencyPreparationBlocked('Native R resolution unavailable: '+failure['reason']) from error
            finally:
                await executor._cli('rm','-f',name,check=False,timeout=20)
            evidence=json.loads(out)
            # Never persist the private broker credential in solver diagnostics.
            for key in ('stdout','stderr'): evidence[key]=evidence[key].replace(broker.base,'[private-download-broker]')
            evidence['downloads']=broker.error_records
    save_json(materials.root/'reports'/(digest(evidence)+'.json'),evidence)
    if evidence['exit_code']:
        raise DependencyPreparationBlocked(redact('R repository resolution failed: '+evidence['stderr'][-2500:]))
    return evidence['resolution']


def resolved_sources(report, template):
    base={p.name:p.version for p in template.base_packages}
    result=[]
    changed={row['name'] for row in report['packages'] if row['name'] in base and row['version']!=base[row['name']]}
    rebuild=set()
    while True:
        affected={row['name'] for row in report['packages'] if any(d.key[2:] in changed|rebuild
            for d in r_dependencies({'linking_to':row.get('linking_to')}))}
        more=affected-rebuild-changed
        if not more:break
        rebuild.update(more)
    for row in report['packages']:
        if base.get(row['name'])==row['version'] and row['name'] not in rebuild:continue
        source=row['source']
        if source=='installed-template':
            source='https://cloud.r-project.org/src/contrib/Archive/'+row['name']+'/'+row['name']+'_'+row['version']+'.tar.gz'
        url=source if source.endswith('.tar.gz') else (row.get('repository') or source+'/src/contrib').rstrip('/')+'/'+row['name']+'_'+row['version']+'.tar.gz'
        item={'ecosystem':'r','name':row['name'],'version':row['version'],'url':url,'md5':row.get('md5')}
        archived=report.get('archives') or {}
        if isinstance(archived,dict) and row['name'] in archived:item['sha256']=archived[row['name']]['sha256']
        result.append(item)
    return result


async def resolve_dynamic(executor, materials, template, spec, policy):
    roots = [requirement for requirement in spec.requirements if requirement.strength == 'hard' or requirement.steps]
    try:
        report = await repository_resolution(executor, materials, template, spec, policy)
    except DependencyPreparationBlocked as error:
        if ('version_conflict' not in str(error) or
                repository_arguments(roots, prefer_suggestions=True) == repository_arguments(roots, prefer_suggestions=False)):
            raise
        report = await repository_resolution(executor, materials, template, spec, policy, prefer_suggestions=False)
    sources=resolved_sources(report,template)
    # Only explicitly fixed core packages are immutable in a derived image.
    # Reject their replacement before fetching scientific package materials.
    base={p.name:p.version for p in template.base_packages}
    replacements=[p for p in sources if 'r:'+p['name'] in fixed_package_keys(template)]
    if replacements:
        raise DependencyPreparationBlocked('BIOAGENT_ERROR version_conflict trusted template pins '+
            ', '.join(p['name']+'='+base[p['name']]+'; selected candidate '+p['version'] for p in replacements))
    for source in sources:
        if not spec.source_policy.permits(source['url'], *repository_identity(source['url'])):
            raise DependencyPreparationBlocked('Resolved R material is outside approved source policy')
    records=(await materials.preflight(sources))['materials'] if sources else []
    records={p['name']:p for p in records}
    packages={p.name:p for p in template.base_packages}
    for row in report['packages']:
        dependencies=r_dependencies(row)
        if row['name'] not in records:
            original=packages.get(row['name'])
            if original is None or original.version != row['version']:
                raise DependencyPreparationBlocked('Resolved R package has neither installed provenance nor material')
            packages[row['name']]=original.model_copy(update={
                'dependencies':tuple(sorted({d.key for d in dependencies})),
                'dependency_constraints':dependencies})
            continue
        record=records[row['name']]
        channel, official = repository_identity(record['url'])
        packages[row['name']]=LockedPackage(ecosystem='r',name=row['name'],version=row['version'],manager='native-r',
            artifact=Artifact(filename=row['name']+'_'+row['version']+'.tar.gz',url=record['url'],sha256=record['sha256'],
                channel=channel,official=official,kind='r-source',metadata_sha256=digest(report)),
            dependencies=tuple(sorted({d.key for d in dependencies})),dependency_constraints=dependencies)
    lock=EnvironmentLockfile(template_digest=template.digest,source_policy_digest=spec.source_policy.digest,
        base=template.image,runtimes=template.runtimes,packages=tuple(packages[n] for n in sorted(packages)),
        native_solver_digest=digest({'R_INSTALL':R_INSTALL,'worker':WORKER,'report':report}),
        metadata_snapshot_digest=digest(report),expected_system_inventory_digest=template.system_inventory_digest,complete=True)
    verify_solution(spec,template,lock)
    return lock
