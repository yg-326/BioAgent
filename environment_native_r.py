"""Native R glue: reusable frozen materials plus the original official resolver."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from capability_contracts import digest
from capability_types import DependencyPreparationBlocked
from package_installation import DependencyProgress
from docker_dependencies import DockerPreparedPackageBackend, prepare_locked_packages
from environment_builds import material_evidence_digest, verify_manifest
from environment_contracts import (Artifact, EnvironmentBinding, EnvironmentLockfile, EnvironmentManifest,
                                  ImageIdentity, LockedPackage, ObservedPackage, Runtime, Template)
from environment_selection import verify_solution


R_FACTS = r'''ip<-installed.packages();ip<-ip[!duplicated(ip[,'Package']),,drop=FALSE]
rows<-lapply(seq_len(nrow(ip)),function(i) {
 d<-read.dcf(file.path(ip[i,'LibPath'],ip[i,'Package'],'DESCRIPTION'))[1,]
 list(name=ip[i,'Package'],version=ip[i,'Version'],library=ip[i,'LibPath'],
  metadata=as.list(d[intersect(names(d),c('Depends','Imports','LinkingTo','Priority'))]))})
cat(jsonlite::toJSON(list(version=as.character(getRversion()),platform=R.version$platform,
 libraries=.libPaths(),packages=rows,IRkernel=as.character(packageVersion('IRkernel'))),auto_unbox=TRUE))'''
FACTS = r'''import hashlib,json,subprocess,shutil,os
from pathlib import Path
from jupyter_client.kernelspec import KernelSpecManager
k=KernelSpecManager().get_kernel_spec('ir');argv=list(k.argv)
argv[0]=os.path.realpath(shutil.which(argv[0]) or argv[0])
r=json.loads(subprocess.check_output(['Rscript','--vanilla','-e',R_FACTS],text=True))
r.update(executable=argv[0],executable_sha256=hashlib.sha256(Path(argv[0]).read_bytes()).hexdigest(),
 kernel_argv=argv,kernel_spec_sha256=hashlib.sha256(json.dumps(k.to_dict(),sort_keys=True).encode()).hexdigest(),
 engine_sha256=hashlib.sha256(Path('/usr/lib/R/bin/exec/R').read_bytes()).hexdigest())
r['system_inventory_sha256']=hashlib.sha256(subprocess.check_output(['dpkg-query','-W','-f=${Package}\t${Version}\t${Architecture}\n'])).hexdigest()
print(json.dumps(r))'''


def affected_r_packages(lock):
    affected = {p.key for p in lock.packages if p.ecosystem=='r' and not p.base}
    while True:
        more = {p.key for p in lock.packages if p.ecosystem=='r' and set(p.dependencies)&affected}-affected
        if not more: break
        affected.update(more)
    return tuple(sorted(k[2:] for k in affected))


async def r_facts(executor, image, *, include_metadata=False, validate_packages=()):
    from uuid import uuid4
    from agent_types import AgentNotConfigured
    config = executor.environments[executor.default_environment]
    name = 'bioagent-r-facts-'+uuid4().hex
    validation = ('for(n in c('+','.join(json.dumps(n) for n in validate_packages)+'))loadNamespace(n)\n'
                  if validate_packages else '')
    try:
        _, out, _ = await executor._cli('run','--name',name,'--rm','--pull=never','--network=none','--read-only',
            '--cap-drop=ALL','--security-opt=no-new-privileges','--security-opt=seccomp=builtin',
            '--user',config.user,'--cpus=1',
            '--memory='+str(1073741824 if validate_packages else 536870912),
            '--memory-swap='+str(1073741824 if validate_packages else 536870912),'--pids-limit=64',
            '--tmpfs=/tmp:rw,nosuid,nodev,size=67108864','--env=HOME=/tmp','--entrypoint=python',image,
            '-I','-c','R_FACTS='+repr(validation+R_FACTS)+'\n'+FACTS, timeout=120 if validate_packages else 60)
    except AgentNotConfigured as error:
        if validate_packages:
            raise DependencyPreparationBlocked('R retained/reverse-dependency namespace verification failed: '+str(error)) from error
        raise
    finally:
        await executor._cli('rm','-f',name,check=False,timeout=20)
    facts = json.loads(out)
    if not include_metadata:
        for row in facts['packages']: row.pop('metadata',None)
    if validate_packages:
        facts['validated_packages'] = list(validate_packages)
    return facts


def runtime(facts):
    return Runtime(language='r',version=facts['version'],executable=facts['executable'],
        executable_sha256=facts['executable_sha256'],abi=facts['platform']+':'+facts['engine_sha256'],
        kernel_argv=tuple(facts['kernel_argv']),kernel_spec_sha256=facts['kernel_spec_sha256'])


def recipe():
    return digest({name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                   for name in ('environment_native_r.py','environment_native_r_dynamic.py','r_dependency_support.py')})


def r_inventory(facts):
    from environment_contracts import PackagePolicy
    from environment_native_r_dynamic import r_dependencies
    packages = []
    fixed = set()
    for row in sorted(facts['packages'],key=lambda p:p['name']):
        metadata = row.get('metadata',{})
        deps = r_dependencies({'r_dependency':metadata.get('Depends',''),
            'imports':metadata.get('Imports',''),'linking_to':metadata.get('LinkingTo','')})
        p = LockedPackage(ecosystem='r',name=row['name'],version=row['version'],manager='native-r',base=True,
            dependencies=tuple(sorted({d.key for d in deps})),dependency_constraints=tuple(deps))
        packages.append(p)
        if metadata.get('Priority') == 'base' or row['name'] in {'IRkernel','jsonlite','pbdZMQ'}: fixed.add(p.key)
    # Kernel dependencies remain governed by their real DESCRIPTION ranges.
    # Freezing their entire transitive closure would freeze ordinary scientific
    # packages again (for example rlang/vctrs) and defeat legal derivation.
    return tuple(packages),PackagePolicy(fixed_packages=tuple(sorted(fixed)))


async def native_template(executor, template_id='native-r', *, include_python=True, external_conda=False):
    image = executor.image_identities[executor.default_environment]
    facts = await r_facts(executor, image['image_id'],include_metadata=True)
    if facts['version'] != '4.2.2':
        raise DependencyPreparationBlocked('Native template requires actual R 4.2.2')
    runtimes = (runtime(facts),)
    packages,package_policy = r_inventory(facts)
    tags = ()
    if include_python:
        from environment_backend import python_template, shell_runtime
        python = await python_template(executor, template_id=template_id)
        runtimes += python.runtimes + (await shell_runtime(executor, image['image_id']),)
        packages += python.base_packages
        package_policy = package_policy.model_copy(update={'fixed_packages':tuple(sorted(
            (*package_policy.fixed_packages,*python.package_policy.fixed_packages)))})
        tags = python.wheel_tags
    from environment_conda import external_conda_recipe_digest
    return Template(runtime_contract='isolated-runtime/v3',id=template_id,family='native-bioc',
        external_conda_recipe=external_conda_recipe_digest() if external_conda else None,
        image=ImageIdentity(image_id=image['image_id'],architecture=image['architecture']),
        runtimes=runtimes,base_packages=packages,package_policy=package_policy,
        system_inventory_digest=facts['system_inventory_sha256'],bioconductor='3.16',
        recipe_sha256=recipe(),
        solver_executable='/usr/bin/Rscript',solver_version='R-tools-4.2.2',solver_sha256=facts['engine_sha256'],wheel_tags=tags)


def inputs(options):
    result={}
    for key in ('source_plan','resolution','approval'):
        item=options[key]; path=Path(item['path'])
        if not path.is_absolute(): raise DependencyPreparationBlocked('Operator native input must be absolute')
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=item['sha256']:
            raise DependencyPreparationBlocked('Operator native '+key+' changed')
        result[key]=json.loads(raw)
        result[key+'_bytes']=raw
    return result


# R itself owns graph expansion and version ordering. Only the supplied frozen
# catalog is considered; no repository refresh or bespoke historical solver.
RESOLVE = r'''p<-jsonlite::fromJSON('/control/request.json',simplifyVector=FALSE)
rows<-p$catalog;keys<-vapply(rows,`[[`,character(1),'name')
db<-matrix('',length(rows),5,dimnames=list(keys,c('Package','Version','Depends','Imports','LinkingTo')))
for(i in seq_along(rows)) for(k in colnames(db)) {
 v<-if(k=='Package')rows[[i]]$name else if(k=='Version') rows[[i]]$version else rows[[i]][[k]]
 if(!is.null(v))db[i,k]<-v
}
closure<-if(length(p$roots))unique(c(unlist(p$roots),unlist(tools::package_dependencies(unlist(p$roots),db,
 which=c('Depends','Imports','LinkingTo'),recursive=TRUE)))) else character()
closure<-setdiff(closure,'R')
known<-c(rownames(db),names(p$base))
if(length(setdiff(closure,known)))stop(paste('Frozen dependency absent',paste(setdiff(closure,known),collapse=',')))
edges<-list()
for(n in intersect(closure,rownames(db))) {
 direct<-unique(unlist(tools::package_dependencies(n,db,which=c('Depends','Imports','LinkingTo'),recursive=FALSE)))
 edges[[n]]<-as.list(setdiff(direct,'R'))
 for(k in c('Depends','Imports','LinkingTo')) for(x in strsplit(db[n,k],',',fixed=TRUE)[[1]]) {
  x<-trimws(x);if(!nzchar(x))next
  m<-regmatches(x,regexec('^([[:alnum:].]+)[[:space:]]*(?:\\(([><=]+)[[:space:]]*([^)]*)\\))?$',x,perl=TRUE))[[1]]
  if(!length(m))stop('Unparsed frozen dependency')
  v<-if(m[2]=='R')as.character(getRversion()) else if(m[2] %in% names(p$base))p$base[[m[2]]] else db[m[2],'Version']
  if(length(m)>=4 && nzchar(m[3])) {cmp<-compareVersion(v,trimws(m[4]));if(!switch(m[3],'>='=cmp>=0,'>'=cmp>0,'<='=cmp<=0,'<'=cmp<0,'=='=cmp==0,'='=cmp==0,FALSE))stop(paste('Frozen version conflict',n,x,v))}
 }
}
cat(jsonlite::toJSON(list(closure=as.list(closure),edges=edges),auto_unbox=TRUE))'''


async def resolve_native_r(executor, template, spec, options, *, materials=None, policy=None):
    """Resolve the native environment's R and Python domains with their existing solvers.

    Both domains share one base, system inventory, immutable image and final
    Lock. No second environment is activated or granted to the run.
    """
    if {r.language for r in template.runtimes} == {'r'}:
        return await _resolve_r(executor, template, spec, options, materials=materials, policy=policy)
    from environment_resolution import PipResolver
    from environment_backend import DockerSolverPort, PROBE
    from planning import fingerprint
    from environment_contracts import EnvironmentError, FailureKind
    if any(r.ecosystem not in {'python','r'} for r in spec.requirements):
        raise EnvironmentError(FailureKind.UNSUPPORTED, 'Native environments manage Python and R packages only')
    def domain(language, family):
        runtimes=tuple(r for r in template.runtimes if r.language==language)
        packages=tuple(p for p in template.base_packages if p.ecosystem==language)
        updates={'runtimes':runtimes,'base_packages':packages,'family':family}
        if template.package_policy is not None:
            updates['package_policy']=template.package_policy.model_copy(update={'fixed_packages':tuple(
                k for k in template.package_policy.fixed_packages if k.startswith(language+':'))})
        if language=='python':
            updates.update(bioconductor=None,parser_sha256=None,recipe_sha256=fingerprint(PROBE),
                solver_executable=runtimes[0].executable,solver_sha256=runtimes[0].executable_sha256,
                solver_version=next(p.version for p in packages if p.name.lower()=='pip'))
        return template.model_copy(update=updates),spec.model_copy(update={
            'runtimes':tuple(r for r in spec.runtimes if r.language==language),
            'requirements':tuple(r for r in spec.requirements if r.ecosystem==language),
            **({'bioconductor':None} if language=='python' else {})})
    rt,rs=domain('r','native-bioc');pt,ps=domain('python','python')
    rlock=await _resolve_r(executor,rt,rs,options,materials=materials,policy=policy)
    plock=await PipResolver(DockerSolverPort(executor,materials,pt,spec.source_policy)).resolve(ps,pt)
    lock=EnvironmentLockfile(template_digest=template.digest,source_policy_digest=spec.source_policy.digest,
        base=template.image,runtimes=template.runtimes,packages=rlock.packages+plock.packages,
        build_requirements=rlock.build_requirements+plock.build_requirements,system_packages=rlock.system_packages,
        native_solver_digest=digest({'r':rlock.native_solver_digest,'python':plock.native_solver_digest}),
        metadata_snapshot_digest=digest({'r':rlock.metadata_snapshot_digest,'python':plock.metadata_snapshot_digest}),
        expected_system_inventory_digest=template.system_inventory_digest,complete=True)
    verify_solution(spec,template,lock)
    return lock


async def resolve_catalog(executor, template, catalog, roots, base):
    with TemporaryDirectory(prefix='native-r-resolve-',dir='/tmp') as temporary:
        root=Path(temporary);root.chmod(0o755)
        (root/'request.json').write_text(json.dumps({'catalog':list(catalog.values()),'roots':roots,
                                                    'base':{n:p.version for n,p in base.items()}}))
        _,out,_=await executor._cli('run','--rm','--pull=never','--network=none','--read-only',
            '--cap-drop=ALL','--security-opt=no-new-privileges','--security-opt=seccomp=builtin',
            '--user',executor.environments[executor.default_environment].user,'--cpus=1',
            '--memory=536870912','--memory-swap=536870912','--pids-limit=64',
            '--tmpfs=/tmp:rw,nosuid,nodev,size=67108864','--mount',f'type=bind,source={root},target=/control,readonly',
            '--entrypoint=Rscript',template.image.image_id,'--vanilla','-e',RESOLVE,timeout=60)
    return json.loads(out)


async def resolve_imported_r(executor, materials, template, spec):
    from package_materials import inspect_package
    base = {p.name:p for p in template.base_packages}
    catalog = {p.name:{'name':p.name,'version':p.version} for p in template.base_packages}
    imported = {}
    for record in sorted((materials.root/'imports').glob('*.json')):
        info = json.loads(record.read_text())
        if info['ecosystem'] != 'r' or info['name'] in base or not info['filename'].endswith('.tar.gz'):
            continue
        origin = materials.root/'origins'/(info['sha256']+'.json')
        if origin.exists() and 'manual' not in json.loads(origin.read_text()).get('sources',[]):
            continue
        path = await materials.imported(info['filename'],info['sha256'])
        if path is None:
            continue
        info = inspect_package(path,info['filename'],'r')
        import tarfile
        from email.parser import Parser
        with tarfile.open(path) as archive:
            description = Parser().parsestr(archive.extractfile(info['name'] + '/DESCRIPTION').read().decode('utf-8'))
        info['metadata'] = {k: description.get(k, '') for k in ('Depends', 'Imports', 'LinkingTo')}
        constraints = [r.constraint for r in spec.requirements if r.name == info['name'] and r.strength == 'hard']
        if any(not c.matches(info['version'],'r') for c in constraints):
            continue
        if info['name'] in imported and imported[info['name']]['sha256'] != info['sha256']:
            raise DependencyPreparationBlocked('Ambiguous uploaded R package versions; select exact constraints')
        imported[info['name']] = info
        catalog[info['name']] = {'name':info['name'],'version':info['version'],**info['metadata']}
    roots = sorted({r.name for r in spec.requirements if r.strength == 'hard' or r.steps})
    if not set(roots) <= set(catalog):
        return None
    report = await resolve_catalog(executor,template,catalog,roots,base)
    packages = list(template.base_packages)
    for name in report['closure']:
        if name in base:
            continue
        info = imported[name]
        packages.append(LockedPackage(ecosystem='r',name=name,version=info['version'],manager='native-r',
            dependencies=tuple('r:'+n for n in report['edges'].get(name,[])),
            artifact=Artifact(filename=info['filename'],url='material:sha256:'+info['sha256']+'/'+info['filename'],
                sha256=info['sha256'],channel='user-upload',official=False,kind='r-source',metadata_sha256=digest(info))))
    lock = EnvironmentLockfile(template_digest=template.digest,source_policy_digest=spec.source_policy.digest,
        base=template.image,runtimes=template.runtimes,packages=tuple(packages),
        native_solver_digest=digest({'resolver':RESOLVE,'report':report}),metadata_snapshot_digest=digest(catalog),
        expected_system_inventory_digest=template.system_inventory_digest,complete=True)
    verify_solution(spec,template,lock)
    return lock


async def _resolve_r(executor, template, spec, options, *, materials=None, policy=None):
    if template.recipe_sha256!=recipe() or any(r.ecosystem!='r' for r in spec.requirements):
        raise DependencyPreparationBlocked('Native R recipe/management domain differs')
    if spec.bioconductor not in (None,template.bioconductor):
        raise DependencyPreparationBlocked('Frozen native R/Bioconductor version conflict')
    roots=sorted({r.name for r in spec.requirements if r.strength=='hard' or r.steps})
    base={p.name:p for p in template.base_packages}
    from environment_selection import installed_solution
    existing = installed_solution(spec,template)
    if existing is not None:
        return existing
    if materials is not None and materials.allow_user_imports:
        local = await resolve_imported_r(executor,materials,template,spec)
        if local is not None:
            return local
    data=None
    if all(key in options for key in ('source_plan','resolution','approval')):
        try:
            data=inputs(options)
        except (DependencyPreparationBlocked,OSError,ValueError) as error:
            # Reject this optional frozen-cache proof. Independent official
            # resolution does not depend on a historical G04 directory.
            if materials is not None:
                from package_materials import save_json,redact
                rejected={'stage':'frozen-cache-rejected','reason':redact(str(error))}
                save_json(materials.root/'reports'/(digest(rejected)+'.json'),rejected)
    if data and data['source_plan'].get('r')!=template.runtimes[0].version:
        data=None
    catalog={p['name']:p for p in data['resolution']['packages']} if data else {}
    # This frozen-material optimization retains the installed versions. A
    # required version change uses the native repository path below.
    for name,p in base.items():catalog[name]={'name':name,'version':p.version}
    approved={r['official_artifact']['name']:r for r in data['approval']['materials']} if data else {}
    # Frozen imports are a finite material optimization, not a global whitelist.
    # Otherwise the original official R preflight supplies a fresh exact lock.
    if (not data or set(roots)-set(catalog)
            or any(n not in base and n not in approved for n in roots)
            or any(r.name in catalog and not r.constraint.matches(catalog[r.name]['version'],'r')
                   for r in spec.requirements if r.strength=='hard' or r.steps)):
        if materials is None or policy is None:
            raise DependencyPreparationBlocked('Configure the existing official R materials/resolver port')
        from environment_native_r_dynamic import resolve_dynamic
        return await resolve_dynamic(executor,materials,template,spec,policy)
    report=await resolve_catalog(executor,template,catalog,roots,base)
    packages=list(template.base_packages)
    for name in report['closure']:
        if name in base:continue
        row=approved.get(name)
        if not row:
            if materials is None or policy is None:
                raise DependencyPreparationBlocked('Configure the existing official R materials/resolver port')
            from environment_native_r_dynamic import resolve_dynamic
            return await resolve_dynamic(executor,materials,template,spec,policy)
        source=row['official_artifact']
        if source['version']!=catalog[name]['version']:raise DependencyPreparationBlocked('Frozen version differs')
        packages.append(LockedPackage(ecosystem='r',name=name,version=source['version'],manager='native-r',
            artifact=Artifact(filename=row['filename'],url=source['url'],sha256=row['sha256'],channel='CRAN' if 'cloud.r-project.org' in source['url'] else 'Bioconductor',
                official=True,kind='r-source',metadata_sha256=options['source_plan']['sha256']),
            dependencies=tuple('r:'+n for n in report['edges'].get(name,[]))))
    lock=EnvironmentLockfile(template_digest=template.digest,source_policy_digest=spec.source_policy.digest,
        base=template.image,runtimes=template.runtimes,packages=tuple(packages),
        native_solver_digest=digest({'report':report,'resolver':RESOLVE,'inputs':options}),
        metadata_snapshot_digest=options['resolution']['sha256'],expected_system_inventory_digest=template.system_inventory_digest,complete=True)
    verify_solution(spec,template,lock)
    return lock


async def prepare_native_r(manager,agent,executor,spec,template,lock,options,*,progress=None):
    frozen_digest=options.get('source_plan',{}).get('sha256')
    uses_frozen=any(p.artifact and p.artifact.metadata_sha256==frozen_digest for p in lock.packages)
    data=inputs(options) if uses_frozen and all(key in options for key in ('source_plan','resolution','approval')) else None
    owner=agent.context.user_id
    policy=manager.policy.model_copy(update={'required_r_version':lock.runtimes[0].version,'bioconductor_version':template.bioconductor})
    backend=DockerPreparedPackageBackend(executor,progress=DependencyProgress(progress));backend.configure_policy(policy)
    backend.identity=digest({'native_recipe':recipe(),'legacy_recipe':backend.identity,'template':template.digest,
                             'lock':lock.digest,'operator_inputs':options})
    manager.material_roots[backend.identity]=backend.build.root/'materials'
    materials=manager.materials(owner,backend.identity);materials.max_cache_bytes=backend.build.max_material_bytes
    materials.allow_user_imports = 'user-upload' in spec.source_policy.allowed_channels and not spec.source_policy.official_only
    backend.allow_user_imports = materials.allow_user_imports
    for p in lock.packages:
        if p.base:continue
        if not spec.source_policy.permits(p.artifact.url,p.artifact.channel,p.artifact.official):raise DependencyPreparationBlocked('Native source policy differs')
        approved=next((r for r in data['approval']['materials'] if r['filename']==p.artifact.filename
                       and r['sha256']==p.artifact.sha256),None) if data else None
        if approved and data['approval']['owner']==owner:
            source_path=Path(options['download_directory'])/p.artifact.filename
            await materials.register_equivalent(source_path,owner=owner,approval=data['approval'],
                source_plan=data['source_plan_bytes'],filename=p.artifact.filename)
    selected=[p for p in lock.packages if not p.base]
    if selected:
        # Downloads remain in PackageMaterials; exact lock SHA256 and archive
        # identity must verify before the original offline builder is invoked.
        for p in selected:
            if p.artifact.channel == 'user-upload':
                await materials.fetch(p.artifact.url)
        r_sources=[{'ecosystem':'r','name':p.name,'version':p.version,
                    'url':p.artifact.url,'sha256':p.artifact.sha256} for p in selected if p.ecosystem=='r' and p.artifact.channel != 'user-upload']
        if r_sources:
            await materials.preflight(r_sources)
        for p in selected:
            if p.ecosystem=='python':
                path=await materials.fetch(p.artifact.url+'#sha256='+p.artifact.sha256)
                await materials.register(path,p.artifact.filename,'python',source=p.artifact.url)
        receipt=await prepare_locked_packages(manager,agent,backend,[{'ecosystem':p.ecosystem,'name':p.name,'version':p.version} for p in selected],policy=policy,artifacts=[p.artifact for p in selected],progress=progress,
            force_reinstall=tuple(p.key for p in selected if any(b.key==p.key and b.version==p.version for b in template.base_packages)))
    else:
        receipt={'status':'ready','owner':owner,'key':backend.identity,'backend':backend.identity,'resources':[],
                 'libraries':{},'requirements':[],'versions':{},'image_binding':{'image':backend.base}}
    facts=await r_facts(executor,receipt['image_binding']['image']['image_id'],validate_packages=affected_r_packages(lock))
    check_facts(facts,lock)
    if any(r.language=='python' for r in lock.runtimes):
        facts['python'] = await python_lock_facts(executor,receipt['image_binding']['image']['image_id'],lock)
    if any(r.language=='bash' for r in lock.runtimes):
        from environment_backend import shell_runtime
        shell = await shell_runtime(executor,receipt['image_binding']['image']['image_id'])
        if shell not in lock.runtimes:
            raise DependencyPreparationBlocked('Actual Bash identity differs from the lock')
        facts['bash'] = shell.model_dump(mode='json')
    manifest=EnvironmentManifest(lock_digest=lock.digest,template_digest=template.digest,runtimes=lock.runtimes,
        packages=tuple(ObservedPackage(ecosystem=p.ecosystem,name=p.name,version=p.version,manager=p.manager,
            artifact_sha256=p.artifact.sha256 if p.artifact else None) for p in lock.packages),
        system_inventory_digest=facts['system_inventory_sha256'],source_evidence_digest=material_evidence_digest(lock),
        validation_evidence_digest=digest(facts),build_output_digests=(digest(receipt['image_binding']),) if selected else (),
        abi_verified=True,kernels_verified=True,build_stopped=True,isolation_verified=True)
    verify_manifest(lock,template,manifest)
    binding=EnvironmentBinding(spec_digest=spec.digest,lock_digest=lock.digest,manifest_digest=manifest.digest,
        template_digest=template.digest,image=ImageIdentity(image_id=receipt['image_binding']['image']['image_id'],architecture='amd64'),
        recipe_digest=backend.identity,runtime_contract=template.runtime_contract)
    return {**receipt,'environment':{'family':'native-bioc','lock':lock.model_dump(mode='json'),
        'manifest':manifest.model_dump(mode='json'),'binding':binding.model_dump(mode='json'),'r_facts':facts}}


def check_facts(facts,lock):
    if runtime(facts) not in lock.runtimes or {p['name']:p['version'] for p in facts['packages']}!={p.name:p.version for p in lock.packages if p.ecosystem=='r'}:
        raise DependencyPreparationBlocked('Actual R runtime/kernel/package inventory differs from lock')
    if facts['system_inventory_sha256']!=lock.expected_system_inventory_digest:
        raise DependencyPreparationBlocked('Actual native system inventory differs')


async def verify_native_r(executor,receipt):
    lock=EnvironmentLockfile.model_validate(receipt['environment']['lock'])
    binding=EnvironmentBinding.model_validate(receipt['environment']['binding'])
    manifest=EnvironmentManifest.model_validate(receipt['environment']['manifest'])
    if binding.runtime_contract != 'isolated-runtime/v3':
        raise DependencyPreparationBlocked('Historical parser-bound environment requires a new runtime-v3 Binding')
    expected_checks = receipt['environment'].get('r_facts',{}).get('validated_packages')
    required_checks = affected_r_packages(lock) if expected_checks is not None else ()
    if expected_checks is not None and list(required_checks) != expected_checks:
        raise DependencyPreparationBlocked('R compatibility validation coverage changed')
    facts=await r_facts(executor,binding.image.image_id,validate_packages=required_checks)
    check_facts(facts,lock);verify_manifest(lock,None,manifest)
    if any(r.language=='python' for r in lock.runtimes):
        facts['python'] = await python_lock_facts(executor,binding.image.image_id,lock)
    if any(r.language=='bash' for r in lock.runtimes):
        from environment_backend import shell_runtime
        shell=await shell_runtime(executor,binding.image.image_id)
        if shell not in lock.runtimes:
            raise DependencyPreparationBlocked('Actual Bash identity differs from the lock')
        facts['bash']=shell.model_dump(mode='json')
    if digest(facts)!=manifest.validation_evidence_digest:
        raise DependencyPreparationBlocked('Native R library paths or verification evidence changed')


async def python_lock_facts(executor,image,lock):
    from environment_backend import python_facts,runtime_from_facts
    from packaging.utils import canonicalize_name
    expected=next(r for r in lock.runtimes if r.language=='python')
    facts=await python_facts(executor,image,expected.executable)
    if runtime_from_facts(facts)!=expected or {
        canonicalize_name(n):v for n,v in facts['packages'].items()
    } != {canonicalize_name(p.name):p.version for p in lock.packages if p.ecosystem=='python'}:
        raise DependencyPreparationBlocked('Actual Python runtime/kernel/package inventory differs from the joint lock')
    return facts
