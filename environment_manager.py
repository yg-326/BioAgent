"""The sole authority for trusted execution environment selection and preparation."""

from __future__ import annotations

from capability_contracts import FinalCapabilityScope, digest
from capability_types import DependencyPreparationBlocked
from pathlib import Path
from package_installation import DependencyProgress
from capability_types import EnvironmentPolicy
from environment_contracts import (
    EnvironmentIntent,
    EnvironmentLockfile,
    EnvironmentSpec,
    SourcePolicy,
    Template,
)
from environment_resolution import PipResolver
from environment_selection import installed_solution, selection_policy_digest, template_candidates, verify_solution
from package_materials import PackageMaterials
from runtime_store import scope_key


class EnvironmentManager:
    def __init__(self, *, root, store, policy=None, templates=(), source_policies=(), retained_templates=()):
        self.root, self.store = Path(root).resolve(), store
        self.policy = policy or EnvironmentPolicy()
        self.material_roots = {}
        self.templates = tuple(
            Template.model_validate(t.model_dump() if isinstance(t, Template) else t) for t in templates
        )
        self.retained_templates = tuple(Template.model_validate(
            t.model_dump() if isinstance(t, Template) else t) for t in retained_templates)
        if len({t.digest for t in self.retained_templates}) != len(self.retained_templates):
            raise ValueError("Retained template records must have unique digests")
        self.source_policies = tuple(
            SourcePolicy.model_validate(p.model_dump() if isinstance(p, SourcePolicy) else p)
            for p in source_policies
        )
        if len({t.id for t in self.templates}) != len(self.templates) or len(
            {p.id for p in self.source_policies}
        ) != len(self.source_policies):
            raise ValueError("Trusted template/source-policy identities must be unique")
        self.selection_policy_digest = selection_policy_digest(self.templates, self.source_policies)

    def approved_template(self, candidate):
        lock = EnvironmentLockfile.model_validate(candidate["lock"])
        template = next((t for t in (*self.templates, *self.retained_templates)
                         if t.id == candidate["template_id"] and t.digest == lock.template_digest), None)
        if template is None:
            raise DependencyPreparationBlocked("Restore the exact SQL-approved template record")
        return template

    def executor_for(self, executor, template):
        from execution_backend import DockerExecutor

        control = getattr(executor, "control", executor)
        config = control.environments.get(template.id)
        if (
            config is None
            or control.image_identities.get(config.id, {}).get("image_id") != template.image.image_id
        ):
            raise DependencyPreparationBlocked("Trusted template differs from configured base image")
        child = DockerExecutor(
            store=control.store,
            storage=control.storage,
            root=control.root,
            environments=(config,),
            default_environment=config.id,
            docker_command=control.docker,
            host_root=control.host_root,
            dependency_preparation=control.dependency_preparation,
            environment_manager_options={},
        )
        child.image_identities = {config.id: dict(control.image_identities[config.id])}
        return child

    async def resolve_environment(self, agent, executor, spec):
        from environment_backend import DockerSolverPort

        spec = EnvironmentSpec.model_validate(
            spec.model_dump() if isinstance(spec, EnvironmentSpec) else spec
        )
        if spec.source_policy not in self.source_policies:
            raise DependencyPreparationBlocked("Environment source policy is not operator-approved")
        if spec.default_policy_digest != self.selection_policy_digest:
            raise DependencyPreparationBlocked("Environment default/template selection policy changed")
        templates = template_candidates(spec,tuple(t for t in self.templates if t.owner_id in (None,agent.context.user_id)))
        # Verified complete environments precede every incremental preparation.
        # These files contain facts only, never PreparedReceipt/SQL approval.
        for candidate in await self.compatible_preparations(executor,agent.context.user_id,spec,templates):
            template = next(t for t in templates if t.id==candidate['template_id'])
            lock = EnvironmentLockfile.model_validate(candidate['lock'])
            return self.resolved_candidate(spec,template,lock,candidate)
        for template in templates:
            lock = installed_solution(spec,template)
            if lock is not None:
                return self.resolved_candidate(spec,template,lock)
        failures = []
        failure_records = []
        causes = []
        for template in templates:
            selected = self.executor_for(executor, template)
            seed_candidate = None
            _, materials = self.material_context(selected, agent.context.user_id)
            materials.allowed_hosts = set(spec.source_policy.allowed_hosts)
            materials.allow_user_imports = ('user-upload' in spec.source_policy.allowed_channels
                                           and not spec.source_policy.official_only)
            from environment_contracts import EnvironmentError, FailureKind
            try:
                if template.family == "python":
                    lock = await PipResolver(DockerSolverPort(selected, materials, template, spec.source_policy)).resolve(spec, template)
                elif template.family == "conda":
                    from environment_conda import resolve_conda
                    lock = await resolve_conda(selected, materials, template, spec)
                elif template.family == "native-bioc":
                    from environment_native_r import resolve_native_r
                    external = tuple(r for r in spec.requirements
                                     if r.ecosystem in {"conda", "cli"} and (r.steps or r.strength == "hard"))
                    native_spec = spec.model_copy(update={"requirements": tuple(
                        r for r in spec.requirements if r.ecosystem in {"r", "python"})})
                    native_template = template.model_copy(update={"external_conda_recipe": None})
                    lock = await resolve_native_r(selected, native_template, native_spec, self.native_r_options(executor),
                                                  materials=materials, policy=self.policy)
                    lock = lock.model_copy(update={"template_digest": template.digest})
                    if external:
                        from environment_conda import resolve_external_conda
                        old = await self.compatible_preparations(
                            executor, agent.context.user_id, native_spec, (template,), external_seed=True)
                        requested = {r.name: r.key for r in external}
                        seed_candidate = next((c for c in old if c["lock"].get("external_commands")
                            and c["lock"]["external_commands"].items() <= requested.items()
                            and tuple(p for p in EnvironmentLockfile.model_validate(c["lock"]).packages
                                      if p.manager != "conda") == lock.packages), None)
                        seed = (await self.reuse_preparation(selected, agent.context.user_id, native_spec,
                                                             template, seed_candidate)) if seed_candidate else None
                        lock = await resolve_external_conda(selected, materials, template, spec, lock, external, seed)
                verify_solution(spec, template, lock)
            except EnvironmentError as error:
                if error.failure.kind not in {FailureKind.UNSAT, FailureKind.UNSUPPORTED, FailureKind.SOURCE, FailureKind.METADATA}:
                    raise
                failures.append(template.id + ': ' + error.failure.kind.value + ': ' + str(error))
                failure_records.append({'template_id':template.id, **error.failure.model_dump(mode='json')})
                causes.append(error)
                continue
            except DependencyPreparationBlocked as error:
                # Each candidate is independently operator-approved. Failed recipe,
                # availability or preparation evidence never authorizes a build;
                # another candidate must pass all the same checks itself.
                failures.append(template.id + ': ' + str(error))
                failure_records.append({'template_id':template.id, **self.failure_record(error)})
                causes.append(error)
                continue
            return self.resolved_candidate(spec, template, lock,
                {"external_seed": seed_candidate} if seed_candidate else None)
        from environment_contracts import EnvironmentError, FailureKind
        kinds = {f['kind'] for f in failure_records}
        kind = next(iter(kinds)) if len(kinds)==1 else FailureKind.METADATA
        blocked = EnvironmentError(kind, ('Trusted environment resolution incomplete: ' + '; '.join(failures))[:4000],
            sources=tuple(dict.fromkeys(source for f in failure_records for source in f.get('sources', ()))),
            retryable=any(f['retryable'] for f in failure_records))
        blocked.candidate_failures = tuple(failure_records)
        if causes:
            raise blocked from ExceptionGroup('Trusted environment candidate failures', causes)
        raise blocked

    @staticmethod
    def failure_record(error):
        from environment_contracts import Failure, FailureKind
        from dependency_diagnostics import classify_failure,redact
        if getattr(error,'failure',None) is not None:
            return error.failure.model_dump(mode='json')
        category = classify_failure(str(error))
        kind = {'source_unavailable':FailureKind.SOURCE,'timeout':FailureKind.SOURCE,
            'disk_full':FailureKind.CAPACITY,'oom':FailureKind.CAPACITY,
            'compilation_failed':FailureKind.BUILD,'installation_failed':FailureKind.BUILD,
            'version_conflict':FailureKind.UNSUPPORTED,'package_unavailable':FailureKind.UNSUPPORTED,
            'candidate_scope_incomplete':FailureKind.UNSUPPORTED}.get(category,FailureKind.METADATA)
        return Failure(kind=kind,message=redact(str(error))[:4000],retryable=kind==FailureKind.SOURCE).model_dump(mode='json')

    @staticmethod
    def resolved_candidate(spec,template,lock,candidate=None):
        intent = EnvironmentIntent(spec_digest=spec.digest,template_digest=template.digest,lock_digest=lock.digest)
        return {'environment_intent':intent.model_dump(mode='json'),'environment_candidate':{
            **(candidate or {}),'template_id':template.id,'lock':lock.model_dump(mode='json'),
            'unmet_soft_versions':list(verify_solution(spec,template,lock))}}

    def preparation_directory(self,owner):
        # A metadata index beside the existing prepared package directories;
        # no second package, image or build cache is introduced.
        return self.root / 'receipts' / digest({'owner':owner})

    async def publish_preparation(self,receipt):
        from package_materials import material_lease, save_json
        folder = self.preparation_directory(receipt['owner'])
        identifier = digest(receipt)
        async with material_lease(self.store,'environment-publication:'+str(folder)):
            path = folder / (identifier+'.json')
            if path.exists():
                import json
                if digest(json.loads(path.read_text())) != identifier:
                    raise DependencyPreparationBlocked('Published environment facts changed')
                return
            # Reuse the existing operator receipt budget. Files only reference
            # immutable images/materials and never authorize their execution.
            from docker_dependencies import DockerPreparationSettings
            maximum = getattr(self,'_receipt_limit',DockerPreparationSettings.model_fields['max_receipts'].default)
            if len(list(folder.glob('*.json'))) >= maximum:
                raise DependencyPreparationBlocked('Environment receipt capacity reached; existing facts are retained')
            save_json(path,receipt)

    async def compatible_preparations(self,executor,owner,spec,templates,*,external_seed=False):
        import json
        from environment_backend import verify_prepared_image
        from environment_contracts import EnvironmentBinding, EnvironmentError
        result = []
        for path in sorted(self.preparation_directory(owner).glob('*.json')):
            try:
                receipt = json.loads(path.read_text())
                if digest(receipt) != path.stem or receipt.get('owner') != owner: continue
                environment = receipt['environment']
                template = next((t for t in templates if t.id == environment['template_id']),None)
                if template is None: continue
                lock = EnvironmentLockfile.model_validate(environment['lock'])
                binding = EnvironmentBinding.model_validate(environment['binding'])
                if binding.template_digest != template.digest or binding.lock_digest != lock.digest: continue
                verify_solution(spec,template,lock)
                if not external_seed and lock.external_commands != {
                    r.name: r.key for r in spec.requirements
                    if template.external_conda_recipe and r.ecosystem in {"conda", "cli"}
                    and (r.steps or r.strength == "hard")
                }:
                    continue
                await verify_prepared_image(self.executor_for(executor,template),receipt)
                result.append({'template_id':template.id,'lock':lock.model_dump(mode='json'),
                    'prepared_receipt_digest':path.stem})
            except (OSError,ValueError,KeyError,TypeError,EnvironmentError,DependencyPreparationBlocked):
                # A stale candidate is not evidence that another compatible
                # template is unusable. Keep the immutable failed fact record.
                continue
        return sorted(result,key=lambda c:(len(c['lock']['packages']),c['template_id'],c['prepared_receipt_digest']))

    async def reuse_preparation(self,executor,owner,spec,template,candidate):
        import copy,json,re
        from environment_backend import verify_prepared_image
        from environment_contracts import EnvironmentBinding
        identifier = candidate['prepared_receipt_digest']
        if not re.fullmatch('[a-f0-9]{64}',identifier):
            raise DependencyPreparationBlocked('Invalid prepared environment reference')
        receipt = json.loads((self.preparation_directory(owner)/(identifier+'.json')).read_text())
        if receipt.get('owner') != owner or digest(receipt) != identifier:
            raise DependencyPreparationBlocked('Prepared owner or immutable facts changed')
        lock = EnvironmentLockfile.model_validate(receipt['environment']['lock'])
        if lock != EnvironmentLockfile.model_validate(candidate['lock']):
            raise DependencyPreparationBlocked('Compatible candidate changed after selection')
        verify_solution(spec,template,lock)
        binding = await verify_prepared_image(executor,receipt)
        if binding.template_digest != template.digest or binding.lock_digest != lock.digest:
            raise DependencyPreparationBlocked('Prepared binding belongs to another template or lock')
        receipt = copy.deepcopy(receipt)
        receipt['environment']['binding'] = EnvironmentBinding.model_validate({
            **binding.model_dump(mode='json'),'spec_digest':spec.digest}).model_dump(mode='json')
        return receipt

    async def prepare_environment(self, agent, executor, state, *, progress=None):
        plan = state["plan"]
        spec = EnvironmentSpec.model_validate(plan["draft"]["environment_spec"])
        candidate = state["environment_candidate"]
        template = self.approved_template(candidate)
        if template.owner_id not in (None,agent.context.user_id):
            raise DependencyPreparationBlocked('Trusted environment belongs to another owner')
        lock = EnvironmentLockfile.model_validate(candidate["lock"])
        verify_solution(spec, template, lock)
        if not self.policy.enforce_limits:
            raise DependencyPreparationBlocked("Environment preparation requires finite resource limits")
        if not candidate.get('prepared_receipt_digest') and any(not p.base for p in lock.packages) and not self.policy.allow_install:
            raise DependencyPreparationBlocked(
                "Environment installation is disabled by the existing dependency policy"
            )
        if (
            template.family == "conda"
            and not candidate.get("prepared_receipt_digest")
            and any(not p.base for p in lock.packages)
            and not self.policy.allow_unlisted_packages
        ):
            raise DependencyPreparationBlocked(
                "Conda preparation requires operator permission for channel packages"
            )
        key = scope_key(state["owner_id"], state["request"]["task_id"], state["request"]["run_id"])
        authority = await self.store.capability_authority(key)
        scope = FinalCapabilityScope.model_validate(authority["scope"]) if authority else None
        if (
            scope is None
            or scope.environment_intent
            != EnvironmentIntent(
                spec_digest=spec.digest, template_digest=template.digest, lock_digest=lock.digest
            )
            or not plan.get("approved")
        ):
            raise DependencyPreparationBlocked("Environment preparation requires current SQL intent")
        if state.get("dependency_receipt"):
            from environment_backend import verify_prepared_image

            prior = state["dependency_receipt"]
            binding = await verify_prepared_image(self.executor_for(executor, template), prior)
            if (prior.get("owner"), binding.spec_digest, binding.template_digest, binding.lock_digest) != (
                agent.context.user_id,
                spec.digest,
                template.digest,
                lock.digest,
            ):
                raise DependencyPreparationBlocked(
                    "Existing receipt belongs to another owner or environment intent"
                )
            return prior
        receipt = await self._prepare_candidate(agent, executor, spec, candidate, progress=progress,
                                                template=template)
        if (await self.store.capability_authority(key))["reference"] != authority["reference"]:
            raise DependencyPreparationBlocked("SQL preparation intent changed during build")
        return receipt

    async def _prepare_candidate(self, agent, executor, spec, candidate, *, progress=None, template=None):
        """Materialize a resolved environment; the caller owns its approval boundary."""
        template = template or self.approved_template(candidate)
        if template.digest != EnvironmentLockfile.model_validate(candidate['lock']).template_digest:
            raise DependencyPreparationBlocked("Preparation template differs from approved lock")
        if template.owner_id not in (None,agent.context.user_id):
            raise DependencyPreparationBlocked('Trusted environment belongs to another owner')
        lock = EnvironmentLockfile.model_validate(candidate['lock'])
        verify_solution(spec, template, lock)
        if not self.policy.enforce_limits:
            raise DependencyPreparationBlocked('Environment preparation requires finite resource limits')
        if not candidate.get('prepared_receipt_digest') and any(not p.base for p in lock.packages) and not self.policy.allow_install:
            raise DependencyPreparationBlocked('Controlled installation is disabled')
        if not candidate.get('prepared_receipt_digest') and not self.policy.allow_unlisted_packages:
            allowed = {'python': set(self.policy.allowed_python_packages),
                       'r': set(self.policy.allowed_r_packages)}
            from environment_contracts import package_key
            for package in lock.packages:
                if not package.base and package.key not in {
                    package_key(package.ecosystem, name)
                    for name in allowed.get(package.ecosystem, ())
                }:
                    raise DependencyPreparationBlocked('Installation is outside the operator package catalog: ' + package.key)
        selected = self.executor_for(executor, template)
        if candidate.get('prepared_receipt_digest'):
            receipt = await self.reuse_preparation(selected,agent.context.user_id,spec,template,candidate)
        elif template.family == "python":
            from environment_backend import prepare_python

            receipt = await prepare_python(self, agent, selected, spec, template, lock, progress=progress)
        elif template.family == "conda":
            from environment_conda import prepare_conda

            receipt = await prepare_conda(self, agent, selected, spec, template, lock, progress=progress)
        elif template.family == "native-bioc":
            from environment_native_r import prepare_native_r

            native_lock = lock
            native_spec = spec
            if lock.external_commands:
                native_lock = EnvironmentLockfile.model_validate({
                    **lock.model_dump(mode="json"),
                    "packages": tuple(p for p in lock.packages if p.manager != "conda"),
                    "external_commands": {}, "external_solver_digest": None,
                })
                native_spec = spec.model_copy(update={"requirements": tuple(
                    r for r in spec.requirements if r.ecosystem in {"r", "python"})})
                verify_solution(native_spec, template, native_lock)
            receipt = await prepare_native_r(self, agent, selected, native_spec, template, native_lock,
                                             self.native_r_options(executor), progress=progress)
            if lock.external_commands:
                from environment_conda import prepare_external_conda
                _, materials = self.material_context(selected, agent.context.user_id)
                materials.allowed_hosts = set(spec.source_policy.allowed_hosts)
                seed = (await self.reuse_preparation(selected, agent.context.user_id, native_spec,
                                                     template, candidate["external_seed"])
                        if candidate.get("external_seed") else None)
                receipt = await prepare_external_conda(selected, materials, template, spec, lock, receipt, seed)
        else:
            raise DependencyPreparationBlocked("Unsupported template family")
        receipt["environment"]["template_id"] = template.id
        from resources import SoftwareDefinition, ResourceNotFound
        requested = {r.key for r in spec.requirements if r.strength == 'hard' or r.steps}
        resources = []
        for package in lock.packages:
            if package.key not in requested or package.ecosystem not in {'python', 'r'}:
                continue
            definition = SoftwareDefinition(name=package.name, package_name=package.name,
                version=package.version, environment_id=package.ecosystem, source='managed-environment',
                description='Package identity verified by the environment Lock and Manifest')
            identifier = digest({'owner':agent.context.user_id,'image':receipt['environment']['binding']['image'],
                                 'manifest':receipt['environment']['binding']['manifest_digest'],
                                 'definition':definition.model_dump(mode='json')})
            from package_materials import material_lease
            async with material_lease(self.store, 'environment-resource:' + identifier):
                try:
                    record = await agent.repository.get(agent.context, identifier)
                    if not record.enabled or record.definition != definition:
                        raise DependencyPreparationBlocked('Prepared software resource changed or was disabled')
                except ResourceNotFound:
                    record = await agent.manage_resource('create', resource_id=identifier, definition=definition)
            resources.append({'id':record.id,'revision':record.revision})
        receipt['resources'] = resources
        from docker_dependencies import DockerPreparationSettings
        self._receipt_limit = DockerPreparationSettings.model_validate(selected.dependency_preparation).max_receipts
        if not candidate.get('prepared_receipt_digest'):
            await self.publish_preparation(receipt)
        return receipt

    def material_context(self, executor, owner):
        """Owner-scoped imports and automatic preparation share material storage."""
        from docker_dependencies import DockerPreparedPackageBackend
        control = getattr(executor, 'control', executor)
        backend = DockerPreparedPackageBackend(control)
        backend.configure_policy(self.policy)
        self.material_roots[backend.identity] = backend.build.root / 'materials'
        materials = self.materials(owner, backend.identity)
        materials.max_cache_bytes = backend.build.max_material_bytes
        materials.capacity_root = materials.root.parent
        return backend, materials

    async def prepare_import(self, agent, executor, requirements, *, progress=None):
        """Explicitly confirmed Software import; never grants permission to a Run."""
        from environment_contracts import Requirement, RuntimeRequirement, Origin, VersionConstraint, Bound
        requirements = tuple(requirements)
        languages = {r.ecosystem for r in requirements}
        if not languages or not languages <= {'python','r'}:
            raise DependencyPreparationBlocked('Software imports require Python or R package metadata')
        origin = Origin(kind='user', reference='confirmed-software-import',
                        source_digest=digest([r.model_dump(mode='json') for r in requirements]))
        channels = ({'pypi'} if 'python' in languages else set()) | ({'CRAN','Bioconductor'} if 'r' in languages else set())
        control = getattr(executor, 'control', executor)
        preferred = next(t for t in self.templates if t.id == control.default_environment)
        if preferred.family == 'native-bioc':
            channels |= {'CRAN','Bioconductor'}
        sources = [p for p in self.source_policies if channels <= set(p.allowed_channels)]
        if len(sources) != 1:
            raise DependencyPreparationBlocked('Select one unambiguous approved import source policy')
        spec = EnvironmentSpec(runtimes=tuple(RuntimeRequirement(language=l,origin=origin) for l in sorted(languages)),
            requirements=tuple(Requirement(ecosystem=r.ecosystem,name=r.name,origin=origin,
                constraint=VersionConstraint(terms=(Bound(op='==',version=r.version),))) for r in requirements),
            source_policy=sources[0],default_policy_digest=self.selection_policy_digest)
        resolved = await self.resolve_environment(agent,executor,spec)
        return await self._prepare_candidate(agent,executor,spec,resolved['environment_candidate'],progress=progress)

    def native_r_options(self, executor):
        control = getattr(executor, 'control', executor)
        return (control.environment_manager_options or {}).get('native_r', {})

    async def activate(self, executor, receipt, **identity):
        if "environment" not in receipt:
            raise DependencyPreparationBlocked("Historical package receipts cannot authorize a new environment execution")
        from environment_backend import verify_prepared_image

        if receipt.get("owner") != identity["owner_id"]:
            raise DependencyPreparationBlocked("Prepared environment belongs to another owner")
        await verify_prepared_image(getattr(executor, "control", executor), receipt)

    def describe(self, requirements):
        return {"requirements": requirements, "installation_enabled": self.policy.allow_install,
                "installation_scope": "approved_plan" if self.policy.allow_unlisted_packages else "catalog",
                "timeout_seconds": self.policy.timeout_seconds if self.policy.enforce_limits else None,
                "max_environment_bytes": self.policy.max_environment_bytes if self.policy.enforce_limits else None,
                "execution": "Only after plan approval; verified libraries are reused; generated analysis cannot install packages"}


    def materials(self, owner, backend, progress=None):
        from planning import fingerprint
        import json
        namespace = fingerprint({"owner": owner})
        docker_root = self.material_roots.get(backend)
        materials = PackageMaterials((docker_root or self.root / "_materials") / namespace,
                                     self.store, self.policy, progress or DependencyProgress())
        if docker_root is not None:
            previous_roots = set()
            for folder, pattern in (('failures', '*.json'), ('receipts', '*')):
                for path in (docker_root.parent / folder).glob(pattern):
                    try:
                        record = json.loads(path.read_text(encoding='utf-8'))
                        if folder == 'receipts':
                            record = record['binding']
                        previous_backend = record.get('backend')
                        if record.get('owner') == owner and isinstance(previous_backend, str) and previous_backend != backend:
                            previous_roots.add(docker_root / fingerprint({'owner': owner, 'backend': previous_backend}))
                    except (OSError, ValueError, KeyError, AttributeError, TypeError):
                        continue
            materials.previous_roots = tuple(sorted(previous_roots))
        return materials

