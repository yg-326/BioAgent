"""Agent boundary adapters; no second environment state or installation path."""
from __future__ import annotations

from capability_contracts import digest
from environment_contracts import (Bound, EnvironmentSpec, Origin, Requirement, RuntimeRequirement,
                                   VersionConstraint, package_key)
from environment_selection import attach_to_plan, import_selected_constraints
from resources import InvalidResource
from capability_types import DependencyPreparationBlocked
from agent_types import AgentState


class EnvironmentAgentState(AgentState, total=False):
    # A new-run routing marker, never environment requirements or authority.
    # Keep the platform AgentState bytes unchanged for pinned Conda templates.
    environment_protocol: str


def environment_repairable(error, spec, *, approved=False):
    """Only attributable unapproved proposal constraints can ask the Planner to change."""
    from environment_contracts import FailureKind
    failure = getattr(error, 'failure', None)
    if approved or spec is None or failure is None or failure.kind not in {FailureKind.UNSAT, FailureKind.UNSUPPORTED}:
        return False
    if failure.kind == FailureKind.UNSAT and not failure.sources:
        return False  # An unattributed solver failure is not proof the model may change a constraint.
    requirements = [*spec.requirements, *spec.runtimes]
    if failure.sources:
        requirements = [r for r in requirements if r.origin.reference in failure.sources]
        if not requirements:
            return False
    if any(r.strength == 'hard' and r.origin.kind in {'user','document'} for r in requirements):
        return False
    return any(r.origin.kind in {'model','resource'} for r in requirements)


def environment_issues(error, spec):
    """Reuse plan issues with exact constraint paths whenever the producer identified sources."""
    failure = error.failure
    issues = []
    if spec is not None:
        for field in ('requirements','runtimes'):
            for index, value in enumerate(getattr(spec, field)):
                if value.origin.reference in failure.sources:
                    issues.append(dict(code=failure.kind.value, field_path=['environment_spec',field,index,'constraint'],
                        actual=value.constraint.model_dump(mode='json'), allowed=[], reason=failure.message,
                        source=value.origin.model_dump(mode='json')))
    return issues or [dict(code=failure.kind.value, field_path=['environment_spec'],
        actual=failure.model_dump(mode='json'), allowed=[], reason=failure.message)]


def normalize_environment(draft, request, manager, executor, selection, records, *, previous=None, required=False):
    """Normalize a compiled proposal, then intersect trusted non-model constraints."""
    from agent_types import PlanDraft
    value=draft.model_dump(mode='json')
    ids={s.id for s in draft.steps}
    # A deleted step is not permission to erase its trusted runtime/package pin.
    def remap(spec):
        return spec.model_copy(update={'requirements':tuple(r.model_copy(update={'steps':tuple(s for s in r.steps if s in ids)})
                                                            for r in spec.requirements)})
    if request.environment_spec is not None:
        value=attach_to_plan(value,remap(request.environment_spec))
    if previous is not None and previous.environment_spec is not None:
        prior=previous.environment_spec
        trusted=prior.model_copy(update={'requirements':tuple(r for r in prior.requirements if r.origin.kind in {'user','document'}),
                                        'runtimes':tuple(r for r in prior.runtimes if r.origin.kind in {'user','document'})})
        if trusted.requirements or trusted.runtimes:
            value=attach_to_plan(value,remap(trusted))
    if not required and value.get('environment_spec') is None:
        return draft
    if not hasattr(manager,'templates') or not manager.templates or not manager.source_policies:
        raise DependencyPreparationBlocked('A formal environment requires trusted templates and source policies')
    declared={package_key(*v.split(':',1)) for s in draft.steps for v in s.dependency_ids
              if ':' in v and v.split(':',1)[0] in {'python','r','conda','cli'}}
    if value.get('environment_spec') is not None:
        spec=EnvironmentSpec.model_validate(value['environment_spec'])
    else:
        control=getattr(executor,'control',executor)
        preferred=next((t for t in manager.templates if t.id==control.default_environment),None)
        if preferred is None: raise DependencyPreparationBlocked('No verified operator default template')
        domains={v.split(':',1)[0] for v in declared}
        needed=({'r'} if 'r' in domains else set())|({'python'} if domains & {'python','conda','cli'} else set())
        eligible=[t for t in manager.templates if needed <= {r.language for r in t.runtimes}
                  and (not domains & {'conda','cli'} or t.family=='conda' or t.external_conda_recipe)]
        if needed:
            if preferred not in eligible: preferred=next(iter(eligible),None)
            if preferred is None:raise DependencyPreparationBlocked('No trusted template covers declared runtime domains')
        channels={'pypi'} if preferred.family=='python' else {'CRAN','Bioconductor'} if preferred.family=='native-bioc' else {'conda-forge','bioconda'}
        policies=[p for p in manager.source_policies if channels & set(p.allowed_channels)
                  and (not domains & {'conda','cli'} or 'conda-forge' in p.allowed_channels)]
        if len(policies)!=1:raise DependencyPreparationBlocked('Environment source policy is ambiguous; confirm a formal Spec')
        origin=Origin(kind='resource',reference='operator-template:'+preferred.id,source_digest=preferred.digest)
        runtimes=tuple(RuntimeRequirement(language=lang,origin=origin) for lang in sorted(needed or {preferred.runtimes[0].language}))
        spec=EnvironmentSpec(runtimes=runtimes,source_policy=policies[0],default_policy_digest=manager.selection_policy_digest)
    known={r.key for r in spec.requirements}
    suggestions=[]
    for key in sorted(declared-known):
        ecosystem,name=key.split(':',1)
        old=next((r for r in selection.get('requirements',()) if r['ecosystem']==ecosystem and r['name']==name),{})
        version=old.get('version')
        suggestions.append(Requirement(ecosystem=ecosystem,name=name,strength='soft',
            constraint=VersionConstraint(terms=(Bound(op='==',version=version),) if version is not None else ()),
            origin=Origin(kind='model',reference='compiled-step-dependency',source_digest=digest({'key':key,'steps':sorted(ids)}))))
    spec=spec.model_copy(update={'requirements':(*spec.requirements,*suggestions)})
    value['environment_spec']=spec.model_dump(mode='json')
    value=attach_to_plan(value,spec)
    value=import_selected_constraints(value,selection,records)
    value=attach_to_plan(value,EnvironmentSpec.model_validate(value['environment_spec']))
    return PlanDraft.model_validate(value)


def environment_summary(receipt, scope, spec):
    """Only current SQL-approved evidence; no image IDs, paths, or credentials."""
    from environment_contracts import EnvironmentBinding, EnvironmentLockfile, EnvironmentManifest
    from environment_builds import verify_manifest
    if scope.prepared is None or scope.prepared.environment_binding is None:
        raise InvalidResource('Environment facts require SQL preparation approval')
    if digest(receipt)!=scope.prepared.preparation_digest:
        raise InvalidResource('Environment facts differ from SQL receipt')
    env=receipt['environment'];binding=EnvironmentBinding.model_validate(env['binding'])
    lock=EnvironmentLockfile.model_validate(env['lock']);manifest=EnvironmentManifest.model_validate(env['manifest'])
    if binding!=scope.prepared.environment_binding or binding.manifest_digest!=manifest.digest or binding.lock_digest!=lock.digest:
        raise InvalidResource('Environment summary binding differs')
    verify_manifest(lock,None,manifest)
    requested={r.key for r in spec.requirements}
    packages={p.key:p.version for p in manifest.packages if p.key in requested}
    differences=[{'package':r.key,'suggested':r.constraint.render(),'actual':packages.get(r.key)} for r in spec.requirements
                 if r.strength=='soft' and (r.key not in packages or not r.constraint.matches(packages[r.key],r.ecosystem))]
    runtimes={r.language:r.version for r in manifest.runtimes}
    differences.extend({'runtime':r.language,'suggested':r.constraint.render(),'actual':runtimes.get(r.language)}
        for r in spec.runtimes if r.strength=='soft' and
        (r.language not in runtimes or not r.constraint.matches(runtimes[r.language],r.language)))
    languages=sorted({r.language for r in lock.runtimes})
    if scope.input_policy:languages=[v for v in languages if v in scope.input_policy.languages]
    return {'protocol':'approved-run-environment/v1','languages':languages,
        'runtimes':{r.language:r.version for r in manifest.runtimes},'family':env.get('family','python'),
        'packages':packages,'version_differences':differences,'source_policy':{'official_only':spec.source_policy.official_only,
            'channels':list(spec.source_policy.allowed_channels)},
        'restrictions':'Use only approved runtime languages and step dependencies. No installation, interpreter switching, or image selection.'}


def check_environment_language(receipt, language):
    from environment_contracts import EnvironmentLockfile
    lock=EnvironmentLockfile.model_validate(receipt['environment']['lock'])
    if language not in {r.language for r in lock.runtimes}:
        raise InvalidResource('Execution language is outside the current SQL-approved runtime set')


def reusable_preparation(state, spec):
    """Retain immutable preparation evidence, never the old revision's approval."""
    from environment_contracts import EnvironmentBinding, EnvironmentIntent
    if spec is None or state.get('environment_intent') is None or not state.get('dependency_receipt'):
        return {}
    receipt=state['dependency_receipt'];env=receipt.get('environment')
    if env is None:return {}
    intent=EnvironmentIntent.model_validate(state['environment_intent'])
    binding=EnvironmentBinding.model_validate(env['binding'])
    if (intent.spec_digest, binding.spec_digest, receipt.get('owner'))!=(spec.digest,spec.digest,state['owner_id']):
        return {}
    if (intent.template_digest,intent.lock_digest)!=(binding.template_digest,binding.lock_digest):
        return {}
    return {'environment_intent':state['environment_intent'],'environment_candidate':state.get('environment_candidate'),
            'dependency_receipt':receipt}
