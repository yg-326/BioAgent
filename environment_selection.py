"""Pure plan codecs, constraint merging and template selection. No SAT solver."""

from __future__ import annotations

from environment_contracts import (
    EnvironmentError,
    EnvironmentLockfile,
    EnvironmentSpec,
    FailureKind,
    Requirement,
    Template,
    checked,
)


def selection_policy_digest(templates, source_policies):
    from environment_contracts import SourcePolicy, digest

    return digest(
        {
            "protocol": "environment-selection/v1",
            "templates": [checked(Template, t).digest for t in templates],
            "sources": [checked(SourcePolicy, p).digest for p in source_policies],
        }
    )


def check_exact_conflicts(spec: EnvironmentSpec) -> None:
    """Detect provably conflicting hard pins; general satisfiability belongs to solvers."""
    groups = {}
    for item in spec.requirements:
        if item.strength == "hard":
            groups.setdefault(item.key, []).append(item)
    for runtime in spec.runtimes:
        if runtime.strength == "hard":
            groups.setdefault("runtime:" + runtime.language, []).append(runtime)
    for key, items in groups.items():
        exacts = [t.version for item in items for t in item.constraint.terms if t.op == "=="]
        ecosystem = key.split(":", 1)[0]
        if ecosystem == "runtime":
            ecosystem = key.split(":", 1)[1]
        for exact in exacts:
            if not all(item.constraint.matches(exact, ecosystem) for item in items):
                raise EnvironmentError(
                    FailureKind.UNSAT,
                    "Conflicting hard constraints for " + key,
                    sources=[item.origin.reference for item in items],
                )


def merge_requirements(
    spec: EnvironmentSpec, *, user=(), documents=(), suggestions=(), resources=()
) -> EnvironmentSpec:
    spec = checked(EnvironmentSpec, spec)
    combined = list(spec.requirements)
    for expected, items in (
        ("user", user),
        ("document", documents),
        ("model", suggestions),
        ("resource", resources),
    ):
        for value in items:
            item = checked(Requirement, value)
            if item.origin.kind != expected:
                raise EnvironmentError(FailureKind.POLICY, "Constraint provenance does not match input lane")
            combined.append(item)
    # Preserve all sources and intersect them. No last-write-wins dictionary.
    combined = sorted({item.digest: item for item in combined}.values(), key=lambda r: (r.key, r.digest))
    result = checked(EnvironmentSpec, {**spec.model_dump(mode="json"), "requirements": combined})
    check_exact_conflicts(result)
    return result


def attach_to_plan(plan: dict, spec: EnvironmentSpec) -> dict:
    """Non-mutating future compiler adapter; preserves unrelated and legacy fields."""
    import copy

    result = copy.deepcopy(plan)
    spec = checked(EnvironmentSpec, spec)
    ids = {step["id"] for step in result.get("steps", ())}
    unknown = {step for r in spec.requirements for step in r.steps} - ids
    if unknown:
        raise EnvironmentError(FailureKind.METADATA, "Requirement references unknown plan steps")
    existing = result.get("environment_spec")
    if existing is not None and checked(EnvironmentSpec, existing) != spec:
        previous = checked(EnvironmentSpec, existing)
        if (previous.os, previous.architecture, previous.group) != (spec.os, spec.architecture, spec.group):
            raise EnvironmentError(FailureKind.BINDING, "Plan and user environment platforms differ")
        # The request owns policy/default selection; model/document suggestions
        # retain provenance and intersect constraints instead of replacing pins.
        spec = checked(
            EnvironmentSpec,
            {
                **spec.model_dump(mode="json"),
                "requirements": sorted(
                    {r.digest: r for r in (*previous.requirements, *spec.requirements)}.values(),
                    key=lambda r: r.digest,
                ),
                "runtimes": sorted(
                    {r.digest: r for r in (*previous.runtimes, *spec.runtimes)}.values(),
                    key=lambda r: r.digest,
                ),
            },
        )
        check_exact_conflicts(spec)
    from environment_contracts import package_key

    normalized = []
    for requirement in spec.requirements:
        steps = set(requirement.steps)
        for step in result.get("steps", ()):
            declared = set()
            for value in step.get("dependency_ids", ()):
                ecosystem, separator, name = value.partition(":")
                declared.add(package_key(ecosystem, name) if separator else value)
            if requirement.key in declared:
                steps.add(step["id"])
        normalized.append(requirement.model_copy(update={"steps": tuple(sorted(steps))}))
    spec = checked(EnvironmentSpec, {**spec.model_dump(mode="json"), "requirements": normalized})
    result["environment_spec"] = spec.model_dump(mode="json")
    if {step for r in spec.requirements for step in r.steps} - ids:
        raise EnvironmentError(FailureKind.METADATA, "Requirement references unknown plan steps")
    for step in result.get("steps", ()):
        if step.get("environment_ref") not in (None, "run"):
            raise EnvironmentError(FailureKind.UNSUPPORTED, "Only one environment group is supported")
        step["environment_ref"] = "run"
        applicable = {r.key for r in spec.requirements if step["id"] in r.steps}
        if applicable:
            step["dependency_ids"] = sorted(set(step.get("dependency_ids", ())) | applicable)
    return result


def import_selected_constraints(plan, selection, records):
    """One-way normalization of existing provenance into the compiled Spec.

    Legacy selection remains an audit/resource selection record, never another
    solver input once a formal EnvironmentSpec exists.
    """
    import copy

    from capability_contracts import RequirementSource, ResourceRef
    from environment_contracts import Bound, Origin, VersionConstraint

    if not plan.get("environment_spec"):
        return plan
    result = copy.deepcopy(plan)
    spec = checked(EnvironmentSpec, plan["environment_spec"])
    documents = []
    user = []
    resources = []
    declared = {identifier for step in plan["steps"] for identifier in step.get("dependency_ids", ())}
    used = {identifier for step in plan["steps"] for identifier in step.get("resource_ids", ())}
    for value in selection.get("document_requirements", ()):
        source = RequirementSource.model_validate(value)
        if source.source_kind != "document_requirement":
            raise EnvironmentError(FailureKind.POLICY, "Invalid document constraint provenance")
        if source.ecosystem not in {"python", "r"}:
            continue
        if source.ecosystem + ":" + source.name not in declared and not any(
            r.id in used and getattr(r.definition, "package_name", None) == source.name for r in records
        ):
            continue
        documents.append(
            Requirement(
                ecosystem=source.ecosystem,
                name=source.name,
                constraint=VersionConstraint(
                    terms=(Bound(op="==", version=source.version),) if source.version else ()
                ),
                origin=Origin(
                    kind="document",
                    reference=source.source_id + "@" + str(source.source_revision),
                    source_digest=source.digest,
                ),
            )
        )
    by_id = {r.id: r for r in records}
    pinned = {value["id"] for value in selection.get("user_pins", ())}
    confirmed = set(selection.get('confirmed_choices', {}).values())
    for identifier in sorted(confirmed - pinned):
        record = by_id.get(identifier)
        if record is None:
            raise EnvironmentError(FailureKind.BINDING, 'Confirmed resource choice is outside the planning snapshot')
        if record.kind.value != 'software' or not record.definition.package_name:
            continue
        language = 'r' if record.definition.environment_id in {'r','local-r','seurat-pilot'} else 'python'
        key = language + ':' + record.definition.package_name
        if identifier not in used and key not in declared:
            continue
        ref = ResourceRef.from_record(record)
        resources.append(Requirement(ecosystem=language, name=record.definition.package_name,
            constraint=VersionConstraint(terms=(Bound(op='==',version=ref.version),) if ref.version else ()),
            origin=Origin(kind='resource',reference='plan-choice:'+ref.id+'@'+str(ref.revision),source_digest=ref.digest),
            steps=tuple(s['id'] for s in plan['steps'] if identifier in s.get('resource_ids', ()) or key in s.get('dependency_ids', ()))))
    for identifier in sorted(used - pinned - confirmed):
        record = by_id.get(identifier)
        if record is None or record.kind.value != "software" or not record.definition.package_name:
            continue
        ref = ResourceRef.from_record(record)
        language = "r" if record.definition.environment_id in {"r", "local-r", "seurat-pilot"} else "python"
        resources.append(
            Requirement(
                ecosystem=language,
                name=record.definition.package_name,
                constraint=VersionConstraint(
                    terms=(Bound(op="==", version=ref.version),) if ref.version else ()
                ),
                origin=Origin(
                    kind="resource", reference=ref.id + "@" + str(ref.revision), source_digest=ref.digest
                ),
                steps=tuple(s["id"] for s in plan["steps"] if identifier in s.get("resource_ids", ())),
            )
        )
    for value in selection.get("user_pins", ()):
        ref = ResourceRef.model_validate(value)
        record = by_id.get(ref.id)
        if record is None or ResourceRef.from_record(record) != ref:
            raise EnvironmentError(FailureKind.BINDING, "Selected user software revision changed")
        name = getattr(record.definition, "package_name", None)
        if record.kind.value != "software" or not name:
            continue
        language = "r" if record.definition.environment_id in {"r", "local-r", "seurat-pilot"} else "python"
        if record.id not in used and language + ":" + name not in declared:
            continue
        user.append(
            Requirement(
                ecosystem=language,
                name=name,
                constraint=VersionConstraint(
                    terms=(Bound(op="==", version=ref.version),) if ref.version else ()
                ),
                origin=Origin(
                    kind="user", reference=ref.id + "@" + str(ref.revision), source_digest=ref.digest
                ),
            )
        )
    result["environment_spec"] = merge_requirements(
        spec, user=user, documents=documents, resources=resources
    ).model_dump(mode="json")
    return result


def validate_plan_environment(
    plan: dict, *, approved_spec_digest: str | None = None
) -> EnvironmentSpec | None:
    value = plan.get("environment_spec")
    if value is None:
        if approved_spec_digest or any(s.get("environment_ref") for s in plan.get("steps", ())):
            raise EnvironmentError(FailureKind.BINDING, "Environment contract was stripped")
        return None  # A legacy plan remains byte-for-byte legacy.
    spec = checked(EnvironmentSpec, value)
    if any(s.get("environment_ref") != "run" for s in plan.get("steps", ())):
        raise EnvironmentError(FailureKind.BINDING, "Step environment reference was lost")
    if approved_spec_digest and spec.digest != approved_spec_digest:
        raise EnvironmentError(FailureKind.BINDING, "Plan environment differs from SQL intent")
    check_exact_conflicts(spec)
    return spec


def environment_revision_changed(old_plan: dict, new_plan: dict) -> bool:
    old, new = validate_plan_environment(old_plan), validate_plan_environment(new_plan)
    return (old.digest if old else None) != (new.digest if new else None)


def logical_package_name(template: Template, manager_name: str) -> tuple[str, str]:
    alias = next((a for a in template.aliases if a.manager_name == manager_name), None)
    return (alias.ecosystem, alias.name) if alias else ("conda", manager_name)


def manager_package_name(template: Template, requirement: Requirement) -> str:
    if requirement.ecosystem == "conda":
        return requirement.name
    alias = next(
        (a for a in template.aliases if (a.ecosystem, a.name) == (requirement.ecosystem, requirement.name)),
        None,
    )
    if alias is None:
        raise EnvironmentError(
            FailureKind.UNSUPPORTED, "No verified Conda package mapping: " + requirement.key
        )
    return alias.manager_name


def template_candidates(spec: EnvironmentSpec, catalog: tuple[Template, ...]) -> tuple[Template, ...]:
    spec = checked(EnvironmentSpec, spec)
    check_exact_conflicts(spec)
    eligible = []
    active = [r for r in spec.requirements if r.strength == "hard" or r.steps]
    for raw in catalog:
        template = checked(Template, raw)
        if (template.image.os, template.image.architecture) != (spec.os, spec.architecture):
            continue
        # Template content ownership and approved channels must agree before a
        # resolver is selected. A Conda template is not a fallback for a pip Spec.
        channels = {"python": {"pypi"}, "conda": {"conda-forge"},
                    "native-bioc": {"CRAN", "Bioconductor"}}[template.family]
        if not channels.intersection(spec.source_policy.allowed_channels):
            continue
        runtimes = {r.language: r for r in template.runtimes}
        if any(
            r.language not in runtimes
            or (r.strength == "hard" and not r.constraint.matches(runtimes[r.language].version, r.language))
            for r in spec.runtimes
        ):
            continue
        if spec.bioconductor and template.bioconductor != spec.bioconductor:
            continue
        if any(r.ecosystem == "r" for r in active) and "r" not in runtimes:
            continue
        if any(r.ecosystem == "python" for r in active) and "python" not in runtimes:
            continue
        external = [r for r in active if r.ecosystem in {"conda", "cli"}]
        if external and template.family != "conda":
            if template.external_conda_recipe is None or "conda-forge" not in spec.source_policy.allowed_channels:
                continue
            if any(r.ecosystem == "cli" and not any(
                a.ecosystem == "cli" and a.name == r.name for a in template.aliases
            ) for r in external):
                continue
        if template.family == "python" and any(r.ecosystem == "r" for r in active):
            continue
        soft_score = sum(
            r.constraint.matches(runtimes[r.language].version, r.language)
            for r in spec.runtimes
            if r.strength == "soft" and r.language in runtimes
        )
        inventory = {p.key:p for p in template.base_packages}
        adjustments = sum(r.key not in inventory or (r.strength == 'hard' and
            not r.constraint.matches(inventory[r.key].version,r.ecosystem)) for r in active)
        eligible.append((adjustments, -soft_score, template.default_rank, template.id, template))
    if not eligible:
        raise EnvironmentError(
            FailureKind.UNSUPPORTED, "No trusted template satisfies runtime/platform constraints"
        )
    return tuple(row[4] for row in sorted(eligible, key=lambda row: row[:4]))


def dependency_matches(dependency, version):
    if dependency.key.startswith('python:'):
        from packaging.specifiers import SpecifierSet
        return SpecifierSet(dependency.constraint).contains(version,prereleases=True)
    from environment_contracts import Bound, VersionConstraint
    import re
    terms = []
    for raw in dependency.constraint.split(','):
        if not raw.strip(): continue
        match = re.fullmatch(r'\s*(>=|<=|==|!=|>|<|=)\s*([0-9][0-9.-]*)\s*',raw)
        if not match:
            raise EnvironmentError(FailureKind.UNSUPPORTED,'Unsupported dependency constraint: '+raw)
        terms.append(Bound(op='==' if match[1]=='=' else match[1],version=match[2]))
    return VersionConstraint(terms=tuple(terms)).matches(version,dependency.key.split(':')[0])


def fixed_package_keys(template: Template) -> frozenset[str]:
    """Legacy templates remain frozen; explicit policy separates core from inventory."""
    return frozenset(template.package_policy.fixed_packages if template.package_policy is not None
                     else (p.key for p in template.base_packages))


def installed_solution(spec: EnvironmentSpec, template: Template):
    """Candidate matching only; preparation must still probe the immutable image."""
    packages = {p.key: p for p in template.base_packages}
    if any(r.key not in packages or (r.strength == "hard" and
            not r.constraint.matches(packages[r.key].version, r.ecosystem))
           for r in spec.requirements if r.strength == "hard" or r.steps):
        return None
    from environment_contracts import digest
    lock = EnvironmentLockfile(template_digest=template.digest, source_policy_digest=spec.source_policy.digest,
        base=template.image, runtimes=template.runtimes, packages=template.base_packages,
        native_solver_digest=digest({'verified_base':template.digest}),
        metadata_snapshot_digest=digest({'base_inventory':[p.model_dump(mode='json') for p in template.base_packages]}),
        expected_system_inventory_digest=template.system_inventory_digest, complete=True)
    try:
        verify_solution(spec,template,lock)
    except EnvironmentError as error:
        if error.failure.kind == FailureKind.UNSAT:
            return None  # The retained inventory needs a legitimate incremental solve.
        raise
    return lock


def verify_solution(spec: EnvironmentSpec, template: Template, lock: EnvironmentLockfile) -> tuple[str, ...]:
    spec, template, lock = (
        checked(EnvironmentSpec, spec),
        checked(Template, template),
        checked(EnvironmentLockfile, lock),
    )
    if template not in template_candidates(spec, (template,)):
        raise EnvironmentError(FailureKind.UNSUPPORTED, "Template is not eligible")
    if (
        lock.template_digest != template.digest
        or lock.base != template.image
        or lock.source_policy_digest != spec.source_policy.digest
        or lock.runtimes != template.runtimes
    ):
        raise EnvironmentError(FailureKind.BINDING, "Solver changed template/runtime/source policy")
    packages = {p.key: p for p in lock.packages}
    fixed = fixed_package_keys(template)
    for base in template.base_packages:
        actual = packages.get(base.key)
        if actual is None:
            raise EnvironmentError(FailureKind.POLICY, "Solver removed installed inventory: " + base.key)
        same = (actual.version, actual.build, actual.manager) == (base.version, base.build, base.manager)
        if base.key in fixed and (not same or not actual.base):
            raise EnvironmentError(FailureKind.POLICY, "Solver replaced a fixed core/base package: " + base.key)
        if actual.base and not same:
            raise EnvironmentError(FailureKind.BINDING, "Changed inventory requires locked material: " + base.key)
    for package in lock.packages:
        if package.base and package.key not in {p.key for p in template.base_packages}:
            raise EnvironmentError(FailureKind.BINDING, "Unverified package claims base provenance: " + package.key)
        for dependency in package.dependency_constraints:
            actual = packages.get(dependency.key)
            if actual is None or not dependency_matches(dependency, actual.version):
                raise EnvironmentError(FailureKind.UNSAT, "Dependency constraint violated: " + package.key
                    + " requires " + dependency.key + dependency.constraint)
    missing_soft = []
    for requirement in spec.requirements:
        actual = packages.get(requirement.key)
        if actual is None and requirement.steps:
            raise EnvironmentError(
                FailureKind.UNSAT,
                "Required step package is absent: " + requirement.key,
                sources=(requirement.origin.reference,),
            )
        accepted = bool(actual and requirement.constraint.matches(actual.version, requirement.ecosystem))
        if actual and requirement.channels:
            accepted = accepted and bool(actual.artifact and actual.artifact.channel in requirement.channels)
        if not accepted:
            if requirement.strength == "hard" or (template.external_conda_recipe
                    and requirement.steps and requirement.ecosystem in {"conda", "cli"}):
                raise EnvironmentError(
                    FailureKind.UNSAT,
                    "Solution violates hard requirement " + requirement.key,
                    sources=(requirement.origin.reference,),
                )
            missing_soft.append(requirement.key)
    all_packages = (*lock.packages, *lock.build_requirements)
    allowed = {"conda", "debian"} if template.family == "conda" else {"pip", "native-r", "debian"}
    if template.external_conda_recipe:
        allowed.add("conda")
    elif lock.external_commands:
        raise EnvironmentError(FailureKind.POLICY, "External command prefix is not approved")
    for requirement in spec.requirements:
        if (template.external_conda_recipe and requirement.ecosystem in {"cli", "conda"}
                and (requirement.steps or requirement.strength == "hard")
                and lock.external_commands.get(requirement.name) != requirement.key):
            raise EnvironmentError(FailureKind.BINDING, "Requested external command is missing: " + requirement.key)
    for package in all_packages:
        if package.manager not in allowed:
            raise EnvironmentError(FailureKind.POLICY, "Package-manager ownership overlap")
        if package.artifact:
            artifact = package.artifact
            if not spec.source_policy.permits(artifact.url, artifact.channel, artifact.official):
                raise EnvironmentError(FailureKind.POLICY, "Artifact source is outside policy")
            if artifact.kind.endswith("source") and not spec.source_policy.allow_source:
                raise EnvironmentError(FailureKind.POLICY, "Source building is not authorized by policy")
    for package in lock.system_packages:
        artifact = package.artifact
        if not spec.source_policy.permits(artifact.url, artifact.channel, artifact.official):
            raise EnvironmentError(FailureKind.POLICY, "System material source is outside policy")
    return tuple(missing_soft)
