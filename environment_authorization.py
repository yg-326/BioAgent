"""Environment checks at the original SQL/B2 boundary; never issues approval."""

from capability_contracts import digest
from environment_contracts import (
    EnvironmentError,
    EnvironmentAdmission,
    EnvironmentLockfile,
    EnvironmentManifest,
)
from resources import ConcurrentUpdate, InvalidResource


def validate_environment_scope(scope, snapshot, prior=None):
    intent = scope.environment_intent
    plan = (snapshot or {}).get("plan", {}).get("draft", {})
    spec = plan.get("environment_spec")
    if intent is None:
        if spec or (scope.prepared and scope.prepared.environment_binding):
            raise InvalidResource("Environment plan/preparation requires a SQL environment intent")
        return
    if not spec or digest(spec) != intent.spec_digest:
        raise InvalidResource("SQL environment intent differs from the compiled plan")
    if any(s.get("environment_ref") != "run" for s in plan.get("steps", ())):
        raise InvalidResource("Environment step binding is missing")
    if scope.prepared is None:
        return
    binding = scope.prepared.environment_binding
    if binding is None or (binding.spec_digest, binding.template_digest, binding.lock_digest) != (
        intent.spec_digest,
        intent.template_digest,
        intent.lock_digest,
    ):
        raise InvalidResource("Prepared environment does not materialize the approved intent")
    receipt = (snapshot or {}).get("dependency_receipt", {})
    if receipt.get("owner") != scope.owner_id:
        raise InvalidResource("Prepared environment receipt belongs to another owner")
    if (
        receipt.get("status") != "ready"
        or scope.prepared.backend != receipt.get("backend")
        or receipt.get("backend") != binding.recipe_digest
    ):
        raise InvalidResource("Prepared backend/status differs from canonical environment binding")
    if scope.prepared.preparation_digest != digest(receipt):
        raise InvalidResource("Environment receipt is not bound to SQL materialization")
    facts = receipt.get("environment", {})
    lock = EnvironmentLockfile.model_validate(facts.get("lock", {}))
    manifest = EnvironmentManifest.model_validate(facts.get("manifest", {}))
    from environment_builds import verify_manifest

    try:
        verify_manifest(lock, None, manifest)
    except EnvironmentError as error:
        raise InvalidResource("Environment manifest differs from the approved lock: " + str(error)) from error
    if (
        facts.get("binding") != binding.model_dump(mode="json")
        or lock.digest != binding.lock_digest
        or manifest.digest != binding.manifest_digest
        or manifest.lock_digest != lock.digest
        or lock.template_digest != binding.template_digest
        or manifest.template_digest != binding.template_digest
        or lock.runtimes != manifest.runtimes
        or lock.source_policy_digest != digest(spec["source_policy"])
        or lock.expected_system_inventory_digest != manifest.system_inventory_digest
    ):
        raise InvalidResource("Environment lock/manifest/binding differs from the receipt")
    if prior and prior.prepared and prior.prepared.environment_binding not in (None, binding):
        raise InvalidResource("Changing an approved environment requires a new run")


async def verify_environment_request(store, request, scope, *, metadata=None, container_info=None):
    if (scope.owner_id, scope.task_id, scope.run_id) != (request.owner_id, request.task_id, request.run_id):
        raise InvalidResource("Environment authority belongs to another user or run")
    intent = scope.environment_intent
    supplied = request.environment_binding_digest
    if intent is None:
        if supplied is not None or request.environment_admission is not None:
            raise InvalidResource("Legacy SQL scope cannot grant a new environment")
        return None
    if scope.prepared is None or scope.prepared.environment_binding is None:
        raise InvalidResource("Environment intent is not execution authorization")
    binding = scope.prepared.environment_binding
    if (scope.input_policy is not None and scope.input_policy.ruleset == 'docker-runtime/v3'
            and binding.runtime_contract != 'isolated-runtime/v3'):
        raise InvalidResource('Runtime-v3 authorization requires a new versioned environment Binding')
    if supplied != binding.digest:
        raise ConcurrentUpdate("Request environment differs from current SQL approval")
    from runtime_store import scope_key

    state = await store.load(scope_key(request.owner_id, request.task_id, request.run_id))
    return verify_environment_receipt(request, scope, state.get('dependency_receipt', {}),
        metadata=metadata, container_info=container_info)


def verify_environment_receipt(request, scope, receipt, *, metadata=None, container_info=None):
    """Verify the exact receipt from a protected approval or current SQL state."""
    binding = scope.prepared.environment_binding if scope.prepared else None
    if binding is None or request.environment_binding_digest != binding.digest:
        raise InvalidResource('Original environment binding is missing or changed')
    if receipt.get("owner") != request.owner_id:
        raise InvalidResource("Current environment receipt belongs to another owner")
    if (
        receipt.get("status") != "ready"
        or scope.prepared.backend != receipt.get("backend")
        or receipt.get("backend") != binding.recipe_digest
    ):
        raise InvalidResource("Current environment backend/status differs from SQL binding")
    if scope.prepared.preparation_digest != digest(receipt):
        raise InvalidResource("Current SQL environment receipt changed")
    facts = receipt.get("environment", {})
    if facts.get("binding") != binding.model_dump(mode="json"):
        raise InvalidResource("SQL environment binding projection changed")
    lock = EnvironmentLockfile.model_validate(facts.get("lock", {}))
    manifest = EnvironmentManifest.model_validate(facts.get("manifest", {}))
    from environment_builds import verify_manifest

    try:
        verify_manifest(lock, None, manifest)
    except EnvironmentError as error:
        raise InvalidResource("Environment manifest differs from the approved lock: " + str(error)) from error
    if lock.digest != binding.lock_digest or manifest.digest != binding.manifest_digest:
        raise InvalidResource("SQL environment evidence changed")
    if request.input_admission is not None:
        expected = EnvironmentAdmission(
            binding_digest=binding.digest,
            scope_digest=scope.digest,
            code_digest=digest(request.code),
            base_admission_digest=digest(request.input_admission),
        )
        if request.environment_admission != expected:
            raise InvalidResource("B2 environment admission is stale or missing")
    if metadata is not None:
        if metadata.get("environment_binding_digest") != binding.digest or metadata.get(
            "execution_image"
        ) != binding.image.model_dump(mode="json"):
            raise InvalidResource("Executor metadata differs from the SQL environment")
    if container_info is not None and container_info["Image"] != binding.image.image_id:
        raise InvalidResource("Actual container image differs from SQL environment")
    return binding


async def seal_environment_admission(executor, request, *, seal=False):
    """Keep original B2 code/rules/input verification, add its environment context."""
    from capability_authorization import approved_plan_view
    from execution import enforce_input_admission
    from runtime_store import scope_key

    if not seal:
        await enforce_input_admission(executor, request)
        view = await approved_plan_view(
            executor.store, scope_key(request.owner_id, request.task_id, request.run_id)
        )
        await verify_environment_request(executor.store, request, view.scope)
        return request
    # Do not reuse any prior code admission when producing a new seal.
    raw = request.model_copy(update={"input_admission": None, "environment_admission": None})
    raw = await enforce_input_admission(executor, raw, seal=True)
    view = await approved_plan_view(
        executor.store, scope_key(request.owner_id, request.task_id, request.run_id)
    )
    if view.scope.environment_intent is None:
        return raw
    binding = view.scope.prepared.environment_binding if view.scope.prepared else None
    if binding is None or raw.environment_binding_digest != binding.digest:
        raise InvalidResource("Cannot admit code without a SQL materialized environment")
    annex = EnvironmentAdmission(
        binding_digest=binding.digest,
        scope_digest=view.scope.digest,
        code_digest=digest(raw.code),
        base_admission_digest=digest(raw.input_admission),
    )
    return raw.model_copy(update={"environment_admission": annex})
