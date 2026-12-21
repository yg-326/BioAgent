"""Small shared error/repair contracts. Schemas remain owned by their existing definitions."""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import threading
from contextvars import ContextVar
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import ConfigDict, Field
from pydantic_core import PydanticSerializationError, to_jsonable_python

from resources import InvalidResource, StrictModel

NO_RESULT = object()
OUTPUT_CONTRACT_PROTOCOL = "tool-output/v1"


class ContractIssue(StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    stage: str = "tool.output"
    component: str = "PythonToolRuntime"
    step_id: str | None = None
    field_path: tuple[str | int, ...] = ("result",)
    error_code: str
    expected: dict[str, Any] = Field(default_factory=dict)
    actual_type: str
    operation_state: Literal["not_started", "started", "returned_invalid", "returned_valid"] = "returned_invalid"
    side_effects_possible: bool = True
    retryable: bool = False


class ContractViolation(InvalidResource):
    """Private raw_value is never included in the message or public error envelope."""
    def __init__(self, issues, *, raw_value=NO_RESULT):
        self.issues = tuple(issues)
        self.raw_value = raw_value
        self.call_context = {}
        super().__init__(json.dumps({"code": "parameter_contract_violation", "issues": [
            issue.model_dump(mode="json") for issue in self.issues]}, ensure_ascii=False))


class ToolRepairPlan(StrictModel):
    action: Literal["continue_from_result", "reexecute", "request_input", "unrepairable"]
    diagnosis: str = Field(min_length=1, max_length=4000)
    evidence_gaps: tuple[str, ...] = ()
    code: str = Field(default="", max_length=100000)
    language: Literal["python", "r", "bash"] = "python"


class ToolReplayPolicy(StrictModel):
    """Operator configuration only; an uploaded Tool cannot declare itself safe."""
    tool_id: str
    revision: int = Field(ge=1)
    binding_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    mode: Literal["pure", "read_only"]


def contract_call_unresolved(call):
    """Known business errors are not output Schema violations or pending calls."""
    return call['state'] not in {'returned_valid', 'repaired', 'returned_error'}


def check_tool_continuation(calls, tool, records, policies):
    """Reuse operator replay safety, independently of response certainty and call grants."""
    if any(contract_call_unresolved(call) for call in calls):
        raise InvalidResource('Unresolved Tool outcome or output contract; reconcile before further calls')
    failed = [call for call in calls if call['state'] == 'returned_error']
    if not failed:
        return
    safe = {(policy.tool_id, policy.revision, policy.binding_hash)
            for item in policies for policy in [ToolReplayPolicy.model_validate(item)]}
    def identity(record):
        return record.id, record.revision, digest(record.definition.binding.model_dump(mode='json'))
    # A new read-only call cannot duplicate a failed write. New writes after a
    # potentially partial write still use the existing Recovery/authorization path.
    if identity(tool) in safe:
        return
    by_id = {record.id: record for record in records}
    if any((call['tool_id'], call['tool_revision'], call.get('tool_code_hash',
            identity(by_id[call['tool_id']])[2] if call['tool_id'] in by_id else None)) not in safe
           for call in failed):
        raise InvalidResource('MCP business failure does not authorize another potentially effectful call; use existing Recovery')


def single_tool_program(code, name, input_hash):
    """Conservative proof for a single literal Tool call, never arbitrary Python safety."""
    try:
        tree = ast.parse(code)
        if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.Expr, ast.Assign)):
            return False
        node = tree.body[0]
        if isinstance(node, ast.Assign) and any(not isinstance(target, ast.Name) for target in node.targets):
            return False
        call = node.value
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != name or call.args:
            return False
        if any(keyword.arg is None for keyword in call.keywords):
            return False
        arguments = {keyword.arg: ast.literal_eval(keyword.value) for keyword in call.keywords}
        return digest(arguments) == input_hash
    except (ValueError, TypeError, SyntaxError, RecursionError):
        return False


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def argument_identity(arguments, call_id):
    """Audit serialization only: never replace the actual arguments passed to a Tool."""
    try:
        value = to_jsonable_python(arguments, serialize_unknown=False)
        return {"input_hash": digest(value), "input_identity_kind": "json"}
    except (PydanticSerializationError, ValueError, TypeError, RecursionError):
        # A DataFrame/custom Python input is not silently coerced or rejected.
        # Its opaque call identity cannot authorize reconstruction or auto replay.
        return {"input_hash": digest({"opaque_call": call_id}), "input_identity_kind": "opaque"}


def actual_type(value):
    return {type(None): "null", bool: "boolean", str: "string", int: "integer",
            float: "number", list: "array", dict: "object"}.get(type(value), type(value).__name__)


def json_native(value):
    if value is None or type(value) in (str, bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(json_native(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and json_native(item) for key, item in value.items())
    return False


class DuplicateJSONKey(ValueError):
    pass


def unique_json_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise DuplicateJSONKey('Duplicate JSON key')
        result[key] = value
    return result


def strict_json(text):

    def number(token):
        value = float(token)
        if not math.isfinite(value) or Decimal(str(value)) != Decimal(token):
            raise ValueError("JSON number loses its decimal meaning")
        return value

    def constant(_):
        raise ValueError("Non-finite JSON number")
    return json.loads(text, object_pairs_hook=unique_json_object, parse_float=number, parse_constant=constant)


def validate_output(value, schema, validator):
    """Return (validated value, original issues for a safe repair), never fabricate data."""
    try:
        native = json_native(value)
    except RecursionError:
        native = False
    if not native:
        issue = ContractIssue(error_code="unsupported_output_representation", expected={"representation": "JSON"},
                              actual_type=actual_type(value))
        raise ContractViolation((issue,), raw_value=value)
    errors = list(validator.iter_errors(value))
    if not errors:
        return value, ()
    issues = []
    for error in errors:
        path = ("result", *error.absolute_path)
        # Missing values are distinct from a present null; never expose actual values/ctx.
        if error.validator == "required":
            missing = [key for key in error.validator_value if key not in error.instance]
            issues.extend(ContractIssue(field_path=(*path, key), error_code="missing_required",
                expected={"required": True}, actual_type="missing") for key in missing)
        else:
            expected = {error.validator: error.validator_value} if error.validator in {
                "type", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minItems", "maxItems",
                "minLength", "maxLength"} else {"constraint": error.validator}
            issues.append(ContractIssue(field_path=path, error_code="invalid_" + str(error.validator),
                expected=expected, actual_type=actual_type(error.instance)))
    if type(value) is str and schema.get("type") in ("object", "array"):
        try:
            repaired = strict_json(value)
        except (ValueError, OverflowError, RecursionError):
            pass
        else:
            if json_native(repaired) and validator.is_valid(repaired):
                return repaired, tuple(issues)
    raise ContractViolation(issues, raw_value=value)


# A scoped journal is supplied by CodeToolBindings, never a process-global user identity.
CALL_JOURNAL: ContextVar = ContextVar("bioagent_tool_call_journal", default=None)


def repair_fingerprint(repair):
    value = {key: repair.get(key) for key in ("owner_id", "task_id", "run_id", "step_id", "execution_id",
        "record_hash", "binding_revision", "plan_revision", "origin_attempt", "plan", "decision", "recovery_inputs")}
    # Preserve old legacy fingerprints; a new scope requires an explicitly bound proposal.
    if "capability_binding" in repair:
        value["capability_binding"] = repair["capability_binding"]
    return digest(value)


def repair_capability_binding(state):
    """Proposal identity only; effective approval remains a protected SQL fact."""
    from capability_contracts import CapabilityApprovalRef, FinalCapabilityScope
    from resources import ConcurrentUpdate
    protocol = state.get('resource_contract_protocol')
    raw = state.get('final_capability_scope')
    if raw is None and protocol is None:
        return {'protocol': None, 'scope_digest': None, 'grant_digest': None, 'authority': None}
    if protocol != 'capability/v1' or not raw:
        raise ConcurrentUpdate('Repair capability scope is missing or unsupported')
    scope = FinalCapabilityScope.model_validate(raw)
    authority = state.get('capability_scope_ref')
    if authority is not None:
        parsed = CapabilityApprovalRef.model_validate(authority)
        if parsed.digest != scope.digest:
            raise ConcurrentUpdate('Repair capability approval differs from its scope')
    return {'protocol': protocol, 'scope_digest': scope.digest,
        'grant_digest': scope.grant(state['step_id']).digest, 'authority': deepcopy(authority)}


def redacted_code(source):
    """Diagnostic syntax, not executable replacement code. Literal values are excluded."""
    class Literals(ast.NodeTransformer):
        def visit_Constant(self, node):
            return ast.copy_location(ast.Constant(value="<" + actual_type(node.value) + ">"), node)
    try:
        text = ast.unparse(Literals().visit(ast.parse(source)))
    except (SyntaxError, ValueError, RecursionError):
        return {"available": False, "reason": "source_not_parseable"}
    return {"available": True, "syntax_excerpt": text[:12000], "excerpt_truncated": len(text) > 12000}


def diagnostic_schema(schema):
    """Display projection only; validation uses the unchanged registered Schema."""
    if not isinstance(schema, dict):
        return schema
    result = {}
    for key, value in schema.items():
        if key in {"description", "title", "default", "examples", "enum", "const"}:
            if key in {"enum", "const"}:
                result[key + "_constraint_present"] = True
            continue
        if isinstance(value, dict):
            result[key] = {name: diagnostic_schema(child) for name, child in value.items()} if key in {
                "properties", "$defs", "definitions", "patternProperties"} else diagnostic_schema(value)
        elif isinstance(value, list):
            result[key] = [diagnostic_schema(child) for child in value]
        else:
            result[key] = value
    return result


class ToolCallJournal:
    def __init__(self, root, request):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.identity = {key: request.get(key) for key in ("owner_id", "task_id", "run_id", "step_id", "execution_id")}
        self.identity["attempt"] = (request.get("step_context") or {}).get("attempt", 1)
        self.calls = []
        self.lock = threading.RLock()
        self.path = self.root / (str(request["execution_id"]) + ".json")
        if self.path.exists():
            raise InvalidResource("Tool call journal already exists; reconcile the original execution")
        self.flush()

    def flush(self):
        data = {"version": 1, **self.identity, "calls": self.calls}
        temporary = self.path.with_suffix("." + uuid4().hex + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.path)

    def start(self, record, arguments, *, state="started", call_id=None):
        with self.lock:
            call_id = call_id or uuid4().hex
            call = {"call_id": call_id, "tool_id": record.id, "tool_revision": record.revision,
                    "tool_version": record.definition.version,
                    "tool_code_hash": digest(record.definition.binding.model_dump(mode="json")),
                    **argument_identity(arguments, call_id), "schema_hash": digest(record.definition.output_schema),
                    "state": state, "issues": []}
            previous = next((item for item in self.calls if item['call_id'] == call_id), None)
            if previous is not None:
                if any(previous.get(key) != value for key, value in call.items() if key not in {'state', 'issues'}):
                    raise InvalidResource('Original Tool call identity cannot be replaced')
                return call_id  # Evidence replay only; never permission to invoke remotely again.
            if any(contract_call_unresolved(item) for item in self.calls):
                raise InvalidResource("Unresolved Tool contract call; further calls require a separate repair decision")
            self.calls.append(call)
            try:
                self.flush()  # Durable before invoking a potentially effectful function.
            except BaseException:
                self.calls.pop()
                raise
            return call["call_id"]

    def finish(self, call_id, state, *, value=NO_RESULT, issues=()):
        with self.lock:
            call = next(call for call in self.calls if call["call_id"] == call_id)
            updated = {**call, 'state': state, 'issues': [
                issue.model_copy(update={"step_id": self.identity["step_id"]}).model_dump(mode="json")
                for issue in issues]}
            try:
                native = json_native(value)
            except RecursionError:
                native = False
            data = None
            if value is NO_RESULT:
                updated["raw_unavailable"] = "not_returned"
            elif native:
                data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
                name = call_id + "-raw.json"
                updated["raw"] = {"filename": name, "sha256": hashlib.sha256(data).hexdigest()}
            else:
                updated["raw_unavailable"] = actual_type(value)
            if call['state'] not in {'started', 'not_started'} or 'raw_unavailable' in call or 'raw' in call:
                if updated != call:
                    raise InvalidResource('Original Tool completion cannot be replaced')
                if data is not None:
                    path = self.root / name
                    if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
                        raise InvalidResource('Original Tool response is unavailable or changed')
                return
            if data is not None:
                path = self.root / name
                if path.exists():
                    if path.is_symlink() or path.read_bytes() != data:
                        raise InvalidResource('Original Tool response cannot be replaced')
                else:
                    temporary = path.with_suffix('.' + uuid4().hex + '.tmp')
                    try:
                        with temporary.open('xb') as stream:
                            stream.write(data)
                            stream.flush()
                            os.fsync(stream.fileno())
                        try:
                            os.link(temporary, path)
                        except FileExistsError:
                            if path.is_symlink() or path.read_bytes() != data:
                                raise InvalidResource('Original Tool response cannot be replaced') from None
                    except BaseException as primary:
                        try:
                            temporary.unlink(missing_ok=True)
                        except Exception as cleanup:
                            from execution_evidence import record_cleanup_failure

                            record_cleanup_failure(primary, cleanup, source='tool_response_temporary_cleanup')
                        raise
                    else:
                        temporary.unlink(missing_ok=True)
            previous = dict(call)
            call.clear()
            call.update(updated)
            try:
                self.flush()
            except BaseException:
                call.clear()
                call.update(previous)
                raise


def read_report(root, request):
    """Parent-side identity validation. File integrity is not evidence of effect safety."""
    path = Path(root) / (request.execution_id + ".json")
    if not path.exists():
        return None
    if path.is_symlink() or not path.resolve().is_relative_to(Path(root).resolve()):
        raise InvalidResource("Invalid contract report path")
    report = json.loads(path.read_text(encoding="utf-8"))
    for key in ("owner_id", "task_id", "run_id", "step_id", "execution_id"):
        if report.get(key) != getattr(request, key):
            raise InvalidResource("Contract report belongs to a different execution")
    attempt = request.step_context.attempt if request.step_context else 1
    if report.get("version") != 1 or report.get("attempt") != attempt:
        raise InvalidResource("Contract report version/attempt mismatch")
    for call in report["calls"]:
        for issue in call.get("issues", ()):
            ContractIssue.model_validate(issue)
    return report


def attach_report(root, request, result):
    """Capture known failures before artifact IO; transport uncertainty never erases them."""
    from agent_types import ExecutionResult
    report = read_report(root, request)
    if report is None:
        return result
    unresolved = any(contract_call_unresolved(call) for call in report["calls"])
    status = "error" if unresolved and result.status == "success" else result.status
    facts = {"error_code": "tool_output_contract_invalid"} if status == "error" and result.status == "success" and result.execution_phase else {}
    return ExecutionResult.model_validate({**result.model_dump(mode="json"), **facts,
                                          "status": status, "contract_report": report})


def preserve_contract_evidence(previous, incoming):
    """Receipt reconciliation cannot retrospectively repair a failed Tool call."""
    from agent_types import ExecutionResult
    old = previous.contract_report
    if not old:
        return incoming
    report = deepcopy(incoming.contract_report or old)
    current = {call["call_id"]: call for call in report["calls"]}
    for call in old["calls"]:
        if call["state"] in {"returned_valid", "repaired"}:
            continue
        replacement = current.get(call["call_id"])
        if replacement is not None and any(replacement.get(key) != call.get(key)
                for key in ("tool_id", "tool_revision", "input_hash", "schema_hash")):
            raise InvalidResource("Reconciled Tool call identity differs from its original evidence")
        # Additional protected artifacts may arrive later; the original failure
        # and execution facts remain immutable and need a separate repair action.
        merged = {**(replacement or {}), **call}
        if replacement and "raw_artifact" in replacement:
            merged["raw_artifact"] = replacement["raw_artifact"]
        current[call["call_id"]] = merged
    report["calls"] = list(current.values())
    invalid = any(contract_call_unresolved(call) for call in report["calls"])
    business_failure = previous.status == 'error' and any(call['state'] == 'returned_error' for call in old['calls'])
    status = "error" if (invalid or business_failure) and incoming.status == "success" else incoming.status
    facts = {"error_code": "tool_output_contract_invalid" if invalid else "mcp_tool_error"} if status == "error" and incoming.status == "success" and incoming.execution_phase else {}
    return ExecutionResult.model_validate({**incoming.model_dump(mode="json"), **facts,
                                          "status": status, "contract_report": report})


async def collect_report(root, request, artifacts, result, *, cached_artifacts=None):
    """Keep known schema failure even when a separate transport/collection failure occurs."""
    from agent_types import ExecutionResult
    report = read_report(root, request)
    if report is None:
        return result
    saved = []
    transport_errors = list(result.transport_errors)
    for call in report["calls"]:
        raw = call.pop("raw", None)
        if raw:
            try:
                name = raw["filename"]
                if Path(name).name != name or ":" in name or "\\" in name:
                    raise InvalidResource("Invalid protected output reference")
                path = Path(root) / name
                if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != raw["sha256"]:
                    raise InvalidResource("Protected output changed or is unavailable")
                artifact = (cached_artifacts or {}).get(name)
                if artifact is None:
                    identity = digest([request.model_dump(mode='json'), call['call_id'], raw['sha256']])
                    artifact = await artifacts.save_file(path, allowed_directory=Path(root),
                        owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id,
                        execution_id=request.execution_id, role="raw", title="Protected Tool result",
                        **({'id': identity, 'cache_key': identity} if call['state'] == 'returned_error' else {}))
                call["raw_artifact"] = artifact.model_dump(mode="json")
                if artifact.id not in {item.id for item in result.artifacts}:
                    saved.append(artifact)
            except (OSError, ValueError, InvalidResource) as error:
                call["raw_unavailable"] = "protected_result_unavailable"
                transport_errors.append("protected_result_collection_failed:" + type(error).__name__)
    unresolved = any(contract_call_unresolved(call) for call in report["calls"])
    status = "error" if unresolved and result.status == "success" else result.status
    facts = {"error_code": "tool_output_contract_invalid"} if status == "error" and result.status == "success" and result.execution_phase else {}
    return ExecutionResult.model_validate({**result.model_dump(mode="json"), **facts, "status": status,
        "contract_report": report, "transport_errors": transport_errors,
        "artifacts": [a.model_dump(mode="json") for a in (*result.artifacts, *saved)]})


def reexecution_permission(*, original_status, stopped, authorized, exact_policy=False, same_inputs=False,
                         whole_program_safe=False):
    """A human decision cannot turn unknown execution facts into evidence."""
    if original_status in {"unknown", "timeout", "cancelled"} or not stopped:
        return "deny"
    if not authorized:
        return "confirm"
    return "allow" if exact_policy and same_inputs and whole_program_safe else "confirm"
