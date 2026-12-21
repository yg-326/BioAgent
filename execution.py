"""BIOMNI protocol parsing and the external execution boundary; never exec in an API worker."""

from __future__ import annotations

import json
import hashlib
import os
import re
from pathlib import Path
from typing import Literal, Protocol

from agent_types import (
    CodeDecision,
    ContextQuery,
    ExecutionRequest,
    ExecutionResult,
    FrozenModel,
    ProtocolError,
)
from resources import InvalidResource


from input_admission_rules import (  # Preserve the existing public import path.
    INPUT_POLICY_PROTOCOL, INPUT_RULESET_DIGEST, DOCKER_INPUT_RULESET, DOCKER_INPUT_RULESETS,
    InputAdmissionError, executor_input_policy, bash_input_keys, admit_code,
    approved_previous_artifacts, admission_inputs, enforce_input_admission,
    admit_scope_code, verify_staged_inputs,
)

# Exact legacy source identities reviewed against the unchanged input guards.
# They are NOT a generic allowlist: the consumer must match the pinned target
# enforcement implementation and the original protocol/ruleset on every use.
INPUT_RULESET_EQUIVALENCE = {'0603d1fb98adc23b79d8fbbd3d3121ba5f8d345ced9a9a2775b839f9db7714fe': {'protocol': 'input-policy/v1', 'ruleset': 'docker-runtime/v3', 'current_sha256': 'cb68f1276b6213b9568e28ee7ff614f04edc3c5ff96950259353640b9216cd84', 'equivalence': 'exact-input-enforcement/v1', 'enforcement_sha256': '68fee5e886210f344f0b0768f937cba7022cfa2cee075b80942d0fd961975f2c'}, 'a7571027af732c2a6e8dcb6bc401a33d69efe6c94bb80f29ce54fc0ae8f2c4aa': {'protocol': 'input-policy/v1', 'ruleset': 'docker-runtime/v3', 'current_sha256': 'cb68f1276b6213b9568e28ee7ff614f04edc3c5ff96950259353640b9216cd84', 'equivalence': 'exact-input-enforcement/v1', 'enforcement_sha256': '68fee5e886210f344f0b0768f937cba7022cfa2cee075b80942d0fd961975f2c'}}


class ExecutionStopResult(FrozenModel):
    """A positive acknowledgement means the execution environment is no longer active."""

    status: Literal["stopped", "unknown"]


class ExecutionRetryAssessment(FrozenModel):
    """Trusted backend facts. Safety must cover the operation across NEW IDs."""

    stopped: bool = False
    risk_known: bool = False
    safe_to_repeat: bool = False
    reason: str = 'Backend has not established retry safety'


def execution_outcome(request, *, status, phase, submission, code=None, **values):
    """Construct facts at the boundary; never infer submission from exception types."""
    return ExecutionResult(execution_id=request.execution_id, status=status,
        execution_phase=phase, submission_state=submission,
        error_code=code if status != 'success' or phase == 'collection' else None, **values)


def rejected_execution(request, error, *, phase='preflight', code='preflight_rejected'):
    """Only call inside a fenced scope which has NOT entered submission."""
    from execution_evidence import exception_text, redact
    detail = redact(str(error))
    chained = isinstance(error, Exception) and (error.__cause__ is not None or error.__context__ is not None)
    return execution_outcome(request, status='error', phase=phase, submission='not_submitted',
        code=code, summary=f'Execution rejected during {phase}: {detail[:1000]}',
        **({'stderr':detail} if isinstance(error, InputAdmissionError) and not chained else
           {'stderr':exception_text(error)} if isinstance(error, Exception) else {}))


def execution_category(result):
    if result.status == 'unknown' or result.submission_state == 'unknown':
        return 'unknown'
    if result.submission_state == 'not_submitted':
        return 'rejected'
    if result.status == 'success':
        return 'success'
    return 'failed'  # Legacy errors carry no proof of non-submission.


def submitted_execution_budget_used(state):
    """Keep receipt numbering intact while exempting proven pre-submission refusals."""
    rejected = sum(record["result"].get("status") == "error"
                   and record["result"].get("submission_state") == "not_submitted"
                   and record["result"].get("execution_phase") in {"preflight", "staging", "dispatch"}
                   for record in state.get("executions", ()))
    return max(0, state.get("execution_count", 0) - rejected)


async def record_preflight_rejection(store, request, error, *, code='preflight_rejected', b2_rejection=False):
    """Claim a rejected ID without replacing a concurrent/original execution."""
    result = rejected_execution(request, error, code=code)
    saved = await store.record_execution_rejection(request, result, b2_rejection=True) if b2_rejection else await store.record_execution_rejection(request, result)
    if saved.get('result') is not None:
        return ExecutionResult.model_validate(saved['result'])
    return execution_outcome(request, status='unknown', phase='submission', submission='unknown',
        code='existing_claim_unresolved', summary='Original execution already has a claim; rejection cannot replace its submission facts')


# Only operator-configured native interpreters have a known read-only version
# command. Arbitrary registered programs are never executed as discovery probes.
CLI_PROBE = r'''import hashlib,json,os,re,shutil,subprocess,sys
from pathlib import Path
command = sys.argv[-1]
name = Path(command).name.lower().removesuffix('.exe')
fact = {'status':'unverified','reason_code':'cli_probe_unsupported'}
if re.fullmatch(r'python(?:[0-9]+(?:\.[0-9]+)*)?|rscript|r|bash', name):
    path = shutil.which(command)
    if path is None:
        fact = {'status':'unverified','reason_code':'cli_not_found'}
    elif os.name == 'posix' and (os.access(path,os.W_OK) or any(
            Path(path).resolve().is_relative_to(Path(root)) for root in ('/workspace','/inputs','/bioagent','/tmp'))):
        fact = {'status':'unverified','reason_code':'cli_untrusted_location'}
    else:
        try:
            result = subprocess.run([path,'--version'],stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=10)
            match = re.search(r'(?i)(?:version\s+|python\s+)([0-9]+(?:\.[0-9A-Za-z_+-]+)+)',result.stdout+'\n'+result.stderr)
            if result.returncode == 0 and match:
                with open(path,'rb') as source:
                    sha = hashlib.file_digest(source,'sha256').hexdigest()
                fact = {'status':'ready','path':str(Path(path).resolve()),'version':match.group(1),'executable_sha256':sha}
            else:
                fact = {'status':'unverified','reason_code':'cli_version_unproven'}
        except (OSError,subprocess.TimeoutExpired):
            fact = {'status':'unverified','reason_code':'cli_probe_failed'}
print(json.dumps(fact))
'''


def native_cli_name(value):
    return isinstance(value, str) and re.fullmatch(
        r'(?i)(?:python(?:[0-9]+(?:\.[0-9]+)*)?|rscript|r|bash)(?:\.exe)?', value) is not None


async def cli_probe_context(executor, resource, *, owner_id, task_id, run_id):
    """Read current run metadata. SQL errors deliberately propagate unchanged."""
    from capability_contracts import ResourceRef
    from resources import InvalidResource, ResourceRecord, SoftwareDefinition
    from runtime_store import scope_key
    if (resource.owner_id not in {owner_id, '@system'} or not resource.enabled or
            not isinstance(resource.definition, SoftwareDefinition) or not resource.definition.executable):
        raise InvalidResource('CLI verification requires an accessible Software resource')
    metadata = await executor.store.environment(scope_key(owner_id, task_id, run_id))
    if metadata is None:
        return None  # Legitimate pre-select_step state; not a database failure.
    records = metadata.get('resources', metadata.get('manifest', {}).get('resources', ()))
    original = next((r for r in records if r['id'] == resource.id), None)
    if original is None or ResourceRef.from_record(ResourceRecord.model_validate(original)) != ResourceRef.from_record(resource):
        raise InvalidResource('CLI resource differs from the prepared run identity or revision')
    return metadata


def cli_verification(resource, fact, metadata, *, owner_id, task_id, run_id):
    from capability_contracts import ResourceRef
    if not isinstance(fact, dict):
        fact = {'status': 'unverified', 'reason_code': 'cli_probe_invalid_response'}
    result = {**fact, 'owner_id': owner_id, 'task_id': task_id, 'run_id': run_id,
        'resource': ResourceRef.from_record(resource).model_dump(mode='json')}
    if metadata is None:
        return {**result, 'status': 'unverified', 'reason_code': 'cli_environment_not_prepared'}
    result.update(environment_digest=metadata['cli_environment_digest'],
        binding_revision=metadata.get('binding_revision', metadata.get('manifest', {}).get('binding_revision')))
    if result.get('status') == 'ready':
        version = resource.definition.version
        if version is None or result.get('version') != version:
            result.update(status='unverified', reason_code='cli_version_conflict', expected_version=version)
            result['options'] = ['Provision the exact pinned version', 'Change the resource version through approval', 'Stop']
        elif (not isinstance(result.get('executable_sha256'), str) or
                re.fullmatch(r'[a-f0-9]{64}', result['executable_sha256']) is None or not result.get('path')):
            result.update(status='unverified', reason_code='cli_identity_unproven')
    return result


def require_cli_evidence(prior, current):
    """A new observation must match the original run's prepared CLI identity."""
    from resources import InvalidResource
    fields = ('resource', 'owner_id', 'task_id', 'run_id', 'binding_revision',
        'environment_digest', 'version', 'path', 'executable_sha256')
    if (not isinstance(prior, dict) or not isinstance(current, dict) or
            prior.get('status') != 'ready' or current.get('status') != 'ready' or any(
                name not in prior or name not in current or prior[name] != current[name] for name in fields)):
        raise InvalidResource('Current CLI identity, exact version or preparation fact could not be verified')


def save_execution_proof(path, request, result):
    """Durable original result before collection; never a license to resubmit."""
    path = Path(path)
    temporary = path.with_suffix('.partial')
    with temporary.open('w', encoding='utf-8') as output:
        json.dump({'request':request.model_dump(mode='json'), 'result':result.model_dump(mode='json')}, output)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def load_execution_proof(path, request):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data['request'] != request.model_dump(mode='json'):
        raise ValueError('Original execution proof belongs to a different request')
    result = ExecutionResult.model_validate(data['result'])
    if result.execution_id != request.execution_id:
        raise ValueError('Original execution proof has a different execution ID')
    return result

_TAG = re.compile(r"</?(execute|solution|context_query|plan_revision)>")


def parse_generation(text: str, *, finish_reason: str | None = None) -> CodeDecision:
    """Accept one complete protocol block. Never repair truncated output or execute Markdown fences."""
    if not isinstance(text, str) or not text.strip():
        raise ProtocolError("Model returned no text")
    if finish_reason in {"length", "max_tokens", "max_output_tokens"}:
        raise ProtocolError("Model output was truncated; code was not executed")
    tags = list(_TAG.finditer(text))
    if len(tags) != 2:
        raise ProtocolError("Return exactly one complete <execute>, <solution>, or <context_query> block")
    first, last = tags
    kind = first.group(1)
    if first.group() != f"<{kind}>" or last.group() != f"</{kind}>":
        raise ProtocolError("Protocol tags are mismatched or nested")
    body = text[first.end() : last.start()].strip()
    if not body:
        raise ProtocolError("Protocol block is empty")
    if kind == 'plan_revision':
        from public_fetch import PublicFetchNeed
        from external_discovery import ExternalRevision
        try:
            payload = json.loads(body)
            if isinstance(payload, dict) and 'revision_reason' in payload:
                from agent_types import EvidencePlanRevision
                need = EvidencePlanRevision.model_validate(payload)
            elif isinstance(payload, dict) and {'external_query', 'external_use'} & payload.keys():
                need = ExternalRevision.model_validate(payload)
                if (not (bool(need.external_query) ^ bool(need.external_use))
                        or (need.external_use and need.external_use.operation != 'mcp_discover' and not need.files)):
                    raise ValueError('Supply one discovery query or one candidate with declared outputs')
            else:
                need = PublicFetchNeed.model_validate(payload)
        except (ValueError,TypeError) as error:
            raise ProtocolError('plan_revision requires a public fetch, catalog query, or candidate with declared outputs') from error
        return CodeDecision(kind=kind,text=need.model_dump_json())
    if kind == "context_query":
        try:
            query = ContextQuery.model_validate(json.loads(body))
        except (ValueError, TypeError) as error:
            raise ProtocolError("context_query requires a valid read-only ContextQuery JSON object") from error
        return CodeDecision(kind=kind, text=query.model_dump_json())
    language = "python"
    if kind == "execute":
        if body.startswith("```"):
            raise ProtocolError("Put executable code directly inside <execute>, without Markdown fences")
        lines = body.splitlines()
        marker = lines[0].strip()
        if marker in {"#!R", "#!BASH"}:
            language = "r" if marker == "#!R" else "bash"
            body = "\n".join(lines[1:]).strip()
        if not body:
            raise ProtocolError("Execution block has no code")
    return CodeDecision(kind=kind, text=body, language=language)


class CodeExecutor(Protocol):
    """Implemented by a trusted execution service, process manager or container adapter.

    Must isolate sessions by owner/task/run, pin resources, persist deduplicated
    execution receipts, enforce timeouts and terminate the whole process group on
    cancellation. An unknown receipt must not be automatically resubmitted.
    Python/R namespace recovery is an executor concern, not a graph checkpoint.
    """

    async def describe(self, *, owner_id: str, task_id: str, run_id: str, binding_revision: int) -> str: ...

    def dependency_environment_id(self, ecosystem: str) -> str:
        """Return an existing compatible environment ID, or reject unsupported packages."""
        ...

    async def execute(self, request: ExecutionRequest) -> ExecutionResult: ...

    async def query(self, request: ExecutionRequest) -> ExecutionResult | None: ...

    async def cancel(self, *, owner_id: str, task_id: str, run_id: str) -> ExecutionStopResult: ...
