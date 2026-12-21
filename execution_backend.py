"""Configurable Docker executor. No images, biological tools or MCP servers are installed.

One pinned environment per run, durable receipt before launch, persistent kernels,
bounded processes and whole-container cancellation. The API only awaits Docker
I/O; generated code and tool source execute inside the container.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from pydantic import Field

from agent_types import (
    AgentNotConfigured,
    ExecutionRecoveryBlocked,
    ExecutionResult,
    FrozenModel,
    StepExecutionContext,
)
from execution import execution_outcome, load_execution_proof, rejected_execution, save_execution_proof
from media import ArtifactManager
from parameter_contracts import OUTPUT_CONTRACT_PROTOCOL, ToolReplayPolicy, collect_report
from planning import fingerprint
from resources import (
    ConcurrentUpdate,
    DataDefinition,
    InvalidResource,
    ResourceKind,
    ResourceRecord,
    SoftwareDefinition,
)
from runtime_store import RuntimeStore, scope_key
from skills import package_files


class DockerEnvironment(FrozenModel):
    image_dependencies: bool = Field(default=False, exclude_if=lambda value: not value)
    attempt_isolation: bool = Field(default=False, exclude_if=lambda value: not value)
    tool_reexecution_policies: tuple[ToolReplayPolicy, ...] = Field(default=(), exclude_if=lambda value: not value)
    id: str = Field(min_length=1, max_length=128)
    image: str = Field(pattern=r"^(?:[A-Za-z0-9_.:/-]+@)?sha256:[0-9a-f]{64}$")
    cpus: float = Field(default=2, gt=0)
    memory_bytes: int = Field(default=2 * 1024**3, ge=128 * 1024**2)
    pids: int = Field(default=128, ge=16)
    max_file_bytes: int = Field(default=256 * 1024**2, ge=1)
    max_workspace_bytes: int = Field(default=2 * 1024**3, ge=1)
    max_files: int = Field(default=1000, ge=1)
    user: str = Field(default="10001:10001", pattern=r"^[1-9][0-9]*:[1-9][0-9]*$")
    network: str = Field(default="none", pattern=r"^[A-Za-z0-9_-]+$")
    credential_provider_module: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_.]*$")
    compatible_environment_ids: tuple[str, ...] = ()


class DockerExecutor:
    # Driver capabilities; an approved input policy may allow a strict subset.
    languages = ('python', 'r', 'bash')
    input_policy_versions = ('input-policy/v1',)

    @property
    def isolated_input_paths(self):
        configs = self.environments.values()
        return self.credential_provider is None and all(
            config.attempt_isolation and config.network == 'none' and not config.credential_provider_module
            for config in configs)

    @property
    def skill_input_storage(self):
        if all(config.attempt_isolation for config in self.environments.values()):
            return self.storage
        return None

    @property
    def result_collection_idempotent(self):
        return all(c.attempt_isolation for c in self.environments.values())

    async def verify_software(self, *, owner_id, task_id, run_id, resource):
        from execution import CLI_PROBE, cli_probe_context, cli_verification, native_cli_name
        metadata = await cli_probe_context(self, resource, owner_id=owner_id, task_id=task_id, run_id=run_id)
        if metadata is None:
            return cli_verification(resource, {}, None, owner_id=owner_id, task_id=task_id, run_id=run_id)
        from capability_contracts import digest
        config = DockerEnvironment.model_validate(metadata['config'])
        image = metadata.get('execution_image', self.image_identities.get(config.id))
        metadata = {**metadata, 'cli_environment_digest': digest({'config': metadata['config'], 'image': image})
                    if config.attempt_isolation else digest(metadata['config'])}
        command = resource.definition.executable
        fact = {'status': 'unverified', 'reason_code': 'cli_probe_unsupported'}
        if native_cli_name(command) and config.attempt_isolation and image:
            name = 'bioagent-cli-probe-' + uuid4().hex
            try:
                code, stdout, _ = await self._cli('run', '--pull=never', '--name', name,
                    '--label=bioagent.auxiliary=cli-probe', '--network=none', '--read-only', '--cap-drop=ALL',
                    '--security-opt=no-new-privileges', '--security-opt=seccomp=builtin', '--user', config.user,
                    '--cpus=1', '--memory=134217728', '--memory-swap=134217728', '--pids-limit=32',
                    '--tmpfs=/tmp:rw,nosuid,nodev,size=16777216', '--entrypoint=python', image['image_id'],
                    '-I', '-c', CLI_PROBE, '--bioagent-cli-probe', command, timeout=20, check=False)
                if code == 0:
                    _, actual, _ = await self._cli('inspect', name, '--format', '{{.Image}}')
                    if actual.strip() == image['image_id']:
                        fact = json.loads(stdout)
            except (ValueError, AgentNotConfigured, TimeoutError):
                fact = {'status': 'unverified', 'reason_code': 'cli_probe_failed'}
            finally:
                await self._cli('rm', '-f', name, check=False)
        elif native_cli_name(command) and not config.attempt_isolation:
            async with self.store.lease(scope_key('@execution-session', scope_key(owner_id, task_id, run_id))):
                await self._ensure_container(scope_key(owner_id, task_id, run_id), metadata)
                code, stdout, _ = await self._cli('exec', metadata['container'], 'python', '-I', '-c',
                    CLI_PROBE, '--bioagent-cli-probe', command, timeout=20, check=False)
            if code == 0:
                try:
                    fact = json.loads(stdout)
                except (TypeError, ValueError):
                    fact = {'status': 'unverified', 'reason_code': 'cli_probe_invalid_response'}
        return cli_verification(resource, fact, metadata, owner_id=owner_id, task_id=task_id, run_id=run_id)

    def dependency_environment_id(self, ecosystem):
        from capability_types import DependencyPreparationBlocked
        if ecosystem not in {"python", "r"} or not any(
                ecosystem in {item.id, *item.compatible_environment_ids} for item in self.environments.values()):
            raise DependencyPreparationBlocked("No configured Docker environment declares this package ecosystem")
        return ecosystem

    def __init__(self, *, store: RuntimeStore, storage, root: Path, environments: tuple[DockerEnvironment, ...],
                 default_environment: str, docker_command: str = "docker", host_root: Path | None = None,
                  credential_provider=None, dependency_preparation=None,
                  environment_manager_options, public_fetch_policies=()):
        self.store, self.storage = store, storage
        self.credential_provider = credential_provider
        self.artifacts = ArtifactManager(storage)
        self.root = root.resolve()
        self.host_root = host_root or self.root
        if not self.host_root.is_absolute() or "," in str(self.host_root):
            raise InvalidResource("Docker host mount root must be an absolute path without commas")
        if "," in str(self.root):
            raise InvalidResource("Docker mount root cannot contain commas")
        self.environments = {item.id: item for item in environments}
        if default_environment not in self.environments:
            raise AgentNotConfigured("Configure a prebuilt default environment")
        self.default_environment, self.docker = default_environment, docker_command
        self.image_identities = {}
        self.dependency_preparation = dependency_preparation
        self.mcp_manager = None
        from public_fetch import PublicFetchPolicy
        self.public_fetch_policies = tuple(PublicFetchPolicy.model_validate(p) for p in public_fetch_policies)
        if len({p.id for p in self.public_fetch_policies}) != len(self.public_fetch_policies):
            raise InvalidResource('Public fetch policy IDs must be unique')
        if environment_manager_options is None:
            raise InvalidResource('Formal Docker analysis requires EnvironmentManager configuration')
        self.environment_manager_options = environment_manager_options
        if environment_manager_options is not None:
            from environment_contracts import Template
            templates = [Template.model_validate(t) for t in environment_manager_options.get('templates', ())]
            self.languages = tuple(sorted({runtime.language for t in templates for runtime in t.runtimes}))

    @property
    def supports_managed_packages(self):
        return self.environments[self.default_environment].image_dependencies

    def wait_timeout(self, request):
        # The code deadline is enforced by the driver/independent guard. Permit
        # bounded image/admission verification and durable stop/collection IO;
        # cancelling that work at the code deadline can strand an empty receipt.
        if any(c.attempt_isolation for c in self.environments.values()):
            return request.timeout_seconds + 180 if request.timeout_seconds is not None else 180
        return request.timeout_seconds

    def dependency_backend(self, *, progress=None):
        if self.dependency_preparation is not None:
            from docker_dependencies import DockerPreparedPackageBackend
            return DockerPreparedPackageBackend(self, progress=progress)
        raise InvalidResource('Controlled preparation is unavailable; use a verified provisioned template')

    @property
    def supports_package_installation(self):
        return self.dependency_preparation is not None

    async def _verify_public_policy(self, request):
        from public_fetch import verified_policy
        return await verified_policy(self, request)

    def planning_environment(self):
        from execution import executor_input_policy
        from model_context import environment_view

        config = self.environments[self.default_environment]
        policy = executor_input_policy(self)
        if self.environment_manager_options is not None:
            from environment_contracts import SourcePolicy, Template
            from environment_selection import selection_policy_digest
            templates=[Template.model_validate(t) for t in self.environment_manager_options.get('templates',())]
            sources=[SourcePolicy.model_validate(p) for p in self.environment_manager_options.get('source_policies',())]
            return {'languages':list(policy.languages),'environment_mode':'environment-spec/v1',
                'public_fetch_policies':[{'id':p.id,'allowed_hosts':list(p.allowed_hosts)} for p in self.public_fetch_policies],
                'installed':{},'memory_bytes':config.memory_bytes,'max_execution_seconds':None,
                'tool_call_policy_protocols':list(self.tool_call_policy_protocols),
                'trusted_templates':environment_view({
                    'trusted_templates':[t.model_dump(mode='json') for t in templates]})['trusted_templates'],
                'source_policies':[p.model_dump(mode='json') for p in sources],
                'default_policy_digest':selection_policy_digest(templates,sources),
                'protocol':'Declare one formal environment_spec and step.environment_ref=run. '
                    'Preserve user/document hard constraints; model proposals are soft. '
                    'Select only operator-provided policies/templates. Main CodeAct cannot install software.'}
    @property
    def tool_call_policy_protocols(self):
        from capability_contracts import TOOL_CALLS_V2

        return ('codeact-tool-calls/v1', TOOL_CALLS_V2) if self.environments[self.default_environment].attempt_isolation else ()

    @property
    def recovery_policy_versions(self):
        if self.environment_manager_options is not None:
            if (self.credential_provider is None and all(c.attempt_isolation and c.image_dependencies
                    and c.network=='none' and not c.credential_provider_module and c.id in self.image_identities
                    for c in self.environments.values())):
                return ('code-repair/v1', 'execution-recovery/v1')
            return ()
        return ()
    async def _retry_evidence(self, request, result, *, pre_submission=False, stopped_unknown=False):
        """Use SQL-anchored host evidence; mutable journal/State flags grant nothing."""
        from capability_authorization import original_execution_approval
        from capability_contracts import TOOL_CALLS_V2, digest
        from docker_attempt import directory
        if 'code-repair/v1' not in self.recovery_policy_versions or request.language not in self.languages:
            raise InvalidResource('Docker corrected-attempt capability is unavailable')
        key = scope_key(request.owner_id, request.task_id, request.run_id)
        saved = await self.store.get_execution(request)
        if not saved or saved['result'] != result.model_dump(mode='json'):
            raise InvalidResource('Original SQL receipt differs from supplied execution facts')
        unsubmitted = (pre_submission and result.status == 'error' and result.submission_state == 'not_submitted'
            and result.execution_phase in {'preflight','staging','dispatch'})
        if stopped_unknown and not (result.status == 'unknown' and result.submission_state == 'submitted'
                and request.execution_domain == 'offline'):
            raise InvalidResource('Stopped-unknown correction requires the original submitted offline receipt')
        if not unsubmitted and not stopped_unknown and (result.status != 'error' or result.submission_state != 'submitted' or result.execution_phase != 'completed'):
            raise InvalidResource('Original computation needs a confirmed failure')
        activity = await self.store.execution_activity(request.owner_id, request.task_id, request.run_id)
        if activity['unresolved'] and not (stopped_unknown
                and set(activity['unresolved_execution_ids']) == {request.execution_id}):
            raise InvalidResource('Original executions must be reconciled before correction')
        metadata = await self.store.environment(key, config_hash=saved['environment'].get('config_hash'))
        if metadata is None or metadata.get('status') in {'stopped','released'}:
            raise InvalidResource('Pinned execution environment is unavailable')
        config = self._run_config(metadata)
        original_environment = {k: v for k, v in saved['environment'].items()
            if k not in {'completion_digest', 'tool_calls'}}
        if metadata['config'] != config.model_dump(mode='json') or original_environment != {'run_key':key,'config_hash':metadata['config_hash']}:
            raise InvalidResource('Original execution environment identity changed')
        view, _ = await original_execution_approval(self.store, request)
        grant = view.scope.grant(request.step_id)
        if stopped_unknown and (grant.execution_domain != 'offline' or grant.tool_refs or grant.service_refs
                or grant.external_refs or grant.external_grant is not None or grant.public_fetch is not None
                or saved['environment'].get('tool_calls') or result.contract_report):
            raise InvalidResource('Unknown Tool/MCP/network effects must be reconciled independently')
        state = await self.store.load(key)
        history = [r for r in state.get('executions', ()) if r['request'].get('step_id') == request.step_id
                   and r['request'].get('plan_revision') == request.plan_revision]
        from execution_steps import stopped_unknown_dispositions
        disposed = stopped_unknown_dispositions(state)
        if not history or (history[-1]['request']['execution_id'] != request.execution_id
                and not (stopped_unknown and request.execution_id in disposed)):
            raise InvalidResource('Original failure is no longer the current execution')
        from execution_steps import is_file_recovery
        if (metadata.get('scoped_mcp_credentials') or request.step_context is None
                or any(not is_file_recovery(k,a) for k,a in request.step_context.recovery_inputs.items())):
            raise InvalidResource('Tool/MCP or legacy side effects are outside Docker code repair')
        if grant.tool_refs or grant.service_refs:
            if grant.tool_calls is None:
                raise InvalidResource('Correcting this Tool step requires a verified Tool policy')
            from agent_types import ExecutionRequest
            from docker_tools import bounded_limits, policy_tools, tool_policy

            policy = tool_policy(request)
            if policy != grant.tool_calls:
                raise InvalidResource('Original Tool policy differs from the current approval')
            tools = policy_tools(request, metadata)
            allow_local_calls = (policy.protocol == TOOL_CALLS_V2
                and request.capability_authority == view.approval_ref.model_dump(mode='json')
                and not grant.service_refs)
            if any(entry.get('committed') and entry.get('step_id') == request.step_id
                    and entry.get('signature') == request.step_context.signature
                    for entry in metadata['steps'].values()):
                raise InvalidResource('An already committed Step cannot be automatically recomputed')
            for raw in await self.store.execution_requests(request.owner_id, request.task_id, request.run_id):
                if raw['step_id'] != request.step_id:
                    continue
                original = ExecutionRequest.model_validate(raw)
                prior = saved if original == request else await self.store.get_execution(original)
                observed = (prior or {}).get('result') or {}
                calls = (observed.get('contract_report') or {}).get('calls')
                reserved = (prior or {}).get('environment', {}).get('tool_calls', ())
                if not reserved and (calls == [] or observed.get('submission_state') == 'not_submitted'):
                    continue
                if not (allow_local_calls and reserved and tool_policy(original) == policy
                        and original.step_context is not None and original.step_context.signature == request.step_context.signature):
                    raise InvalidResource('Earlier Tool execution lacks safe offline replay evidence')
                await self._verify_completed_tool_workers(original, prior, metadata)
            config = DockerEnvironment.model_validate(bounded_limits(metadata['config'], policy, tools))
        elif saved['environment'].get('tool_calls'):
            raise InvalidResource('Original execution contains Tool calls outside the current approval')
        if request.input_admission is None or view.scope.input_policy is None or request.input_admission.policy_digest != view.scope.input_policy.digest or request.input_admission.code_digest != digest(request.code):
            raise InvalidResource('Original B2 admission identity is missing or changed')
        await self.verify_dependency_execution(request, metadata, original=True)
        logs = [a for a in result.artifacts if a.role == 'log' and a.original.filename == 'attempt-isolation.json']
        if len(logs) != 1 or logs[0].execution_id != request.execution_id:
            raise InvalidResource('Original isolation receipt is missing or ambiguous')
        await self.artifacts.verify(logs[0], owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id)
        source = await self.storage.verify(logs[0].original, owner_id=request.owner_id)
        evidence = json.loads(await asyncio.to_thread(source.read_text, encoding='utf-8'))
        if unsubmitted and evidence.get('business_dispatch_attempted') is not False:
            raise InvalidResource('Original business non-submission is not independently proven')
        info, terminal = evidence['inspect'], evidence['terminal_state']
        if (evidence['protocol'] != 'docker-attempt/v1' or evidence['request_digest'] != fingerprint(request)
                or evidence['execution_id'] != request.execution_id or evidence['identity'] != fingerprint([key,request.execution_id])
                or evidence.get('stop_confirmed') is not True or terminal['Running'] or terminal['Pid'] != 0
                or terminal.get('Status') != 'exited' or not terminal.get('FinishedAt')
                or info['Id'] != evidence['container_id'] or info['Image'] != metadata.get('execution_image',self.image_identities[config.id])['image_id']
                or info['Config']['Labels'].get('bioagent.attempt') != evidence['identity'] or info['Config']['User'] != config.user):
            raise InvalidResource('Original isolation/stop/image evidence does not match')
        hc = info['HostConfig']
        from public_fetch import request_grant, inspect_network
        fetch = request_grant(request) if request.execution_domain=='public_fetch' else None
        inspect_network(info,fetch)
        if fetch is not None:
            if evidence.get('public_fetch') != fetch.model_dump(mode='json'):
                raise InvalidResource('Original public execution proof changed')
            await self._verify_public_policy(request)
        security = hc.get('SecurityOpt') or []
        if (not hc['ReadonlyRootfs'] or hc.get('Privileged') or hc.get('CapAdd')
                or 'ALL' not in hc['CapDrop'] or hc.get('PidMode') == 'host' or hc.get('IpcMode') == 'host'
                or hc.get('Devices') or hc.get('PortBindings') or hc['Memory'] != config.memory_bytes
                or hc['MemorySwap'] != config.memory_bytes or hc['PidsLimit'] != config.pids
                or hc['NanoCpus'] != int(config.cpus*10**9) or hc.get('RestartPolicy',{}).get('Name') not in {'no',''}
                or 'seccomp=builtin' not in security or not any(x.startswith('no-new-privileges') for x in security)):
            raise InvalidResource('Original sandbox restrictions are not sufficient')
        host = self.host_root / directory(self,request).relative_to(self.root)
        mounts = info['Mounts']
        expected = {'/inputs':str(host/'inputs'), '/bioagent':str(host/'control')}
        if len(mounts) != 2 or {m['Destination'] for m in mounts} != set(expected) or any(
                m['Type'] != 'bind' or m['RW'] or m['Source'] != expected[m['Destination']] or m.get('Propagation') != 'rprivate' for m in mounts):
            raise InvalidResource('Original mount set exposes unapproved mutable storage')
        uid,gid = config.user.split(':')
        expected_tmpfs = {'/workspace':f'rw,nosuid,nodev,size={config.max_workspace_bytes},nr_inodes={config.max_files+64},uid={uid},gid={gid},mode=0700',
            '/tmp':f'rw,nosuid,nodev,size={min(config.memory_bytes//4,512*1024**2)}'}
        if hc.get('Tmpfs') != expected_tmpfs:
            raise InvalidResource('Original private output quotas are not attested')
        actual = evidence['runtime_probe']
        quota,period = map(int, actual['cgroup']['cpu.max'].split())
        if (set(actual['status']['Uid'].split()) != {uid} or actual['status']['CapEff'] != '0000000000000000'
                or actual['status']['NoNewPrivs'] != '1' or actual['status']['Seccomp'] != '2'
                or int(actual['cgroup']['memory.max']) != config.memory_bytes or int(actual['cgroup']['pids.max']) != config.pids
                or abs(quota/period-config.cpus) > .001):
            raise InvalidResource('Original runtime isolation probe is insufficient')
        # A removed container is acceptable only with the immutable original
        # terminal proof above. A restarted original container is never safe.
        await self._confirm_original_attempt_stopped(evidence)
        for artifact in result.artifacts:
            await self.artifacts.verify(artifact, owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id)
        return metadata

    async def public_access_failure(self, request, result):
        """Verified current/historical public-download denial, never an ACL grant."""
        from public_fetch import request_grant, proxy_access_evidence
        from datetime import datetime
        from planning import fingerprint
        if request.execution_domain != 'public_fetch' or result.status != 'error':
            return None
        from agent_types import ExecutionResult
        from execution_steps import execution_facts
        saved = await self.store.get_execution(request)
        native = ExecutionResult.model_validate((saved or {}).get('result'))
        if execution_facts(native) != execution_facts(result):
            raise InvalidResource('Public failure differs from the original SQL execution')
        result = native  # Supplemental diagnostic archives never redefine SQL.
        grant = request_grant(request)
        if not grant.policy.dynamic or grant.spec.api_request is not None:
            return None  # Payload forwarding needs its exact API binding, not a host inference.
        await self._retry_evidence(request, result)
        artifact = next(a for a in result.artifacts if a.role == 'log'
                        and a.original.filename == 'attempt-isolation.json')
        source = await self.storage.verify(artifact.original, owner_id=request.owner_id)
        observation = json.loads(await asyncio.to_thread(source.read_text, encoding='utf-8'))
        facts = observation.get('public_proxy_evidence')
        if facts is None:
            # Old immutable receipts are not rewritten. The immutable dispatch
            # deadline and terminal time bound a read of the original proxy log.
            started = observation.get('public_transfer_started_at',
                observation['deadline'] - request.timeout_seconds - 45)
            finished = datetime.fromisoformat(observation['terminal_state']['FinishedAt'].replace('Z','+00:00')).timestamp()
            facts = await proxy_access_evidence(self, request, observation, started, finished)
        if not facts.get('denied_hosts'):
            return None
        return {**facts, 'original_urls':list(grant.spec.urls), 'source_execution_id':request.execution_id,
            'source_request_digest':fingerprint(request), 'source_result_digest':fingerprint(result),
            'isolation_artifact_id':artifact.id}

    async def _confirm_original_attempt_stopped(self, evidence):
        terminal = evidence['terminal_state']
        code, output, error = await self._cli('inspect', evidence['container_id'], check=False)
        if code:
            if not any(x in error.lower() for x in ('no such object','no such container')):
                raise InvalidResource('Original container state cannot be verified')
        else:
            live = json.loads(output)[0]
            if live['Id'] != evidence['container_id'] or live['Image'] != evidence['inspect']['Image'] or live['State']['Running'] or live['State']['Pid'] != 0 or live['State']['FinishedAt'] != terminal['FinishedAt']:
                raise InvalidResource('Original execution domain is active or has changed')

    async def _verify_completed_tool_workers(self, request, saved, metadata):
        """Replay only settled v2 calls with SQL-bound private worker snapshots."""
        from docker_attempt import load_completion, snapshot_manifest
        from docker_tools import policy_tools, verify_policy_completion
        from capability_contracts import isolated_python_tool

        folder, completion, environment = load_completion(self, request, saved)
        isolation = completion['isolation']
        if (completion['protocol'] != 'docker-completion/v1' or environment['config_hash'] != metadata['config_hash']
                or not isolation['stop_confirmed'] or not isolation['writers_finished']
                or saved['result']['status'] not in {'success', 'error'}
                or any(call['state'] != 'returned_valid' for call in environment['tool_calls'])
                or any(not isolated_python_tool(tool) for tool in policy_tools(request, metadata))
                or snapshot_manifest(folder/'snapshot', metadata['config']) != completion['manifest']):
            raise InvalidResource('Original isolated Tool completion is not safe to repeat')
        await verify_policy_completion(self, request, metadata, completion, saved)
        await self._confirm_original_attempt_stopped(isolation)
        for worker in isolation['tool_workers']:
            proof = worker['isolation']
            host = proof['inspect']['HostConfig']
            if (host['NetworkMode'] != 'none' or not host['ReadonlyRootfs'] or host.get('Privileged')
                    or {mount['Destination'] for mount in proof['inspect']['Mounts']} != {'/inputs', '/bioagent'}
                    or any(mount['RW'] for mount in proof['inspect']['Mounts'])):
                raise InvalidResource('Original Tool worker was not offline and private')
            await self._confirm_original_attempt_stopped(proof)

    async def verify_stopped_unknown_dispositions(self, request):
        from execution_steps import stopped_unknown_dispositions
        from agent_types import ExecutionRequest
        from resources import ResourceNotFound
        try:
            state = await self.store.load(scope_key(request.owner_id,request.task_id,request.run_id))
        except ResourceNotFound:
            return
        for op in stopped_unknown_dispositions(state).values():
            source = ExecutionRequest.model_validate(op['source_request'])
            original = await self.store.get_execution(source)
            if not original or fingerprint(original.get('result')) != op['source_result_digest']:
                raise InvalidResource('Original unknown receipt changed')
            await self._retry_evidence(source, ExecutionResult.model_validate(original['result']), stopped_unknown=True)

    async def assess_stopped_unknown(self, request, result):
        """Read-only evidence assessment, never a result reconciliation or replay grant."""
        from capability_types import DependencyPreparationBlocked
        from execution_steps import CorrectedExecutionRetryAssessment
        from resources import ResourceError
        try:
            await self._retry_evidence(request, result, stopped_unknown=True)
        except (OSError, ValueError, KeyError, TypeError, ResourceError, AgentNotConfigured, DependencyPreparationBlocked) as error:
            return CorrectedExecutionRetryAssessment(reason='Stopped unknown evidence unavailable: ' + str(error))
        return CorrectedExecutionRetryAssessment(stopped=True, risk_known=True, safe_to_repeat=False,
            safe_for_corrected_attempt=True,
            reason='Original result remains unknown; original SQL, stop, immutable inputs and private offline isolation verified')

    async def assess_retry(self, request, result):
        if result.status == 'unknown':
            from execution_steps import stopped_unknown_dispositions, CorrectedExecutionRetryAssessment
            state = await self.store.load(scope_key(request.owner_id,request.task_id,request.run_id))
            if request.execution_id in stopped_unknown_dispositions(state):
                return await self.assess_stopped_unknown(request, result)
            return CorrectedExecutionRetryAssessment(reason='Unknown outcome has no authorized effect disposition')
        from capability_types import DependencyPreparationBlocked
        from execution_steps import CorrectedExecutionRetryAssessment
        from resources import ResourceError
        try:
            await self._retry_evidence(request, result)
        except (OSError, ValueError, KeyError, TypeError, ResourceError, AgentNotConfigured, DependencyPreparationBlocked) as error:
            return CorrectedExecutionRetryAssessment(reason='Docker retry evidence unavailable: '+str(error))
        return CorrectedExecutionRetryAssessment(stopped=True, risk_known=True, safe_to_repeat=False,
            safe_for_corrected_attempt=True, reason='SQL-anchored private offline container, immutable outputs and confirmed terminal domain; corrected code requires fresh admission')

    async def inspect_image(self, config):
        _, output, _ = await self._cli('image', 'inspect', config.image)
        info = json.loads(output)[0]
        if info['Os'] != 'linux' or not info['Id'].startswith('sha256:'):
            raise InvalidResource('Docker dependency environment requires a Linux image')
        if info.get('Config', {}).get('Volumes'):
            raise InvalidResource('Verified dependency images cannot declare writable volumes')
        return {'reference': config.image, 'image_id': info['Id'], 'os': info['Os'], 'architecture': info['Architecture']}

    def _run_config(self, metadata):
        """Recover the configured template from original run metadata, never defaults."""
        supplied = DockerEnvironment.model_validate(metadata['config'])
        config = self.environments.get(supplied.id)
        if config is None or supplied != config:
            raise InvalidResource('Pinned run template configuration changed')
        return config

    async def image_probe(self, config, requirements, *, expected=None):
        from capability_types import DependencyPreparationBlocked
        from package_installation import DOCKER_IMAGE_PROBE, PYTHON_PROBE, R_PROBE
        before = await self.inspect_image(config)
        pinned = expected or self.image_identities.get(config.id)
        if pinned != before:
            raise DependencyPreparationBlocked('Pinned Docker image identity changed; verify the environment again')
        name = 'bioagent-environment-' + uuid4().hex
        try:
            _, output, _ = await self._cli('run', '--pull=never', '--name', name, '--network=none', '--read-only',
                '--cap-drop=ALL', '--security-opt=no-new-privileges', '--security-opt=seccomp=builtin',
                '--user', config.user, '--memory=4294967296', '--memory-swap=4294967296', '--cpus=1', '--pids-limit=64',
                '--tmpfs', '/tmp:rw,nosuid,nodev,size=67108864', '--env=HOME=/tmp', '--entrypoint=python', before['image_id'],
                '-I', '-c', DOCKER_IMAGE_PROBE, json.dumps([p.model_dump(mode='json') for p in requirements]),
                PYTHON_PROBE, R_PROBE, timeout=40)
            facts = json.loads(output)
            if await self.inspect_image(config) != before:
                raise DependencyPreparationBlocked('Docker image identity changed during verification')
            if not hasattr(self,'image_runtime'):
                self.image_runtime={}
            if before == self.image_identities.get(config.id):
                self.image_runtime[config.id]=facts['runtime']
            return {**facts, 'image': before}
        finally:
            await self._cli('rm', '-f', name, check=False)

    async def verify_dependency_execution(self, request, metadata, container_info=None, *, original=False):
        if request.environment_binding_digest is not None:
            if self.environment_manager_options is None:
                raise InvalidResource('EnvironmentManager execution is disabled in operator configuration')
            from capability_authorization import approved_plan_view, verify_current_scope
            from environment_authorization import verify_environment_request
            from environment_backend import verify_prepared_image
            if original:
                from capability_authorization import original_execution_approval
                from environment_authorization import verify_environment_receipt
                view, state = await original_execution_approval(self.store, request)
                verify_environment_receipt(request, view.scope, state.get('dependency_receipt', {}),
                    metadata=metadata, container_info=container_info)
            else:
                view = await approved_plan_view(self.store, scope_key(request.owner_id,request.task_id,request.run_id))
                await verify_current_scope(self.store, self.resource_repository, request)
                await verify_environment_request(self.store, request, view.scope, metadata=metadata, container_info=container_info)
                state = await self.store.load(scope_key(request.owner_id,request.task_id,request.run_id))
            from environment_agent import check_environment_language
            check_environment_language(state['dependency_receipt'],request.language)
            if self._run_config(metadata).id != state['dependency_receipt']['environment']['template_id']:
                raise InvalidResource('Run metadata selected another environment template')
            await verify_prepared_image(self, state['dependency_receipt'])
            from environment_contracts import EnvironmentLockfile, package_key
            lock=EnvironmentLockfile.model_validate(state['dependency_receipt']['environment']['lock'])
            packages={p.key:p for p in lock.packages}
            step=next(s for s in view.plan.draft.steps if s.id==request.step_id)
            for identifier in step.dependency_ids:
                language,separator,name=identifier.partition(':')
                if separator and language in {'python','r','conda','cli'} and package_key(language,name) not in packages:
                    raise InvalidResource('Approved step package is absent from the environment lock')
            from resources import UserContext
            for ref in view.scope.grant(request.step_id).software_refs:
                record=await self.resource_repository.get(UserContext(user_id=request.owner_id),ref.id,revision=ref.revision)
                if record.definition.package_name:
                    language='r' if record.definition.environment_id in {'r','local-r','seurat-pilot'} else 'python'
                    package=packages.get(package_key(language,record.definition.package_name))
                    if package is None or (ref.version is not None and package.version!=ref.version):
                        raise InvalidResource('Approved software revision differs from environment lock')
            return
        raise InvalidResource('Historical execution requests require reconciliation; an approved environment Binding is required')

    def _directory(self, key):
        path = (self.root / key).resolve()
        if path == self.root or not path.is_relative_to(self.root):
            raise InvalidResource("Execution directory escaped the configured root")
        return path

    @staticmethod
    def _check_workspace_identity(config):
        # The API control and compute worker both prepare/read 0700 workspaces.
        # Non-root controllers cannot chown them to a different container user.
        geteuid = getattr(os, "geteuid", None)
        if geteuid is not None and geteuid() != 0:
            identity = (int(value) for value in config.user.split(":"))
            if tuple(identity) != (geteuid(), os.getegid()):
                raise AgentNotConfigured(
                    "Execution UID/GID must match the non-root controller; "
                    "align the API/compute images, environment user and shared directory ownership"
                )

    async def _cli(self, *arguments, timeout=30, check=True):
        process = await asyncio.create_subprocess_exec(self.docker, *arguments,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout)
        except BaseException:
            if process.returncode is None:
                process.kill()
                await process.wait()
            raise
        if check and process.returncode:
            raise AgentNotConfigured("Docker operation failed: " + stderr.decode(errors="replace")[-2000:])
        return process.returncode, stdout.decode(errors="replace"), stderr.decode(errors="replace")

    async def prepare_run(self, *, owner_id, task_id, run_id, binding_revision, resources, skills,
                          required_environment_ids: tuple[str, ...] | None = None):
        key = scope_key(owner_id, task_id, run_id)
        if required_environment_ids is None:
            requested = {record.definition.environment_id for record in resources if isinstance(record.definition, SoftwareDefinition)}
            for skill in skills:
                requested.update(skill.package.environment_ids)
        else:
            requested = set(required_environment_ids)
        from capability_authorization import approved_plan_view
        from environment_backend import verify_prepared_image
        saved = await self.store.load(key)
        receipt = saved.get('dependency_receipt', {})
        if not receipt.get('environment'):
            raise InvalidResource('An approved formal environment is required before preparing a run')
        view = await approved_plan_view(self.store, key)
        external_ids = {ref.id for grant in view.scope.grants for ref in grant.external_refs}
        if external_ids:
            resources = [record for record in resources if record.id not in external_ids]
        environment_binding = await verify_prepared_image(self, receipt)
        if view.scope.prepared is None or view.scope.prepared.environment_binding != environment_binding:
            raise InvalidResource('Prepared environment is not SQL-approved')
        config = self.environments[receipt['environment']['template_id']]
        if not requested <= {config.id, *config.compatible_environment_ids}:
            raise InvalidResource('Approved environment template does not cover requested environments')
        execution_image = environment_binding.image.model_dump(mode='json')
        self._check_workspace_identity(config)
        signature = fingerprint({"config": config.model_dump(mode="json"), "binding": binding_revision,
                                 "resources": [(item.id, item.revision) for item in resources],
                                 "skills": [(item.resource_id, item.revision) for item in skills]})
        if environment_binding is not None:
            signature = fingerprint({'legacy_config':signature, 'environment_binding':environment_binding.digest})
        metadata = await self.store.environment(key, config_hash=signature,
            **({'binding_digest':environment_binding.digest} if environment_binding is not None else {}))
        if metadata is not None:
            return
        if environment_binding is not None:
            for previous in await self.store.environment_history(key):
                await self._verify_retired_environment(key, previous)
        directory = self._directory(key)
        workspace, control, inputs = directory / "workspace", directory / "control", directory / "inputs"
        if environment_binding is not None and config.attempt_isolation:
            # Published controls are read-only. A later approved environment
            # receives its own controls instead of overwriting the old manifest.
            control = control / environment_binding.digest
        await asyncio.to_thread(lambda: [path.mkdir(parents=True, exist_ok=True) for path in (workspace, control, inputs)])
        await asyncio.to_thread(control.chmod, 0o755)
        await asyncio.to_thread(inputs.chmod, 0o755)
        if os.name == "posix":
            uid, gid = (int(part) for part in config.user.split(":"))
            if (workspace.stat().st_uid, workspace.stat().st_gid) != (uid, gid):
                await asyncio.to_thread(os.chown, workspace, uid, gid)
            await asyncio.to_thread(workspace.chmod, 0o700)
        mounts, data_locations = {}, {}
        for record in resources:
            definition = record.definition
            artifact = getattr(definition, "artifact", None) if isinstance(definition, DataDefinition) else None
            if record.kind == ResourceKind.TOOL and definition.binding.backend == "python":
                artifact = definition.binding.artifact
            if artifact is not None:
                source = await self.storage.verify(artifact, owner_id=record.owner_id)
                suffix = ".py" if record.kind == ResourceKind.TOOL else Path(artifact.filename).suffix
                if not suffix[1:].isalnum() or len(suffix) > 20:
                    suffix = ".bin"
                target = inputs / (fingerprint([record.id, record.revision, artifact.sha256]) + suffix)
                if target.exists():
                    with target.open('rb') as stream:
                        if hashlib.file_digest(stream,'sha256').hexdigest() != artifact.sha256:
                            raise InvalidResource('Pinned input copy changed after publication')
                else:
                    await asyncio.to_thread(shutil.copyfile, source, target)
                await asyncio.to_thread(target.chmod, 0o444)
                location = "/inputs/" + target.name
                mounts[record.owner_id + ":" + artifact.key] = location
                data_locations[record.id] = location
        skill_locations = {}
        for activation in skills:
            source = await self.storage.verify(activation.artifact, owner_id=activation.owner_id)
            files = await asyncio.to_thread(lambda p=source: package_files(p.read_bytes()))
            skill_key = fingerprint(activation.resource_id)
            package_root = control / "skills" / skill_key
            for name, content in files.items():
                target = (package_root / name).resolve()
                if not target.is_relative_to(package_root.resolve()):
                    raise InvalidResource("Skill package path escaped its mount")
                await asyncio.to_thread(target.parent.mkdir, parents=True, exist_ok=True)
                await asyncio.to_thread(target.write_bytes, content)
                await asyncio.to_thread(target.chmod, 0o444)
                for ancestor in (package_root, *target.parent.parents):
                    if ancestor.is_relative_to(control) and ancestor != control:
                        await asyncio.to_thread(ancestor.chmod, 0o755)
            skill_locations[activation.resource_id] = "/bioagent/skills/" + skill_key
        manifest = {"owner_id": owner_id, "task_id": task_id, "run_id": run_id, "binding_revision": binding_revision,
                    "resources": [item.model_dump(mode="json") for item in resources], "mounts": mounts,
                    "skill_locations": skill_locations, "data_locations": data_locations,
                    "credential_provider_module": config.credential_provider_module or
                        ("mcp_credentials" if self.credential_provider is not None else None)}
        if config.tool_reexecution_policies:
            manifest['tool_reexecution_policies'] = [policy.model_dump(mode='json')
                for policy in config.tool_reexecution_policies]
        if any(getattr(record.definition, "output_schema", None) is not None
               and getattr(getattr(record.definition, "binding", None), "backend", None) == "python" for record in resources):
            manifest["tool_output_contract_protocol"] = OUTPUT_CONTRACT_PROTOCOL
        await asyncio.to_thread((control / "manifest.json").write_text, json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        await asyncio.to_thread(shutil.copyfile, Path(__file__).with_name("execution_driver.py"), control / "driver.py")
        for path in (control / "manifest.json", control / "driver.py"):
            await asyncio.to_thread(path.chmod, 0o444)
        container_key = fingerprint([key,environment_binding.digest]) if environment_binding is not None else key
        metadata = {"container": "bioagent-" + container_key[:40], "config": config.model_dump(mode="json"),
                    "config_hash": signature, "manifest": manifest, "status": "prepared", "kernels": [], "had_execution": False,
                    "steps": {}, "active_session": None,
                    "scoped_mcp_credentials": self.credential_provider is not None
                        and config.credential_provider_module in {None, "mcp_credentials"}}
        if self.dependency_preparation is not None or environment_binding is not None:
            metadata['execution_image'] = execution_image
        if environment_binding is not None:
            metadata['environment_binding_digest'] = environment_binding.digest
        await self.store.environment(key, config_hash=signature, metadata=metadata)

    async def _verify_retired_environment(self, key, metadata):
        """A new approved slot never changes an old execution or its repair rights."""
        if not metadata['config'].get('attempt_isolation') or metadata.get('kernels'):
            raise ConcurrentUpdate('Retire the original execution domain before switching environments')
        manifest = metadata['manifest']
        activity = await self.store.execution_activity(manifest['owner_id'],manifest['task_id'],manifest['run_id'])
        if activity['unresolved']:
            raise ConcurrentUpdate('Original executions are still running or unresolved')
        from docker_attempt import directory
        from agent_types import ExecutionRecord
        for step in metadata.get('steps',{}).values():
            for raw in step.get('isolated_records',()):
                record = ExecutionRecord.model_validate(raw)
                saved = await self.store.get_execution(record.request)
                if not saved or saved['result'] != record.result.model_dump(mode='json') or saved['environment'].get('config_hash') != metadata['config_hash']:
                    raise ConcurrentUpdate('Original execution receipt or environment changed')
                path = directory(self,record.request)/'computation.json'
                if not path.is_file():
                    raise ConcurrentUpdate('Original writer/stop evidence is unavailable')
                completion = json.loads(await asyncio.to_thread(path.read_text))
                from capability_contracts import digest
                if digest(completion) != saved['environment'].get('completion_digest'):
                    raise ConcurrentUpdate('Original terminal evidence differs from SQL')
                isolation = completion['isolation']
                terminal = isolation.get('terminal_state',{})
                if (not isolation.get('stop_confirmed') or not isolation.get('writers_finished')
                        or terminal.get('Running') is not False or terminal.get('Pid') != 0
                        or isolation['expected_image_id'] != metadata['execution_image']['image_id']):
                    raise ConcurrentUpdate('Original execution lacks confirmed writer convergence and stop')
                code, output, error = await self._cli('inspect',isolation['container_id'],check=False)
                if code:
                    if not any(v in error.lower() for v in ('no such object','no such container')):
                        raise ConcurrentUpdate('Original domain stop cannot be verified')
                else:
                    actual=json.loads(output)[0]
                    if actual['Id'] != isolation['container_id'] or actual['Image'] != metadata['execution_image']['image_id'] or actual['State']['Running'] or actual['State']['Pid'] != 0 or actual['State']['FinishedAt'] != terminal['FinishedAt']:
                        raise ConcurrentUpdate('Original execution domain is active or changed')

    async def check_ready(self):
        """Read-only Docker/image checks. Never pulls an image or starts a container."""
        for config in self.environments.values():
            self._check_workspace_identity(config)
        await self._cli("info", "--format", "{{.ServerVersion}}")
        for config in self.environments.values():
            await self._cli("image", "inspect", config.image, "--format", "{{.Id}}")
            if config.image_dependencies:
                actual = await self.inspect_image(config)
                if config.id in self.image_identities and self.image_identities[config.id] != actual:
                    raise InvalidResource('Verified image changed; construct a new execution environment')
                self.image_identities[config.id] = actual

    async def prepare_step(self, *, owner_id, task_id, run_id, context, parameters, resource_ids=()):
        context = StepExecutionContext.model_validate(context)
        key = scope_key(owner_id, task_id, run_id)
        metadata = await self.store.environment(key)
        if metadata is None:
            raise AgentNotConfigured("Prepare the run before preparing a step")
        if metadata.get("had_execution") and "steps" not in metadata:
            raise ConcurrentUpdate("Legacy live Kernel requires explicit reconstruction for step sessions")
        session_id = fingerprint([context.step_id, context.signature, context.attempt, metadata.get("generation", 0)])
        steps = metadata.setdefault("steps", {})
        if session_id in steps:
            if steps[session_id].get("context") != context.model_dump(mode="json") or steps[session_id]["parameters"] != parameters:
                raise ConcurrentUpdate("Step session inputs or parameters changed")
            metadata["active_session"] = session_id
            await self.store.update_environment(key, metadata)
            return steps[session_id]
        previous = metadata.get("active_session")
        if previous and previous != session_id:
            await self._close_session(metadata, previous)
        records = {r["id"]: r for r in metadata["manifest"]["resources"]}
        external_records = []
        if set(resource_ids) - records.keys():
            from capability_authorization import approved_plan_view
            from capability_contracts import ResourceRef
            from resources import UserContext

            view = await approved_plan_view(self.store, key)
            for ref in view.scope.grant(context.step_id).external_refs:
                record = await self.resource_repository.get(UserContext(user_id=owner_id), ref.id, revision=ref.revision)
                if ResourceRef.from_record(record) != ref or not record.enabled:
                    raise ConcurrentUpdate('Approved external resource changed before preparing the step')
                raw = record.model_dump(mode='json')
                records[record.id] = raw
                external_records.append(raw)
        if not set(resource_ids) <= records.keys():
            raise InvalidResource("Step references resources outside this run")
        directory = self._directory(key)
        relative = Path("steps") / context.step_id / f"attempt-{context.attempt}-{session_id[:16]}"
        work = directory / "workspace" / relative
        config = DockerEnvironment.model_validate(metadata["config"])
        self._check_workspace_identity(config)
        def create_work():
            work.mkdir(parents=True, exist_ok=True)
            folders = (directory / "workspace" / "steps", work.parent, work)
            for folder in folders:
                if os.name == "posix":
                    uid, gid = (int(value) for value in config.user.split(":"))
                    if (folder.stat().st_uid, folder.stat().st_gid) != (uid, gid):
                        os.chown(folder, uid, gid)
                folder.chmod(0o700)
        await asyncio.to_thread(create_work)
        inputs = {}
        api_request = None
        if context.inputs:
            from capability_authorization import approved_plan_view
            view = await approved_plan_view(self.store, key)
            public = view.scope.grant(context.step_id).public_fetch
            api_request = public.spec.api_request if public else None
        for source_step, artifacts in context.inputs.items():
            locations = []
            for artifact in artifacts:
                await self.artifacts.verify(artifact, owner_id=owner_id, task_id=task_id, run_id=run_id)
                source = await self.storage.verify(artifact.original, owner_id=owner_id)
                if api_request:
                    binding = api_request.input
                    if source_step != binding.source_step or artifact.original.filename != binding.filename or len(artifacts) != 1:
                        raise InvalidResource('Only the authorized API payload artifact may enter the networked step')
                    if source.stat().st_size > 1_048_576:
                        raise InvalidResource('API payload exceeds its explicit transfer limit')
                    from public_fetch import validate_api_payload
                    validate_api_payload(await asyncio.to_thread(source.read_text, encoding='utf-8'), binding)
                name = fingerprint([artifact.id, artifact.original.sha256]) + "/" + Path(artifact.original.filename).name
                target = directory / "inputs" / "upstream" / name
                await asyncio.to_thread(target.parent.mkdir, parents=True, exist_ok=True)
                await asyncio.to_thread(target.parent.chmod, 0o755)
                await asyncio.to_thread(target.parent.parent.chmod, 0o755)
                if not target.exists():
                    await asyncio.to_thread(shutil.copyfile, source, target)
                    await asyncio.to_thread(target.chmod, 0o444)
                def verify_copy(p=target, expected=artifact.original.sha256):
                    with p.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                            raise InvalidResource("Upstream input changed while preparing the step")
                await asyncio.to_thread(verify_copy)
                locations.append({"artifact_id": artifact.id, "sha256": artifact.original.sha256,
                    "filename": artifact.title or artifact.original.filename, "location": "/inputs/upstream/" + name})
            inputs[source_step] = locations
        recovery_inputs, file_inputs = {}, {}
        from execution_steps import is_file_recovery, artifact_file_location
        for call_id, artifact in context.recovery_inputs.items():
            if len(call_id) != 32 or any(c not in "0123456789abcdef" for c in call_id):
                raise InvalidResource("Invalid recovery call ID")
            await self.artifacts.verify(artifact, owner_id=owner_id, task_id=task_id, run_id=run_id)
            source = await self.storage.verify(artifact.original, owner_id=owner_id)
            ordinary_file = is_file_recovery(call_id, artifact)
            name = Path(artifact_file_location(artifact)).name if ordinary_file else fingerprint([artifact.id, artifact.original.sha256]) + ".json"
            target = directory / "inputs" / "recovery" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.parent.chmod(0o755)
            await asyncio.to_thread(shutil.copyfile, source, target)
            with target.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != artifact.original.sha256:
                    raise InvalidResource("Recovery result changed during staging")
            target.chmod(0o444)
            (file_inputs if ordinary_file else recovery_inputs)[call_id] = "/inputs/recovery/" + name
        entry = {"session_id": session_id, "step_id": context.step_id, "attempt": context.attempt,
            "context": context.model_dump(mode="json"),
            "signature": context.signature, "workspace": "/workspace/" + relative.as_posix(),
            "parameters": parameters, "inputs": inputs, "recovery_inputs": recovery_inputs, "file_recovery_inputs":file_inputs,
            "resources": [{"id": r["id"], "revision": r["revision"], "name": r["definition"]["name"],
                           "version": r["definition"].get("version"),
                           "sha256": r["definition"].get("artifact", {}).get("sha256")}
                          for r in records.values() if r["id"] in resource_ids], "committed": False}
        if external_records:
            entry['external_resource_records'] = external_records
        steps[session_id] = entry
        metadata["active_session"] = session_id
        await self.store.update_environment(key, metadata)
        return entry

    async def _close_session(self, metadata, session_id):
        keys = [item for item in metadata["kernels"] if item.startswith(session_id + ":")]
        if not keys:
            return
        await self._cli("exec", metadata["container"], "python", "/bioagent/driver.py", "--close-session", session_id)
        metadata["kernels"] = [item for item in metadata["kernels"] if item not in keys]

    async def suspend_step(self, *, owner_id, task_id, run_id, context):
        """Results are already durable: free the Kernel before a human result review."""
        key = scope_key(owner_id, task_id, run_id)
        metadata = await self.store.environment(key)
        if metadata is None:
            return
        session_id = fingerprint([context.step_id, context.signature, context.attempt, metadata.get("generation", 0)])
        await self._close_session(metadata, session_id)
        await self.store.update_environment(key, metadata)

    commit_step_idempotent = True

    async def commit_step(self, *, owner_id, task_id, run_id, context, records):
        key = scope_key(owner_id, task_id, run_id)
        metadata = await self.store.environment(key)
        if metadata is None:
            raise AgentNotConfigured("Run environment is missing")
        session_id = fingerprint([context.step_id, context.signature, context.attempt, metadata.get("generation", 0)])
        entry = metadata.get("steps", {}).get(session_id)
        if entry is None or not records or records[-1].result.status != "success":
            raise InvalidResource("Only a successfully executed current attempt can be committed")
        for record in records:
            if record.request.step_context != context:
                raise ConcurrentUpdate("Commit includes a receipt from another attempt")
            for artifact in record.result.artifacts:
                await self.artifacts.verify(artifact, owner_id=owner_id, task_id=task_id, run_id=run_id)
        await self._close_session(metadata, session_id)
        from execution_steps import latest_artifacts

        entry.update(committed=True, execution_ids=[r.request.execution_id for r in records],
                     outputs=[a.model_dump(mode="json") for a in latest_artifacts(records) if a.role not in {"log", "raw"}])
        await self.store.update_environment(key, metadata)

    async def _ensure_container(self, key, metadata):
        if metadata['config'].get('attempt_isolation'):
            raise AgentNotConfigured('Run containers are disabled for isolated attempts')
        config = DockerEnvironment.model_validate(metadata["config"])
        name = metadata["container"]
        code, out, _ = await self._cli("inspect", name, check=False)
        if not code:
            info = json.loads(out)[0]
            if info.get("Config", {}).get("Labels", {}).get("bioagent.run") != key:
                raise ConcurrentUpdate("Container does not belong to this run")
            if not info["State"]["Running"]:
                raise ConcurrentUpdate("Execution environment was stopped; explicit reconstruction is required")
            return
        if metadata["had_execution"] or metadata["status"] != "prepared":
            raise ConcurrentUpdate("Execution environment was lost; do not silently replay old code")
        directory = self.host_root / key
        args = ["run", "--pull", "never", "--detach", "--name", name, "--label", "bioagent.run=" + key, "--init", "--read-only",
                "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user", config.user,
                "--cpus", str(config.cpus), "--memory", str(config.memory_bytes), "--memory-swap", str(config.memory_bytes),
                "--pids-limit", str(config.pids), "--network", config.network,
                "--ulimit", f"fsize={config.max_file_bytes}:{config.max_file_bytes}",
                "--tmpfs", f"/tmp:rw,nosuid,nodev,size={min(config.memory_bytes // 4, 512 * 1024**2)}",
                "--mount", f"type=bind,source={directory / 'workspace'},target=/workspace",
                "--mount", f"type=bind,source={directory / 'control'},target=/bioagent,readonly",
                "--mount", f"type=bind,source={directory / 'inputs'},target=/inputs,readonly",
                "--workdir", "/workspace", "--env", "HOME=/tmp", "--env", "MPLBACKEND=Agg",
                "--env", f"OMP_NUM_THREADS={max(1, int(config.cpus))}",
                "--env", f"OPENBLAS_NUM_THREADS={max(1, int(config.cpus))}",
                "--env", f"MKL_NUM_THREADS={max(1, int(config.cpus))}",
                "--entrypoint", "sleep", config.image, "infinity"]
        if metadata.get("scoped_mcp_credentials"):
            args[-2:-2] = ["--mount", f"type=bind,source={directory / 'secrets'},target=/run/bioagent-secrets,readonly",
                            "--env", "BIOAGENT_MCP_CREDENTIALS_FILE=/run/bioagent-secrets/mcp.json"]
        await self._cli(*args)
        metadata["status"] = "running"
        await self.store.update_environment(key, metadata)

    async def describe(self, *, owner_id, task_id, run_id, binding_revision):
        metadata = await self.store.environment(scope_key(owner_id, task_id, run_id))
        if metadata is None or metadata["manifest"]["binding_revision"] != binding_revision:
            raise AgentNotConfigured("Prepare the pinned run environment before generating code")
        if metadata['config'].get('attempt_isolation'):
            packet = await self.store.capability_authority(scope_key(owner_id,task_id,run_id))
            policies = {grant['step_id']:grant['tool_calls'] for grant in packet['scope']['grants']
                if grant.get('tool_calls') is not None} if packet else {}
            bash = None
            current = metadata.get('steps', {}).get(metadata.get('active_session'), {})
            if (packet and current and not current.get('committed')
                    and 'bash' in (packet['scope'].get('input_policy') or {}).get('languages', ())):
                state = await self.store.load(scope_key(owner_id, task_id, run_id))
                runtimes = state.get('dependency_receipt', {}).get('environment', {}).get('lock', {}).get('runtimes', ())
                if any(runtime['language'] == 'bash' for runtime in runtimes):
                    from capability_authorization import approved_plan_view
                    from execution import admission_inputs, bash_input_keys
                    view = await approved_plan_view(self.store, scope_key(owner_id, task_id, run_id))
                    step = next(s for s in view.plan.draft.steps if s.id == current['step_id'])
                    # Read-only projection of the existing authoritative input
                    # resolver. No execution request or admission seal is issued.
                    preview = SimpleNamespace(owner_id=owner_id, task_id=task_id, run_id=run_id,
                        execution_id='', language='bash', step_id=step.id, binding_revision=binding_revision,
                        plan_revision=view.plan.revision, parameters=step.parameters,
                        step_context=StepExecutionContext.model_validate(current['context']))
                    namespace, _, _ = await admission_inputs(self.store, preview, view, self.resource_repository,
                        skill_storage=self.skill_input_storage)
                    bash = {'inputs': {'BIOAGENT_INPUT_' + str(i): list(path)
                                       for i, path in enumerate(bash_input_keys(namespace))},
                        'contract': 'Use the exact listed input variable in double quotes, e.g. "${BIOAGENT_INPUT_0}". '
                            'Literal echo/printf, cat/wc/head/tail/sort/uniq, tee/mkdir/touch and two-path cp are supported, '
                            'with pipelines and < > >>. Write declared outputs or scratch/. '
                            + ('Use approved Bash source within the runtime sandbox. No installation or permission changes; await all writers.'
                             if (packet['scope'].get('input_policy') or {}).get('ruleset') == 'docker-runtime/v3' else
                             'No assignments, other expansion, substitution, background jobs, installers or interpreters.')}
            return json.dumps({'environment': metadata['config']['id'], 'workspace': '/workspace',
                'protocol': 'Every analysis execution uses a new container and interpreter. No variables persist between analysis executions. Await all writers. Read committed upstream files through inputs and successful same-attempt files through inputs.previous. Older attempt files are available only when explicitly verified and injected through inputs.recovery. Follow approved_tool_calls below for bounded Python/R calls; without an explicit policy, only one exact Python call matching step parameters is available. MCP data is in structured_content alongside content/preview/artifact metadata; Python source and image-module Tools return native JSON. Local Python Tool workers have no shared variables or network; approved MCP calls go through the backend adapter and do not grant analysis code direct network access. Validated results are original execution Artifacts.',
                'tool_call_mode': sorted({p.get('protocol', 'codeact-tool-calls/v1') for p in policies.values()}) or ['legacy-exact'],
                'input_ruleset': (packet['scope'].get('input_policy') or {}).get('ruleset') if packet else None,
                'approved_tool_calls':policies,
                'bounded_tool_protocol':'Explicit approved_tool_calls permits Python/R named calls inside CodeAct conditions/loops. Each call is checked against current SQL identity, argument domain, resource bindings and any explicit count limit. Python Tools run in separate offline domains and return native JSON; MCP returns MCPResult JSON. Without this policy only the legacy single exact Python call is allowed.',
                'network': 'none', 'bash': bash,
                'current_step': metadata.get('steps', {}).get(metadata.get('active_session'), {}).get('step_id')})
        from capability_resolver import logical_input_catalog
        catalog = logical_input_catalog([ResourceRecord.model_validate(value) for value in metadata['manifest']['resources']])
        return json.dumps({"environment": metadata["config"]["id"], "workspace": "/workspace",
            "input_handles": {name: {"revision": ref.revision} for name, ref in catalog.items()},
            "current_step": {k: v for k, v in metadata.get("steps", {}).get(metadata.get("active_session"), {}).items()
                             if k not in {"context", "outputs"}},
            "data_locations": metadata["manifest"]["data_locations"], "skills": metadata["manifest"]["skill_locations"],
            "tools": {r["definition"]["name"]: "Python function: name(**kwargs); async: await name.ainvoke(**kwargs)"
                      for r in metadata["manifest"]["resources"] if r["definition"]["kind"] == "tool"},
            "protocol": "Python/R/Bash; variables persist only within the same step attempt. Cross-step inputs are files. "
                        "Historical attempts are audit records, never implicit inputs. Python and R have separate namespaces.",
            "network": metadata["config"]["network"],
            "live_sessions": metadata["kernels"],
            "deliverables": "Save files relative to current_step.workspace; use declared input locations. "
                            "Read DATA using Python inputs['handle'] or R inputs$handle. Never copy UUIDs into code. "
                            "Python inputs['handle'] and parameters['name']; R inputs$handle and parameters$name. "
                            "Upstream files use inputs['step_id']['filename'] / inputs$step_id[['filename']]; "
                            "read only supplied bindings and write declared output filenames or scratch/. No legacy resource dictionaries. "
                            "Bash: BIOAGENT_EXECUTION_REQUEST JSON. Code, parameters and receipts are retained."}, ensure_ascii=False)

    async def assess(self, decision, plan, *, owner_id, task_id, run_id):
        # Container limits guarantee read-only inputs/isolated writes, not semantics of remote operations.
        # Network-enabled runs require concrete code approval; no AST claim of perfect side-effect detection.
        metadata = await self.store.environment(scope_key(owner_id, task_id, run_id))
        if metadata is None:
            raise AgentNotConfigured("Execution environment is not prepared")
        if metadata["config"]["network"] != "none":
            return ("Network-enabled execution may send data or change external state",)
        return ()

    async def execute(self, request):
        from capability_authorization import independently_authorize
        from execution import record_preflight_rejection
        try:
            await self.verify_stopped_unknown_dispositions(request)
            await independently_authorize(self, request)
        except Exception as error:
            return await record_preflight_rejection(self.store, request, error, code=getattr(error, 'code', 'authorization_rejected'))
        key = scope_key(request.owner_id, request.task_id, request.run_id)
        async with self.store.lease(scope_key("@execution-session", key)):
            async with self.store.lease(self.store.receipt_key(request)):
                result = await self._execute(request)
                # SQL JSON may canonicalize floating-point metadata. The first
                # reply and every duplicate must expose the same durable fact.
                saved = await self.store.get_execution(request)
                return ExecutionResult.model_validate(saved["result"]) if saved and saved["result"] is not None else result

    async def repair_preflight(self, request, result):
        if (result.status != 'error' or result.submission_state != 'not_submitted'
                or result.execution_phase not in {'preflight','staging','dispatch'} or result.error_code not in {
                    'staging_failed', 'step_preparation_failed', 'kernel_preparation_failed',
                    'container_preparation_failed', 'dispatch_preparation_failed'}):
            return False
        from capability_authorization import independently_authorize
        await independently_authorize(self, request)
        metadata = await self.store.environment(scope_key(request.owner_id, request.task_id, request.run_id))
        if metadata is None or metadata.get('status') in {'stopped', 'released'}:
            return False
        from docker_attempt import attempt_resource_view
        attempt_view = attempt_resource_view(request, metadata)
        if set(request.allowed_resource_ids) - {value['id'] for value in attempt_view['manifest']['resources']}:
            return False
        saved = await self.store.get_execution(request)
        if not saved or saved['result'] != result.model_dump(mode='json'):
            raise InvalidResource('Original pre-submission SQL receipt changed')
        if (await self.store.execution_activity(request.owner_id, request.task_id, request.run_id))['unresolved']:
            raise InvalidResource('Original execution requires reconciliation')
        if result.execution_phase == 'dispatch':
            metadata = await self._retry_evidence(request, result, pre_submission=True)
        # Rebuild request/control files in a fresh authorized attempt, never replay
        # a lost live kernel. Readiness does not submit a payload.
        self._run_config(metadata)
        await self.check_ready()
        from docker_attempt import recheck_preparation
        ready = await recheck_preparation(self, request, metadata)
        await independently_authorize(self, request)
        if (await self.store.execution_activity(request.owner_id, request.task_id, request.run_id))['unresolved']:
            raise InvalidResource('Execution activity changed during preparation recheck')
        return ready

    async def _execute(self, request):
        current = await self.store.environment(scope_key(request.owner_id, request.task_id, request.run_id))
        from docker_tools import tool_policy
        from execution import DOCKER_INPUT_RULESETS, record_preflight_rejection

        policy = (request.capability_scope or {}).get('input_policy') or {}
        if policy.get('ruleset') in DOCKER_INPUT_RULESETS and not (current
                and current['config'].get('attempt_isolation') and current['config'].get('network') == 'none'
                and not current['config'].get('credential_provider_module') and not current.get('scoped_mcp_credentials')):
            return await record_preflight_rejection(self.store, request,
                'Approved input rules require a prepared isolated Docker attempt', code='input_policy_unsupported')

        if tool_policy(request) is not None and not (current and current['config'].get('attempt_isolation')):
            return await record_preflight_rejection(self.store, request,
                'Approved Tool policy requires the prepared isolated Docker environment', code='tool_handoff_rejected')
        if current and current['config'].get('image_dependencies'):
            try:
                await self.verify_dependency_execution(request, current)
            except Exception as error:
                return await record_preflight_rejection(self.store, request, error, code='dependency_environment_rejected')
        if current and current['config'].get('attempt_isolation'):
            from docker_tools import policy_tools, selected_tool
            from docker_attempt import attempt_resource_view
            try:
                attempt_view = attempt_resource_view(request, current)
                tool = selected_tool(request, attempt_view)
                bounded_tools = policy_tools(request, attempt_view)
            except InvalidResource as error:
                from execution import record_preflight_rejection
                return await record_preflight_rejection(self.store, request, error, code='tool_handoff_rejected')
            for remote in ([tool] if tool is not None else bounded_tools):
                if remote.definition.binding.backend != 'mcp':
                    continue
                if self.mcp_manager is None or self.mcp_manager.network_policy is None:
                    from execution import record_preflight_rejection
                    return await record_preflight_rejection(self.store, request,
                        'Restricted MCPManager is unavailable', code='tool_handoff_rejected')
                from resources import HTTPConnection, UserContext
                service = await self.resource_repository.get(UserContext(user_id=request.owner_id),
                    remote.definition.binding.service_id, revision=remote.definition.binding.service_revision)
                if not isinstance(service.definition.connection, HTTPConnection):
                    from execution import record_preflight_rejection
                    return await record_preflight_rejection(self.store, request,
                        'Isolated MCP handoff supports approved HTTP services only', code='tool_handoff_rejected')
            from docker_attempt import execute_attempt
            if request.execution_domain == 'public_fetch':
                from public_fetch import request_grant
                fetch = request_grant(request)
                if fetch.policy.dynamic:
                    async with self.store.lease(scope_key('@public-egress', fetch.policy.network)):
                        return await execute_attempt(self, request, current)
            return await execute_attempt(self, request, current)
        key = scope_key(request.owner_id, request.task_id, request.run_id)
        metadata = await self.store.environment(key)
        if metadata is None:
            from execution import record_preflight_rejection
            return await record_preflight_rejection(self.store, request, "Execution environment is not prepared", code="binding_invalid")
        prior = await self.store.claim_execution(request, {"run_key": key, "config_hash": metadata["config_hash"]})
        if prior and prior["result"] is not None and prior["result"]["status"] != "unknown":
            return ExecutionResult.model_validate(prior["result"])
        if prior and prior["status"] != "reserved":
            result = await self._query_receipt(request, prior)
            if result is not None:
                return result
            return ExecutionResult(execution_id=request.execution_id, status="unknown",
                summary="Existing execution has no terminal receipt; automatic replay stopped")
        try:
            data, kernel_key = await self._stage_request(request, metadata, key)
        except Exception as error:
            result = rejected_execution(request, error, phase="staging", code=getattr(error, 'code', 'staging_failed'))
            await self.store.mark_execution(request, result.status, result)
            return result
        await self.store.mark_execution(request, "running")
        metadata["had_execution"] = True
        if request.language != "bash" and kernel_key not in metadata["kernels"]:
            metadata["kernels"].append(kernel_key)
        await self.store.update_environment(key, metadata)
        monitor = asyncio.create_task(self._monitor_workspace(key, metadata))
        result = None
        try:
            from capability_contracts import digest
            proof = ('--payload-sha256', digest(data)) if request.input_admission is not None else ()
            _, output, _ = await self._cli("exec", metadata["container"], "python", "/bioagent/driver.py",
                f"/bioagent/{request.execution_id}.json", *proof, timeout=request.timeout_seconds + 45 if request.timeout_seconds else None)
            packet = json.loads(output)
            packet.pop('driver_exception', None)  # IPC diagnostic metadata is not an ExecutionResult field.
            result = ExecutionResult.model_validate(packet)
            if result.execution_id != request.execution_id:
                result = None
                raise InvalidResource("Driver returned a different execution ID")
            await asyncio.to_thread(save_execution_proof, self._directory(key)/"control"/f"result-{request.execution_id}.json", request, result)
            if result.status in {"timeout", "unknown"}:
                await self.cancel(owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id)
            result = result.model_copy(update={"artifacts": await self._collect_changes(request)})
            result = await self._collect_contract_report(request, result)
            await self.store.mark_execution(request, result.status, result)
            return result
        except asyncio.CancelledError as primary:
            try:
                await self.cancel(owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id)
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(primary, error, source='Docker execution cancellation')
            raise
        except Exception as error:
            from execution_evidence import exception_text, record_cleanup_failure
            record_cleanup_failure(None, error, source='Docker submission or collection')
            if result is not None and result.status != "unknown":
                result = result.model_copy(update={'stderr': result.stderr + '\nDocker collection:\n' + exception_text(error)})
                result = await self._collect_contract_report(request, result)
                return result.model_copy(update={"execution_phase": "collection", "error_code": "collection_failed",
                    "summary": result.summary + f"\nResult collection failed: {type(error).__name__}: {error}"})
            try:
                await self.cancel(owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id)
            except Exception as cleanup_error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(error, cleanup_error, source='Docker failed execution cancellation')
            result = execution_outcome(request, status="unknown", phase="submission", submission="unknown",
                code="submission_unconfirmed", summary=f"Original execution requires reconciliation: {type(error).__name__}: {error}")
            result = result.model_copy(update={'stderr': result.stderr + '\nDocker submission:\n' + exception_text(error)})
            result = await self._collect_contract_report(request, result)
            await self.store.mark_execution(request, result.status, result)
            return result
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)

    async def _stage_request(self, request, metadata, key):
        manifest = metadata["manifest"]
        declared = any(value["definition"].get("output_schema") is not None
            and value["definition"].get("binding", {}).get("backend") == "python" for value in manifest["resources"])
        if declared and manifest.get("tool_output_contract_protocol") != OUTPUT_CONTRACT_PROTOCOL:
            raise AgentNotConfigured("Python output contracts require a current worker protocol and a newly prepared run")
        # Container startup is infrastructure; the payload is submitted by docker exec below.
        await self._stage_credentials(request, metadata)
        await self._ensure_container(key, metadata)
        data = request.model_dump(mode="json")
        from capability_resolver import execution_input_namespace, execution_input_paths
        records = [ResourceRecord.model_validate(value) for value in manifest['resources']]
        bound_inputs = execution_input_paths(request, records, manifest['data_locations'])
        if request.step_context is not None:
            sid = fingerprint([request.step_id, request.step_context.signature, request.step_context.attempt, metadata.get("generation", 0)])
            entry = metadata.get("steps", {}).get(sid)
            if (entry is None or entry["committed"] or entry["parameters"] != request.parameters
                    or entry.get("context") != request.step_context.model_dump(mode="json")):
                raise ConcurrentUpdate("Prepare an uncommitted current step attempt before execution")
            data.update(session_id=sid, workspace=entry["workspace"], inputs=entry["inputs"], resources=entry["resources"],
                        recovery_inputs=entry.get("recovery_inputs", {}))
            kernel_key = sid + ":" + request.language
        else:
            kernel_key = request.language  # Legacy direct executor callers retain their existing protocol.
        data["allow_kernel_start"] = kernel_key not in metadata["kernels"]
        data['bound_inputs'] = execution_input_namespace(bound_inputs, data.get('inputs', {}))
        data["environment"] = {"image": metadata["config"]["image"], "config_hash": metadata["config_hash"],
                               "generation": metadata.get("generation", 0)}
        if request.input_admission is not None:
            from execution import InputAdmissionError, verify_staged_inputs
            try:
                _, capability_text, _ = await self._cli('exec', metadata['container'], 'python', '/bioagent/driver.py', '--capabilities')
                capability = json.loads(capability_text)
                expected_driver = hashlib.sha256(Path(__file__).with_name('execution_driver.py').read_bytes()).hexdigest()
                if 'input-policy/v1' not in capability['input_policy_versions'] or capability['sha256'] != expected_driver:
                    raise ValueError('Driver policy or bytes are incompatible')
            except (KeyError, ValueError, TypeError, OSError, AgentNotConfigured) as error:
                raise InputAdmissionError('Driver capability is not verified', 'input_policy_unsupported') from error
            def host_path(location):
                relative = Path(location.lstrip('/'))
                value = (self._directory(key) / relative).resolve()
                if not value.is_relative_to(self._directory(key).resolve()) or relative.parts[0] not in {'inputs','workspace'}:
                    raise InputAdmissionError('Staged path escapes approved run input/workspace', 'input_staging_changed')
                return value
            recovered = {**data.get('recovery_inputs', {}), **entry.get('file_recovery_inputs', {})}
            if recovered:
                data['bound_inputs']['recovery'] = recovered
            from capability_authorization import approved_plan_view
            from execution import admission_inputs
            view=await approved_plan_view(self.store,key)
            expected,_,_=await admission_inputs(self.store,request,view,self.resource_repository)
            if 'previous' in expected:
                data['bound_inputs']['previous']={name:data['workspace'].rstrip('/')+'/'+name for name in expected['previous']}
            hashes = await verify_staged_inputs(self, request, data['bound_inputs'], data['workspace'], resolve_path=host_path)
            data['input_materialization'] = {'hashes':hashes}
        control = self._directory(key) / "control"
        await asyncio.to_thread((control / f"{request.execution_id}.json").write_text, json.dumps(data), encoding="utf-8")
        await asyncio.to_thread((control / f"{request.execution_id}.json").chmod, 0o444)
        return data, kernel_key

    async def _collect_changes(self, request):
        directory = self._directory(scope_key(request.owner_id, request.task_id, request.run_id))
        workspace = directory / "workspace"
        metadata = await self.store.environment(scope_key(request.owner_id, request.task_id, request.run_id))
        if request.step_context is not None:
            sid = fingerprint([request.step_id, request.step_context.signature, request.step_context.attempt, metadata.get("generation", 0)])
            entry = metadata.get("steps", {}).get(sid)
            if entry is None:
                raise ConcurrentUpdate("Artifact attempt is missing")
            workspace = workspace / entry["workspace"].removeprefix("/workspace/")
        files = await asyncio.to_thread(lambda: list(workspace.rglob("*")))
        records = []
        for path in files:
            if "contracts" in path.relative_to(workspace).parts:
                continue  # Raw Tool outputs are protected artifacts, not ordinary result previews.
            if path.is_symlink() or not path.resolve().is_relative_to(workspace.resolve()) or not path.is_file():
                continue
            # Content hash prevents reuploading unchanged artifacts after each chunk.
            marker = directory / "control" / ("file-" + fingerprint(path.relative_to(directory / "workspace").as_posix()) + ".json")
            def file_digest(p=path):
                with p.open("rb") as stream:
                    return hashlib.file_digest(stream, "sha256").hexdigest()
            digest = await asyncio.to_thread(file_digest)
            old = await asyncio.to_thread(marker.read_text) if marker.exists() else ""
            if old:
                saved = json.loads(old)
                if saved["sha256"] == digest:
                    if saved["artifact"]["execution_id"] == request.execution_id:
                        from agent_types import RunArtifact

                        records.append(RunArtifact.model_validate(saved["artifact"]))
                    continue
            artifact = await self.artifacts.save_file(path, allowed_directory=workspace, owner_id=request.owner_id,
                task_id=request.task_id, run_id=request.run_id, execution_id=request.execution_id,
                title=path.relative_to(workspace).as_posix(),
                role="log" if path.relative_to(workspace).parts[0] == "logs" else "result")
            records.append(artifact)
            await asyncio.to_thread(marker.write_text, json.dumps({"sha256": digest, "artifact": artifact.model_dump(mode="json")}))
        request_file = directory / "control" / f"{request.execution_id}.json"
        if request_file.is_file():
            audit_marker = directory / "control" / f"audit-{request.execution_id}.json"
            if audit_marker.is_file():
                from agent_types import RunArtifact

                audit = RunArtifact.model_validate(json.loads(await asyncio.to_thread(audit_marker.read_text)))
            else:
                data = await asyncio.to_thread(request_file.read_bytes)
                audit = await self.artifacts.save_bytes(data, owner_id=request.owner_id, task_id=request.task_id,
                    run_id=request.run_id, execution_id=request.execution_id, filename=f"{request.execution_id}-manifest.json",
                    role="log", source="execution", media_type="application/json")
                await asyncio.to_thread(audit_marker.write_text, audit.model_dump_json(), encoding="utf-8")
            records.append(audit)
        return tuple(records)

    async def _collect_contract_report(self, request, result):
        key = scope_key(request.owner_id, request.task_id, request.run_id)
        metadata = await self.store.environment(key)
        workspace = self._directory(key) / "workspace"
        if request.step_context is not None:
            sid = fingerprint([request.step_id, request.step_context.signature, request.step_context.attempt, metadata.get("generation", 0)])
            entry = metadata.get("steps", {}).get(sid)
            if entry is None:
                raise ConcurrentUpdate("Contract report attempt is missing")
            workspace /= entry["workspace"].removeprefix("/workspace/")
        return await collect_report(workspace / "mcp-results" / "contracts", request, self.artifacts, result)

    async def _stage_credentials(self, request, metadata):
        if not metadata.get("scoped_mcp_credentials"):
            return
        if self.credential_provider is None:
            raise AgentNotConfigured("The compute worker requires the configured owner-scoped MCP provider")
        records = {item["id"]: item for item in metadata["manifest"]["resources"]}
        owners = {}
        for resource_id in request.allowed_resource_ids:
            record = records.get(resource_id)
            if record is None or record["owner_id"] not in {request.owner_id, "@system"}:
                raise InvalidResource("Execution credential scope contains an unavailable resource")
            binding = record["definition"].get("binding", {})
            if binding.get("backend") != "mcp":
                continue
            service = records.get(binding["service_id"])
            if service is None or service["owner_id"] != record["owner_id"] or not service["enabled"]:
                raise InvalidResource("Execution MCP service is missing from its pinned resource scope")
            reference = service["definition"]["connection"].get("credential_ref")
            if reference is not None:
                owner = record["owner_id"]
                owners.setdefault(owner, {})[reference] = await self.credential_provider(owner, reference)
        folder = self._directory(scope_key(request.owner_id, request.task_id, request.run_id)) / "secrets"

        def write():
            folder.mkdir(parents=True, exist_ok=True)
            uid, gid = (int(part) for part in metadata["config"]["user"].split(":"))
            if os.name == "posix" and (folder.stat().st_uid, folder.stat().st_gid) != (uid, gid):
                os.chown(folder, uid, gid)
            folder.chmod(0o700)
            temporary = folder / (uuid4().hex + ".partial")
            try:
                with temporary.open("x", encoding="utf-8") as output:
                    if os.name == "posix" and (temporary.stat().st_uid, temporary.stat().st_gid) != (uid, gid):
                        os.chown(temporary, uid, gid)
                    temporary.chmod(0o600)
                    json.dump({"owners": owners}, output)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temporary, folder / "mcp.json")
            finally:
                temporary.unlink(missing_ok=True)

        writing = asyncio.create_task(asyncio.to_thread(write))
        try:
            await asyncio.shield(writing)
        except asyncio.CancelledError:
            # Keep the execution lease until the file write finishes. A later
            # release must not race a detached thread recreating the secret file.
            while not writing.done():
                try:
                    await asyncio.shield(writing)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if writing.done() and not writing.cancelled():
                writing.exception()
            raise

    async def _monitor_workspace(self, key, metadata):
        config = DockerEnvironment.model_validate(metadata["config"])
        root = self._directory(key) / "workspace"
        while True:
            def size():
                paths = [path for path in root.rglob("*") if path.is_file() and not path.is_symlink()]
                return len(paths), sum(path.stat().st_size for path in paths)
            count, total = await asyncio.to_thread(size)
            if count > config.max_files or total > config.max_workspace_bytes:
                await self._cli("stop", "--time", "1", metadata["container"], check=False)
                return
            await asyncio.sleep(0.5)

    async def cancel(self, *, owner_id, task_id, run_id):
        from execution import ExecutionStopResult

        key = scope_key(owner_id, task_id, run_id)
        metadata = await self.store.environment(key)
        if metadata is None:
            history = await self.store.environment_history(key)
            activity = await self.store.execution_activity(owner_id, task_id, run_id)
            if history or activity['unresolved']:
                return ExecutionStopResult(status='unknown')
            return ExecutionStopResult(status="stopped")
        if metadata['config'].get('attempt_isolation'):
            from docker_attempt import record_observation, stop
            confirmed = True
            try:
                async with self.store.lease(scope_key('@attempt-register', key)):
                    paths = list((self._directory(key) / 'attempts').glob('*/isolation.json'))
                    unresolved = set((await self.store.execution_activity(owner_id, task_id, run_id))['unresolved_execution_ids'])
                    for path in paths:
                        try:
                            (path.parent / 'cancel-requested').touch()
                            observation = json.loads(path.read_text(encoding='utf-8'))
                            if observation.get('run_key', key) != key:
                                raise ConcurrentUpdate('Attempt journal belongs to another run')
                            unresolved.discard(observation['execution_id'])
                            if observation.get('stop_confirmed'):
                                continue
                            if await stop(self, observation):
                                record_observation(path, observation)
                            else:
                                confirmed = False
                        except (OSError, ValueError, KeyError, ConcurrentUpdate, AgentNotConfigured, TimeoutError):
                            confirmed = False
                    confirmed = confirmed and not unresolved
            except ConcurrentUpdate:
                confirmed = False
            return ExecutionStopResult(status='stopped' if confirmed else 'unknown')
        await self._cli("stop", "--time", "1", metadata["container"], check=False)
        code, out, error = await self._cli("inspect", metadata["container"], check=False)
        if code:
            absent = "no such object" in error.lower() or "no such container" in error.lower()
            if not absent:
                return ExecutionStopResult(status="unknown")
        elif json.loads(out)[0]["State"]["Running"]:
            return ExecutionStopResult(status="unknown")
        metadata["status"] = "stopped"
        await self.store.update_environment(key, metadata)
        return ExecutionStopResult(status="stopped")

    async def detach(self, *, owner_id, task_id, run_id):
        """A paused graph/viewer leaves its run container available for explicit resume.

        In-flight direct execution still handles cancellation in _execute. A
        detached waiter must not stop an idle Kernel or an independent consumer.
        """

    async def release(self, *, owner_id, task_id, run_id):
        key = scope_key(owner_id, task_id, run_id)
        metadata = await self.store.environment(key)
        if metadata is None:
            return
        stopped = await self.cancel(owner_id=owner_id, task_id=task_id, run_id=run_id)
        if stopped.status != "stopped":
            raise ConcurrentUpdate("Container termination is unconfirmed; retain the environment for inspection")
        if metadata['config'].get('attempt_isolation'):
            activity = await self.store.execution_activity(owner_id, task_id, run_id)
            if activity['unresolved']:
                raise ConcurrentUpdate('Reconcile the original receipts before releasing isolated attempts')
            for path in (self._directory(key) / 'attempts').glob('*/isolation.json'):
                evidence = json.loads(path.read_text(encoding='utf-8'))
                cid = evidence.get('container_id')
                if not cid or evidence.get('removed_before_start'):
                    continue
                code, output, error = await self._cli('inspect', cid, check=False)
                if code:
                    if any(message in error.lower() for message in ('no such container', 'no such object')):
                        continue
                    raise AgentNotConfigured('Cannot verify attempt before release')
                info = json.loads(output)[0]
                state = info['State']
                if (not evidence.get('stop_confirmed') or info['Id'] != cid
                        or info['Config']['Labels'].get('bioagent.attempt') != evidence['identity']
                        or evidence['identity'] != fingerprint([key, evidence['execution_id']])
                        or state['Running'] or state['Pid'] != 0 or state['Status'] != 'exited'
                        or state['FinishedAt'] != evidence['terminal_state']['FinishedAt']):
                    raise ConcurrentUpdate('Attempt stop evidence does not match the container being released')
                await self._cli('rm', cid)
        code, _, error = await self._cli("rm", metadata["container"], check=False)
        if code and "no such container" not in error.lower() and "no such object" not in error.lower():
            raise AgentNotConfigured("Container removal failed; stopped environment retained for inspection")
        metadata["status"] = "released"
        await self.store.update_environment(key, metadata)
        await asyncio.to_thread((self._directory(key) / "secrets" / "mcp.json").unlink, missing_ok=True)

    async def inspect_result(self, request):
        return await self.query(request, collect=False)

    async def query(self, request, *, collect=True):
        """Query only. Does not launch code, recreate kernels or resubmit remote calls."""
        key = scope_key(request.owner_id, request.task_id, request.run_id)
        async with self.store.lease(scope_key("@execution-session", key)):
            async with self.store.lease(self.store.receipt_key(request)):
                return await self._query_receipt(request, await self.store.get_execution(request), recovery=True, collect=collect)

    async def _query_receipt(self, request, saved, *, recovery=False, collect=True):
        if saved is None:
            return None
        current = await self.store.environment(scope_key(request.owner_id, request.task_id, request.run_id),
            config_hash=saved['environment'].get('config_hash'))
        if current and current['config'].get('attempt_isolation'):
            from docker_attempt import collect_completion, directory
            proof = directory(self, request) / 'result.json'
            cached = ExecutionResult.model_validate(saved['result']) if saved['result'] is not None else None
            if saved['environment'].get('completion_digest') and (cached is None or cached.error_code == 'collection_failed'):
                return await collect_completion(self, request, saved, collect=collect)
            if cached and cached.status != 'unknown':
                return cached
            if proof.is_file():
                result = load_execution_proof(proof, request)
                if result.status != 'unknown':
                    key = scope_key(request.owner_id, request.task_id, request.run_id)
                    environment = {'run_key': key, 'config_hash': current['config_hash']}
                    if saved['environment'] != environment:
                        raise ConcurrentUpdate('Recovered isolated execution environment changed')
                    for artifact in result.artifacts:
                        if artifact.execution_id != request.execution_id:
                            raise InvalidResource('Recovered Artifact belongs to another execution')
                        await self.artifacts.verify(artifact, owner_id=request.owner_id,
                            task_id=request.task_id, run_id=request.run_id)
                    return await self.store.reconcile_execution(request, result, environment=environment)
            return cached
        cached = ExecutionResult.model_validate(saved["result"]) if saved["result"] is not None else None
        if cached is not None and cached.status != "unknown" and cached.error_code != "collection_failed":
            return cached
        key = scope_key(request.owner_id, request.task_id, request.run_id)
        metadata = current
        proof = self._directory(key)/"control"/f"result-{request.execution_id}.json"
        if proof.is_file():
            original = await asyncio.to_thread(load_execution_proof, proof, request)
            environment = {"run_key": key, "config_hash": metadata["config_hash"]} if metadata else None
            if environment != saved["environment"]:
                raise ConcurrentUpdate("Recovered execution environment changed")
            if original.status != "unknown":
                if not collect:
                    return original.model_copy(update={"execution_phase":"collection", "error_code":"collection_required"})
                try:
                    result = original.model_copy(update={"artifacts": await self._collect_changes(request)})
                    result = await self._collect_contract_report(request, result)
                    return await self.store.reconcile_execution(request, result, environment=environment)
                except (OSError, InvalidResource) as error:
                    return original.model_copy(update={"execution_phase": "collection", "error_code": "collection_failed",
                        "summary": original.summary + f"\nResult collection failed: {error}"})
        if recovery and (metadata is None or metadata.get("status") in {"stopped", "released"}):
            raise ExecutionRecoveryBlocked("execution_environment_lost")
        if metadata is None or "config_hash" not in saved["environment"]:
            return cached
        environment = {"run_key": key, "config_hash": metadata["config_hash"]}
        if saved["environment"] != environment:
            raise ConcurrentUpdate("Recovered execution environment changed")
        code, out, error = await self._cli("inspect", metadata["container"], check=False)
        if code:
            if recovery:
                missing = "no such container" in error.lower() or "no such object" in error.lower()
                raise ExecutionRecoveryBlocked("execution_environment_lost" if missing else "execution_query_unavailable")
            return cached
        info = json.loads(out)[0]
        if info.get("Config", {}).get("Labels", {}).get("bioagent.run") != key:
            raise ConcurrentUpdate("Recovery container does not belong to this run")
        if not info["State"]["Running"]:
            if recovery:
                raise ExecutionRecoveryBlocked("execution_environment_lost")
            return cached
        code, out, _ = await self._cli("exec", metadata["container"], "cat",
            f"/tmp/bioagent-driver/receipt-{request.execution_id}.json", check=False)
        if code:
            return cached
        packet = json.loads(out)
        packet.pop('driver_exception', None)  # Compatible with current and historical driver receipts.
        result = ExecutionResult.model_validate(packet)
        if result.execution_id != request.execution_id:
            raise InvalidResource("Driver returned another execution's receipt")
        if result.status == "unknown":
            return result
        await asyncio.to_thread(save_execution_proof, proof, request, result)
        if not collect:
            return result.model_copy(update={"execution_phase":"collection", "error_code":"collection_required"})
        result = result.model_copy(update={"artifacts": await self._collect_changes(request)})
        result = await self._collect_contract_report(request, result)
        return await self.store.reconcile_execution(request, result, environment=environment)

    async def rebuild_run(self, *, owner_id, task_id, run_id, expected_config_hash: str,
                          acknowledged_variable_loss: bool, restore_artifacts=()):
        """Explicit reconstruction from files. Never replays previous Python/R/Bash code."""
        if not acknowledged_variable_loss:
            raise InvalidResource("Kernel variable loss must be acknowledged before reconstruction")
        key = scope_key(owner_id, task_id, run_id)
        async with self.store.lease(key):
            metadata = await self.store.environment(key, config_hash=expected_config_hash)
            if metadata is None:
                raise AgentNotConfigured("Run environment is missing")
            stopped = await self.cancel(owner_id=owner_id, task_id=task_id, run_id=run_id)
            if stopped.status != "stopped":
                raise ConcurrentUpdate("Confirm the old container stopped before rebuilding")
            await self._cli("rm", metadata["container"], check=False)
            workspace = self._directory(key) / "workspace"
            for artifact in restore_artifacts:
                await self.artifacts.verify(artifact, owner_id=owner_id, task_id=task_id, run_id=run_id)
                target = workspace / artifact.original.filename
                if target.is_symlink() or not target.resolve().is_relative_to(workspace.resolve()):
                    raise InvalidResource("Restore destination escaped the run workspace")
                source = await self.storage.verify(artifact.original, owner_id=owner_id)
                await asyncio.to_thread(shutil.copyfile, source, target)
            metadata.update(status="prepared", kernels=[], had_execution=False,
                generation=metadata.get("generation", 0) + 1, variables_lost=True, steps={}, active_session=None)
            metadata["container"] = "bioagent-" + key[:32] + "-" + str(metadata["generation"])
            await self.store.update_environment(key, metadata)
            return metadata

