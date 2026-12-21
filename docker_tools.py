"""Restricted Tool handoff using existing scoped requests and Tool runtimes."""
import ast
import json

from agent_types import ExecutionResult
from capability_contracts import TOOL_CALLS_V2, isolated_python_tool
from mcp_adapter import MCPResponseError, MCPResult, MCPToolError, response_outcome
from parameter_contracts import (
    ContractIssue,
    ContractViolation,
    ToolCallJournal,
    check_tool_continuation,
    digest,
    validate_output,
)
from resources import ConcurrentUpdate, InvalidResource, ResourceRecord, UserContext
from tool_adapter import schema_validator

TOOL_WORKER_MODULES = ('execution_bindings.py', 'parameter_contracts.py', 'tool_adapter.py',
                       'mcp_adapter.py', 'execution_evidence.py', 'dependency_diagnostics.py')


async def call_mcp_tool(executor, request, tool, arguments):
    context = UserContext(user_id=request.owner_id)
    manager = executor.mcp_manager
    options = {}
    if request.capability_scope:
        from capability_contracts import FinalCapabilityScope

        grant = FinalCapabilityScope.model_validate(request.capability_scope).grant(request.step_id)
        if tool.id in {ref.id for ref in grant.external_refs}:
            options['external'] = (executor.store, request.task_id, grant.external_grant)
    result = await manager.call(executor.resource_repository, context, tool.id, arguments, revision=tool.revision, **options)
    if result.artifact is None:
        return result
    return await manager.read_result(context, result, keep_reference=True)


def codeact_single_exact_call(code, name, input_hash):
    """One direct source-Tool call; runtime checks exact values. No replay-safety claim."""
    try:
        tree = ast.parse(code)
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == name:
                parent = parents.get(node)
                if not isinstance(node.ctx, ast.Load) or not isinstance(parent, ast.Call) or parent.func is not node:
                    return False
                calls.append(parent)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
                return False
            if isinstance(node, ast.alias) and (node.asname or node.name.split('.')[0]) == name:
                return False
        if len(calls) != 1:
            return False
        call = calls[0]
        parent = parents.get(call)
        # Only a direct top-level expression/assignment invokes the Tool.
        if (not isinstance(parent, (ast.Expr, ast.Assign)) or parent.value is not call
                or parents.get(parent) is not tree):
            return False
        if call.args or any(keyword.arg is None for keyword in call.keywords):
            return False
        if isinstance(parent, ast.Assign) and any(not isinstance(target, ast.Name) for target in parent.targets):
            return False
        try:
            arguments = {keyword.arg: ast.literal_eval(keyword.value) for keyword in call.keywords}
        except (ValueError, TypeError):
            # Computed values are checked against the exact approved digest in
            # CodeToolBindings before source loading. This grants no new values.
            return True
        return digest(arguments) == input_hash
    except (ValueError, TypeError, SyntaxError, RecursionError):
        return False


def selected_tool(request, metadata):
    if tool_policy(request) is not None:
        return None  # Explicit policy is consumed only by the bounded host dispatcher.
    records = [ResourceRecord.model_validate(value) for value in metadata['manifest']['resources']
        if value['id'] in request.allowed_resource_ids]
    tools = [record for record in records if record.kind.value == 'tool']
    if not tools:
        return None
    if request.capability_scope is None or request.input_admission is None:
        raise InvalidResource('Isolated Tool calls require SQL Tool grants and fresh B2 admission')
    from capability_contracts import FinalCapabilityScope, ResourceRef

    scope = FinalCapabilityScope.model_validate(request.capability_scope)
    if any(ResourceRef.from_record(tool) not in scope.grant(request.step_id).tool_refs for tool in tools):
        raise InvalidResource('Prepared Tool identity differs from its approved SQL grant')
    verifier = codeact_single_exact_call
    if (len(tools) != 1 or request.language != 'python'
            or not verifier(request.code, tools[0].definition.name, digest(request.parameters))):
        raise InvalidResource('Isolated Tools require one permitted call matching the approved step parameters')
    if not schema_validator(tools[0].definition.input_schema).is_valid(request.parameters):
        raise InvalidResource('Approved Tool parameters do not satisfy the input Schema')
    return tools[0]


def tool_policy(request):
    from capability_contracts import FinalCapabilityScope
    return (FinalCapabilityScope.model_validate(request.capability_scope).grant(request.step_id).tool_calls
        if request.capability_scope else None)


def policy_tools(request, metadata):
    from capability_contracts import ResourceRef
    policy = tool_policy(request)
    if policy is None:
        return ()
    if request.language not in {'python', 'r'} or request.input_admission is None:
        raise InvalidResource('Bounded Tool calls require Python/R and fresh B2 admission')
    records = {value['id']: ResourceRecord.model_validate(value) for value in metadata['manifest']['resources']}
    tools = []
    for rule in policy.calls:
        tool = records.get(rule.tool_ref.id)
        if (tool is None or tool.id not in request.allowed_resource_ids
                or ResourceRef.from_record(tool) != rule.tool_ref):
            raise InvalidResource('Tool call policy differs from the prepared SQL identity')
        binding = tool.definition.binding
        if binding.backend == 'python' and binding.artifact is None and tool.owner_id != '@system':
            raise InvalidResource('Image module bindings require an operator-registered system Tool')
        if rule.max_calls is None and not isolated_python_tool(tool):
            raise InvalidResource('Tool without a call limit must use a verified offline binding')
        tools.append(tool)
    names = [tool.definition.name for tool in tools]
    if len(set(names)) != len(names) or any(not name.isidentifier() for name in names):
        raise InvalidResource('Tool names must be unambiguous code identifiers')
    return tuple(tools)


def tool_output_paths(outputs, tools):
    from pathlib import PurePosixPath

    return {tool.definition.name: {name: '/inputs/' + digest(['tool_outputs', tool.id, name]) + PurePosixPath(name).suffix
            for name in outputs} for tool in tools if outputs and tool.definition.binding.backend == 'python'}


def stage_tool_outputs(snapshot, staged, manifest, approved_paths, *, run_config=None, reserved_bytes=0):
    import hashlib
    from pathlib import Path

    published = {}
    for item in manifest:
        name = item['name']
        if name not in approved_paths:
            continue
        source = snapshot / name
        if source.is_symlink() or not source.is_file():
            raise InvalidResource('Original Tool output is missing or unsafe')
        data = source.read_bytes()
        if len(data) != item['size'] or hashlib.sha256(data).hexdigest() != item['sha256']:
            raise InvalidResource('Original Tool output differs from the verified snapshot')
        location = approved_paths[name]
        target = staged / Path(location).name
        if target.exists():
            if target.is_symlink() or target.read_bytes() != data:
                raise ConcurrentUpdate('A Tool cannot overwrite a previously published Step output')
        else:
            if run_config is not None:
                from docker_attempt import attempt_storage_room

                attempt_storage_room(staged.parent, run_config, entries=9, size=len(data) + reserved_bytes)
            with target.open('xb') as stream:
                stream.write(data)
            target.chmod(0o444)
        published[name] = (location, item['sha256'])
    return published


def bounded_limits(config, policy, tools, *, worker=False):
    """Main plus one serial worker never exceed the approved CPU/memory caps."""
    if not any(tool.definition.binding.backend == 'python' for tool in tools):
        return dict(config)
    result = dict(config)
    for name in ('memory_bytes', 'pids'):
        result[name] = config[name] // 2
    result['cpus'] = config['cpus'] / 2
    # Recompute old completion proofs with their original resource division.
    if worker and policy.protocol != TOOL_CALLS_V2:
        result['max_workspace_bytes'] = config['max_workspace_bytes'] // (4 * policy.max_calls_per_step_attempt)
        result['max_files'] = max(1, config['max_files'] // (2 * policy.max_calls_per_step_attempt))
    else:
        result['max_workspace_bytes'] = config['max_workspace_bytes'] // (4 if worker else 2)
        result['max_files'] = config['max_files'] // 2
    result['max_file_bytes'] = min(config['max_file_bytes'], result['max_workspace_bytes'])
    if result['memory_bytes'] < 64*1024**2 or result['pids'] < 16 or result['max_workspace_bytes'] < 4096 or result['max_files'] < 16:
        raise InvalidResource('Approved limits are insufficient for an isolated Tool worker')
    return result


def validate_tool_arguments(rule, tool, arguments, resource_paths):
    """Bind file arguments to SQL resources; never infer authorization from paths."""
    import copy
    if not isinstance(arguments, dict):
        raise InvalidResource('Tool arguments must be a JSON object')
    normalized = copy.deepcopy(arguments)
    files = set()
    for pointer, resource in rule.resource_bindings.items():
        if not pointer.startswith('/') or pointer == '/':
            raise InvalidResource('Resource binding requires an argument JSON pointer')
        keys = [part.replace('~1', '/').replace('~0', '~') for part in pointer[1:].split('/')]
        node = normalized
        try:
            for key in keys[:-1]:
                node = node[int(key)] if isinstance(node, list) else node[key]
            key = int(keys[-1]) if isinstance(node, list) else keys[-1]
            actual = node[key]
            expected = resource_paths[resource]
        except (KeyError, IndexError, ValueError, TypeError) as error:
            raise InvalidResource('Tool resource is not an approved materialized input') from error
        if actual != expected or tool.definition.binding.backend != 'python':
            # Remote file upload needs a separately registered upload contract.
            raise InvalidResource('Tool resource differs from its authorized input binding')
        files.add(expected)
        node[key] = resource
    policy = rule.arguments
    if policy.mode == 'exact':
        valid = digest(normalized) == digest(policy.value)
    else:
        valid = schema_validator(policy.value_schema).is_valid(normalized)
    from tool_adapter import validate_argument_schema
    validate_argument_schema(arguments, tool.definition.input_schema)
    if not valid:
        raise InvalidResource('Tool arguments exceed the approved domain or input Schema')
    # A file location is never granted merely because it fits a string range.
    def paths(value):
        if isinstance(value, dict):
            return any(paths(item) for item in value.values())
        if isinstance(value, list):
            return any(paths(item) for item in value)
        return isinstance(value, str) and value.startswith(('/inputs/', '/workspace/', '/bioagent/', 'file://')) and value not in files
    if paths(arguments):
        raise InvalidResource('Unbound execution file argument')
    return files


async def execute_tool_worker(executor, request, metadata, parent_folder, tool, arguments, files, call_id, deadline, input_hashes):
    """One existing PythonToolRuntime in a fresh, offline Docker attempt domain."""
    import asyncio
    import hashlib
    import shutil
    import time
    from pathlib import Path
    from types import SimpleNamespace
    from docker_attempt import (attempt_arguments, attempt_evidence_space, directory, export_snapshot, inspect_attempt, journal,
        record_observation, snapshot_manifest, stop, prepare_kernel)
    from docker_processes import observe, wait_for_baseline
    from planning import fingerprint
    from runtime_store import scope_key

    scope = SimpleNamespace(owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id, execution_id=call_id)
    folder = directory(executor, scope)
    folder.mkdir(parents=True, exist_ok=False)
    staged, control = folder/'inputs', folder/'control'
    staged.mkdir(); control.mkdir()
    policy = tool_policy(request)
    run_config = metadata['config'] if policy.protocol == TOOL_CALLS_V2 else None
    config = bounded_limits(metadata['config'], policy, policy_tools(request, metadata), worker=True)
    for location in files:
        source = parent_folder/'inputs'/Path(location).name
        if not location.startswith('/inputs/') or source.is_symlink() or not source.is_file():
            raise InvalidResource('Tool input escaped the approved parent materialization')
        shutil.copyfile(source, staged/source.name)
        (staged/source.name).chmod(0o444)
        if hashlib.sha256((staged/source.name).read_bytes()).hexdigest() != input_hashes.get(location):
            raise InvalidResource('Tool input changed from its B2 materialization')
    manifest = {**metadata['manifest'], 'resources': [tool.model_dump(mode='json')], 'mounts': {},
        'data_locations': {}, 'skill_locations': {}, 'credential_provider_module': None, 'isolated_tool_call': True}
    if tool.definition.binding.artifact is not None:
        source = await executor.storage.verify(tool.definition.binding.artifact, owner_id=tool.owner_id)
        target = staged/(fingerprint([tool.id,tool.revision])+'.py')
        shutil.copyfile(source,target); target.chmod(0o444)
        manifest['mounts'][tool.owner_id+':'+tool.definition.binding.artifact.key] = '/inputs/'+target.name
    runtime = control/'runtime'
    runtime.mkdir()
    for module in TOOL_WORKER_MODULES:
        shutil.copyfile(Path(__file__).with_name(module),runtime/module)
    shutil.copyfile(Path(__file__).with_name('execution_driver.py'),control/'driver.py')
    journal(control/'manifest.json',manifest)
    payload = request.model_dump(mode='json')
    payload.update(execution_id=call_id,language='python',parameters=arguments,
        code='_bioagent_tool_value = '+tool.definition.name+'(**parameters)',workspace='/workspace',
        session_id=fingerprint(call_id),allow_kernel_start=True,bound_inputs={},inputs={},recovery_inputs={},
        input_admission=None,capability_scope=None,capability_authority=None,
        allowed_resource_ids=[tool.id],tool_worker=tool.id,tool_revision=tool.revision,
        require_application_completion=True,timeout_seconds=max(.001,deadline-time.monotonic()))
    if tool.definition.binding.artifact is None:
        payload['module_binding'] = {'module':tool.definition.binding.module,'entrypoint':tool.definition.binding.entrypoint}
    journal(control/'request.json',payload)
    key = scope_key(request.owner_id,request.task_id,request.run_id)
    identity = fingerprint([key,call_id])
    image = metadata.get('execution_image',{}).get('image_id',config['image'])
    observation = {'protocol':'docker-attempt/v1','identity':identity,'execution_id':call_id,'run_key':key,
        'parent_execution_id':request.execution_id,'request_digest':digest(payload),'container_name':'bioagent-attempt-'+identity[:40],
        'expected_image_id':image,'deadline':time.time()+max(0,deadline-time.monotonic())+45,'stop_confirmed':False,
        'runtime_limits':config}
    isolation = folder/'isolation.json'
    async def may_start():
        from run_control import RunControl
        if ((parent_folder/'cancel-requested').exists() or (folder/'cancel-requested').exists()
                or time.monotonic() >= deadline or (await RunControl(executor.store).get(key))['cancel_requested']
                or (isolation.exists() and json.loads(isolation.read_text()).get('stop_confirmed'))):
            raise InvalidResource('Tool worker launch was revoked')
    async with executor.store.lease(scope_key('@attempt-register',key)):
        await may_start()
        record_observation(isolation,observation)
    packet = None
    try:
        host = executor.host_root/folder.relative_to(executor.root)
        _,cid,_ = await executor._cli(*attempt_arguments(config,image,observation,host))
        observation['container_id'] = cid.strip()
        record_observation(isolation,observation)
        await may_start()
        await executor._cli('start',observation['container_id'])
        await inspect_attempt(executor,request,metadata,observation,config,isolation)
        baseline = await observe(executor,observation)
        extra = ['--payload-sha256',digest(payload)]
        prepared = await prepare_kernel(executor, observation, isolation, extra)
        observation['module_origin'] = prepared.get('module_origin')
        kernel = await observe(executor,observation)
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Tool budget expired before invocation')
        await may_start()
        _,out,_ = await executor._cli('exec',observation['container_id'],'python','/bioagent/driver.py',
            '/bioagent/request.json',*extra,timeout=remaining+5)
        packet = json.loads(out)
        observation['driver_result'] = ({k: v for k, v in packet.items() if k != 'tool_value'}
            if run_config is not None else packet)
        if packet.get('execution_id') != call_id or packet.get('status') not in {'success','error'} or packet.get('submission_state') != 'submitted':
            raise InvalidResource('Tool computation outcome is unconfirmed')
        await wait_for_baseline(executor,observation,kernel,timeout=max(0,deadline-time.monotonic()))
        await executor._cli('exec',observation['container_id'],'python','/bioagent/driver.py','--close-session',payload['session_id'],timeout=12)
        observation['writers_finished'] = await wait_for_baseline(executor,observation,baseline,timeout=5)
        await export_snapshot(executor, observation['container_id'], folder, config, run_config=run_config,
            evidence_bytes=attempt_evidence_space(parent_folder) + attempt_evidence_space(folder)
                if run_config is not None else 0)
    finally:
        cleanup = asyncio.create_task(stop(executor,observation))
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
            raise
        finally:
            record_observation(isolation,observation)
    if not observation['stop_confirmed'] or not observation.get('writers_finished'):
        raise InvalidResource('Tool stop or writer completion is unconfirmed')
    evidence = {'call_id':call_id,'payload_digest':digest(payload),'isolation':observation,
        'manifest':snapshot_manifest(folder/'snapshot',config)}
    journal(folder/'tool-computation.json',evidence)
    return packet,evidence


async def execute_tool_program(executor,request,metadata,folder,observation,data,deadline,extra):
    """Service serial, SQL-reserved requests while the original CodeAct Kernel runs."""
    import asyncio
    import time
    from pathlib import Path
    from uuid import uuid4
    from capability_authorization import verify_current_scope
    from capability_contracts import FinalCapabilityScope
    from capability_resolver import logical_input_catalog
    from docker_attempt import attempt_evidence_space, attempt_storage_room, journal, record_observation
    from execution_evidence import excerpt
    from runtime_store import scope_key

    tools = {tool.definition.name:tool for tool in policy_tools(request,metadata)}
    policy = tool_policy(request)
    run_config = metadata['config'] if policy.protocol == TOOL_CALLS_V2 else None
    worker_control_bytes = 0
    if run_config is not None and any(tool.definition.binding.backend == 'python' for tool in tools.values()):
        worker_control_bytes = len(json.dumps(request.model_dump(mode='json'))) + sum(
            Path(__file__).with_name(name).stat().st_size for name in (*TOOL_WORKER_MODULES, 'execution_driver.py'))
    rules = {rule.tool_ref.id:rule for rule in policy.calls}
    calls = ToolCallJournal(folder/'contracts',request.model_dump(mode='json'))
    observation['mcp_report'] = json.loads(calls.path.read_text())
    observation['tool_workers'] = []
    record_observation(folder/'isolation.json',observation)
    grant = FinalCapabilityScope.model_validate(request.capability_scope).grant(request.step_id)
    catalog = logical_input_catalog([ResourceRecord.model_validate(value) for value in metadata['manifest']['resources']])
    resource_paths = {ref.id:data['bound_inputs'][name] for name,ref in catalog.items() if name in data['bound_inputs']}
    resource_paths.update({identifier:data['bound_inputs'][name] for name,identifier in grant.input_bindings.items()
        if name in data['bound_inputs'] and isinstance(data['bound_inputs'][name],str)})
    for step,values in data['bound_inputs'].items():
        if isinstance(values,dict):
            resource_paths.update({step+'/'+name:path for name,path in values.items()})
    for artifact in grant.artifact_refs:
        for item in request.step_context.inputs.get(artifact.step_id,()):
            if item.id == artifact.id:
                resource_paths[artifact.id] = data['bound_inputs'][artifact.step_id][item.title or item.original.filename]
    def flatten(values,prefix=''):
        result = {}
        for name,value in values.items():
            if isinstance(value,dict):
                result.update(flatten(value,prefix+name+'/'))
            else:
                result[value] = data['input_materialization']['hashes'][prefix+name]
        return result
    input_hashes = flatten(data['bound_inputs'])
    runner = asyncio.create_task(executor._cli('exec',observation['container_id'],'python','/bioagent/driver.py',
        '/bioagent/request.json',*extra,timeout=max(.001,deadline-time.monotonic())+35))
    sequence = 0
    rejected_arguments = {}
    try:
        while not runner.done():
            if time.monotonic() >= deadline:
                raise TimeoutError('Approved Tool program deadline exceeded')
            _,out,_ = await executor._cli('exec',observation['container_id'],'python','-I','/bioagent/driver.py',
                '--read-tool-request','/bioagent/request.json',digest(data),timeout=5)
            frame = json.loads(out)
            if frame is None or frame.get('sequence') == sequence:
                await asyncio.sleep(.04)
                continue
            if (frame.get('execution_id') != request.execution_id or type(frame.get('sequence')) is not int
                    or frame['sequence'] != sequence+1 or frame.get('tool') not in tools):
                raise InvalidResource('Tool request identity, order or capability changed')
            tool = tools[frame['tool']]
            arguments = frame.get('arguments')
            from run_control import RunControl
            key = scope_key(request.owner_id,request.task_id,request.run_id)
            if (folder/'cancel-requested').exists() or (await RunControl(executor.store).get(key))['cancel_requested']:
                raise InvalidResource('Tool submission was cancelled')
            # The endpoint approved this code before launch. At each call,
            # reread live capabilities and let the reservation check this exact
            # running receipt; the original repair assessment cannot be rerun
            # while this very attempt is active.
            await verify_current_scope(executor.store, executor.resource_repository, request)
            if run_config is not None and sequence:
                # The next frame acknowledges the previous response. The SQL
                # reservation and protected raw journal remain durable.
                (folder/'control'/f'tool-response-{sequence}.json').unlink(missing_ok=True)
            sequence = frame['sequence']
            response = {'execution_id': request.execution_id, 'sequence': sequence}
            target = folder/'control'/('tool-response-'+str(sequence)+'.json')
            if observation.get('tool_returned_error'):
                journal(target, {**response, 'error': 'Earlier Tool failure requires Recovery before further calls'})
                continue
            try:
                check_tool_continuation(calls.calls, tool, tools.values(),
                    metadata.get('config', {}).get('tool_reexecution_policies', ()))
            except InvalidResource as error:
                from execution_evidence import exception_text
                observation.setdefault('transport_errors', []).append(exception_text(error))
                observation['tool_returned_error'] = str(error)
                journal(target, {**response, 'error': str(error)})
                continue
            try:
                files = validate_tool_arguments(rules[tool.id],tool,arguments,resource_paths)
            except InvalidResource as error:
                from execution_evidence import exception_text, exception_facts
                rejected_arguments[tool.definition.name] = str(error)
                observation.setdefault('transport_errors',[]).append(exception_text(error))
                journal(target, {**response, 'error': str(error), 'issues':getattr(error,'issues',[]),
                    'diagnostics':exception_facts(error)})
                continue
            remote = tool.definition.binding.backend == 'mcp'
            if run_config is not None:
                staged_bytes = 0
                if not remote:
                    source = tool.definition.binding.artifact
                    staged_bytes = (worker_control_bytes
                        + len(json.dumps(tool.model_dump(mode='json'))) + len(json.dumps(arguments))
                        + sum((folder/'inputs'/Path(location).name).stat().st_size for location in files)
                        + (source.size_bytes if source is not None else 0))
                try:
                    attempt_storage_room(folder, run_config, entries=16 if remote else 32 + len(files),
                        size=staged_bytes + attempt_evidence_space(folder))
                except InvalidResource as error:
                    from execution_evidence import exception_text
                    observation.setdefault('transport_errors', []).append(exception_text(error))
                    observation['tool_returned_error'] = str(error)
                    journal(target, {**response, 'error': str(error)})
                    continue
            call_id = uuid4().hex
            try:
                await executor.store.reserve_tool_call(request,call_id,tool.id,digest(arguments))
            except ConcurrentUpdate as error:
                from execution_evidence import exception_text
                observation.setdefault('transport_errors', []).append(exception_text(error))
                journal(target, {**response, 'error': str(error)})
                observation['tool_returned_error'] = str(error)
                continue
            calls.start(tool,arguments,call_id=call_id)
            observation['mcp_report'] = json.loads(calls.path.read_text())
            record_observation(folder/'isolation.json',observation)
            issues = ()
            error_message = None
            business_error = False
            async with asyncio.timeout(max(.001,deadline-time.monotonic())):
                if remote:
                    try:
                        result = await call_mcp_tool(executor,request,tool,arguments)
                    except MCPResponseError as error:
                        if not error.result.is_error and error.result.artifact is not None:
                            raise
                        from execution_evidence import exception_text, record_cleanup_failure

                        result = error.result
                        record_cleanup_failure(MCPToolError(result) if result.is_error else None, error, source='mcp_response_evidence')
                        observation.setdefault('transport_errors', []).append(exception_text(error))
                    value, output = result.model_dump(mode='json'), result.structured_content
                    state, issues, error_message = response_outcome(result, tool.definition.output_schema)
                    business_error = state == 'returned_error'
                else:
                    packet,evidence = await execute_tool_worker(executor,request,metadata,folder,tool,arguments,files,call_id,deadline,input_hashes)
                    observation['tool_workers'].append(evidence)
                    if packet['status'] == 'error':
                        value = {'status': 'error', 'summary': packet.get('summary', ''), 'stderr': packet.get('stderr', '')}
                        error_message = value['stderr'] or value['summary'] or 'Python Tool failed'
                    else:
                        value = packet['tool_value']
                    output = value
                if not remote and error_message is None and tool.definition.output_schema is not None:
                    try:
                        validate_output(output,tool.definition.output_schema,
                            schema_validator(tool.definition.output_schema,require_object=False))
                    except ContractViolation as error:
                        issues, error_message = error.issues, str(error)
            encoded = json.dumps(value, allow_nan=False).encode()
            delivery_bytes = data['tool_rpc']['max_bytes']
            evidence_bytes = 0
            if run_config is not None:
                # Keep the raw journal and the wire response within the same
                # host quota as the published files. Allow for framing/errors.
                evidence_bytes = attempt_evidence_space(folder) + 8192
                _, remaining = attempt_storage_room(folder, run_config, entries=8, size=evidence_bytes)
                delivery_bytes = min(delivery_bytes, (remaining - evidence_bytes) // 2)
            if len(encoded) > delivery_bytes:
                import hashlib

                if business_error:
                    if result.artifact is None:
                        raise MCPResponseError(result) from InvalidResource('MCP failure response exceeds the approved evidence budget')
                    value = {'is_error': True, 'artifact': result.artifact.model_dump(mode='json'),
                             'preview': excerpt(error_message, 2000)}
                else:
                    error_message = error_message or 'Tool response exceeds approved delivery budget'
                    value = {'size_bytes': len(encoded), 'sha256': hashlib.sha256(encoded).hexdigest(),
                        'artifact': value.get('artifact') if remote else None}
            if not remote and error_message is None:
                from types import SimpleNamespace
                from docker_attempt import directory

                scope = SimpleNamespace(owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id,
                    execution_id=call_id)
                output_paths = data['tool_rpc'].get('output_paths', {}).get(tool.definition.name, {})
                try:
                    published = await asyncio.to_thread(stage_tool_outputs, directory(executor, scope)/'snapshot',
                        folder/'inputs', evidence['manifest'], output_paths, run_config=run_config,
                        reserved_bytes=evidence_bytes + 2 * len(encoded))
                except ConcurrentUpdate as error:
                    error_message = str(error)
                except InvalidResource as error:
                    if run_config is None:
                        raise
                    error_message = str(error)
                else:
                    for name, (location, checksum) in published.items():
                        input_hashes[location] = checksum
                        resource_paths[f'tool_outputs/{tool.definition.name}/{name}'] = location
                    evidence['published_outputs'] = sorted(published)
            if error_message is not None and not issues and not business_error:
                issues = (ContractIssue(error_code='tool_returned_error', actual_type=type(value).__name__,
                    component='MCP' if remote else 'PythonToolRuntime'),)
            state = 'returned_error' if business_error else 'returned_invalid' if error_message is not None else 'returned_valid'
            try:
                calls.finish(call_id,state,value=value,issues=issues)
                await executor.store.finish_tool_call(request,call_id,state,digest(value))
                observation['mcp_report'] = json.loads(calls.path.read_text())
                record_observation(folder/'isolation.json',observation)
                wire = {'error': excerpt(error_message, 2400)} if error_message is not None else {'result': value}
                if business_error:
                    wire.update(error_code='mcp_tool_error', call_id=call_id, result={
                        'is_error': True, 'preview': excerpt(error_message, 2000), 'artifact': value.get('artifact')})
                journal(target, {**response, **wire})
            except Exception as error:
                if not business_error:
                    raise
                from execution_evidence import record_cleanup_failure

                primary = MCPToolError(result)
                record_cleanup_failure(primary, error, source='mcp_failure_persistence')
                raise primary from error
            if error_message is not None and not business_error:
                observation['tool_returned_error'] = error_message[:2400]
            else:
                rejected_arguments.pop(tool.definition.name, None)
        _,out,_ = await runner
        if rejected_arguments and not observation.get('tool_returned_error'):
            observation['tool_returned_error'] = next(iter(rejected_arguments.values()))[:2400]
        return json.loads(out)
    finally:
        import sys

        primary = sys.exception()
        try:
            observation['mcp_report'] = json.loads(calls.path.read_text())
            record_observation(folder/'isolation.json',observation)
        except Exception as error:
            if primary is None:
                raise
            from execution_evidence import record_cleanup_failure

            record_cleanup_failure(primary, error, source='mcp_program_cleanup')
        finally:
            if not runner.done():
                runner.cancel()
            await asyncio.gather(runner,return_exceptions=True)


async def verify_policy_completion(executor,request,metadata,completion,saved):
    """SQL reservations, host journal and every isolated worker precede publishing."""
    import hashlib
    from pathlib import Path
    from types import SimpleNamespace
    from docker_attempt import directory, snapshot_manifest
    from parameter_contracts import read_report
    tools = policy_tools(request,metadata)
    policy = tool_policy(request)
    observation = completion['isolation']
    if observation.get('runtime_limits') != bounded_limits(metadata['config'],policy,tools):
        raise InvalidResource('Original bounded Tool domain limits differ')
    report = read_report(directory(executor,request)/'contracts',request)
    if report != completion.get('mcp_report') or report != observation.get('mcp_report'):
        raise InvalidResource('Original Tool journal differs from its SQL-bound evidence')
    reservations = saved['environment'].get('tool_calls', ())
    calls = report['calls']
    if len(reservations) != len(calls):
        raise InvalidResource('Original SQL Tool reservations are incomplete')
    by_id = {tool.id:tool for tool in tools}
    workers = {worker['call_id']:worker for worker in observation.get('tool_workers',())}
    for index,(reservation,call) in enumerate(zip(reservations,calls,strict=True)):
        tool = by_id.get(call['tool_id'])
        if (tool is None or reservation['call_id'] != call['call_id'] or reservation['tool_id'] != tool.id
                or reservation['tool_revision'] != tool.revision or call['tool_revision'] != tool.revision
                or reservation['arguments_digest'] != call['input_hash'] or reservation['policy_digest'] != policy.digest
                or reservation['state'] != call['state'] or call['state'] not in {'returned_valid', 'returned_invalid', 'returned_error'}
                or (call['state'] == 'returned_invalid' and completion['result']['status'] != 'error')):
            raise InvalidResource('Original Tool call differs from its SQL reservation')
        raw = call.get('raw')
        if raw is None or Path(raw['filename']).name != raw['filename']:
            raise InvalidResource('Tool call lacks an original result')
        raw_path = directory(executor,request)/'contracts'/raw['filename']
        if raw_path.is_symlink() or hashlib.sha256(raw_path.read_bytes()).hexdigest() != raw['sha256']:
            raise InvalidResource('Tool raw result changed')
        value = json.loads(raw_path.read_text())
        if digest(value) != reservation.get('result_digest'):
            raise InvalidResource('Tool raw value differs from SQL')
        check_tool_continuation(calls[:index], tool, tools,
            metadata.get('config', {}).get('tool_reexecution_policies', ()))
        if call['state'] == 'returned_error' and (tool.definition.binding.backend != 'mcp'
                or value.get('is_error') is not True or call.get('issues')):
            raise InvalidResource('Known MCP business failure lacks its original failure response')
        if call['state'] == 'returned_valid':
            if tool.definition.binding.backend == 'mcp':
                outcome, _, _ = response_outcome(MCPResult.model_validate(value), tool.definition.output_schema)
                if outcome != 'returned_valid':
                    raise InvalidResource('MCP successful call does not match its original response semantics')
            elif tool.definition.output_schema is not None:
                validate_output(value, tool.definition.output_schema,
                    schema_validator(tool.definition.output_schema,require_object=False))
        if tool.definition.binding.backend != 'python':
            continue
        worker = workers.get(call['call_id'])
        if worker is None:
            raise InvalidResource('Isolated Tool worker evidence missing')
        proof = worker['isolation']
        config = bounded_limits(metadata['config'],policy,tools,worker=True)
        if (not proof.get('writers_finished') or not proof.get('stop_confirmed')
                or proof['execution_id'] != call['call_id'] or proof['parent_execution_id'] != request.execution_id
                or proof['terminal_state']['Running'] or proof['terminal_state']['Pid'] != 0
                or proof['runtime_limits'] != config or proof['inspect']['Image'] != observation['inspect']['Image']):
            raise InvalidResource('Original Tool worker completion/stop/image proof is invalid')
        if tool.definition.binding.artifact is None and not proof.get('module_origin'):
            raise InvalidResource('System module origin evidence is missing')
        scope = SimpleNamespace(owner_id=request.owner_id,task_id=request.task_id,run_id=request.run_id,execution_id=call['call_id'])
        root = directory(executor,scope)
        if snapshot_manifest(root/'snapshot',config) != worker['manifest']:
            raise InvalidResource('Original Tool worker snapshot changed')


async def collect_worker_artifacts(executor,request,completion):
    """Use the parent's original Artifact/receipt, with deterministic cache keys."""
    from types import SimpleNamespace
    from docker_attempt import directory
    from collections import Counter
    artifacts = []
    workers = completion['isolation'].get('tool_workers', ())
    published = Counter(name for worker in workers for name in worker.get('published_outputs', ()))
    parent_names = {item['name'] for item in completion['manifest']}
    failed = {call['call_id'] for call in completion['mcp_report']['calls'] if call['state'] != 'returned_valid'}
    for worker in workers:
        call_id = worker['call_id']
        scope = SimpleNamespace(owner_id=request.owner_id,task_id=request.task_id,run_id=request.run_id,execution_id=call_id)
        snapshot = directory(executor,scope)/'snapshot'
        for item in worker['manifest']:
            name = item['name']
            title = name if (name in worker.get('published_outputs', ()) and published[name] == 1
                and name not in parent_names) else 'tools/'+call_id+'/'+name
            identity = digest([request.model_dump(mode='json'),'tool-worker',call_id,item])
            artifact = await executor.artifacts.save_file(snapshot/item['name'],allowed_directory=snapshot,
                owner_id=request.owner_id,task_id=request.task_id,run_id=request.run_id,execution_id=request.execution_id,
                id=identity,cache_key=identity,title=title,
                role='log' if call_id in failed or name.startswith(('displays/','mcp-results/contracts/')) else 'result')
            if artifact.original.sha256 != item['sha256'] or artifact.original.size_bytes != item['size']:
                raise InvalidResource('Tool worker Artifact changed during collection')
            artifacts.append(artifact)
    return artifacts


def mcp_program(request, tool):
    """Split one approved top-level call, preserving one Kernel and execution ID."""
    tree = ast.parse(request.code)
    compile(tree, '<approved-codeact>', 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    index, statement = next((index, statement) for index, statement in enumerate(tree.body)
        if isinstance(statement, (ast.Assign, ast.Expr)) and isinstance(statement.value, ast.Call)
        and isinstance(statement.value.func, ast.Name) and statement.value.func.id == tool.definition.name)
    call = statement.value
    suffix_id = digest(request.execution_id)[:24]
    args_name, value_name = '_bioagent_mcp_args_' + suffix_id, '_bioagent_mcp_value_' + suffix_id
    arguments = ast.Assign(targets=[ast.Name(id=args_name, ctx=ast.Store())],
        value=ast.Dict(keys=[ast.Constant(keyword.arg) for keyword in call.keywords],
                       values=[keyword.value for keyword in call.keywords]))
    prefix = ast.Module(body=[*tree.body[:index], arguments], type_ignores=[])
    suffix = list(tree.body[index+1:])
    if isinstance(statement, ast.Assign):
        suffix.insert(0, ast.Assign(targets=statement.targets, value=ast.Name(id=value_name, ctx=ast.Load())))
    return {'prefix': ast.unparse(ast.fix_missing_locations(prefix)),
            'suffix': ast.unparse(ast.fix_missing_locations(ast.Module(body=suffix, type_ignores=[]))) or 'pass',
            'args_name': args_name, 'value_name': value_name}


async def continue_mcp_attempt(executor, request, metadata, folder, observation, packet, deadline, extra):
    """One exact approved host call between two Driver phases; never replay it."""
    import hashlib
    import time

    from capability_authorization import independently_authorize
    from docker_attempt import journal, record_observation

    tool = selected_tool(request, metadata)
    arguments = packet['mcp_arguments']
    calls = ToolCallJournal(folder / 'contracts', request.model_dump(mode='json'))
    response = {'execution_id': request.execution_id}
    value = None
    if digest(arguments) != digest(request.parameters):
        response['error'] = 'MCP parameters differ from exact approved arguments'
    else:
        await independently_authorize(executor, request)
        if deadline <= time.monotonic():
            raise InvalidResource('Approved code budget expired before MCP submission')
        call_id = calls.start(tool, arguments)
        observation['mcp_report'] = json.loads(calls.path.read_text())
        record_observation(folder / 'isolation.json', observation)
        try:
            import asyncio

            async with asyncio.timeout(max(.001, deadline - time.monotonic())):
                try:
                    value = await call_mcp_tool(executor, request, tool, arguments)
                except MCPResponseError as error:
                    value = error.result
                    if not value.is_error and value.artifact is not None:
                        raise
                    from execution_evidence import exception_text

                    observation.setdefault('transport_errors', []).append(exception_text(error))
            state, issues, error_message = response_outcome(value, tool.definition.output_schema)
            raw = value.model_dump(mode='json')
            encoded = json.dumps(raw, allow_nan=False).encode()
            limit = min(metadata['config']['max_file_bytes'], metadata['config']['max_workspace_bytes'])
            if len(encoded) > limit:
                observation['mcp_delivery_error'] = {'code': 'response_quota_exceeded', 'size_bytes': len(encoded),
                    'sha256': hashlib.sha256(encoded).hexdigest(),
                    'artifact': value.artifact.model_dump(mode='json') if value.artifact else None}
                raise InvalidResource('MCP response exceeds the approved file/workspace delivery budget')
            calls.finish(call_id, state, value=raw, issues=issues)
            if error_message is not None:
                response['error'] = error_message
                response['error_code'] = 'mcp_tool_error' if value.is_error else 'tool_output_contract_invalid'
            else:
                response['result'] = raw
        except Exception as error:
            from execution_evidence import record_cleanup_failure
            from external_authorization import ExternalAuthorizationRejected, ExternalMCPSchemaChanged, ExternalMCPUnavailable

            if isinstance(error, (ExternalAuthorizationRejected, ExternalMCPSchemaChanged, ExternalMCPUnavailable)):
                raise

            primary = MCPToolError(value) if value is not None and value.is_error else InvalidResource(
                'MCP outcome remains unknown: ' + type(error).__name__)
            if value is not None and value.is_error:
                record_cleanup_failure(primary, error, source='mcp_continuation_evidence')
            try:
                observation['mcp_report'] = json.loads(calls.path.read_text())
                record_observation(folder / 'isolation.json', observation)
            except Exception as secondary:
                record_cleanup_failure(primary, secondary, source='mcp_continuation_cleanup')
            raise primary from error
    try:
        observation['mcp_report'] = json.loads(calls.path.read_text())
        record_observation(folder / 'isolation.json', observation)
        response['remaining_seconds'] = deadline - time.monotonic()
        if response['remaining_seconds'] <= 0:
            raise InvalidResource('No approved code budget remains after MCP')
        target = folder / 'control' / 'mcp-response.json'
        journal(target, response)
    except Exception as error:
        if value is not None and value.is_error:
            from execution_evidence import record_cleanup_failure

            primary = MCPToolError(value)
            record_cleanup_failure(primary, error, source='mcp_continuation_delivery')
            raise primary from error
        raise
    _, output, _ = await executor._cli('exec', observation['container_id'], 'python', '/bioagent/driver.py',
        '--resume-mcp', '/bioagent/request.json', *extra,
        '--response-sha256', hashlib.sha256(target.read_bytes()).hexdigest(),
        timeout=response['remaining_seconds'] + 35)
    return json.loads(output)


async def execute_mcp(executor, request, metadata, tool):
    from docker_attempt import directory, journal
    from execution import execution_outcome, record_preflight_rejection, save_execution_proof
    from resources import HTTPConnection, UserContext
    from runtime_store import scope_key

    manager = executor.mcp_manager
    if manager is None or manager.network_policy is None:
        raise InvalidResource('Trusted MCP calls require the configured restricted MCPManager')
    service = await executor.resource_repository.get(UserContext(user_id=request.owner_id),
        tool.definition.binding.service_id, revision=tool.definition.binding.service_revision)
    if not isinstance(service.definition.connection, HTTPConnection):
        return await record_preflight_rejection(executor.store, request,
            'Isolated MCP handoff supports approved HTTP services only', code='tool_handoff_rejected')
    environment = {'run_key': scope_key(request.owner_id, request.task_id, request.run_id),
        'config_hash': metadata['config_hash']}
    folder = directory(executor, request)
    prior = await executor.store.get_execution(request)
    if prior is None:
        prior = await executor.store.claim_execution(request, environment)
    if prior:
        if {k: v for k, v in prior['environment'].items() if k != 'completion_digest'} != environment:
            raise InvalidResource('Original MCP execution environment changed')
        result = await executor._query_receipt(request, prior)
        if result is not None:
            return result
        return execution_outcome(request, status='unknown', phase='submission', submission='unknown',
            code='mcp_call_unresolved', summary='Original MCP call requires reconciliation and was not repeated')
    folder.mkdir(parents=True)
    calls = ToolCallJournal(folder / 'contracts', request.model_dump(mode='json'))
    call_id = calls.start(tool, request.parameters)
    report = json.loads(calls.path.read_text())
    await executor.store.mark_execution(request, 'running')
    response = None
    try:
        transport_errors = ()
        try:
            response = await call_mcp_tool(executor, request, tool, request.parameters)
        except MCPResponseError as error:
            response = error.result
            if not response.is_error and response.artifact is not None:
                raise
            from execution_evidence import exception_text

            transport_errors = (exception_text(error),)
        value = response.model_dump(mode='json')
        state, issues, error_message = response_outcome(response, tool.definition.output_schema)
        calls.finish(call_id, state, value=value, issues=issues)
        journal(folder / 'mcp-response.json', value)
        report = json.loads(calls.path.read_text())
        result = execution_outcome(request, status='error' if response.is_error or issues else 'success',
            phase='completed', submission='submitted', stdout=response.preview,
            code='mcp_tool_error' if response.is_error else 'tool_output_contract_invalid' if issues else None,
            stderr=error_message or '', summary=error_message or 'Approved MCP response received',
            contract_report=report, transport_errors=transport_errors)
    except Exception as error:
        from execution_evidence import exception_text, excerpt, record_cleanup_failure

        if response is not None and response.is_error:
            primary = MCPToolError(response)
            record_cleanup_failure(primary, error, source='mcp_execution_evidence')
        else:
            primary = error
        try:
            report = json.loads(calls.path.read_text())
        except Exception as secondary:
            record_cleanup_failure(primary, secondary, source='mcp_report_read')
        result = execution_outcome(request, status='unknown', phase='submission', submission='unknown',
            code='mcp_call_unresolved', summary='MCP execution requires reconciliation: ' + excerpt(exception_text(primary), 2000),
            stderr=exception_text(primary),
            contract_report=report)
    if result.status == 'unknown':
        try:
            save_execution_proof(folder / 'result.json', request, result)
            await executor.store.mark_execution(request, result.status, result)
        except Exception as error:
            if response is not None and response.is_error:
                primary = MCPToolError(response)
                record_cleanup_failure(primary, error, source='mcp_unresolved_receipt_persistence')
                raise primary from error
            raise
        return result
    completion = {'protocol': 'mcp-completion/v1', 'request': request.model_dump(mode='json'),
        'environment': environment, 'result': result.model_dump(mode='json'), 'response': value}
    pending = result.model_copy(update={'execution_phase': 'collection', 'error_code': 'collection_failed'})
    try:
        journal(folder / 'computation.json', completion)
        await executor.store.mark_execution(request, result.status, pending, completion_digest=digest(completion))
    except Exception as error:
        if response.is_error:
            primary = MCPToolError(response)
            from execution_evidence import record_cleanup_failure

            record_cleanup_failure(primary, error, source='mcp_completion_persistence')
            raise primary from error
        raise
    from docker_attempt import collect_completion

    try:
        return await collect_completion(executor, request, await executor.store.get_execution(request))
    except (OSError, InvalidResource):
        return pending


async def collect_mcp_response(executor, request, saved, completion, *, collect=True):
    from docker_attempt import directory
    from execution import save_execution_proof

    original = ExecutionResult.model_validate(completion['result'])
    if not collect:
        return original.model_copy(update={'execution_phase': 'collection', 'error_code': 'collection_required'})
    if any(call['state'] == 'returned_error' for call in (original.contract_report or {}).get('calls', ())):
        from parameter_contracts import collect_report, read_report

        report_root = directory(executor, request) / 'contracts'
        if read_report(report_root, request) != original.contract_report:
            raise InvalidResource('Host MCP journal differs from SQL-bound completion evidence')
        result = await collect_report(report_root, request, executor.artifacts, original)
    else:
        artifact = await executor.artifacts.save_bytes(json.dumps(completion['response']).encode(),
            owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id,
            execution_id=request.execution_id, filename='mcp-result.json',
            id=saved['environment']['completion_digest'], cache_key=saved['environment']['completion_digest'])
        result = original.model_copy(update={'artifacts': (artifact,)})
    save_execution_proof(directory(executor, request) / 'result.json', request, result)
    return await executor.store.reconcile_execution(request, result, environment=saved['environment'])
