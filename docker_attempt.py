"""Private attempt operations owned by DockerExecutor; no graph or retry policy.

Output lives on a bounded tmpfs. A bounded archive precedes termination because
tmpfs does not survive stopping. Only the host snapshot is collected after stop.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import stat
import sys
import time
import tarfile
from tempfile import TemporaryDirectory
from uuid import uuid4
from pathlib import Path

from agent_types import ExecutionRecord, ExecutionResult
from capability_contracts import TOOL_CALLS_V2
from execution import execution_outcome, rejected_execution, save_execution_proof
from planning import fingerprint
from resources import ConcurrentUpdate, InvalidResource, ResourceRecord
from runtime_store import scope_key


def directory(executor, request):
    return executor._directory(scope_key(request.owner_id, request.task_id, request.run_id)) / 'attempts' / fingerprint(request.execution_id)


def journal(path, data):
    temporary = path.with_name(path.name + '.' + uuid4().hex + '.partial')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(data, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def record_observation(path, observation):
    """Keep the first confirmed stop across the launcher, cancel and guard writers."""
    with path.with_suffix('.lock').open('ab') as lock:
        if os.name == 'nt':
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            prior = json.loads(path.read_text(encoding='utf-8'))
            for field in ('identity', 'execution_id', 'request_digest', 'container_name'):
                if prior.get(field) != observation.get(field):
                    raise ConcurrentUpdate('Attempt journal identity changed')
            if prior.get('stop_confirmed'):
                observation['stop_confirmed'] = True
                for field in ('container_id', 'terminal_state', 'removed_before_start', 'launch_skipped', 'reaped'):
                    if field in prior:
                        observation[field] = prior[field]
        journal(path, observation)


def attempt_storage_room(folder, config, *, entries=0, size=0):
    """Remaining host space across the run's attempts, including transient files."""
    free_entries, free_bytes = config['max_files'], config['max_workspace_bytes']
    for path in folder.parent.rglob('*'):
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue  # A concurrent stop journal can atomically rename a temporary file.
        free_entries -= 1
        if stat.S_ISREG(info.st_mode):
            free_bytes -= info.st_size
        elif not stat.S_ISDIR(info.st_mode):
            raise InvalidResource('Unexpected file in the run attempt store')
    if free_entries < entries or free_bytes < size:
        raise InvalidResource('Run attempt storage quota exhausted')
    return free_entries, free_bytes


def attempt_evidence_space(folder):
    observation = folder / 'isolation.json'
    return 128 * 1024 + (4 * observation.stat().st_size if observation.is_file() else 0)


async def export_snapshot(executor, cid, folder, config, *, run_config=None, evidence_bytes=0):
    """Bound a raw archive before parsing; never extract links or special files."""
    archive = folder / 'output.tar'
    archive_limit = config['max_workspace_bytes'] + (config['max_files'] + 64) * 4096
    file_limit = config['max_files'] + 64
    byte_limit = config['max_workspace_bytes']
    if run_config is not None:
        entries, space = attempt_storage_room(folder, run_config, entries=8, size=evidence_bytes + 10240)
        # The archive and extracted bytes can briefly coexist on the host.
        space -= evidence_bytes
        archive_limit = min(archive_limit, space)
        file_limit = min(file_limit, entries - 8)
    try:
        await _extract_snapshot(executor, cid, folder, archive, archive_limit, file_limit, byte_limit,
            space if run_config is not None else None)
    finally:
        if run_config is not None:
            archive.unlink(missing_ok=True)


async def _extract_snapshot(executor, cid, folder, archive, archive_limit, file_limit, byte_limit, host_space):
    process = await asyncio.create_subprocess_exec(executor.docker, 'exec', cid, 'tar', '-C', '/workspace', '-cf', '-', '.',
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    total = 0
    try:
        async with asyncio.timeout(30):
            with archive.open('xb') as stream:
                while chunk := await process.stdout.read(65536):
                    total += len(chunk)
                    if total > archive_limit:
                        raise InvalidResource('Output archive exceeds limit')
                    stream.write(chunk)
            if await process.wait():
                raise InvalidResource('Output changed during archive or archive failed')
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    if host_space is not None:
        byte_limit = min(byte_limit, host_space - total)
    with TemporaryDirectory(dir=folder, prefix='snapshot-') as temporary:
        target = Path(temporary) / 'contents'
        target.mkdir()
        with tarfile.open(archive) as tar:
            size, count = 0, 0
            for member in tar:
                count += 1
                size += member.size
                name = Path(member.name)
                if name.is_absolute() or '..' in name.parts or not (member.isdir() or member.isfile()) or count > file_limit or size > byte_limit:
                    raise InvalidResource('Unsafe output archive')
                path = target / name
                if member.isdir():
                    path.mkdir(parents=True, exist_ok=True)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open('xb') as stream, tar.extractfile(member) as source:
                        shutil.copyfileobj(source, stream)
        target.rename(folder / 'snapshot')


async def stop(executor, observation):
    target = observation.get('container_id') or observation.get('container_name')
    if not target:
        return False
    code, out, _ = await executor._cli('inspect', target, check=False)
    if code:
        return False  # Absence without an earlier terminal observation is not proof.
    info = json.loads(out)[0]
    if info['Config']['Labels'].get('bioagent.attempt') != observation['identity']:
        raise ConcurrentUpdate('Attempt container identity changed')
    if (not observation.get('container_id') and observation.get('expected_image_id')
            and info['Image'] != observation['expected_image_id']):
        raise ConcurrentUpdate('Attempt container image changed')
    cid = info['Id']
    if observation.get('container_id') and cid != observation['container_id']:
        raise ConcurrentUpdate('Attempt container ID changed')
    observation['container_id'] = cid
    if info['State']['Status'] == 'created':
        # Removing an inactive container also revokes any delayed start by ID.
        code, _, _ = await executor._cli('rm', cid, check=False)
        if code:
            return False
        observation.update(stop_confirmed=True, terminal_state=info['State'], removed_before_start=True)
        return True
    if info['State'].get('Paused'):
        await executor._cli('unpause', cid)
    if info['State']['Running']:
        await executor._cli('kill', cid, check=False)
    await executor._cli('wait', cid, timeout=20)
    _, out, _ = await executor._cli('inspect', cid)
    info = json.loads(out)[0]
    if info['Id'] != cid or info['Config']['Labels'].get('bioagent.attempt') != observation['identity']:
        raise ConcurrentUpdate('Attempt container identity changed during stop')
    confirmed = (info['State']['Status'] == 'exited' and not info['State']['Running']
                 and info['State']['Pid'] == 0)
    observation['stop_confirmed'] = confirmed
    observation['terminal_state'] = info['State']
    return confirmed


async def stage(executor, request, metadata, folder):
    from capability_resolver import execution_input_namespace, execution_input_paths
    config = metadata['config']
    from public_fetch import verified_policy
    fetch = await verified_policy(executor, request) if request.execution_domain=='public_fetch' else None
    if metadata.get('status') in {'stopped', 'released'}:
        raise InvalidResource('Execution environment is no longer available')
    if config['network'] != 'none' or metadata.get('scoped_mcp_credentials') or config.get('credential_provider_module'):
        raise InvalidResource('Attempt isolation requires no network or business credentials')
    if request.timeout_seconds is None:
        raise InvalidResource('Attempt isolation requires a finite deadline')
    if request.step_context is None:
        raise InvalidResource('Attempt isolation requires an explicit step context')
    records = [ResourceRecord.model_validate(r) for r in metadata['manifest']['resources']]
    permitted = set(request.allowed_resource_ids)
    selected = [r for r in records if r.id in permitted]
    from docker_tools import selected_tool, policy_tools, tool_policy
    tool = selected_tool(request, metadata)
    tools = policy_tools(request, metadata)
    policy = tool_policy(request)
    shared_storage = policy is not None and policy.protocol == TOOL_CALLS_V2
    remote_tool = tool is not None and tool.definition.binding.backend == 'mcp'
    if any(r.kind.value == 'mcp_service' for r in selected) and not (remote_tool or tools):
        raise InvalidResource('This Tool requires a separately verified execution domain')
    sid = fingerprint([request.step_id, request.step_context.signature, request.step_context.attempt, metadata.get('generation', 0)])
    entry = metadata['steps'].get(sid)
    if not entry or entry['committed'] or entry['context'] != request.step_context.model_dump(mode='json') or entry['parameters'] != request.parameters:
        raise ConcurrentUpdate('Prepare the exact current uncommitted step attempt')
    from execution_steps import is_file_recovery, artifact_file_location
    if any(not is_file_recovery(k,a) for k,a in request.step_context.recovery_inputs.items()):
        raise InvalidResource('Tool recovery is outside phase one')
    namespace_files = entry.get('file_recovery_inputs', {})
    if set(namespace_files) != set(request.step_context.recovery_inputs):
        raise InvalidResource('Prepared file recovery differs from its pinned context')
    namespace = execution_input_namespace(execution_input_paths(request, records, metadata['manifest']['data_locations']), entry['inputs'])
    if entry.get('file_recovery_inputs'):
        namespace['recovery'] = dict(entry['file_recovery_inputs'])
    previous_artifacts = {}
    if request.input_admission:
        from capability_authorization import approved_plan_view
        from execution import approved_previous_artifacts

        key = scope_key(request.owner_id, request.task_id, request.run_id)
        view = await approved_plan_view(executor.store, key)
        step = next(step for step in view.plan.draft.steps if step.id == request.step_id)
        run_state = await executor.store.load(key)
        previous_artifacts = await approved_previous_artifacts(executor.store, run_state, request, step)
        if fetch is not None and previous_artifacts:
            public_executions = {entry['request']['execution_id'] for entry in run_state.get('executions', ())
                                 if entry['request'].get('execution_domain') == 'public_fetch'}
            if any(artifact.execution_id not in public_executions for artifact in previous_artifacts.values()):
                raise InvalidResource('Public download can inherit only outputs of public fetch executions')
    else:
        # Legacy direct callers have no graph projection. Still require original SQL receipts.
        for raw in entry.get('isolated_records', []):
            record = ExecutionRecord.model_validate(raw)
            if fetch is not None and record.request.execution_domain != 'public_fetch':
                continue
            saved = await executor.store.get_execution(record.request)
            if not saved or not saved['result']:
                raise ConcurrentUpdate('Previous execution receipt missing')
            result = ExecutionResult.model_validate(saved['result'])
            if result.status == 'success' and record.request.step_context == request.step_context:
                for artifact in result.artifacts:
                    if artifact.role not in {'log', 'raw', 'input'}:
                        previous_artifacts[artifact.title or artifact.original.filename] = artifact
    previous = {}
    for name, artifact in previous_artifacts.items():
        await executor.artifacts.verify(artifact, owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id)
        previous[name] = str(await executor.storage.verify(artifact.original, owner_id=request.owner_id))
    if previous:
        namespace['previous'] = previous
    staged = folder / 'inputs'
    staged.mkdir()
    run = executor._directory(scope_key(request.owner_id, request.task_id, request.run_id))
    def copy(values, group=None):
        output = {}
        for name, value in values.items():
            if isinstance(value, dict):
                output[name] = copy(value, name)
                continue
            source = Path(value) if value in previous.values() else run / value.lstrip('/')
            if source.is_symlink() or not source.is_file():
                raise InvalidResource('Input must be a verified regular file')
            artifact = (previous_artifacts.get(name) if group == 'previous' else
                request.step_context.recovery_inputs.get(name) if group == 'recovery' else None)
            target = staged / (Path(artifact_file_location(artifact)).name if artifact else fingerprint([name, str(source)]) + source.suffix)
            if shared_storage:
                attempt_storage_room(folder, config, entries=8, size=source.stat().st_size + attempt_evidence_space(folder))
            if not target.exists():
                shutil.copyfile(source, target)
            if artifact:
                with target.open('rb') as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != artifact.original.sha256:
                        raise InvalidResource('Recovered Artifact bytes changed during input materialization')
            target.chmod(0o444)
            output[name] = '/inputs/' + target.name
        return output
    bound = await asyncio.to_thread(copy, namespace)
    if request.input_admission and getattr(executor, 'skill_input_storage', None) is not None:
        from capability_contracts import FinalCapabilityScope
        from resources import UserContext
        from skills import approved_skill_files

        grant = FinalCapabilityScope.model_validate(request.capability_scope).grant(request.step_id)
        attachments = await approved_skill_files(executor.resource_repository, executor.skill_input_storage,
            UserContext(user_id=request.owner_id), grant.skill_refs)
        if attachments:
            def stage_skills():
                paths = {}
                for skill, files in attachments.items():
                    paths[skill] = {}
                    for name, content in files.items():
                        target = staged / (fingerprint(['skill', skill, name]) + Path(name).suffix)
                        if shared_storage:
                            attempt_storage_room(folder, config, entries=8, size=len(content) + attempt_evidence_space(folder))
                        target.write_bytes(content)
                        target.chmod(0o444)
                        paths[skill][name] = '/inputs/' + target.name
                return paths
            bound['skill'] = await asyncio.to_thread(stage_skills)
    data = request.model_dump(mode='json')
    if fetch is not None:
        data = {field: data[field] for field in ('execution_domain', 'execution_id', 'language', 'code',
            'timeout_seconds')}
        data.update(owner_id='public',task_id='public',run_id=request.execution_id,parameters={}, allowed_resource_ids=[])
        if request.input_admission:
            data['input_admission'] = {'protocol': request.input_admission.protocol}
    data.update(workspace='/workspace', session_id=fingerprint(request.execution_id), allow_kernel_start=True,
                bound_inputs=bound, inputs={}, recovery_inputs={}, require_application_completion=True)
    control = folder / 'control'
    control.mkdir()
    manifest = {**metadata['manifest'], 'resources': [], 'mounts': {}, 'data_locations': {}, 'credential_provider_module': None, 'skill_locations': {}}
    if fetch is not None:
        manifest = {k:v for k,v in manifest.items() if k in {'environment','languages','python','r','bash','libraries'}}
        manifest.update(owner_id='public',resources=[],mounts={},credential_provider_module=None)
    if policy is not None:
        from docker_tools import tool_output_paths

        data['tool_rpc'] = {'tools': [item.definition.name for item in tools],
            'request_file': '/tmp/bioagent-driver/tool-request.json',
            'output_paths': tool_output_paths([item.filename or item.name for item in step.outputs], tools),
            'max_bytes': min(config['max_file_bytes'], config['max_workspace_bytes']//(
                4 if shared_storage else 4*policy.max_calls_per_step_attempt))}
    elif remote_tool:
        from docker_tools import mcp_program
        data['mcp_handoff'] = mcp_program(request, tool)
    elif tool is not None:
        if tool.definition.binding.artifact is None:
            raise InvalidResource('Isolated Python Tools require an approved source Artifact')
        source = await executor.storage.verify(tool.definition.binding.artifact, owner_id=tool.owner_id)
        destination = staged / (fingerprint([tool.id, tool.revision]) + '.py')
        shutil.copyfile(source, destination)
        destination.chmod(0o444)
        manifest.update(resources=[tool.model_dump(mode='json')], isolated_tool_call=True,
            mounts={tool.owner_id + ':' + tool.definition.binding.artifact.key: '/inputs/' + destination.name})
        runtime = control / 'runtime'
        runtime.mkdir()
        for module in ('execution_bindings.py', 'parameter_contracts.py'):
            shutil.copyfile(Path(__file__).with_name(module), runtime / module)
    driver = Path(__file__).with_name('execution_driver.py')
    manifest_json = json.dumps(manifest)
    if shared_storage:
        attempt_storage_room(folder, config, entries=8,
            size=len(manifest_json) + driver.stat().st_size + attempt_evidence_space(folder))
    (control / 'manifest.json').write_text(manifest_json, encoding='utf-8')
    shutil.copyfile(driver, control / 'driver.py')
    if request.input_admission:
        from execution import verify_staged_inputs
        def resolve(location):
            if location == '/workspace':
                work = folder / 'validation-workspace'
                work.mkdir(exist_ok=True)
                return work
            path = staged / Path(location).name
            if not location.startswith('/inputs/'):
                raise InvalidResource('Input namespace escaped attempt')
            return path
        data['input_materialization'] = {'hashes': await verify_staged_inputs(executor, request, bound, '/workspace', resolve_path=resolve)}
    request_json = json.dumps(data)
    if shared_storage:
        attempt_storage_room(folder, config, entries=8, size=len(request_json) + attempt_evidence_space(folder))
    (control / 'request.json').write_text(request_json, encoding='utf-8')
    return data, sid


def attempt_arguments(config, image, observation, host):
    uid, gid = config['user'].split(':')
    return ['create', '--pull=never', '--name', observation['container_name'], '--label', 'bioagent.attempt=' + observation['identity'],
            '--init', '--read-only', '--cap-drop=ALL', '--security-opt=no-new-privileges', '--security-opt=seccomp=builtin',
            '--user', config['user'], '--network=none', '--cpus', str(config['cpus']), '--memory', str(config['memory_bytes']),
            '--memory-swap', str(config['memory_bytes']), '--pids-limit', str(config['pids']),
            '--ulimit', f"fsize={config['max_file_bytes']}:{config['max_file_bytes']}",
            '--tmpfs', f"/workspace:rw,nosuid,nodev,size={config['max_workspace_bytes']},nr_inodes={config['max_files']+64},uid={uid},gid={gid},mode=0700",
            '--tmpfs', f"/tmp:rw,nosuid,nodev,size={min(config['memory_bytes']//4,512*1024**2)}",
            '--mount', f'type=bind,source={host / "inputs"},target=/inputs,readonly,bind-recursive=readonly,bind-propagation=rprivate',
            '--mount', f'type=bind,source={host / "control"},target=/bioagent,readonly,bind-recursive=readonly,bind-propagation=rprivate',
            '--workdir=/workspace', '--env=HOME=/tmp', '--env=MPLBACKEND=Agg', '--entrypoint=sleep',
            image, 'infinity']


async def inspect_attempt(executor, request, metadata, observation, config, isolation, *, preparation_only=False):
    uid = config['user'].split(':')[0]
    _, out, _ = await executor._cli('inspect', observation['container_id'])
    info = json.loads(out)[0]
    observation['inspect'] = info
    await executor.verify_dependency_execution(request, metadata, container_info=info)
    hc = info['HostConfig']
    from public_fetch import request_grant, inspect_network
    fetch = request_grant(request) if request.execution_domain=='public_fetch' and not preparation_only else None
    inspect_network(info, fetch)
    if fetch is not None: observation['public_fetch']=fetch.model_dump(mode='json')
    host = executor.host_root / isolation.parent.relative_to(executor.root)
    expected_mounts = {'/inputs': str(host / 'inputs'), '/bioagent': str(host / 'control')}
    mounts = info['Mounts']
    _, gid = config['user'].split(':')
    workspace = (f"rw,nosuid,nodev,size={config['max_workspace_bytes']},nr_inodes={config['max_files']+64},"
                 f"uid={uid},gid={gid},mode=0700")
    tmp = f"rw,nosuid,nodev,size={min(config['memory_bytes']//4,512*1024**2)}"
    if (not hc['ReadonlyRootfs'] or info['Config']['User'] != config['user']
            or info['Config']['WorkingDir'] != '/workspace' or hc.get('Tmpfs') != {'/workspace': workspace, '/tmp': tmp}
            or hc.get('Privileged') or hc.get('CapAdd') or 'ALL' not in hc['CapDrop']
            or hc.get('PidMode') == 'host' or hc.get('IpcMode') == 'host' or hc.get('Devices')
            or hc.get('DeviceRequests') or hc.get('PortBindings') or hc['Memory'] != config['memory_bytes']
            or hc['MemorySwap'] != config['memory_bytes'] or hc['PidsLimit'] != config['pids']
            or hc['NanoCpus'] != int(config['cpus']*10**9)
            or len(mounts) != len(expected_mounts) or {m['Destination'] for m in mounts} != set(expected_mounts)
            or any(m['Type'] != 'bind' or m['RW'] or m['Source'] != expected_mounts[m['Destination']]
                or m.get('Propagation') != 'rprivate' for m in mounts)):
        raise InvalidResource('Actual attempt configuration differs')
    probe = "import json,pathlib; s=dict(l.split(':',1) for l in pathlib.Path('/proc/self/status').read_text().splitlines() if ':' in l); print(json.dumps({'status':{k:s[k].strip() for k in ['Uid','CapEff','NoNewPrivs','Seccomp']},'cgroup':{k:pathlib.Path('/sys/fs/cgroup/'+k).read_text().strip() for k in ['memory.max','pids.max','cpu.max']}}))"
    _, out, _ = await executor._cli('exec', observation['container_id'], 'python', '-I', '-c', probe)
    observation['runtime_probe'] = json.loads(out)
    actual = observation['runtime_probe']
    quota, period = map(int, actual['cgroup']['cpu.max'].split())
    if (actual['status']['Uid'].split()[0] != uid or actual['status']['CapEff'] != '0000000000000000'
            or actual['status']['NoNewPrivs'] != '1' or actual['status']['Seccomp'] != '2'
            or int(actual['cgroup']['memory.max']) != config['memory_bytes']
            or int(actual['cgroup']['pids.max']) != config['pids'] or abs(quota/period-config['cpus']) > .001):
        raise InvalidResource('Runtime restrictions are not effective')
    record_observation(isolation, observation)
    if not preparation_only:
        await executor.store.mark_execution(request, 'running')


def attempt_resource_view(request, metadata):
    if not request.capability_scope:
        return metadata
    from capability_contracts import FinalCapabilityScope, ResourceRef

    grant = FinalCapabilityScope.model_validate(request.capability_scope).grant(request.step_id)
    if not grant.external_refs:
        return metadata
    context = request.step_context
    identity = fingerprint([request.step_id, context.signature, context.attempt, metadata.get('generation', 0)])
    resources = metadata['steps'].get(identity, {}).get('external_resource_records', ())
    if tuple(ResourceRef.from_record(ResourceRecord.model_validate(record)) for record in resources) != grant.external_refs:
        raise InvalidResource('Attempt external resources differ from the approved revisions')
    return {**metadata, 'manifest': {**metadata['manifest'], 'resources': [*metadata['manifest']['resources'], *resources]}}


async def prepare_kernel(executor, observation, isolation, extra):
    """Persist preparation evidence before stop destroys the private tmpfs."""
    from execution_evidence import diagnostic_value, exception_facts
    try:
        code, stdout, stderr = await executor._cli('exec', observation['container_id'], 'python', '/bioagent/driver.py',
            '--prepare-session', '/bioagent/request.json', *extra, timeout=35, check=False)
        observation['kernel_preparation'] = diagnostic_value({'returncode':code, 'stdout':stdout, 'stderr':stderr})
        record_observation(isolation, observation)
        packet = json.loads(stdout)
        observation['preparation'] = diagnostic_value(packet)
        record_observation(isolation, observation)
        if (code != 0 or not isinstance(packet, dict) or packet.get('status') != 'success'
                or packet.get('execution_id') != observation['execution_id']):
            detail = (packet.get('stderr') or packet.get('summary') or stderr or 'Invalid preparation identity/status'
                      if isinstance(packet, dict) else 'Preparation is not an object')
            raise InvalidResource('Kernel preparation failed before user submission') from RuntimeError(detail)
        return packet
    except Exception as error:
        error.diagnostics = {key: observation[key] for key in ('kernel_preparation', 'preparation') if key in observation}
        observation['preparation_exception'] = exception_facts(error)
        try:
            record_observation(isolation, observation)
        except Exception as archive_error:
            from execution_evidence import record_cleanup_failure
            record_cleanup_failure(archive_error, error, source='kernel preparation evidence awaiting persistence')
            raise archive_error from error
        raise


async def recheck_preparation(executor, request, metadata):
    """Check current staging/kernel in a guarded private attempt; never dispatch code or write a receipt."""
    key = scope_key(request.owner_id, request.task_id, request.run_id)
    nonce = uuid4().hex
    folder = executor._directory(key) / 'attempts' / fingerprint(['preparation-check', nonce])
    folder.mkdir(parents=True, exist_ok=False)
    isolation = folder / 'isolation.json'
    observation = {'protocol':'docker-attempt/v1', 'identity':fingerprint(nonce),
        'execution_id':request.execution_id, 'request_digest':fingerprint(request),
        'run_key':key, 'container_name':'bioagent-attempt-check-' + nonce,
        'deadline':time.time()+45, 'stop_confirmed':False, 'preparation_only':True,
        'business_dispatch_attempted':False,
        'expected_image_id':metadata.get('execution_image', {}).get('image_id', metadata['config']['image'])}
    record_observation(isolation, observation)
    try:
        heartbeat = json.loads((executor.root / 'attempt-guard.json').read_text())
        if time.time()-heartbeat['observed_at']>2:
            raise InvalidResource('Independent attempt guard is not healthy')
        data, _ = await stage(executor, request, metadata, folder)
        # No model/business code is sent even though prepare-session cannot execute it.
        data['code'] = 'raise RuntimeError("Preparation check must never execute business code")'
        journal(folder / 'control' / 'request.json', data)
        from capability_contracts import digest
        image = observation['expected_image_id']
        host = executor.host_root / folder.relative_to(executor.root)
        _, cid, _ = await executor._cli(*attempt_arguments(metadata['config'], image, observation, host))
        observation['container_id'] = cid.strip()
        record_observation(isolation, observation)
        await executor._cli('start', observation['container_id'])
        await inspect_attempt(executor, request, metadata, observation, metadata['config'], isolation, preparation_only=True)
        if request.language in {'python','r'}:
            await prepare_kernel(executor, observation, isolation, ['--payload-sha256',digest(data)] if request.input_admission else [])
    except Exception as error:
        from execution_evidence import exception_facts
        observation['recheck_failure'] = exception_facts(error)
        raise
    finally:
        cleanup = asyncio.create_task(stop(executor, observation))
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
            raise
        finally:
            record_observation(isolation, observation)
    if not observation['stop_confirmed']:
        raise InvalidResource('Preparation check stop is unconfirmed')
    return True


async def execute_attempt(executor, request, metadata):
    base_metadata = metadata
    metadata = attempt_resource_view(request, metadata)
    key = scope_key(request.owner_id, request.task_id, request.run_id)
    environment = {'run_key': key, 'config_hash': metadata['config_hash']}
    folder = directory(executor, request)
    proof = folder / 'result.json'
    key_identity = fingerprint([key, request.execution_id])
    config = metadata['config']
    image = metadata.get('execution_image', {}).get('image_id', config['image'])
    expected_image = metadata.get('execution_image', executor.image_identities.get(config['id'], {})).get('image_id')
    observation = {'protocol': 'docker-attempt/v1', 'identity': key_identity, 'execution_id': request.execution_id,
                   'run_key': key, 'request_digest': fingerprint(request),
                   'container_name': 'bioagent-attempt-' + key_identity[:40], 'expected_image_id': expected_image,
                   'deadline': time.time() + (request.timeout_seconds or 0) + 45, 'stop_confirmed': False}
    isolation = folder / 'isolation.json'
    async with executor.store.lease(scope_key('@attempt-register', key)):
        prior = await executor.store.get_execution(request)
        if prior is None:
            prior = await executor.store.claim_execution(request, environment)
        elif {k: v for k, v in prior['environment'].items() if k not in {'completion_digest','tool_calls'}} != environment:
            raise ConcurrentUpdate('Original attempt environment changed')
        if not prior:
            folder.mkdir(parents=True, exist_ok=False)
            record_observation(isolation, observation)
    if prior:
        original = await executor._query_receipt(request, prior)
        if original is not None and original.status != 'unknown':
            return original
        return execution_outcome(request, status='unknown', phase='submission', submission='unknown', code='attempt_reconciliation_required')
    async def check_start_permission():
        from run_control import RunControl

        if (observation['stop_confirmed'] or time.time() >= observation['deadline']
                or (folder / 'cancel-requested').exists() or (await RunControl(executor.store).get(key))['cancel_requested']):
            raise ConcurrentUpdate('Attempt start eligibility was revoked')

    try:
        heartbeat = json.loads((executor.root / 'attempt-guard.json').read_text())
        if time.time() - heartbeat['observed_at'] > 2:
            raise InvalidResource('Independent attempt guard is not healthy')
        from docker_tools import bounded_limits, policy_tools, tool_policy
        tools = policy_tools(request,metadata)
        if tool_policy(request) is not None:
            # Validate both serial domains before submitting any user code.
            bounded_limits(config,tool_policy(request),tools,worker=True)
            config = bounded_limits(config,tool_policy(request),tools)
            observation['runtime_limits'] = config
        data, sid = await stage(executor, request, metadata, folder)
        await check_start_permission()
    except Exception as error:
        result = rejected_execution(request, error, phase='staging', code='staging_failed')
        observation.update(stop_confirmed=True, launch_skipped=True)
        record_observation(isolation, observation)
        await executor.store.mark_execution(request, result.status, result)
        isolation.unlink(missing_ok=True)  # No Docker operation was issued.
        return result
    host = executor.host_root / folder.relative_to(executor.root)
    args = attempt_arguments(config, image, observation, host)
    if request.execution_domain == 'public_fetch':
        from public_fetch import container_arguments, request_grant
        args = container_arguments(args, request_grant(request))
    result = None
    # This flag belongs to the trusted launcher, never a driver-controlled packet.
    # Kernel/container preparation does not attempt the approved business code.
    observation['business_dispatch_attempted'] = False
    pre_dispatch_error = None
    pre_dispatch_code = 'container_preparation_failed'
    try:
        _, cid, _ = await executor._cli(*args)
        observation['container_id'] = cid.strip()
        record_observation(isolation, observation)
        await check_start_permission()
        await executor._cli('start', observation['container_id'])
        await inspect_attempt(executor, request, metadata, observation, config, isolation)
        if request.input_admission is not None:
            await executor._cli('exec', observation['container_id'], 'mkdir', '-p', '/workspace/scratch')
        from capability_contracts import digest
        extra = ['--payload-sha256', digest(data)] if request.input_admission else []
        await check_start_permission()
        from docker_processes import observe, wait_for_baseline

        baseline = await observe(executor, observation)
        if request.language in {'python', 'r'}:
            pre_dispatch_code = 'kernel_preparation_failed'
            await prepare_kernel(executor, observation, isolation, extra)
        kernel_baseline = await observe(executor, observation)
        observation['process_baseline'] = baseline
        observation['kernel_baseline'] = kernel_baseline
        observation['deadline'] = time.time() + request.timeout_seconds + 45
        record_observation(isolation, observation)
        from capability_authorization import verify_current_scope
        from execution import enforce_input_admission

        # The endpoint already verified permission to create this attempt. Its
        # own live claim must not be treated as a second proposed computation by
        # the original code-repair gate. Recheck the live SQL scope and B2 here.
        pre_dispatch_code = 'authorization_rejected'
        await verify_current_scope(executor.store, getattr(executor, 'resource_repository', None), request)
        if request.input_admission is not None:
            pre_dispatch_code = 'input_access_denied'
            await enforce_input_admission(executor, request)
        pre_dispatch_code = 'dispatch_preparation_failed'
        await check_start_permission()
        execution_deadline = time.monotonic() + request.timeout_seconds
        if data.get('tool_rpc'):
            from docker_tools import execute_tool_program
            observation['business_dispatch_attempted'] = True
            record_observation(isolation, observation)
            packet = await execute_tool_program(executor,request,metadata,folder,observation,data,execution_deadline,extra)
        else:
            async def run_driver():
                observation['business_dispatch_attempted'] = True
                record_observation(isolation, observation)
                return await executor._cli('exec', observation['container_id'], 'python', '/bioagent/driver.py',
                    '/bioagent/request.json', *extra, timeout=request.timeout_seconds + 35)

            if request.execution_domain == 'public_fetch':
                from public_fetch import run_public_transfer
                _, out, _ = await run_public_transfer(executor, request, observation, run_driver)
            else:
                _, out, _ = await run_driver()
            packet = json.loads(out)
        if packet.get('mcp_pending'):
            from docker_tools import continue_mcp_attempt
            if (not data.get('mcp_handoff') or packet.get('execution_id') != request.execution_id or packet.get('status') != 'success'
                    or packet.get('submission_state') != 'submitted' or packet.get('execution_phase') != 'running'):
                raise InvalidResource('MCP prefix is not this execution\'s confirmed handoff')
            observation['driver_result'] = {k: v for k, v in packet.items() if k not in {'mcp_pending', 'mcp_arguments'}}
            observation['mcp_prefix'] = observation['driver_result']
            await check_start_permission()
            packet = await continue_mcp_attempt(executor, request, metadata, folder, observation, packet, execution_deadline, extra)
            observation['mcp_continuation'] = dict(packet)
            packet['stdout'] = (observation['mcp_prefix'].get('stdout', '') + packet.get('stdout', ''))[:12000]
            packet['stderr'] = (observation['mcp_prefix'].get('stderr', '') + packet.get('stderr', ''))[:12000]
        # IPC-only exception identity stays outside the ExecutionResult contract.
        driver_exception = packet.pop('driver_exception', None)
        if driver_exception:
            from execution_evidence import diagnostic_value
            observation['driver_exception'] = diagnostic_value(driver_exception)
        result = ExecutionResult.model_validate(packet)
        if observation.get('transport_errors'):
            result = result.model_copy(update={'transport_errors': tuple(dict.fromkeys(
                (*result.transport_errors, *observation['transport_errors'])))})
        if observation.get('tool_returned_error') and result.status == 'success':
            result = result.model_copy(update={'status': 'error', 'error_code': 'tool_returned_error',
                'summary': observation['tool_returned_error']})
        if observation.get('mcp_report') is not None:
            result = result.model_copy(update={'contract_report': observation['mcp_report']})
        if (request.execution_domain == 'public_fetch' and result.status == 'error'
                and observation.get('public_proxy_evidence', {}).get('policy_denials')):
            # Preserve driver stderr/chain and the original failed outcome. Only
            # trusted, peer-bound proxy evidence changes the failure family.
            result = result.model_copy(update={'error_code':'external_destination_required'
                if observation['public_proxy_evidence']['denied_hosts'] else 'external_authorization_rejected'})
        observation['driver_result'] = result.model_dump(mode='json')
        if result.execution_id != request.execution_id:
            raise InvalidResource('Wrong execution result identity')
        # A code-controlled driver packet is never positive proof of non-submission.
        if result.submission_state != 'submitted':
            result = execution_outcome(request, status='unknown', phase='submission', submission='unknown', code='submission_unconfirmed')
        if result.status == 'unknown':
            from execution_evidence import unconfirmed_driver_failure
            raise unconfirmed_driver_failure(
                {**packet, 'driver_exception': observation.get('driver_exception')},
                'Unconfirmed computation cannot publish a snapshot')
        await wait_for_baseline(executor, observation, kernel_baseline,
            timeout=max(0, execution_deadline - time.monotonic()))
        if request.language in {'python', 'r'}:
            await executor._cli('exec', observation['container_id'], 'python', '/bioagent/driver.py',
                '--close-session', data['session_id'], timeout=12)
        observation['writers_finished'] = await wait_for_baseline(executor, observation, baseline, timeout=5)
        record_observation(isolation, observation)
        policy = tool_policy(request)
        shared_storage = policy is not None and policy.protocol == TOOL_CALLS_V2
        await export_snapshot(executor, observation['container_id'], folder, config,
            run_config=metadata['config'] if shared_storage else None,
            evidence_bytes=attempt_evidence_space(folder) if shared_storage else 0)
    except Exception as error:
        from execution_evidence import exception_text, excerpt, redact
        from external_authorization import ExternalAuthorizationRejected, ExternalMCPSchemaChanged, ExternalMCPUnavailable

        detail = exception_text(error)
        from execution_evidence import exception_facts
        observation['failure_exception'] = exception_facts(error)
        observation['failure_reason'] = excerpt(detail, 8000)
        if not observation['business_dispatch_attempted']:
            pre_dispatch_error = error
        submitted = (observation.get('driver_result', {}).get('submission_state') == 'submitted'
            or observation.get('mcp_prefix', {}).get('submission_state') == 'submitted')
        result = execution_outcome(request, status='unknown', phase='collection' if submitted else 'submission',
            submission='submitted' if submitted else 'unknown',
            code='output_completion_unconfirmed' if submitted else 'submission_unconfirmed',
            summary=(redact(observation.get('driver_result', {}).get('summary', '')) + '\n'
                + type(error).__name__ + ': ' + redact(str(error))).strip(),
            stdout=redact(observation.get('driver_result', {}).get('stdout', '')), stderr=detail)
        if observation.get('mcp_prefix') and isinstance(error, (
                ExternalAuthorizationRejected, ExternalMCPSchemaChanged, ExternalMCPUnavailable)):
            # The settled local prefix submitted, but the trusted handoff refused before sending a remote call.
            result = execution_outcome(request, status='error', phase='completed', submission='submitted',
                code=error.code, summary=redact(str(error)), stderr=detail)
        if observation.get('mcp_report') is not None:
            result = result.model_copy(update={'contract_report': observation['mcp_report']})
    finally:
        primary = sys.exception()
        cleanup = asyncio.create_task(stop(executor, observation))
        interrupted = False
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                interrupted = True
            except Exception:
                break
        try:
            cleanup.result()
        except Exception as error:
            observation['stop_error'] = str(error)
        finally:
            try:
                record_observation(isolation, observation)
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(primary, error, source='Docker stop observation persistence')
                if primary is None and not interrupted:
                    raise  # Critical stop evidence is still not durable.
        if interrupted:
            raise asyncio.CancelledError
    if not observation['stop_confirmed']:
        result = execution_outcome(request, status='unknown', phase='submission', submission='unknown', code='stop_unconfirmed',
            summary=result.summary, stderr=result.stderr, contract_report=result.contract_report)
    elif pre_dispatch_error is not None:
        result = rejected_execution(request, pre_dispatch_error, phase='dispatch',
            code=getattr(pre_dispatch_error, 'code', pre_dispatch_code))
    if result.status in {'success', 'error'} and observation.get('writers_finished') and observation['stop_confirmed']:
        if result.status == 'success' and request.execution_domain == 'public_fetch':
            from public_fetch import record_provenance
            try:
                await record_provenance(executor,request,folder/'snapshot')
            except (InvalidResource,OSError,ValueError) as error:
                result=result.model_copy(update={'status':'error','error_code':'public_download_invalid',
                    'summary':str(error)})
        from capability_contracts import digest

        completion = {'protocol': 'docker-completion/v1', 'request': request.model_dump(mode='json'),
            'environment': environment, 'result': result.model_dump(mode='json'), 'isolation': observation,
            'manifest': snapshot_manifest(folder / 'snapshot', config)}
        if tool_policy(request) is not None:
            saved = await executor.store.get_execution(request)
            completion['environment'] = {k:v for k,v in saved['environment'].items() if k != 'completion_digest'}
        if observation.get('mcp_report') is not None:
            completion['mcp_report'] = observation['mcp_report']
        journal(folder / 'computation.json', completion)
        pending = result.model_copy(update={'execution_phase': 'collection', 'error_code': 'collection_failed'})
        await executor.store.mark_execution(request, result.status, pending, completion_digest=digest(completion))
        try:
            result = await collect_completion(executor, request, await executor.store.get_execution(request))
        except (OSError, InvalidResource):
            return pending
    else:
        artifacts = [await executor.artifacts.save_bytes(json.dumps(observation).encode(), owner_id=request.owner_id,
            task_id=request.task_id, run_id=request.run_id, execution_id=request.execution_id,
            filename='attempt-isolation.json', role='log')]
        if result.stderr:
            from execution_evidence import save_error_log, record_cleanup_failure
            try:
                artifacts.append(await save_error_log(executor.artifacts, request, result.stderr))
            except Exception as log_error:
                record_cleanup_failure(None, log_error, source='driver error log persistence')
        result = result.model_copy(update={'artifacts': tuple(artifacts)})
        save_execution_proof(proof, request, result)
        await executor.store.mark_execution(request, result.status, result)
    entry = metadata['steps'][sid]
    entry.setdefault('isolated_records', []).append(ExecutionRecord(request=request, result=result, observation=result.summary).model_dump(mode='json'))
    await executor.store.update_environment(key, base_metadata)
    return result


def snapshot_manifest(snapshot, config):
    if snapshot.is_symlink() or not snapshot.is_dir():
        raise InvalidResource('Original snapshot directory is missing')
    entries = []
    paths = sorted(snapshot.rglob('*'))
    if len(paths) > config['max_files']:
        raise InvalidResource('Snapshot exceeded file quota')
    for path in paths:
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not path.resolve().is_relative_to(snapshot.resolve()):
            raise InvalidResource('Snapshot contains linked or special file')
        with path.open('rb') as source:
            sha = hashlib.file_digest(source, 'sha256').hexdigest()
        entries.append({'name': path.relative_to(snapshot).as_posix(), 'size': info.st_size, 'sha256': sha})
    if sum(item['size'] for item in entries) > config['max_workspace_bytes']:
        raise InvalidResource('Snapshot exceeded byte quota')
    return entries


def load_completion(executor, request, saved):
    from capability_contracts import digest

    folder = directory(executor, request)
    completion = json.loads((folder / 'computation.json').read_text(encoding='utf-8'))
    environment = {k: v for k, v in saved['environment'].items() if k != 'completion_digest'}
    if (digest(completion) != saved['environment'].get('completion_digest')
            or completion['protocol'] not in {'docker-completion/v1', 'mcp-completion/v1'}
            or completion['request'] != request.model_dump(mode='json') or completion['environment'] != environment):
        raise InvalidResource('Original computation evidence differs from SQL authority')
    return folder, completion, environment


async def collect_completion(executor, request, saved, *, collect=True):
    from capability_contracts import digest

    folder, completion, environment = load_completion(executor, request, saved)
    if completion['protocol'] == 'mcp-completion/v1':
        from docker_tools import collect_mcp_response

        return await collect_mcp_response(executor, request, saved, completion, collect=collect)
    isolation = completion['isolation']
    if (not isolation.get('writers_finished') or not isolation.get('stop_confirmed')
            or isolation['request_digest'] != fingerprint(request)
            or isolation['terminal_state']['Running'] or isolation['terminal_state']['Pid'] != 0):
        raise InvalidResource('Original writer completion or stop proof is missing')
    original = ExecutionResult.model_validate(completion['result'])
    if not collect:
        return original.model_copy(update={'execution_phase': 'collection', 'error_code': 'collection_required'})
    snapshot = folder / 'snapshot'
    metadata = await executor.store.environment(environment['run_key'], config_hash=environment['config_hash'])
    if metadata is None or metadata['config_hash'] != environment['config_hash']:
        raise InvalidResource('Original computation environment is unavailable')
    if snapshot_manifest(snapshot, metadata['config']) != completion['manifest']:
        raise InvalidResource('Original snapshot differs from its complete SQL-bound manifest')
    from docker_tools import tool_policy, verify_policy_completion
    if tool_policy(request) is not None:
        await verify_policy_completion(executor, request, metadata, completion, saved)
    artifacts = []
    logs = {f'displays/{prefix}.{channel}.txt' for prefix in (request.execution_id, request.execution_id + '.prefix', request.execution_id + '.compile', 'bootstrap', 'setup', 'completion')
            for channel in ('stdout', 'stderr')}
    logs.update(f'displays/{prefix}.error.log' for prefix in (request.execution_id,
        request.execution_id + '.prefix', request.execution_id + '.compile', 'bootstrap', 'setup', 'completion'))
    if request.language == 'bash':
        logs = {f'logs/{request.execution_id}-{channel}.txt' for channel in ('stdout', 'stderr')}
    for item in completion['manifest']:
        identity = digest([request.owner_id, request.task_id, request.run_id, request.execution_id, item])
        role = 'log' if item['name'] in logs else 'result'
        if item['name'].startswith('mcp-results/contracts/'):
            role = 'raw' if item['name'].endswith('-raw.json') else 'log'
        artifact = await executor.artifacts.save_file(snapshot / item['name'], allowed_directory=snapshot,
            owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id,
            execution_id=request.execution_id, id=identity, cache_key=identity,
            title=item['name'], role=role)
        if artifact.original.sha256 != item['sha256'] or artifact.original.size_bytes != item['size']:
            raise InvalidResource('Snapshot changed while an Artifact was being registered')
        artifacts.append(artifact)
    evidence_folder = folder / 'evidence'
    evidence_folder.mkdir(exist_ok=True)
    evidence = evidence_folder / 'attempt-isolation.json'
    if not evidence.exists():
        journal(evidence, isolation)
    if json.loads(evidence.read_text(encoding='utf-8')) != isolation:
        raise InvalidResource('Original isolation evidence changed')
    identity = digest([request.owner_id, request.task_id, request.run_id, request.execution_id, 'isolation', isolation])
    artifacts.append(await executor.artifacts.save_file(evidence, allowed_directory=folder,
        owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id, execution_id=request.execution_id,
        id=identity, cache_key=identity, title='attempt-isolation.json', role='log'))
    if artifacts[-1].original.sha256 != hashlib.sha256(json.dumps(isolation, sort_keys=True).encode()).hexdigest():
        raise InvalidResource('Isolation evidence changed while being registered')
    result = original.model_copy(update={'artifacts': tuple(artifacts)})
    from parameter_contracts import collect_report
    report_root = snapshot / 'mcp-results' / 'contracts'
    cached = {Path(artifact.title).name: artifact for artifact in artifacts if artifact.role == 'raw'}
    if 'mcp_report' in completion:
        from parameter_contracts import read_report
        report_root = folder / 'contracts'
        if read_report(report_root, request) != completion['mcp_report']:
            raise InvalidResource('Host MCP journal differs from SQL-bound completion evidence')
        for call in completion['mcp_report']['calls']:
            raw = call.get('raw')
            if raw is None:
                continue
            name = raw['filename']
            if Path(name).name != name or ':' in name or '\\' in name:
                raise InvalidResource('Invalid host MCP raw filename')
            path = report_root / name
            if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != raw['sha256']:
                raise InvalidResource('Original MCP raw response changed')
            identity = digest([request.model_dump(mode='json'), 'mcp-raw', raw])
            artifact = await executor.artifacts.save_file(path, allowed_directory=report_root,
                owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id,
                execution_id=request.execution_id, id=identity, cache_key=identity, title=name, role='raw')
            if artifact.original.sha256 != raw['sha256']:
                raise InvalidResource('MCP raw response changed during collection')
            cached[name] = artifact
            artifacts.append(artifact)
        result = result.model_copy(update={'artifacts': tuple(artifacts)})
    result = await collect_report(report_root, request, executor.artifacts, result, cached_artifacts=cached)
    if tool_policy(request) is not None:
        from docker_tools import collect_worker_artifacts
        artifacts = [*result.artifacts,*await collect_worker_artifacts(executor,request,completion)]
        result = result.model_copy(update={'artifacts':tuple(artifacts)})
    from docker_tools import selected_tool
    tool = selected_tool(request, attempt_resource_view(request, metadata))
    if tool is not None and original.status == 'error' and not (result.contract_report or {}).get('calls'):
        # A runtime exact-argument rejection precedes source loading. Preserve
        # the actual code error/diagnostics; never infer safe replay or success.
        tool = None
    if tool is not None:
        from parameter_contracts import ContractViolation, validate_output
        from tool_adapter import schema_validator

        report = result.contract_report
        calls = report.get('calls', ()) if report else ()
        if (len(calls) != 1 or calls[0]['tool_id'] != tool.id or calls[0]['tool_revision'] != tool.revision
                or calls[0]['input_hash'] != digest(request.parameters)):
            raise InvalidResource('Tool call evidence differs from the approved invocation')
        raw = calls[0].get('raw_artifact')
        if raw is None and original.status == 'success':
            raise InvalidResource('Isolated Tool did not return a verifiable JSON result')
        if raw is not None:
            from agent_types import RunArtifact
            artifact = RunArtifact.model_validate(raw)
            await executor.artifacts.verify(artifact, owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id)
            value = json.loads((await executor.storage.verify(artifact.original, owner_id=request.owner_id)).read_text())
        if raw is not None and tool.definition.output_schema is not None:
            try:
                checked, _ = validate_output(value.get('structured_content') if tool.definition.binding.backend == 'mcp' else value,
                    tool.definition.output_schema, schema_validator(tool.definition.output_schema, require_object=False))
                if tool.definition.binding.backend == 'python':
                    value = checked
            except ContractViolation as error:
                calls[0].update(state='returned_invalid', issues=[issue.model_dump(mode='json') for issue in error.issues])
                result = result.model_copy(update={'status': 'error', 'error_code': 'tool_output_contract_invalid',
                    'contract_report': report})
        if raw is not None and result.status == 'success':
            identity = digest([request.model_dump(mode='json'), 'validated-tool-result', value])
            output = await executor.artifacts.save_bytes(json.dumps(value, ensure_ascii=False).encode(),
                owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id,
                execution_id=request.execution_id, filename='tool-result.json', title='tool-result.json',
                id=identity, cache_key=identity)
            result = result.model_copy(update={'artifacts': (*result.artifacts, output)})
    if snapshot_manifest(snapshot, metadata['config']) != completion['manifest']:
        raise InvalidResource('Snapshot changed during result collection')
    save_execution_proof(folder / 'result.json', request, result)
    return await executor.store.reconcile_execution(request, result, environment=saved['environment'])


async def reap(root, *, watch=False, docker_command='docker'):
    """Independent deadline guard. Never submits code or changes SQL results."""
    from execution_backend import DockerExecutor
    executor = object.__new__(DockerExecutor)
    executor.docker = docker_command
    while True:
        if watch:
            Path(root).mkdir(parents=True, exist_ok=True)
            journal(Path(root) / 'attempt-guard.json', {'pid':os.getpid(), 'observed_at':time.time()})
        for path in Path(root).glob('*/attempts/*/isolation.json'):
            try:
                observation = json.loads(path.read_text(encoding='utf-8'))
                if observation.get('stop_confirmed'):
                    continue
                if observation['deadline'] > time.time() and not (path.parent / 'cancel-requested').exists():
                    continue
                if await stop(executor, observation):
                    observation['reaped'] = True
                    record_observation(path, observation)
            except Exception as error:
                print(f'Attempt guard: {path.name}: {type(error).__name__}', file=sys.stderr)
        if not watch:
            return
        await asyncio.sleep(.25)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--docker-command', default='docker')
    args = parser.parse_args()
    asyncio.run(reap(args.root, watch=args.watch, docker_command=args.docker_command))
