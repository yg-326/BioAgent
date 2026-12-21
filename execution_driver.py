"""Container-side driver. Never import or launch it in the API event loop.

Persistent Python/R Jupyter kernels; Bash subprocesses share files, not variables.
Disk receipts claim BEFORE code submission. A started/unknown action is never
replayed. This file is mounted read-only; driver invocation uses argv, not a shell.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from queue import Empty


# The host observes all container processes/threads, but a pending coroutine or
# timer can use an existing Kernel/runtime thread. Check these controlled loops
# before requesting normal Kernel shutdown; absence of new PIDs is insufficient.
ASYNC_COMPLETION_SETUP = '''import asyncio as _bioagent_asyncio
import functools as _bioagent_functools
def _bioagent_callback_key(callback):
    if isinstance(callback, _bioagent_functools.partial):
        return (_bioagent_callback_key(callback.func), tuple(map(id, callback.args)),
                tuple(sorted((key, id(value)) for key, value in (callback.keywords or {}).items())))
    try:
        hash(callback)
        return callback
    except TypeError:
        return id(callback)
def _bioagent_async_snapshot():
    loop = _bioagent_asyncio.get_running_loop()
    tasks = set(_bioagent_asyncio.all_tasks(loop))
    return (loop, tasks,
            [(handle._callback, _bioagent_callback_key(handle._callback))
             for handle in (*loop._scheduled, *loop._ready) if not handle.cancelled()],
            {id(task.get_coro().cr_code) for task in tasks if hasattr(task.get_coro(), 'cr_code')
             and any(part in task.get_coro().cr_code.co_filename for part in ('/ipykernel/', '/IPython/'))})
def _bioagent_check_async(baseline):
    loop, tasks, callbacks, _ = _bioagent_async_snapshot()
    current = _bioagent_asyncio.current_task()
    # Jupyter creates a new dispatch task for each control cell. Only code
    # objects observed in trusted preparation may replace those infrastructure
    # tasks; user coroutines have new code identities even on the same thread.
    infrastructure = baseline[1] | {current} | {task for task in tasks
        if hasattr(task.get_coro(), 'cr_code') and id(task.get_coro().cr_code) in baseline[3]}
    pending = [task for task in tasks if task not in infrastructure and not task.done()]
    if loop is not baseline[0] or pending:
        names = [getattr(task.get_coro(), '__qualname__', type(task.get_coro()).__name__) for task in pending]
        raise RuntimeError('Application background async tasks must be explicitly awaited before completion: ' + repr(names))
    allowed = {key for _, key in baseline[2]}
    if any(key not in allowed and getattr(callback, '__self__', None) not in infrastructure
           for callback, key in callbacks):
        raise RuntimeError('Application background callbacks remain pending before completion')
async def _bioagent_probe_async(baseline=None):
    if baseline is None:
        return _bioagent_async_snapshot()
    _bioagent_check_async(baseline)
_bioagent_tool_async = _bioagent_asyncio.run_coroutine_threadsafe(
    _bioagent_probe_async(), _bioagent_bindings.loop).result(timeout=3)
_bioagent_main_async = _bioagent_async_snapshot()
'''
ASYNC_COMPLETION_CHECK = '''_bioagent_check_async(_bioagent_main_async)
_bioagent_asyncio.run_coroutine_threadsafe(
    _bioagent_probe_async(_bioagent_tool_async), _bioagent_bindings.loop).result(timeout=3)
'''


PYTHON_TOOL_RPC_SETUP = '''import time as _bioagent_rpc_time
from pathlib import Path as _BioagentRPCPath
class MCPToolError(RuntimeError):
    def __init__(self, message, result, call_id):
        self.result = result
        self.call_context = {'call_id': call_id}
        super().__init__(message)
_bioagent_rpc_settings = _bioagent_request['tool_rpc']
if _bioagent_rpc_settings.get('output_paths'):
    inputs['tool_outputs'] = _bioagent_rpc_settings['output_paths']
_bioagent_rpc_sequence = 0
_bioagent_rpc_deadline = _bioagent_rpc_time.monotonic() + _bioagent_request['timeout_seconds']
def _bioagent_rpc_tool(name):
    def invoke(**arguments):
        global _bioagent_rpc_sequence
        sequence = _bioagent_rpc_sequence + 1
        frame = {'execution_id': _bioagent_request['execution_id'], 'sequence': sequence,
                 'tool': name, 'arguments': arguments}
        encoded = _bioagent_json.dumps(frame, allow_nan=False).encode()
        if len(encoded) > _bioagent_rpc_settings['max_bytes']:
            raise RuntimeError('Tool request exceeds approved file budget')
        path = _BioagentRPCPath(_bioagent_rpc_settings['request_file'])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        temporary.write_bytes(encoded)
        temporary.replace(path)
        _bioagent_rpc_sequence = sequence
        response = _BioagentRPCPath('/bioagent/tool-response-' + str(sequence) + '.json')
        while _bioagent_rpc_time.monotonic() < _bioagent_rpc_deadline:
            if response.is_file():
                data = _bioagent_json.loads(response.read_text())
                if data['execution_id'] != frame['execution_id'] or data['sequence'] != sequence:
                    raise RuntimeError('Tool response identity changed')
                if data.get('error'):
                    if data.get('error_code') == 'mcp_tool_error':
                        raise MCPToolError(data['error'], data['result'], data['call_id'])
                    raise RuntimeError(data['error'])
                return data['result']
            _bioagent_rpc_time.sleep(.02)
        raise TimeoutError('Tool response exceeded approved execution budget')
    return invoke
globals().update({name: _bioagent_rpc_tool(name) for name in _bioagent_rpc_settings['tools']})
'''

R_TOOL_RPC_SETUP = '''.bioagent_rpc_sequence <- 0L
if (length(.bioagent_request$tool_rpc$output_paths)) inputs$tool_outputs <- .bioagent_request$tool_rpc$output_paths
.bioagent_rpc_deadline <- proc.time()[["elapsed"]] + .bioagent_request$timeout_seconds
.bioagent_rpc_tool <- function(name) {
  force(name)
  function(...) {
    arguments <- list(...)
    if (length(arguments) && (is.null(names(arguments)) || any(!nzchar(names(arguments)))))
      stop("Tool calls require named JSON arguments")
    sequence <- .bioagent_rpc_sequence + 1L
    args_json <- if (!length(arguments)) "{}" else jsonlite::toJSON(arguments, auto_unbox=TRUE, null="null", digits=NA)
    frame <- paste0('{"execution_id":', jsonlite::toJSON(.bioagent_request$execution_id, auto_unbox=TRUE),
      ',"sequence":', sequence, ',"tool":',jsonlite::toJSON(name,auto_unbox=TRUE),',"arguments":',args_json,'}')
    if (nchar(frame,type="bytes") > .bioagent_request$tool_rpc$max_bytes) stop("Tool request exceeds approved file budget")
    path <- .bioagent_request$tool_rpc$request_file
    dir.create(dirname(path), recursive=TRUE, showWarnings=FALSE)
    temporary <- paste0(path,".tmp")
    writeLines(frame,temporary,useBytes=TRUE)
    if (!file.rename(temporary,path)) stop("Tool request could not be published")
    .bioagent_rpc_sequence <<- sequence
    response <- paste0("/bioagent/tool-response-",sequence,".json")
    while (proc.time()[["elapsed"]] < .bioagent_rpc_deadline) {
      if (file.exists(response)) {
        value <- jsonlite::fromJSON(response,simplifyVector=FALSE)
        if (!identical(value$execution_id,.bioagent_request$execution_id) || value$sequence != sequence)
          stop("Tool response identity changed")
        if (!is.null(value$error)) {
          if (identical(value$error_code, 'mcp_tool_error'))
            stop(structure(list(message=value$error, call=NULL, result=value$result, call_id=value$call_id),
              class=c('MCPToolError','error','condition')))
          stop(value$error)
        }
        return(value$result)
      }
      Sys.sleep(.02)
    }
    stop("Tool response exceeded approved execution budget")
  }
}
for (.bioagent_tool_name in .bioagent_request$tool_rpc$tools)
  assign(.bioagent_tool_name,.bioagent_rpc_tool(.bioagent_tool_name),envir=.GlobalEnv)
'''

CONTROL = Path("/tmp/bioagent-driver")
WORKSPACE = Path("/workspace")


def atomic_json(path: Path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def kernel_client(language, *, allow_start, session_id=None, workspace="/workspace"):
    from jupyter_client import BlockingKernelClient, KernelManager

    folder = CONTROL if session_id is None else CONTROL / "sessions" / session_id
    folder.mkdir(parents=True, exist_ok=True)
    connection = folder / f"{language}.json"
    first = not connection.exists()
    manager = None
    if first:
        if not allow_start:
            raise RuntimeError("Kernel state was lost; explicit reconstruction is required")
        # Jupyter owns and deletes its launch file when the short-lived manager
        # is finalized. Keep a separate identity for later driver processes.
        launch = folder / "launch" / f"{language}.json"
        launch.parent.mkdir(parents=True, exist_ok=True)
        manager = KernelManager(connection_file=str(launch), kernel_name="python3" if language == "python" else "ir")
        with (folder / f"{language}-kernel.log").open("ab") as output:
            manager.start_kernel(cwd=workspace, independent=True, stdout=output, stderr=subprocess.STDOUT)
        atomic_json(connection, json.loads(launch.read_text(encoding="utf-8")))
    client = BlockingKernelClient(connection_file=str(connection))
    client.load_connection_file()
    client.start_channels()
    try:
        client.wait_for_ready(timeout=30)
    except BaseException:
        client.stop_channels()
        if manager is not None:
            try:
                manager.shutdown_kernel(now=True)
            finally:
                connection.unlink(missing_ok=True)
        raise
    return client, first


def execute_kernel(client, code, timeout, *, output_prefix, facts=None, expressions=None):
    if facts is not None:
        facts.update(submission_state="unknown", execution_phase="submission")
        facts["terminal_confirmed"] = False
    message_id = client.execute(code, store_history=True, allow_stdin=False, stop_on_error=True,
        user_expressions=expressions or {})
    deadline = time.monotonic() + timeout if timeout is not None else float("inf")
    displays = []
    previews = {channel: {'head': '', 'tail': '', 'total': 0} for channel in ('stdout', 'stderr')}
    def log(channel, text):
        path = Path(output_prefix + "." + channel + ".txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(text)
        preview = previews[channel]
        preview['total'] += len(text)
        preview['head'] += text[:max(0, 3000-len(preview['head']))]
        preview['tail'] = (preview['tail']+text)[-12000:]
    def preview_text(channel):
        preview = previews[channel]
        if preview['total'] <= 12000:
            return preview['tail']
        return preview['head'] + '\n[stream middle omitted]\n' + preview['tail'][-8900:]
    status = "success"
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            error = TimeoutError("Kernel execution exceeded its deadline")
            error.execution_streams = {channel: preview_text(channel) for channel in previews}
            raise error
        try:
            message = client.get_iopub_msg(timeout=min(remaining, 1))
        except Empty:
            continue
        if message.get("parent_header", {}).get("msg_id") != message_id:
            continue
        if facts is not None:
            facts.update(submission_state="submitted", execution_phase="running")
        content, kind = message["content"], message["msg_type"]
        if kind == "stream":
            log("stderr" if content.get("name") == "stderr" else "stdout", content.get("text", ""))
        elif kind == "error":
            status = "error"
            error_text = '\n'.join(content.get('traceback', [])) or str(content.get('ename', '')) + ': ' + str(content.get('evalue', ''))
            log("stderr", error_text)
            Path(output_prefix + '.error.log').write_text(error_text, encoding='utf-8')
        elif kind in {"display_data", "execute_result"}:
            bundle = content.get("data", {})
            if bundle.get("text/plain"):
                log("stdout", bundle["text/plain"])
            for media, extension in (("image/png", "png"), ("image/jpeg", "jpg"), ("image/svg+xml", "svg"), ("text/html", "html")):
                value = bundle.get(media)
                if value is None:
                    continue
                if isinstance(value, list) and all(isinstance(part, str) for part in value):
                    value = ''.join(value)
                if not isinstance(value, str):
                    raise RuntimeError('Display MIME payload has an unsupported representation')
                data = base64.b64decode(value) if media in {"image/png", "image/jpeg"} else value.encode()
                if len(data) > 16 * 1024 * 1024:
                    raise RuntimeError("Display artifact exceeds its byte limit")
                path = Path(f"{output_prefix}-{len(displays)}.{extension}")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                displays.append(str(path))
        elif kind == "status" and content.get("execution_state") == "idle":
            break
    # A shell reply is required as well as IOPub idle; aborts are not successful receipts.
    while True:
        reply = client.get_shell_msg(timeout=max(0.01, deadline - time.monotonic()))
        if reply.get("parent_header", {}).get("msg_id") == message_id:
            if reply["content"].get("status") != "ok":
                status = "error"
            break
    if facts is not None:
        facts["terminal_confirmed"] = True
    result = {"status": status, "stdout": preview_text('stdout'), "stderr": preview_text('stderr')}
    if expressions is not None:
        result['user_values'] = reply['content'].get('user_expressions', {})
    return result


def execute_bash(request, facts=None):
    directory = Path(request.get("workspace", "/workspace")) / "logs"
    directory.mkdir(exist_ok=True)
    stdout = directory / f"{request['execution_id']}-stdout.txt"
    stderr = directory / f"{request['execution_id']}-stderr.txt"
    def preview(path):
        with path.open('rb') as stream:
            if path.stat().st_size <= 12000:
                return stream.read().decode(errors='replace')
            head = stream.read(3000)
            stream.seek(-8900, 2)
            return (head+b'\n[stream middle omitted]\n'+stream.read()).decode(errors='replace')
    with stdout.open("wb") as out, stderr.open("wb") as err:
        if facts is not None:
            facts.update(submission_state="unknown", execution_phase="submission")
        def inputs(value):
            return [p for k in sorted(value) for p in
                    (inputs(value[k]) if isinstance(value[k],dict) else [value[k]])]
        environment={k:v for k,v in os.environ.items() if k not in {'BASH_ENV','ENV','SHELLOPTS','BASHOPTS'}
                     and not k.startswith('BIOAGENT_INPUT_')}
        environment.update({'BIOAGENT_INPUT_'+str(i):path for i,path in enumerate(inputs(request.get('bound_inputs',{})))})
        environment['BIOAGENT_EXECUTION_REQUEST']=request['request_file']
        process = subprocess.Popen(["/usr/bin/bash", "--noprofile", "--norc", "-c", request["code"]], cwd=request.get("workspace", "/workspace"), stdin=subprocess.DEVNULL,
                                   stdout=out, stderr=err, start_new_session=True,
                                   env=environment)
        if facts is not None:
            facts.update(submission_state="submitted", execution_phase="running")
        try:
            code = process.wait(timeout=request["timeout_seconds"])
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            return {"status": "timeout", "stdout": preview(stdout), "stderr": preview(stderr)}
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if facts is not None:
            facts["terminal_confirmed"] = True
    return {"status": "success" if code == 0 else "error", "stdout": preview(stdout), "stderr": preview(stderr)}


def main(request_file, expected_payload_digest=None, *, prepare_only=False, resume_mcp=False, response_digest=None):
    request = json.loads(Path(request_file).read_text())
    if prepare_only and request['language'] not in {'python', 'r'}:
        raise ValueError('Kernel preparation supports only Python and R')
    received_digest = hashlib.sha256(json.dumps(request,sort_keys=True,separators=(',', ':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    if (request.get('mcp_handoff') or request.get('tool_worker') or request.get('tool_rpc')) and received_digest != expected_payload_digest:
        raise ValueError('MCP handoff payload differs from its trusted endpoint digest')
    request["request_file"] = request_file
    workspace = Path(request.get("workspace", str(WORKSPACE))).resolve()
    if not workspace.is_relative_to(WORKSPACE.resolve()):
        raise ValueError("Step workspace escapes the run workspace")
    session_id = request.get("session_id")
    if session_id is not None and (len(session_id) != 64 or any(c not in "0123456789abcdef" for c in session_id)):
        raise ValueError("Invalid step session")
    CONTROL.mkdir(parents=True, exist_ok=True)
    execution_id = request["execution_id"]
    receipt = CONTROL / f"receipt-{execution_id}.json"
    claim = CONTROL / f"claim-{execution_id}"
    if receipt.exists() and not prepare_only:
        print(receipt.read_text())
        return
    # O_EXCL covers simultaneous docker exec/Celery delivery for the same ID.
    try:
        if not prepare_only:
            if resume_mcp and (not claim.is_file() or not (CONTROL / f'mcp-prefix-{execution_id}.json').is_file()):
                raise ValueError('Original MCP prefix claim is missing')
            fence = CONTROL / f'mcp-resume-{execution_id}' if resume_mcp else claim
            descriptor = os.open(fence, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(descriptor)
    except FileExistsError:
        print(json.dumps({"execution_id": execution_id, "status": "unknown",
                          "execution_phase": "submission", "submission_state": "unknown", "error_code": "existing_claim_unresolved",
                          "summary": "Execution was already submitted; inspect its existing receipt"}))
        return
    started = time.monotonic()
    facts = {"submission_state": "not_submitted", "execution_phase": "staging"}
    try:
        if request.get('input_admission') is not None:
            facts['error_code'] = 'input_staging_changed'
            if received_digest != expected_payload_digest:
                raise ValueError('Staged payload differs from the trusted endpoint digest')
            if request['input_admission']['protocol'] != 'input-policy/v1':
                facts['error_code'] = 'input_policy_unsupported'
                raise ValueError('Unknown input policy')
            def flatten(values, prefix=''):
                result = {}
                for key,value in values.items():
                    if isinstance(value,dict): result.update(flatten(value,prefix+key+'/'))
                    else: result[prefix+key] = value
                return result
            paths = flatten(request['bound_inputs']); hashes = request['input_materialization']['hashes']
            if set(paths) != set(hashes):
                raise ValueError('Input materialization namespace changed')
            for key,path in paths.items():
                if hashlib.sha256(Path(path).read_bytes()).hexdigest() != hashes[key]:
                    raise ValueError('Staged input bytes changed: '+key)
            facts.pop('error_code')
        if request["language"] == "bash":
            result = execute_bash(request, facts)
        else:
            client, first = kernel_client(request["language"], allow_start=request.get("allow_kernel_start", False) and not resume_mcp,
                                         session_id=session_id, workspace=str(workspace))
            try:
                if first and request["language"] == "python":
                    boot = ("import json as _bioagent_json\n"
                            "_bioagent_manifest = _bioagent_json.load(open('/bioagent/manifest.json'))\n"
                             "if _bioagent_manifest.get('isolated_tool_call'):\n"
                             "    import sys\n    sys.path.insert(0, '/bioagent/runtime')\n"
                             "from execution_bindings import CodeToolBindings as _BioagentBindings\n"
                            "_bioagent_expected_protocol = _bioagent_manifest.get('tool_output_contract_protocol')\n"
                            "if _bioagent_expected_protocol is not None and getattr(_BioagentBindings, 'output_contract_protocol', None) != _bioagent_expected_protocol:\n"
                            "    raise RuntimeError('Python Tool output contract worker protocol mismatch; update the prebuilt image')\n"
                            "_bioagent_bindings = _BioagentBindings(_bioagent_manifest, "
                            "result_root=" + repr(str(workspace / "mcp-results")) + ")\n"
                            "globals().update(_bioagent_bindings.namespace())\n")
                    bootstrap = execute_kernel(client, boot, 30, output_prefix=str(workspace / "displays/bootstrap"), facts=facts)
                    if bootstrap["status"] != "success":
                        raise RuntimeError("Kernel tool bindings could not be prepared: " + bootstrap["stderr"])
                if request["language"] == "python" and not resume_mcp:
                    setup = "_bioagent_request = _bioagent_json.loads(" + repr(json.dumps(request)) + ")\n"
                    setup += ("_bioagent_parameters = _bioagent_request['parameters']\n"
                              "parameters = _bioagent_request['parameters']\n"
                              "_bioagent_inputs = _bioagent_request.get('inputs', {})\n"
                              "inputs = _bioagent_request.get('bound_inputs', {})\n"
                              "from types import MappingProxyType as _BioagentReadOnly\n"
                              "_bioagent_recovery_inputs = _BioagentReadOnly({key: _bioagent_json.load(open(path)) "
                              "for key, path in _bioagent_request.get('recovery_inputs', {}).items()})\n"
                              "_bioagent_bindings.set_step(_bioagent_request)\n")
                    if request.get('tool_rpc'):
                        setup += PYTHON_TOOL_RPC_SETUP
                    if request.get('tool_worker') and request.get('module_binding'):
                        module, entrypoint = request['module_binding']['module'], request['module_binding']['entrypoint']
                        setup += ("import sys as _bi_sys, importlib.util as _bi_util, hashlib as _bi_hash\n"
                            "from pathlib import Path as _BiPath\n"
                            "_bi_sys.path[:] = [p for p in _bi_sys.path if p and not any(_BiPath(p).resolve().is_relative_to(_BiPath(root)) for root in ('/workspace','/tmp','/inputs'))]\n"
                            "_bi_spec = _bi_util.find_spec(" + repr(module) + ")\n"
                            "if _bi_spec is None: raise RuntimeError('Approved image module is unavailable')\n"
                            "_bi_origin = _bi_spec.origin\n"
                            "if _bi_origin not in ('built-in','frozen') and not str(_BiPath(_bi_origin).resolve()).startswith(('/usr/','/opt/')): raise RuntimeError('Module is outside readonly image libraries')\n"
                            "_bioagent_module_origin = {'module':" + repr(module) + ", 'entrypoint':" + repr(entrypoint) + ", 'origin':_bi_origin, 'sha256':_bi_hash.sha256(_BiPath(_bi_origin if _bi_origin not in ('built-in','frozen') else _bi_sys.executable).read_bytes()).hexdigest()}\n"
                            "_bi_loaded = __import__('asyncio').run_coroutine_threadsafe(_bioagent_bindings.python.load(" + repr(request['tool_worker']) + ", revision=" + str(request['tool_revision']) + "), _bioagent_bindings.loop).result(timeout=15)\n")
                    if request.get('require_application_completion'):
                        setup += ASYNC_COMPLETION_SETUP
                    ready = execute_kernel(client, setup, 30, output_prefix=str(workspace / "displays/setup"), facts=facts)
                    if ready["status"] != "success":
                        raise RuntimeError("Step parameters could not be prepared: " + ready.get('stderr',''))
                elif request["language"] == "r":
                    payload = json.dumps({"parameters": request["parameters"], "inputs": request.get("inputs", {}),
                                          "bound_inputs": request.get("bound_inputs", {}),
                                          "recovery_inputs": request.get("recovery_inputs", {})}, ensure_ascii=False)
                    if request.get('tool_rpc'):
                        payload = json.dumps({**json.loads(payload), 'tool_rpc': request['tool_rpc'],
                            'execution_id': execution_id, 'timeout_seconds': request['timeout_seconds']}, ensure_ascii=False)
                    setup = (".bioagent_request <- jsonlite::fromJSON(" + json.dumps(payload, ensure_ascii=False)
                             + ", simplifyVector = FALSE)\nbioagent_parameters <- .bioagent_request$parameters\n"
                             "bioagent_inputs <- .bioagent_request$inputs\n"
                             "inputs <- .bioagent_request$bound_inputs\n"
                             "parameters <- .bioagent_request$parameters\n"
                             "bioagent_recovery_inputs <- lapply(.bioagent_request$recovery_inputs, "
                             "function(path) jsonlite::fromJSON(path, simplifyVector = FALSE))\n")
                    if request.get('tool_rpc'):
                        setup += R_TOOL_RPC_SETUP
                    ready = execute_kernel(client, setup, 30, output_prefix=str(workspace / "displays/setup"), facts=facts)
                    if ready["status"] != "success":
                        raise RuntimeError("R step parameters could not be prepared")
                if prepare_only:
                    result = {'status': 'success', 'stdout': '', 'stderr': ''}
                    if request.get('module_binding'):
                        fact = execute_kernel(client, 'pass', 5, output_prefix=str(workspace/'displays/module'),
                            expressions={'origin': "__import__('json').dumps(_bioagent_module_origin)"})
                        import ast
                        result['module_origin'] = json.loads(ast.literal_eval(fact['user_values']['origin']['data']['text/plain']))
                elif request.get('mcp_handoff') and not resume_mcp:
                    import ast
                    # The controller and actual Kernel may use different Python
                    # versions. Validate the WHOLE program in the real Kernel
                    # before any prefix side effects or external Tool call.
                    result = execute_kernel(client,
                        'compile(' + repr(request['code']) + ',"<approved-codeact>","exec",'
                        'flags=__import__("ast").PyCF_ALLOW_TOP_LEVEL_AWAIT); None', 5,
                        output_prefix=str(workspace / 'displays' / (execution_id + '.compile')), facts=facts)
                    if result['status'] == 'success':
                        result = execute_kernel(client, request['mcp_handoff']['prefix'], request['timeout_seconds'],
                            output_prefix=str(workspace / 'displays' / (execution_id + '.prefix')), facts=facts,
                            expressions={'arguments': "__import__('json').dumps(" + request['mcp_handoff']['args_name'] + ", allow_nan=False)"})
                        values = result.pop('user_values')
                        if result['status'] == 'success':
                            value = values.get('arguments', {})
                            if value.get('status') != 'ok':
                                raise ValueError('MCP arguments could not be represented as JSON')
                            result['mcp_arguments'] = json.loads(ast.literal_eval(value['data']['text/plain']))
                            result['mcp_pending'] = True
                elif resume_mcp:
                    response_bytes = Path('/bioagent/mcp-response.json').read_bytes()
                    if hashlib.sha256(response_bytes).hexdigest() != response_digest:
                        raise ValueError('Trusted MCP response digest changed')
                    response = json.loads(response_bytes)
                    if response['execution_id'] != execution_id or not 0 < response['remaining_seconds'] <= request['timeout_seconds']:
                        raise ValueError('MCP continuation identity or budget changed')
                    program = ("raise RuntimeError(" + repr(response['error']) + ")" if response.get('error') else
                        request['mcp_handoff']['value_name'] + ' = __import__("json").loads(' + repr(json.dumps(response['result'])) + ')\n' + request['mcp_handoff']['suffix'])
                    if response.get('error_code') == 'mcp_tool_error':
                        program = 'class MCPToolError(RuntimeError): pass\nraise MCPToolError(' + repr(response['error']) + ')'
                    result = execute_kernel(client, program, response['remaining_seconds'],
                        output_prefix=str(workspace / 'displays' / execution_id), facts=facts)
                else:
                    result = execute_kernel(client, request["code"], request["timeout_seconds"],
                        output_prefix=str(workspace / "displays" / execution_id), facts=facts,
                        expressions={'value': "__import__('json').dumps(_bioagent_tool_value,allow_nan=False)"} if request.get('tool_worker') else None)
                    if request.get('tool_worker'):
                        values = result.pop('user_values')
                        if result['status'] == 'success':
                            import ast
                            result['tool_value'] = json.loads(ast.literal_eval(values['value']['data']['text/plain']))
                if (not prepare_only and request['language'] == 'python'
                        and request.get('require_application_completion') and not result.get('mcp_pending')
                        and result['status'] in {'success', 'error'}):
                    complete = execute_kernel(client, ASYNC_COMPLETION_CHECK, 5,
                        output_prefix=str(workspace / 'displays/completion'))
                    if complete['status'] != 'success':
                        facts['error_code'] = 'application_background_unfinished'
                        result.update(status='unknown', summary='Application async writers are not complete',
                            stderr=result.get('stderr', '') + complete.get('stderr', ''))
            finally:
                client.stop_channels()
        result.update(execution_id=execution_id, duration_seconds=time.monotonic() - started)
    except TimeoutError as error:
        # A kernel deadline does not prove termination; reconcile before any retry.
        streams = getattr(error, "execution_streams", {})
        result = {"execution_id": execution_id, "status": "unknown",
            "stdout": streams.get("stdout", ""),
            "stderr": streams.get("stderr", "") + "\n" + traceback.format_exc(),
            "summary": "Kernel deadline exceeded; original computation requires reconciliation",
            "driver_exception": {"type": type(error).__module__ + "." + type(error).__qualname__,
                "message": str(error)}}
    except Exception as error:
        result = {"execution_id": execution_id, "status": "error" if facts["submission_state"] == "not_submitted" or facts.get("terminal_confirmed") else "unknown",
                  "stderr": traceback.format_exc(),
                  "summary": f"Driver failure at {facts['execution_phase']}: {type(error).__name__}: {error}",
                  "driver_exception": {"type": type(error).__module__ + "." + type(error).__qualname__,
                      "message": str(error)}}
    result.update({key: value for key, value in facts.items() if key != "terminal_confirmed"})
    if result["status"] in {"success", "error", "timeout"} and facts["submission_state"] == "submitted" and not result.get('mcp_pending'):
        result["execution_phase"] = "completed"
    # The kernel journal is host-mounted, independently of IOPub/driver replies.
    # Preserve known contract failures even if a later transport operation failed.
    report = workspace / "mcp-results" / "contracts" / (execution_id + ".json")
    if report.is_file():
        try:
            packet = json.loads(report.read_text(encoding="utf-8"))
            if all(packet.get(key) == request.get(key) for key in ("owner_id", "task_id", "run_id", "execution_id", "step_id")):
                result["contract_report"] = packet
                if result["status"] == "success" and any(call["state"] not in {"returned_valid", "repaired", "returned_error"} for call in packet["calls"]):
                    result["status"] = "error"
        except (OSError, ValueError, KeyError):
            result["transport_errors"] = ["contract_report_unreadable"]
    if result["status"] != "success":
        result["error_code"] = facts.get('error_code') or ("preflight_rejected" if facts["submission_state"] == "not_submitted" else "execution_unconfirmed" if result["status"] == "unknown" else "execution_failed")
    if result.get('mcp_pending'):
        result['execution_phase'] = 'running'
        atomic_json(CONTROL / f'mcp-prefix-{execution_id}.json', result)
    elif not prepare_only:
        atomic_json(receipt, result)
    print(json.dumps(result, ensure_ascii=False))


def close_session(session_id):
    """Close only this attempt's Python/R sessions; never touches other steps."""
    from jupyter_client import BlockingKernelClient

    if len(session_id) != 64 or any(c not in "0123456789abcdef" for c in session_id):
        raise ValueError("Invalid step session")
    folder = CONTROL / "sessions" / session_id
    for connection in folder.glob("*.json"):
        client = BlockingKernelClient(connection_file=str(connection))
        client.load_connection_file()
        client.start_channels()
        try:
            message_id = client.shutdown(restart=False)
            deadline = time.monotonic() + 10
            while True:
                reply = client.get_control_msg(timeout=max(.01, deadline - time.monotonic()))
                if reply.get("parent_header", {}).get("msg_id") == message_id:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("Step Kernel did not acknowledge shutdown")
            connection.unlink(missing_ok=True)
        finally:
            client.stop_channels()
    print(json.dumps({"session_id": session_id, "status": "closed"}))


def read_tool_request(request_file, expected_digest):
    """Bounded, non-following read; this command never executes Kernel code."""
    import stat
    request = json.loads(Path(request_file).read_text())
    actual = hashlib.sha256(json.dumps(request,sort_keys=True,separators=(',', ':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    if actual != expected_digest:
        raise ValueError('Tool endpoint payload changed')
    settings = request['tool_rpc']
    try:
        fd = os.open(settings['request_file'], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        print('null')
        return
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > settings['max_bytes']:
            raise ValueError('Unsafe Tool request file')
        raw = stream.read(settings['max_bytes']+1)
    if len(raw) > settings['max_bytes']:
        raise ValueError('Tool request exceeds budget')
    # Preserve object/array distinctions (notably R's empty arguments).
    def unique(items):
        output = {}
        for key,item in items:
            if key in output:
                raise ValueError('Duplicate Tool argument key')
            output[key] = item
        return output
    value = json.loads(raw,object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError('Invalid Tool request')
    print(json.dumps(value, allow_nan=False))


if __name__ == "__main__":
    if sys.argv[1] == '--read-tool-request':
        read_tool_request(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == '--resume-mcp':
        if len(sys.argv) != 7 or sys.argv[3] != '--payload-sha256' or sys.argv[5] != '--response-sha256':
            raise ValueError('Invalid MCP continuation invocation')
        main(sys.argv[2], sys.argv[4], resume_mcp=True, response_digest=sys.argv[6])
    elif sys.argv[1] == '--capabilities':
        print(json.dumps({'input_policy_versions':['input-policy/v1'], 'sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}))
    elif sys.argv[1] == "--close-session":
        close_session(sys.argv[2])
    elif sys.argv[1] == '--prepare-session':
        main(sys.argv[2], sys.argv[4] if len(sys.argv) == 5 and sys.argv[3] == '--payload-sha256' else None,
             prepare_only=True)
    else:
        if len(sys.argv) == 2:
            main(sys.argv[1])
        elif len(sys.argv) == 4 and sys.argv[2] == '--payload-sha256':
            main(sys.argv[1], sys.argv[3])
        else:
            raise ValueError('Unsupported driver invocation')
