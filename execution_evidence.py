"""Small execution-boundary helpers; receipts and Artifact storage own persistence."""
from __future__ import annotations

import asyncio
import builtins
import errno
import hashlib
import json
import logging
import sys
import traceback
from pathlib import Path

from dependency_diagnostics import redact

OMITTED = '\n[execution log excerpt; middle omitted]\n'


def record_cleanup_failure(primary, error, *, source):
    """Best-effort secondary evidence must never replace the active exception."""
    try:
        text = source + ':\n' + exception_text(error)
        if isinstance(primary, BaseException):
            primary.add_note(text)
        logging.getLogger(__name__).warning('%s', text)
    except Exception:
        pass  # A broken formatter/log handler cannot replace the business outcome.


def excerpt(text, limit=16000):
    if limit <= 0:
        return ''
    if limit < len(OMITTED):
        return text[:limit]
    if len(text) <= limit:
        return text
    room = max(0, limit - len(OMITTED))
    head = room // 4
    return text[:head] + OMITTED + text[-(room-head):]


def exception_text(error):
    """Use Python's exception chain; control-flow exceptions stay with the caller."""
    chain = list(exception_chain(error, include_hidden=True))
    sdk = sys.modules.get('openai')
    account = sys.modules.get('website_models')
    provider_types = tuple(cls for cls in (getattr(sdk, 'APIError', None),
        getattr(account, 'AccountModelError', None)) if isinstance(cls, type))
    pending, seen, provider_found = list(chain), set(), False
    while provider_types and pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        provider_found |= isinstance(item, provider_types)
        if isinstance(item, BaseExceptionGroup):
            for branch in item.exceptions:
                pending.extend(exception_chain(branch, include_hidden=True))
    if provider_found:
        # SDK messages can contain arbitrary request bodies, beyond pattern redaction.
        safe = next((item for item in chain if type(item).__module__ == 'website_models'
            and type(item).__name__ == 'AccountModelError'), None)
        summary = str(safe) if safe is not None else 'Model provider operation failed'
        types = ' -> '.join(type(item).__module__+'.'+type(item).__qualname__ for item in chain)
        frames = []
        for item in chain:
            frames.append(type(item).__module__+'.'+type(item).__qualname__)
            for frame in traceback.extract_tb(item.__traceback__):
                frames.append(f'  File "{frame.filename}", line {frame.lineno}, in {frame.name}')
        return redact(summary+'\nException types: '+types+'\nTraceback locations:\n'+'\n'.join(frames))
    return redact(''.join(traceback.format_exception(error)))


def exception_chain(error, *, include_hidden=False, classification=False):
    """Diagnostics keep context; classification follows explicit causes, stopping at program errors."""
    seen = set()
    while isinstance(error, BaseException) and id(error) not in seen:
        seen.add(id(error))
        yield error
        if classification and isinstance(error, (ValueError, TypeError, LookupError, AssertionError)):
            break
        error = error.__cause__ if error.__cause__ is not None else (
            error.__context__ if not classification and (include_hidden or not error.__suppress_context__) else None)


def model_call_unconfirmed(error):
    """Recognize the existing receipt barrier before optional business fallbacks."""
    return any(getattr(source, 'model_call_finalization', None)
               for source in exception_chain(error, classification=True))


def exception_families(source):
    """Shared native/IPC exception facts, without deciding component retry policy."""
    from pydantic import ValidationError

    from memory_types import MemoryBudgetExceeded, MemoryDataIntegrityError, MemoryRetrievalUnavailable
    families = [name for name, cls in (
        ('permission', PermissionError), ('missing', FileNotFoundError), ('timeout', TimeoutError),
        ('connection', ConnectionError), ('os', OSError),
        ('integrity', (MemoryDataIntegrityError, MemoryBudgetExceeded, ValidationError)),
        ('unavailable', MemoryRetrievalUnavailable),
        ('program', (ValueError, TypeError, LookupError, AssertionError))) if isinstance(source, cls)]
    httpx, torch = sys.modules.get('httpx'), sys.modules.get('torch')
    transport = getattr(httpx, 'TransportError', ()) if httpx else ()
    if transport and isinstance(source, transport):
        families.append('transport')
    oom = getattr(torch, 'OutOfMemoryError', ()) if torch else ()
    if (isinstance(source, builtins.MemoryError) or (oom and isinstance(source, oom))
            or (isinstance(source, OSError) and source.errno == errno.ENOMEM)):
        families.append('capacity')
    return families


def exception_facts(error, *, _seen=None):
    """Minimal facts for the existing inference IPC error field, without retry decisions."""
    from model_input_contracts import ModelInputError
    seen = set() if _seen is None else _seen
    records = []
    previous = None
    for source in exception_chain(error):
        if id(source) in seen:
            break
        seen.add(id(source))
        record = {'type': type(source).__module__+'.'+type(source).__qualname__,
                  'message': redact(str(source)), 'families': exception_families(source)}
        if previous is not None:
            record['relation'] = 'cause' if previous.__cause__ is source else 'context'
        previous = source
        if isinstance(source, ModelInputError):
            record['input_contract'] = source.envelope()
        if isinstance(source, BaseExceptionGroup):
            record['group'] = True
            record['exceptions'] = [exception_facts(branch, _seen=seen) for branch in source.exceptions
                                    if id(branch) not in seen]
        # Keep the existing structured diagnostics across wrapping and IPC. Do
        # not serialize arbitrary exception attributes or provider request bodies.
        for name in ('issues', 'conflicts', 'diagnostics', 'failure', 'candidate_failures', 'remote_error', 'call_context', '__notes__'):
            value = getattr(source, name, None)
            if value:
                record['notes' if name == '__notes__' else name] = diagnostic_value(value)
        for name in ('errno', 'code', 'public_code', 'status_code'):
            value = getattr(source, name, None)
            if type(value) in (str, int):
                record[name] = redact(value) if isinstance(value, str) else value
        response = getattr(source, 'response', None)
        if 'status_code' not in record and type(getattr(response, 'status_code', None)) is int:
            record['status_code'] = response.status_code
        headers = getattr(source, 'retry_headers', None)
        if headers is None:
            headers = getattr(response, 'headers', {})
        headers = headers or {}
        selected = {name: headers[name] for name in ('retry-after', 'retry-after-ms', 'x-should-retry') if name in headers}
        if selected:
            record['retry_headers'] = selected
        records.append(record)
    if not records:
        return {}
    result = records[0]
    if len(records) > 1:
        result['causes'] = records[1:]
    return result


def diagnostic_value(value):
    """Redact structured evidence without turning field paths and values into prose."""
    if hasattr(value, 'model_dump'):
        value = value.model_dump(mode='json')
    if isinstance(value, dict):
        return {str(key): '[redacted]' if str(key).casefold().replace('-', '_') in {
            'authorization', 'proxy_authorization', 'password', 'secret', 'api_key', 'access_token',
            'refresh_token', 'credential', 'credentials'} else diagnostic_value(item)
                for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [diagnostic_value(item) for item in value]
    return value if value is None or type(value) in (bool, int, float) else redact(value)


def unconfirmed_driver_failure(packet, message):
    """Carry a remote driver cause into the existing native exception evidence.

    Remote error types are diagnostic facts, never proof of completion or retry
    permission. Old packets retain their original traceback as a generic cause.
    """
    from resources import InvalidResource
    remote = diagnostic_value(packet.get('driver_exception') or {})
    detail = redact(packet.get('stderr') or packet.get('summary') or 'Driver outcome unconfirmed')
    # Decode only the explicit native deadline identity emitted by the driver.
    cause = (TimeoutError(remote.get('message', detail))
             if remote.get('type') == 'builtins.TimeoutError'
             else RuntimeError(remote.get('message') or detail))
    if remote:
        cause.remote_error = remote
    cause.add_note('Original driver evidence:\n' + detail)
    error = InvalidResource(message)
    error.__cause__ = cause
    return error


async def save_error_log(artifacts, request, text):
    """Reuse the existing atomic content cache and stable Artifact identity."""
    content = redact(text).encode('utf-8')
    identity = hashlib.sha256(json.dumps([
        request.owner_id, request.task_id, request.run_id, request.execution_id,
        request.step_context.attempt if request.step_context else None,
        hashlib.sha256(content).hexdigest(),
    ], separators=(',', ':')).encode()).hexdigest()
    return await artifacts.save_bytes(content, owner_id=request.owner_id, task_id=request.task_id,
        run_id=request.run_id, execution_id=request.execution_id, filename='execution-error.log',
        id=identity, cache_key=identity, role='log', source='execution', media_type='text/plain')


async def attach_exception(artifacts, request, result, error, *, source):
    text = source + ':\n' + exception_text(error)
    stderr = result.stderr if text in result.stderr else result.stderr + ('\n' if result.stderr else '') + text
    result = result.model_copy(update={'stderr': stderr})
    try:
        artifact = await save_error_log(artifacts, request, text)
    except Exception as save_error:
        record_cleanup_failure(error, save_error, source='execution error log persistence')
        return result.model_copy(update={'stderr': result.stderr + '\nError log persistence:\n' + exception_text(save_error),
            'transport_errors': tuple(dict.fromkeys(
            (*result.transport_errors, 'error_log_save_failed:' + type(save_error).__name__)))})
    linked = {item.id: item for item in result.artifacts}
    linked[artifact.id] = artifact
    return result.model_copy(update={'artifacts': tuple(linked.values())})


async def drain_log(stream, path, *, limited=True):
    """Keep stream head/tail, including the tail after the disk budget is reached."""
    preview_limit, disk_limit = 16000, 2*1024**2
    marker = OMITTED.encode()
    tail_limit = 64*1024
    prefix_limit = disk_limit - tail_limit - len(marker)
    head, tail, complete = bytearray(), bytearray(), bytearray()
    total = written = 0
    with path.open('wb') as output:
        while chunk := await stream.read(16384):
            total += len(chunk)
            if not limited:
                output.write(chunk)
                complete.extend(chunk)
                continue
            if len(head) < preview_limit//4:
                head.extend(chunk[:preview_limit//4-len(head)])
            tail.extend(chunk)
            del tail[:-tail_limit]
            part = chunk[:max(0, prefix_limit-written)]
            output.write(part)
            written += len(part)
        if limited and total > written:
            tail_start = total-len(tail)
            if tail_start > written:
                output.write(marker)
            output.write(tail[max(0, written-tail_start):])
    if not limited:
        return complete.decode('utf-8', errors='replace')
    if total <= preview_limit:
        return bytes(tail).decode('utf-8', errors='replace')
    end = preview_limit-len(head)-len(marker)
    return (bytes(head)+marker+bytes(tail[-end:])).decode('utf-8', errors='replace')


def read_log_excerpt(path, limit):
    with path.open('rb') as stream:
        size = path.stat().st_size
        if size <= limit:
            data = stream.read(limit)
        else:
            head = limit//4
            data = stream.read(head)
            stream.seek(-max(1, limit-head-len(OMITTED.encode())), 2)
            data += OMITTED.encode() + stream.read(limit)
    return excerpt(redact(data.decode('utf-8', errors='replace')), limit)


async def failure_evidence(artifacts, request, result, *, limit=12000):
    """Read associated logs via the existing Artifact verifier; missing logs are data."""
    logs, gaps, remaining = [], [], max(0, limit)
    seen = []
    def take(value, *, ceiling=None):
        nonlocal remaining
        text = redact(value)
        if not text or any(text in prior for prior in seen):
            return ''
        text = excerpt(text, min(remaining, ceiling) if ceiling is not None else remaining)
        seen.append(text)
        remaining -= len(text)
        return text
    has_supplement = (result.transport_errors or any(a.role == 'log' for a in result.artifacts)
                      or any(c.get('state') == 'returned_error' for c in (result.contract_report or {}).get('calls', ())))
    stderr = take(result.stderr, ceiling=limit // 2 if has_supplement else limit)
    mcp_errors = []
    for call in (result.contract_report or {}).get('calls', ()):
        if call.get('state') != 'returned_error':
            continue
        try:
            from agent_types import RunArtifact
            from mcp_adapter import MCPResult, response_error_message

            if remaining <= 0:
                break
            artifact = RunArtifact.model_validate(call.get('raw_artifact'))
            await artifacts.verify(artifact, owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id)
            if artifact.execution_id != request.execution_id:
                raise ValueError('MCP evidence is associated with another execution')
            path = artifacts.storage.path(artifact.original, owner_id=request.owner_id)
            value = json.loads(await asyncio.to_thread(Path(path).read_text, encoding='utf-8'))
            response = MCPResult.model_validate(value)
            if not response.is_error:
                raise ValueError('MCP failure record does not contain an error response')
            if response.artifact is not None:
                try:
                    path = await artifacts.storage.verify(response.artifact, owner_id=request.owner_id)
                    full = MCPResult.model_validate_json(await asyncio.to_thread(Path(path).read_bytes))
                    if not full.is_error:
                        raise ValueError('Referenced MCP response is not an error')
                    response = full
                except Exception as error:
                    text = take(call['call_id'] + ': Full MCP response unavailable: ' + type(error).__name__)
                    if text:gaps.append(text)
            text = take(response_error_message(response))
            mcp_errors.append({'call_id': call['call_id'], 'tool_id': call['tool_id'],
                'source': 'MCP', 'phase': 'tool.response', 'artifact_id': artifact.id, 'text': text})
        except Exception as error:
            text = take(str(call.get('call_id')) + ': MCP error evidence unavailable: ' + type(error).__name__)
            if text:gaps.append(text)
    candidates = [item for item in result.artifacts if item.role == 'log' and (
        item.original.filename in {'execution-error.log', 'attempt-isolation.json'} or item.original.filename.endswith(
            ('.error.log', 'stderr.log', '.stderr.txt', '-stderr.txt')))]
    candidates.sort(key=lambda item: ('error.log' not in item.original.filename, item.original.filename, item.id))
    for artifact in candidates:
        if remaining <= 0:
            break
        try:
            await artifacts.verify(artifact, owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id)
            if artifact.execution_id != request.execution_id:
                raise ValueError('Log is associated with another execution')
            path = artifacts.storage.path(artifact.original, owner_id=request.owner_id)
            if artifact.original.filename == 'attempt-isolation.json':
                from planning import fingerprint
                # Read a bounded, verified diagnostic document, never publish its workspace.
                if artifact.original.size_bytes > 2 * 1024**2:
                    raise ValueError('Isolation diagnostic exceeds the existing log read budget')
                document = json.loads(await asyncio.to_thread(Path(path).read_text, encoding='utf-8'))
                if (document.get('execution_id') != request.execution_id
                        or document.get('request_digest') != fingerprint(request)):
                    raise ValueError('Isolation diagnostic belongs to another request')
                driver = document.get('driver_result') or {}
                if driver and driver.get('execution_id') != request.execution_id:
                    raise ValueError('Driver diagnostic belongs to another execution')
                # Only the original failure is model-facing; no container config or private mounts.
                detail = '\n'.join(str(driver.get(key) or '') for key in ('stderr', 'summary')).strip()
                text = take('Original execution driver failure:\n' + detail) if detail else ''
            else:
                text = take(await asyncio.to_thread(read_log_excerpt, Path(path), remaining))
            logs.append({'artifact_id': artifact.id, 'sha256': artifact.original.sha256,
                         'filename': artifact.original.filename, 'text': text})
        except Exception as error:
            text = take(artifact.id + ': ' + type(error).__name__)
            if text:gaps.append(text)
    # Supplementary transport/cleanup chains must not crowd out the actual
    # MCP business failure or the original execution log.
    for value in dict.fromkeys(result.transport_errors):
        text = take(value)
        if text:
            gaps.append(text)
        if remaining <= 0:
            break
    return {'stderr': stderr, 'logs': logs, 'gaps': gaps, 'excerpt_budget_exhausted': remaining <= 0,
            **({'mcp_errors': mcp_errors} if mcp_errors else {})}
