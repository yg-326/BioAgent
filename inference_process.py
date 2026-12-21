"""Owned, serial inference process with bounded admission and hard cancellation."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from memory_types import MemoryDataIntegrityError, MemoryError, MemoryRetrievalUnavailable
from model_control import ModelCallGate
from model_input_contracts import ModelInputError


def inference_environment(*, service=False):
    allowed = {'PATH', 'PYTHONPATH', 'SYSTEMROOT', 'SystemRoot', 'WINDIR', 'TEMP', 'TMP',
               'HOME', 'USERPROFILE', 'LANG', 'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES',
               'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'TOKENIZERS_PARALLELISM'}
    if service:
        allowed.update({'BIOAGENT_MODEL_SERVICE_TOKEN', 'BIOAGENT_INFERENCE_PROFILE',
            'BIOAGENT_BGE_MODEL_DIR', 'BIOAGENT_RERANKER_MODEL_DIR',
            'BIOAGENT_EMBEDDING_MODEL_ID', 'BIOAGENT_INFERENCE_DEVICE'})
    return {**{key: value for key, value in os.environ.items() if key in allowed},
            'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_HUB_DISABLE_TELEMETRY': '1'}


class InferenceProcess:
    def __init__(self, config: dict, *, max_queue_size: int = 16, worker_script: Path | None = None):
        self.config = dict(config)
        self.worker_script = worker_script or Path(__file__).with_name("bge_worker.py")
        self.gate = ModelCallGate(max_concurrency=1, max_queue_size=max_queue_size)
        self.process = None
        self._stderr_task = None
        self._stderr = b""
        self._sequence = 0
        self._closed = False

    async def _drain_stderr(self, process):
        while chunk := await process.stderr.read(4096):
            self._stderr = (self._stderr + chunk)[-8192:]

    def _note_request_failure(self, error, operation, phase):
        from dependency_diagnostics import redact
        code = self.process.returncode if self.process is not None else None
        error.add_note(f'BGE IPC request={self._sequence} operation={operation} phase={phase} '
            f'observed_returncode={code}; available stderr tail: '
            + redact(self._stderr.decode('utf-8', errors='replace')))

    async def _exchange(self, operation, arguments):
        self._sequence += 1
        sequence = self._sequence
        data = json.dumps({"id": sequence, "operation": operation, "arguments": arguments}).encode() + b"\n"
        if len(data) > 64 * 1024**2:
            raise MemoryError("Inference request exceeds the 64 MiB protocol limit")
        phase = 'write_request'
        try:
            self.process.stdin.write(data)
            phase = 'drain_request'
            await self.process.stdin.drain()
            phase = 'read_response'
            line = await self.process.stdout.readline()
        except OSError as error:
            self._note_request_failure(error, operation, phase)
            raise
        if not line:
            error = MemoryRetrievalUnavailable("Inference worker closed output before returning a result")
            self._note_request_failure(error, operation, 'stdout_eof_before_response')
            raise error
        response = json.loads(line)
        if response.get("id") != sequence:
            raise MemoryDataIntegrityError("Inference worker returned another request's result")
        if response.get("error"):
            if isinstance(response['error'], dict) and 'issues' in response['error']:
                raise ModelInputError.from_envelope(response['error'])
            if isinstance(response['error'], dict) and isinstance(response['error'].get('type'), str):
                from dependency_diagnostics import redact
                facts = response['error']
                for item in (facts, *facts.get('causes', [])):
                    if item is not facts and item.get('relation') != 'cause':
                        break
                    if item.get('input_contract'):
                        error = ModelInputError.from_envelope(item['input_contract'])
                        error.remote_error = facts
                        raise error
                    if item.get('group') or item.get('families') or item.get('public_code') or item.get('status_code'):
                        break
                messages = [('Context: ' if item.get('relation') == 'context' else 'Caused by: ')
                    +str(item.get('type',''))+': '+str(item.get('message',''))
                    for item in (facts, *facts.get('causes', []))]
                error = MemoryError('Inference worker failed: '+redact('\n'.join(messages))[:2000])
                error.remote_error = facts
                raise error
            raise MemoryError("Inference worker failed: " + str(response["error"])[:2000])
        return response["result"]

    async def _start(self):
        if self._closed:
            raise MemoryError("Inference process is closed")
        if self.process is not None and self.process.returncode is None:
            return
        options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
                   if os.name == "nt" else {"start_new_session": True})
        self._stderr = b""
        spawning = asyncio.create_task(asyncio.create_subprocess_exec(
            sys.executable, "-u", str(self.worker_script), stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            limit=64 * 1024**2, env=inference_environment(), **options,
        ))
        try:
            self.process = await asyncio.shield(spawning)
        except asyncio.CancelledError as primary:
            while not spawning.done():
                try:
                    await asyncio.shield(spawning)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            try:
                self.process = spawning.result()
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(primary, error, source='BGE process creation during cancellation')
            raise
        self._stderr_task = asyncio.create_task(self._drain_stderr(self.process))
        if await self._exchange("initialize", self.config) is not True:
            raise MemoryError("Inference worker did not initialize")

    async def _stop(self):
        process = self.process
        stderr_task = self._stderr_task
        try:
            if process is not None:
                if process.returncode is None:
                    try:
                        if os.name == "posix":
                            os.killpg(process.pid, signal.SIGKILL)
                        else:
                            process.kill()
                    except ProcessLookupError:
                        pass
                await process.wait()
            if self.process is process:
                self.process = None
        except Exception:
            self._closed = True  # Unconfirmed old worker cannot be reused/replaced.
            raise
        finally:
            if stderr_task is not None:
                stderr_task.cancel()
                await asyncio.gather(stderr_task, return_exceptions=True)
                if self._stderr_task is stderr_task:
                    self._stderr_task = None

    async def _abort(self):
        cleanup = asyncio.create_task(self._stop())
        interrupted = None
        # Repeated caller cancellation must not strand a native inference process.
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError as error:
                interrupted = error
            except Exception:
                break
        try:
            cleanup.result()
        except Exception as error:
            if interrupted is None:
                raise
            from execution_evidence import record_cleanup_failure
            record_cleanup_failure(interrupted, error, source='BGE stop during cancellation')
        if interrupted is not None:
            raise interrupted

    async def start(self):
        async with self.gate.slot():
            try:
                await self._start()
            except BaseException as primary:
                try:
                    await self._abort()
                except Exception as error:
                    from execution_evidence import record_cleanup_failure
                    record_cleanup_failure(primary, error, source='BGE start abort')
                raise

    async def request(self, operation: str, arguments: dict):
        # Cancelling a QUEUED request cannot kill another caller's active inference.
        async with self.gate.slot():
            try:
                await self._start()
                return await self._exchange(operation, arguments)
            except ModelInputError:
                raise  # Deterministic invalid input does not require reloading model weights.
            except BaseException as primary:
                try:
                    await self._abort()
                except Exception as error:
                    from execution_evidence import record_cleanup_failure
                    record_cleanup_failure(primary, error, source='BGE request abort')
                raise

    async def aclose(self):
        self._closed = True
        await self._abort()
