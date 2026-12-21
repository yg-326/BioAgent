"""Per-process, loop-owned model admission. No timers or cross-worker routing."""

from __future__ import annotations

import asyncio
import time
import weakref
from collections import deque
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar

from agent_types import AgentError


class ModelQueueFull(AgentError):
    """Admission rejected before starting or reserving a paid model call."""


class ModelCallTimeout(AgentError):
    """The configured model-call wait elapsed; distinct from the run budget."""


class ModelCallGate:
    def __init__(self, *, max_concurrency: int | None = 8, max_queue_size: int | None = 32):
        if max_concurrency is not None and (type(max_concurrency) is not int or max_concurrency < 1):
            raise ValueError("max_concurrency must be a positive integer")
        if max_queue_size is not None and (type(max_queue_size) is not int or max_queue_size < 0):
            raise ValueError("max_queue_size must be a nonnegative integer")
        self.max_concurrency, self.max_queue_size = max_concurrency, max_queue_size
        self.active = 0
        self._waiters = deque()
        self._loop = None

    @property
    def waiting(self):
        return sum(not waiter.done() for waiter in self._waiters)

    def _release(self):
        while self._waiters:
            waiter = self._waiters.popleft()
            if not waiter.done():
                waiter.set_result(None)  # Transfer the existing slot, preserving FIFO.
                return
        self.active -= 1

    @asynccontextmanager
    async def slot(self):
        loop = asyncio.get_running_loop()
        if self._loop is not None and self._loop() is not loop:
            raise RuntimeError("ModelCallGate belongs to another event loop")
        self._loop = weakref.ref(loop)
        started = time.monotonic()
        if self.max_concurrency is None or self.active < self.max_concurrency:
            self.active += 1
        else:
            if self.max_queue_size is not None and self.waiting >= self.max_queue_size:
                raise ModelQueueFull("Model queue is full; no provider request was started")
            waiter = loop.create_future()
            self._waiters.append(waiter)
            try:
                await waiter
            except BaseException:
                if waiter.done() and not waiter.cancelled():
                    self._release()  # Cancellation raced with a slot transfer.
                else:
                    waiter.cancel()
                    if waiter in self._waiters:
                        self._waiters.remove(waiter)
                raise
        try:
            yield time.monotonic() - started
        finally:
            self._release()


_selected_gate: ContextVar[ModelCallGate | None] = ContextVar("bioagent_model_gate", default=None)
_defaults = weakref.WeakKeyDictionary()


def current_model_gate() -> ModelCallGate:
    selected = _selected_gate.get()
    if selected is not None:
        return selected
    loop = asyncio.get_running_loop()
    if loop not in _defaults:
        _defaults[loop] = ModelCallGate()
    return _defaults[loop]


@contextmanager
def model_call_gate(gate: ModelCallGate | None):
    if gate is None:
        yield
        return
    token = _selected_gate.set(gate)
    try:
        yield
    finally:
        _selected_gate.reset(token)
