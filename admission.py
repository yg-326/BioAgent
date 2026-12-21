"""Optional Redis leases for global admission; SQL remains the run authority.

All keys share a Redis Cluster hash tag. Server time, atomic multi-key checks,
unique tokens and compare-by-token renewal prevent leaked/cross-user slots.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from contextlib import asynccontextmanager
from uuid import uuid4

from model_control import ModelCallGate, ModelQueueFull


class AdmissionUnavailable(RuntimeError):
    """Redis could not verify a capacity lease. No new work may start."""


ACQUIRE = """
local t = redis.call('TIME')
local now = t[1] * 1000 + math.floor(t[2] / 1000)
for i,key in ipairs(KEYS) do
  redis.call('ZREMRANGEBYSCORE', key, '-inf', now)
  if redis.call('ZCARD', key) >= tonumber(ARGV[i+2]) then return 0 end
end
for _,key in ipairs(KEYS) do
  redis.call('ZADD', key, now + tonumber(ARGV[2]), ARGV[1])
  redis.call('PEXPIRE', key, tonumber(ARGV[2]) * 2)
end
return 1
"""

RENEW = """
local t = redis.call('TIME')
local now = t[1] * 1000 + math.floor(t[2] / 1000)
for _,key in ipairs(KEYS) do
  local until_ms = redis.call('ZSCORE', key, ARGV[1])
  if not until_ms or tonumber(until_ms) <= now then return 0 end
end
for _,key in ipairs(KEYS) do
  redis.call('ZADD', key, 'XX', now + tonumber(ARGV[2]), ARGV[1])
  redis.call('PEXPIRE', key, tonumber(ARGV[2]) * 2)
end
return 1
"""

RELEASE = """
for _,key in ipairs(KEYS) do redis.call('ZREM', key, ARGV[1]) end
return 1
"""


class RedisAdmission:
    def __init__(self, client, *, namespace="bioagent", ttl_seconds=30, poll_seconds=0.2):
        if not namespace or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in namespace):
            raise ValueError("Invalid admission namespace")
        if ttl_seconds < 3 or not 0 < poll_seconds <= ttl_seconds / 3:
            raise ValueError("Admission polling must fit within lease TTL")
        self.client, self.ttl, self.poll = client, ttl_seconds, poll_seconds
        self.prefix = "{" + namespace + "-admission}:"

    async def _eval(self, script, keys, *args):
        try:
            return await self.client.eval(script, len(keys), *keys, *args)
        except asyncio.CancelledError:
            raise
        except Exception:
            # Provider exceptions may contain Redis URLs/passwords.
            raise AdmissionUnavailable("Global capacity could not be verified") from None

    def run_limits(self, owner, total, per_user):
        user = hashlib.sha256(owner.encode()).hexdigest()
        return {self.prefix + "runs": total, self.prefix + "user:" + user: per_user}

    @asynccontextmanager
    async def slot(self, limits, *, wait=False, timeout_seconds=30):
        keys, token = list(limits), uuid4().hex
        acquired, lost = False, False
        owner = asyncio.current_task()
        started = time.monotonic()
        monitor = None

        async def renew():
            nonlocal lost
            try:
                while True:
                    await asyncio.sleep(self.ttl / 3)
                    if not await self._eval(RENEW, keys, token, int(self.ttl * 1000)):
                        raise AdmissionUnavailable("Global capacity lease expired")
            except asyncio.CancelledError:
                raise
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(None, error, source='global capacity lease renewal')
                lost = True
                owner.cancel()

        try:
            while True:
                acquired = bool(await self._eval(ACQUIRE, keys, token, int(self.ttl * 1000), *limits.values()))
                if acquired:
                    break
                if not wait or time.monotonic() - started >= timeout_seconds:
                    raise ModelQueueFull("Global or per-user capacity is full; retry later")
                await asyncio.sleep(self.poll)
            monitor = asyncio.create_task(renew(), name="bioagent-admission-renew")
            yield time.monotonic() - started
        except asyncio.CancelledError:
            if lost:
                owner.uncancel()  # Remove only the cancellation sent by our monitor.
                if owner.cancelling():
                    raise
                raise AdmissionUnavailable("Global capacity lease was lost; continuation stopped") from None
            raise
        finally:
            if monitor is not None:
                monitor.cancel()
                await asyncio.gather(monitor, return_exceptions=True)
            # Also clean up an acquire whose reply was cancelled/lost. The token
            # is unique; removing it cannot release another caller's reservation.
            cleanup = asyncio.create_task(self._eval(RELEASE, keys, token))
            try:
                await asyncio.shield(cleanup)
            except (AdmissionUnavailable, asyncio.CancelledError):
                # Failed cleanup expires naturally; never grant local fallback.
                await asyncio.gather(cleanup, return_exceptions=True)
                logging.getLogger(__name__).warning("Admission release deferred to lease expiry")


class DistributedModelGate:
    """Local bounded FIFO first, then a global provider slot for each actual call."""

    def __init__(self, pool, *, global_limit, local_limit=2, queue_size=8, wait_seconds=30):
        self.pool, self.global_limit, self.wait_seconds = pool, global_limit, wait_seconds
        self.local = ModelCallGate(max_concurrency=local_limit, max_queue_size=queue_size)

    @asynccontextmanager
    async def slot(self):
        started = time.monotonic()
        async with self.local.slot(), self.pool.slot(
            {self.pool.prefix + "models": self.global_limit}, wait=True, timeout_seconds=self.wait_seconds
        ):
            yield time.monotonic() - started
