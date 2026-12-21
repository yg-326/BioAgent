"""One per-run call scope shared by LCEL, Memory and RAG adapters via ContextVar."""

from __future__ import annotations

import asyncio
import errno
import json
import math
import random
import sys
import time
from asyncio import sleep as _retry_sleep
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from itertools import count
from typing import Any

import httpx
from langchain_core.callbacks.usage import UsageMetadataCallbackHandler
from langchain_core.prompts import ChatPromptTemplate

from model_control import ModelCallTimeout, current_model_gate
from runtime_store import RuntimeStore


def unlimited_model(model):
    """Copy a local model's transport without mutating the account client."""
    routed = getattr(model, "with_unlimited_timeout", None)
    if callable(routed):
        return routed()
    fields = getattr(type(model), "model_fields", {})
    if not callable(getattr(model, "model_copy", None)):
        return model
    updates = {name: None for name in ("request_timeout", "timeout") if name in fields}
    for name in ("max_tokens", "max_output_tokens", "max_completion_tokens", "stop"):
        if name in fields:
            updates[name] = None
    for name in ("model_kwargs", "extra_body"):
        value = getattr(model, name, None)
        if name in fields and isinstance(value, dict):
            updates[name] = {key: item for key, item in value.items()
                             if key not in {"max_tokens", "max_output_tokens", "max_completion_tokens", "stop"}}
    if getattr(model, "_llm_type", None) == "chat-deepseek" and "max_tokens" in fields:
        from model_defaults import DEEPSEEK_MAX_OUTPUT_TOKENS
        updates["max_tokens"] = DEEPSEEK_MAX_OUTPUT_TOKENS
    for root_name, client_name in (("root_async_client", "async_client"), ("root_client", "client")):
        root = getattr(model, root_name, None)
        if root_name in fields and callable(getattr(root, "with_options", None)):
            copied = root.with_options(timeout=None)
            updates[root_name] = copied
            if client_name in fields:
                updates[client_name] = copied.chat.completions
    return model.model_copy(update=updates) if updates else model


def configure_model(model, role: str, snapshot: dict):
    """Copy supported provider configuration fields; never mutate a shared model.

    Do not bind parameters to a completed structured-output sequence: that can
    bind them to the parser/prompt instead of the ChatModel. Configure the model
    first, then build with_structured_output/LCEL.
    """
    settings = snapshot.get("roles", {}).get(role)
    if model is None:
        return model
    if not settings:
        return model.model_copy() if callable(getattr(model, "model_copy", None)) else model
    from agent_types import AgentNotConfigured

    parameters = dict(settings.get("parameters", {}))
    fields = getattr(type(model), "model_fields", {})
    output_field = "max_output_tokens" if "max_output_tokens" in fields else "max_tokens"
    if output_field in fields:
        parameters.setdefault(output_field, settings["max_output_tokens"])
        if settings["max_output_tokens"] is None:
            for name in ("max_tokens", "max_output_tokens", "max_completion_tokens", "stop"):
                parameters.pop(name, None)
            parameters[output_field] = None
            if getattr(model, "_llm_type", None) == "chat-deepseek":
                from model_defaults import DEEPSEEK_MAX_OUTPUT_TOKENS
                parameters[output_field] = DEEPSEEK_MAX_OUTPUT_TOKENS
    if not parameters:
        return model
    if not callable(getattr(model, "model_copy", None)) or parameters.keys() - fields.keys():
        raise AgentNotConfigured(f"{role} model does not expose these configuration fields; configure its provider adapter explicitly")
    return model.model_copy(update=parameters)


def closed_output_schema(value):
    if isinstance(value, dict):
        if value.get('type') == 'object' and ('properties' not in value or value.get('additionalProperties') not in (False, None)):
            return False
        return all(closed_output_schema(v) for v in value.values())
    return not isinstance(value, list) or all(closed_output_schema(v) for v in value)


def structured_model(model, schema, **kwargs):
    """Provider-compatible structured output without mutating shared chat clients.

    ChatDeepSeek forces named tool_choice for Pydantic output, which DeepSeek V4
    rejects in its default thinking mode. Use a non-thinking copy for these
    internal schema calls only. Main code generation keeps the original model.
    Other providers keep their selected/default structured-output behavior.
    """
    if getattr(model, "_llm_type", None) == "chat-deepseek":
        extra = dict(model.extra_body or {})
        extra.update(thinking={"type": "disabled"}, reasoning_effort="none")
        model = model.model_copy(update={"extra_body": extra})
        # Strict generation is available for closed schemas. Arbitrary scientific
        # parameter maps remain function calls plus the authoritative validator.
        from copy import deepcopy
        specification = deepcopy(schema.model_json_schema())
        if closed_output_schema(specification) and kwargs.get('strict') is not False and str(getattr(model, 'api_base', '')).rstrip('/') in {'https://api.deepseek.com', 'https://api.deepseek.com/v1'}:
            updates = {'api_base': 'https://api.deepseek.com/beta'}
            for root, leaf in [('root_client', 'client'), ('root_async_client', 'async_client')]:
                original = getattr(model, root, None)
                if original is not None:
                    copy = original.copy(base_url='https://api.deepseek.com/beta')
                    updates[root], updates[leaf] = copy, copy.chat.completions
            model = model.model_copy(update=updates)
            def compatible(value):
                if isinstance(value, dict):
                    result = {k: compatible(v) for k, v in value.items() if k not in {'minLength', 'maxLength', 'minItems', 'maxItems', 'default'}}
                    if result.get('type') == 'object':
                        result['additionalProperties'] = False
                        result['required'] = list(result.get('properties', {}))
                    return result
                return [compatible(v) for v in value] if isinstance(value, list) else value
            from langchain_core.runnables import RunnableLambda
            raw = kwargs.get('include_raw', False)
            options = {**kwargs, 'strict': True}
            chain = model.with_structured_output(compatible(specification), **options)
            def restore(result):
                if raw:
                    if result.get('parsed') is not None:
                        try: return {**result, 'parsed': schema.model_validate(result['parsed'])}
                        except Exception as error: return {**result, 'parsed': None, 'parsing_error': error}
                    return result
                return schema.model_validate(result)
            return chain | RunnableLambda(restore)
        if (not closed_output_schema(specification)
                and str(getattr(model, 'api_base', '')).rstrip('/') in {'https://api.deepseek.com', 'https://api.deepseek.com/v1'}
                and kwargs.get('method') in (None, 'json_mode') and kwargs.get('strict') is not True):
            # Dynamic scientific maps cannot use the provider's closed strict
            # tool schema. Native JSON output still constrains JSON syntax;
            # the original Pydantic validator remains the field authority.
            import json
            from langchain_core.messages import SystemMessage, HumanMessage, convert_to_messages
            from langchain_core.runnables import RunnableLambda
            header = SystemMessage(content='STRUCTURED_OUTPUT_SCHEMA ' + schema.__name__ + '\n'
                + 'Return exactly one JSON object matching this JSON Schema. No Markdown or trailing content.\n'
                + json.dumps(specification, ensure_ascii=False, separators=(',', ':')))
            def schema_messages(value):
                messages = (value.to_messages() if hasattr(value, 'to_messages') else
                    [HumanMessage(content=value)] if isinstance(value, str) else convert_to_messages(value))
                return [header, *messages]
            options = {key: value for key, value in kwargs.items() if key != 'strict'}
            return RunnableLambda(schema_messages) | model.with_structured_output(schema, **{**options, 'method': 'json_mode'})
    elif (getattr(model, '_llm_type', None) == 'openai-chat'
            and str(getattr(model, 'openai_api_base', None) or 'https://api.openai.com/v1').rstrip('/') == 'https://api.openai.com/v1'
            and str(getattr(model, 'model_name', '')).startswith(('gpt-4o', 'gpt-4.1', 'gpt-5', 'o3', 'o4'))
            and closed_output_schema(schema.model_json_schema())):
        kwargs = {'method': 'json_schema', 'strict': True, **kwargs}
    return model.with_structured_output(schema, **kwargs)


@dataclass
class CallScope:
    store: RuntimeStore
    key: str
    limits: Any
    state: dict
    token_counter: Callable | None = None
    model_snapshot: dict | None = None
    role_token_counters: dict | None = None
    operation_namespace: str | None = None


_scope: ContextVar[CallScope | None] = ContextVar("bioagent_call_scope", default=None)


@contextmanager
def call_scope(scope: CallScope):
    token = _scope.set(scope)
    try:
        yield
    finally:
        _scope.reset(token)


def scoped_limits(state):
    """The current node uses SQL-approved ceilings without changing its request."""
    scope = _scope.get()
    request = state.get('request', {})
    if scope is not None:
        from runtime_store import scope_key
        if scope.key == scope_key(state.get('owner_id'), request.get('task_id'), request.get('run_id')):
            return scope.limits
    return None


def counts(response) -> dict[str, int]:
    if isinstance(response, dict):
        response = response.get("raw")
    usage = getattr(response, "usage_metadata", None) or {}
    return {key: value for key, value in usage.items()
            if key in {"input_tokens", "output_tokens", "total_tokens"}
            and type(value) is int and value >= 0}


async def refresh_budget(scope: CallScope, *, forecast_tokens: int = 0, forecast_executions: int = 0):
    budget = await scope.store.budget(scope.key)
    limits = scope.limits
    if not limits.enforce_limits:
        scope.state["budget"] = budget
        scope.state["usage"] = budget["usage"]
        return
    ratios = [(limits.run_timeout_seconds - budget["active_seconds"]) / limits.run_timeout_seconds]
    if limits.max_model_calls is not None:
        ratios.append((limits.max_model_calls - budget["model_calls"] - 1) / limits.max_model_calls)
    if limits.max_executions is not None:
        from execution import submitted_execution_budget_used

        remaining_executions = limits.max_executions - submitted_execution_budget_used(scope.state) - forecast_executions
        ratios.append(remaining_executions / limits.max_executions)
    if limits.max_total_tokens is not None:
        ratios.append((limits.max_total_tokens - budget["charged_tokens"] - forecast_tokens)
                      / limits.max_total_tokens)
    scope.state["budget"] = budget
    scope.state["usage"] = budget["usage"]
    scope.state["budget_warning_emitted"] = budget["warning_emitted"]
    if min(ratios) <= 0.05 and not budget["warning_saved"]:
        # Save requires no model call. The message is exposed only after this transaction commits.
        await scope.store.save(scope.key, scope.state, reason="budget_5_percent", warning=True)
        scope.state["budget_warning_saved"] = True
    elif budget["warning_saved"]:
        scope.state["budget_warning_saved"] = True


def _provider_error_types():
    # An SDK error can only exist after its module was loaded. Do not import an
    # optional SDK (and block the loop loading it) for a custom adapter's error.
    sdk = sys.modules.get("openai")
    if sdk is None:
        return (), ()
    return (sdk.APIConnectionError,), (sdk.APITimeoutError,)


def _provider_facts(error):
    """Select one source, preserving explicit refusals before unwrapping generic errors."""
    from execution_evidence import exception_chain
    connections, timeouts = _provider_error_types()
    candidates = []
    generic_codes = {'model_connection_failed', 'model_timeout', 'model_rate_limited', 'model_provider_error'}
    for source in exception_chain(error, classification=True):
        response = getattr(source, 'response', None)
        status = getattr(source, 'status_code', None)
        if type(status) is not int:
            status = getattr(response, 'status_code', None)
        headers = getattr(source, 'retry_headers', None)
        if headers is None:
            headers = getattr(response, 'headers', {})
        headers = headers or {}
        code = getattr(source, 'public_code', None)
        blocked = (bool(getattr(source, 'model_call_finalization', None))
            or not isinstance(source, Exception) or isinstance(source, BaseExceptionGroup)
            or isinstance(source, (ValueError, TypeError, LookupError, AssertionError))
            or isinstance(source, (PermissionError, FileNotFoundError))
            or (isinstance(source, OSError) and source.errno in {errno.EACCES,errno.EPERM,errno.ENOENT,errno.EINVAL,errno.EIO})
            or (bool(code) and code not in generic_codes)
            or (type(status) is int and 400 <= status < 500 and status not in {408,409,429})
            or str(headers.get('x-should-retry', '')).lower() == 'false')
        facts = {'error':source,'status':status,'headers':headers,'code':code,'blocked':blocked}
        if blocked:
            return facts
        if (type(status) is int or code in generic_codes-{'model_provider_error'}
                or isinstance(source, (OSError, ModelCallTimeout, httpx.TransportError, *connections, *timeouts))):
            candidates.append(facts)
    def specificity(item):
        if item['code'] in generic_codes-{'model_provider_error'}:
            return 3
        if type(item['status']) is int and item['status'] >= 400:
            return 2
        return int(type(item['error']) is not OSError)
    return max(candidates, key=specificity) if candidates else {
        'error':error,'status':None,'headers':{},'code':None,'blocked':False}


def _provider_timeout(error):
    facts = _provider_facts(error)
    if facts['blocked']:
        return False
    error = facts['error']
    _, sdk_timeouts = _provider_error_types()
    return (isinstance(error, (httpx.TimeoutException, *sdk_timeouts))
            or getattr(error, "public_code", None) == "model_timeout")


def _retry_delay(error, attempt: int, maximum: float) -> float | None:
    """None means do not retry; never shorten a valid server-directed wait."""
    facts = _provider_facts(error)
    if facts['blocked']:
        return None
    error, headers, status = facts['error'], facts['headers'], facts['status']
    sdk_connections, _ = _provider_error_types()
    transport_error = isinstance(error, (httpx.NetworkError, httpx.TimeoutException,
                                        httpx.RemoteProtocolError, *sdk_connections)) or getattr(error, "public_code", None) in {
                                            "model_connection_failed", "model_timeout"}
    if not (transport_error or (isinstance(status, int) and (status in {408, 409, 429} or 500 <= status < 600))):
        return None
    delay = None
    for header, divisor in (("retry-after-ms", 1000), ("retry-after", 1)):
        value = headers.get(header)
        if value is None:
            continue
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            if header == "retry-after":
                try:
                    seconds = parsedate_to_datetime(value).timestamp() - time.time()
                except (TypeError, ValueError, OverflowError):
                    continue
            else:
                continue
        seconds /= divisor
        if seconds >= 0:  # NaN/negative values are invalid; positive overflow declines retry.
            delay = seconds
            break
    if delay is not None:
        return delay if math.isfinite(delay) and delay <= maximum else None
    return min(min(2**attempt, 4) * (0.75 + 0.25 * random.random()), maximum)


async def invoke_model(chain, inputs, *, role: str, messages=None, timeout: float | None = None,
                       max_retries_override: int | None = None):
    """None retains run policy; an explicit retry count also bounds unlimited runs.

    Zero delegates failure recovery to the caller. Admission, timeouts, call
    receipts and budget accounting still pass through the same single-call path.
    """
    if max_retries_override is not None and (type(max_retries_override) is not int or max_retries_override < 0):
        raise ValueError("max_retries_override must be a nonnegative integer or None")
    scope = _scope.get()
    retries = max_retries_override if max_retries_override is not None else (
        scope.limits.max_model_retries if scope is not None else 0)
    maximum = (scope.limits.max_model_retry_delay_seconds if scope.limits.enforce_limits else float("inf")) if scope is not None else 60
    unlimited = max_retries_override is None and scope is not None and not scope.limits.enforce_limits
    for attempt in count() if unlimited else range(retries + 1):
        try:
            async with current_model_gate().slot() as queue_seconds:
                return await _invoke_model_once(chain, inputs, role=role, messages=messages, timeout=timeout,
                                                attempt=attempt, queue_seconds=queue_seconds)
        except Exception as error:
            delay = _retry_delay(error, attempt, maximum) if unlimited or attempt < retries else None
            if delay is None:
                if _provider_timeout(error):
                    raise ModelCallTimeout("Provider model-call timeout elapsed") from error
                raise
            # The gate slot and failed-call receipt have been released/committed.
            # Cancellation here neither reserves a call nor starts another request.
            await _retry_sleep(delay)



def input_component_observation(inputs, messages, counter=None):
    """Store hashes and estimated sizes, never a second copy of prompt content.

    Message blocks and packet fields are two overlapping views, not additive costs.
    Provider-reported usage remains the only actual token accounting.
    """
    import hashlib
    from langchain_core.messages import HumanMessage
    def measure(name, value):
        content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        item = {"name": name, "characters": len(content), "utf8_bytes": len(content.encode()),
                "sha256": hashlib.sha256(content.encode()).hexdigest()}
        if counter is None:
            item.update(estimated_tokens=(len(content) + 3) // 4, estimate_method="character_heuristic")
        else:
            try:
                estimate = counter([HumanMessage(content=content)])
                if type(estimate) is not int or estimate < 0:
                    raise ValueError("Invalid component token estimate")
                item.update(estimated_tokens=estimate, estimate_method="role_counter_with_message_overhead")
            except Exception as error:
                item.update(estimated_tokens=None, estimate_method="unavailable", error=type(error).__name__)
        return item
    blocks = [measure(f"message[{i}].{getattr(m, 'type', 'unknown')}", getattr(m, "content", m))
              for i, m in enumerate(messages or ())]
    packet = inputs.get("packet") if isinstance(inputs, dict) else None
    if isinstance(packet, str):
        try:
            packet = json.loads(packet)
        except (ValueError, TypeError):
            packet = None
    fields = [measure("packet." + key, value) for key, value in packet.items()] if isinstance(packet, dict) else []
    # Existing prompt headings expose Main's projection without another input builder.
    import re
    heading = re.compile(r"(?m)^(?:CURRENT TASK STATE AND PLAN|PROVIDED EXECUTION ENVIRONMENT|"
                         r"CURRENT APPROVED LOGICAL RESOURCES[^\n]*|HISTORY SUMMARY[^\n]*|"
                         r"RAG CONTEXT|MEMORY CONTEXT|BACKEND PROCESS STATE):[^\n]*\n")
    sections = []
    for i, message in enumerate(messages or ()):
        content = getattr(message, "content", None)
        if not isinstance(content, str):
            continue
        matches = list(heading.finditer(content))
        for number, match in enumerate(matches):
            end = matches[number + 1].start() if number + 1 < len(matches) else len(content)
            sections.append(measure(f"message[{i}].section." + match.group().strip(), content[match.end():end]))
    return {"version": 1, "actual_tokens": False, "views_overlap": True,
            "coverage": "rendered_messages_and_packet_fields; provider-added schemas excluded",
            "message_blocks": blocks, "packet_fields": fields, "rendered_sections": sections}

async def _invoke_model_once(chain, inputs, *, role: str, messages=None, timeout: float | None = None,
                             attempt=0, queue_seconds=0):
    """Persist usage before callers parse/validate output; failed calls retain a reservation.

    Outside a run scope this preserves the existing adapter's standalone behavior.
    One callback handler per call avoids mixing users and counts provider retries.
    """
    scope = _scope.get()
    if scope is None:
        try:
            return await asyncio.wait_for(chain.ainvoke(inputs), timeout) if timeout else await chain.ainvoke(inputs)
        except TimeoutError as error:
            raise ModelCallTimeout("Model-call timeout elapsed") from error
    limits = scope.limits
    if messages is None:
        if isinstance(inputs, list):
            messages = inputs
        elif isinstance(getattr(chain, "first", None), ChatPromptTemplate):
            value = chain.first.invoke(inputs)
            if callable(getattr(value, "to_messages", None)):
                messages = value.to_messages()
    counter = (scope.role_token_counters or {}).get(role, scope.token_counter)
    if messages is not None and counter is not None:
        input_tokens = counter(messages)
        if type(input_tokens) is not int or input_tokens < 0:
            raise ValueError("Token counter must return a nonnegative integer")
    else:
        size = len(json.dumps([message.model_dump(mode="json") for message in messages], ensure_ascii=False)) if messages is not None else len(json.dumps(inputs, default=str, ensure_ascii=False))
        input_tokens = max(1, size)  # Conservative estimate, explicitly marked unreported until provider usage.
    if messages is not None:
        # Import locally to avoid output -> budget -> output cycles.
        from output import check_message_budget

        check_message_budget(messages, max_chars=limits.max_input_chars, max_tokens=limits.max_input_tokens,
                             token_counter=counter)
    role_config = (scope.model_snapshot or {}).get("roles", {}).get(role, {})
    output_limit = role_config.get("max_output_tokens", limits.reserve_output_tokens)
    # An uncapped role still gets a provisional reservation and real usage receipt.
    # The reservation estimate must not become a generation parameter.
    output_reserved = output_limit if output_limit is not None else limits.reserve_output_tokens
    reserved = input_tokens + output_reserved
    await refresh_budget(scope, forecast_tokens=reserved)
    metadata = {"node": scope.state.get("last_node", ""), "step_id": scope.state.get("step_id"),
                "config": scope.model_snapshot or {}, "input_estimate": input_tokens,
                "output_reserved": output_reserved, "output_limit": output_limit,
                "input_estimated": counter is None}
    metadata["input_components"] = input_component_observation(inputs, messages, counter)
    metadata["retry_attempt"] = attempt
    metadata["operation_namespace"] = scope.operation_namespace
    metadata["queue_seconds"] = queue_seconds
    if role == "main" and scope.state.get("context_diagnostics"):
        metadata["context_components"] = scope.state["context_diagnostics"]
    call_id = await scope.store.reserve_call(scope.key, role, reserved, limits, metadata)
    handler = UsageMetadataCallbackHandler()
    started = time.monotonic()
    response, status = None, "error"
    primary = None
    try:
        response = await asyncio.wait_for(
            chain.ainvoke(inputs, config={"callbacks": [handler]}), (timeout or limits.model_timeout_seconds) if limits.enforce_limits else None
        )
        status = "returned"
        return response
    except asyncio.CancelledError as error:
        primary = error
        status = "cancelled"
        raise
    except TimeoutError as error:
        status = "timeout"
        primary = ModelCallTimeout("Model-call timeout elapsed")
        raise primary from error
    except Exception as error:
        primary = error
        if _provider_timeout(error):
            status = "timeout"
        raise
    except BaseException as error:
        primary = error
        raise
    finally:
        from execution_evidence import record_cleanup_failure
        usage = {}
        for item in handler.usage_metadata.values():
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                if type(item.get(key)) is int:
                    usage[key] = usage.get(key, 0) + item[key]
        usage = usage or counts(response)
        # Shield a short database receipt write, even if the client disconnected.
        completion = {'status': status, 'usage': usage, 'seconds': time.monotonic() - started}
        finish = asyncio.create_task(scope.store.finish_call(call_id, **completion))
        interrupted = None
        while not finish.done():
            try:
                await asyncio.shield(finish)
            except asyncio.CancelledError as error:
                interrupted = error
            except Exception:
                break
        primary = interrupted or primary
        try:
            finish.result()
        except Exception as error:
            # A committed transaction can report an IO/session-cleanup failure.
            # Verify the SAME call; do not reserve or request another model call.
            confirmed = False
            try:
                calls = await scope.store.operation_calls(scope.key, scope.operation_namespace)
                confirmed = any(item['id'] == call_id and item['status'] == status
                    and item['record'].get('usage') == usage for item in calls)
                if not confirmed and any(item['id'] == call_id and item['status'] == 'pending' for item in calls):
                    # One reconciliation of an observed pending receipt, using the
                    # existing idempotent writer. This never retries the provider.
                    await scope.store.finish_call(call_id, **completion)
                    # A concurrent finisher may have made the writer a no-op.
                    calls = await scope.store.operation_calls(scope.key, scope.operation_namespace)
                    confirmed = any(item['id'] == call_id and item['status'] == status
                        and item['record'].get('usage') == usage for item in calls)
            except Exception as inspection_error:
                record_cleanup_failure(primary, inspection_error, source='model call receipt inspection')
            if not confirmed:
                if primary is None:
                    from agent_types import AgentError
                    primary = AgentError('Model response received; original call receipt requires reconciliation')
                    primary.public_code = 'model_call_finalization_pending'
                primary.model_call_finalization = {'call_id': call_id, 'status': status,
                    'usage': usage, 'response': response}
                record_cleanup_failure(primary, error, source='model call receipt '+call_id)
                if status == 'returned' and interrupted is None:
                    raise primary from error
            else:
                record_cleanup_failure(primary, error, source='model call receipt committed '+call_id)
        except asyncio.CancelledError as error:
            if primary is None:
                primary = error
            primary.model_call_finalization = {'call_id': call_id, 'status': status,
                'usage': usage, 'response': response}
            interrupted = primary if isinstance(primary, asyncio.CancelledError) else error
        if interrupted is not None:
            raise interrupted
        try:
            await refresh_budget(scope)
        except Exception as error:
            record_cleanup_failure(primary, error, source='model call budget refresh '+call_id)
            scope.state['warnings'] = list(dict.fromkeys([*scope.state.get('warnings', []),
                'model_budget_refresh_failed:'+type(error).__name__]))
