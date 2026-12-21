"""LangChain tool metadata and reloadable Python bindings for execution workers.

Registration never executes uploaded source. PythonToolRuntime is for the future
code execution process, not a FastAPI event-loop thread or a security sandbox.
"""

from __future__ import annotations

import ast
import asyncio
import importlib
import inspect
from collections import OrderedDict
from collections.abc import Callable
from copy import deepcopy
from functools import wraps
from pathlib import Path
from typing import Any
from uuid import uuid4

from jsonschema import ValidationError
from jsonschema.validators import validator_for
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field, model_validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012, specification_with

from parameter_contracts import (
    CALL_JOURNAL,
    ContractIssue,
    ContractViolation,
    argument_identity,
    digest,
    validate_output,
)
from resources import (
    InvalidResource,
    PythonBinding,
    ResourceDefinition,
    ResourceNotFound,
    ResourceRecord,
    ToolDefinition,
    UserContext,
)
from storage import LocalStorage


def _output_guard(tool, record):
    schema = record.definition.output_schema
    if schema is None:
        return tool
    validator = schema_validator(schema, require_object=False)

    def enter(arguments):
        journal = CALL_JOURNAL.get()
        arguments = {key: value for key, value in arguments.items() if key in record.definition.input_schema.get("properties", {})}
        if tool.response_format != "content":
            issue = ContractIssue(error_code="unsupported_output_contract",
                expected={"representation": "explicit output projection"}, actual_type=tool.response_format,
                operation_state="not_started", side_effects_possible=True)
            identity = uuid4().hex
            if journal is not None:
                call_id = journal.start(record, arguments, state="not_started")
                journal.finish(call_id, "not_started", issues=(issue,))
                identity = call_id
            error = ContractViolation((issue,))
            error.call_context = {"call_id": identity, "tool_id": record.id, "tool_revision": record.revision,
                "tool_version": record.definition.version, "schema_hash": digest(schema), **argument_identity(arguments, identity)}
            raise error
        return journal, journal.start(record, arguments) if journal is not None else None

    def finish(value, journal, call_id, arguments):
        try:
            result, issues = validate_output(value, schema, validator)
        except ContractViolation as error:
            identity = call_id or uuid4().hex
            error.call_context = {"call_id": identity, "tool_id": record.id, "tool_revision": record.revision,
                "tool_version": record.definition.version, "schema_hash": digest(schema),
                **argument_identity(arguments, identity)}
            if journal is not None:
                try:
                    journal.finish(call_id, "returned_invalid", value=value, issues=error.issues)
                except (OSError, ValueError) as persistence_error:
                    # Keep the primary failure; persistence uncertainty is additional evidence.
                    error.add_note("Contract evidence persistence failed: " + type(persistence_error).__name__)
            raise
        if journal is not None:
            journal.finish(call_id, "repaired" if issues else "returned_valid", value=value, issues=issues)
        return result

    updates = {}
    def bound_arguments(function, args, kwargs):
        signature = inspect.signature(function)
        values = signature.bind(*args, **kwargs).arguments
        result = {}
        for key, value in values.items():
            if signature.parameters[key].kind == inspect.Parameter.VAR_KEYWORD:
                result.update(value)
            else:
                result[key] = value
        return result
    function = getattr(tool, "func", None)
    coroutine = getattr(tool, "coroutine", None)
    if function is not None:
        @wraps(function)
        def guarded(*args, **kwargs):
            arguments = bound_arguments(function, args, kwargs)
            journal, call_id = enter(arguments)
            return finish(function(*args, **kwargs), journal, call_id, arguments)
        updates["func"] = guarded
    if coroutine is not None:
        @wraps(coroutine)
        async def async_guarded(*args, **kwargs):
            arguments = bound_arguments(coroutine, args, kwargs)
            journal, call_id = enter(arguments)
            return finish(await coroutine(*args, **kwargs), journal, call_id, arguments)
        updates["coroutine"] = async_guarded
    if not updates:
        raise InvalidResource("Declared Python output contract requires an inspectable callable")
    return tool.model_copy(update=updates)


def check_schema(schema: dict[str, Any], *, require_object: bool = True):
    """Validate a self-contained schema without fetching external reference targets.

    Walk only schema keywords: default/enum/examples may contain ordinary data
    called '$ref'. Local references into such data are inspected only when they
    actually become referenced schemas.
    """
    if not isinstance(schema, dict):
        raise InvalidResource("Tool Schema must be a JSON Schema dictionary")
    try:
        validator_for(schema).check_schema(schema)
        specification = specification_with(schema.get("$schema", ""), default=DRAFT202012)
        resource = Resource.from_contents(schema, default_specification=specification)
        resolver = Registry().resolver_with_root(resource)
        visited: set[int] = set()
        maps = {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas", "dependencies"}
        children = {
            "additionalProperties",
            "unevaluatedProperties",
            "propertyNames",
            "not",
            "if",
            "then",
            "else",
            "contains",
            "additionalItems",
            "unevaluatedItems",
            "contentSchema",
            "items",
            "extends",
        }
        sequences = {"allOf", "anyOf", "oneOf", "prefixItems"}

        def inspect_schema(node, current_resolver, *, root=False):
            if isinstance(node, bool):
                return
            if not isinstance(node, dict):
                raise InvalidResource("Local Schema references must resolve to a schema")
            if id(node) in visited:
                return
            visited.add(id(node))
            if not root:
                current_resolver = current_resolver.in_subresource(
                    Resource.from_contents(node, default_specification=specification)
                )
            for key in ("$ref", "$dynamicRef", "$recursiveRef"):
                if key not in node:
                    continue
                reference = node[key]
                if not isinstance(reference, str) or (reference and not reference.startswith("#")):
                    raise InvalidResource(
                        "External Schema references are not supported; use local definitions"
                    )
                resolved = current_resolver.lookup(reference)
                inspect_schema(resolved.contents, resolved.resolver, root=True)
            for key, value in node.items():
                if key in maps and isinstance(value, dict):
                    for child in value.values():
                        if isinstance(child, (dict, bool)):
                            inspect_schema(child, current_resolver)
                elif key in children and isinstance(value, (dict, bool)):
                    inspect_schema(value, current_resolver)
                elif key in sequences or key in {"items", "extends"}:
                    if isinstance(value, list):
                        for child in value:
                            inspect_schema(child, current_resolver)

        inspect_schema(schema, resolver, root=True)
    except InvalidResource:
        raise
    except Exception as error:
        raise InvalidResource("Schema is invalid or a local Schema reference cannot be resolved") from error
    if require_object and schema.get("type") != "object":
        raise InvalidResource("Tool arguments must be represented by an object JSON Schema")


def schema_validator(schema: dict[str, Any], *, require_object: bool = True):
    """Build a validated JSON Schema validator with implicit network retrieval disabled."""
    check_schema(schema, require_object=require_object)
    return validator_for(schema)(schema, registry=Registry())


def canonical_schema(schema: Any):
    """Ignore documentation fields while preserving parameter names and literal defaults."""
    if not isinstance(schema, dict):
        return schema
    result = {}
    for key, value in schema.items():
        if key in {"title", "description", "$schema", "$id"}:
            continue
        if key in {"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"}:
            result[key] = {name: canonical_schema(item) for name, item in value.items()}
        elif key in {"items", "additionalProperties", "not", "if", "then", "else", "contains"}:
            result[key] = canonical_schema(value)
        elif key in {"anyOf", "allOf", "oneOf", "prefixItems"}:
            result[key] = [canonical_schema(item) for item in value]
        elif key == "required":
            result[key] = sorted(value)
        else:
            result[key] = value
    if result.get("type") == "object":
        result.setdefault("properties", {})
        result.setdefault("required", [])
    return result


def tool_input_schema(tool: BaseTool) -> dict[str, Any]:
    """A JSON args_schema is already the schema, not Runnable's generic input model."""
    if isinstance(tool.args_schema, dict):
        return deepcopy(tool.args_schema)
    return tool.get_input_schema().model_json_schema()


def _source_wraps_tool(function: Callable, tool: BaseTool) -> bool:
    """Inspect an already-loaded module; never import or execute registration source."""
    module = inspect.getmodule(function)
    candidate = vars(module).get(function.__name__) if module is not None else None
    return (
        isinstance(candidate, BaseTool)
        and (getattr(candidate, "func", None) or getattr(candidate, "coroutine", None)) is function
        and (
            candidate.args_schema is tool.args_schema
            or isinstance(candidate.args_schema, dict)
            and candidate.args_schema == tool.args_schema
        )
        and candidate.response_format == tool.response_format
        and canonical_schema(tool_input_schema(candidate)) == canonical_schema(tool_input_schema(tool))
    )


def _check_external_model(model: type[BaseModel]):
    """Only JSON-native external models are recoverable without a Python class reference.

    Source-defined @tool models retain their Python validators on reload. External
    wrappers support standard JSON constraints/defaults, but not Python validators,
    aliases, factories, nested model instances or behavioral model configuration.
    Inputs follow the existing strict JSON Schema contract rather than coercing
    strings into numbers before checking the registered constraints.
    """
    if not issubclass(model, BaseModel):
        raise InvalidResource("External args_schema must use Pydantic v2 or a JSON Schema dictionary")
    allowed_config = {"title", "extra", "strict", "arbitrary_types_allowed"}
    if (
        set(model.model_config) - allowed_config
        or model.model_config.get("extra") == "allow"
        or model.model_config.get("strict") is True
    ):
        raise InvalidResource("External Pydantic behavioral configuration must be preserved in source @tool")
    allowed_nodes = {
        "model",
        "model-fields",
        "model-field",
        "default",
        "nullable",
        "union",
        "list",
        "dict",
        "tuple",
        "literal",
        "any",
        "none",
        "int",
        "float",
        "str",
        "bool",
    }

    def check(value, *, root=False):
        if isinstance(value, dict):
            node_type = value.get("type")
            if isinstance(node_type, str) and (
                node_type not in allowed_nodes or (node_type == "model" and not root)
            ):
                raise InvalidResource("External Pydantic Python behavior must be preserved in source @tool")
            if any(key in value for key in ("default_factory", "validation_alias", "serialization_alias")):
                raise InvalidResource("External Pydantic aliases/default factories require source @tool")
            if any(
                value.get(key) is True
                for key in (
                    "strict",
                    "strip_whitespace",
                    "to_lower",
                    "to_upper",
                    "coerce_numbers_to_str",
                )
            ):
                raise InvalidResource("External Pydantic coercion/transform settings require source @tool")
            if node_type == "union" and value.get("mode") == "left_to_right":
                raise InvalidResource("External Pydantic union conversion order requires source @tool")
            for key, child in value.items():
                if key not in {"metadata", "config", "cls", "ref", "default", "expected"}:
                    check(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                check(child)

    check(model.__pydantic_core_schema__, root=True)
    schema = model.model_json_schema()
    defaults = {}
    for name, field in model.model_fields.items():
        if field.is_required():
            continue
        property_schema = schema.get("properties", {}).get(name, {})
        if "default" not in property_schema:
            raise InvalidResource(
                "External Pydantic defaults must be representable as JSON; use source @tool"
            )
        defaults[name] = property_schema["default"]
    try:
        schema_validator({**schema, "required": []}).validate(defaults)
    except ValidationError as error:
        raise InvalidResource(
            "External Pydantic defaults must satisfy their registered JSON constraints"
        ) from error


def _schema_shape(schema: Any):
    """Retain argument types while allowing separately enforced JSON constraints."""
    if not isinstance(schema, dict):
        return schema
    keys = {
        "type",
        "properties",
        "items",
        "prefixItems",
        "additionalItems",
        "anyOf",
        "allOf",
        "oneOf",
        "$ref",
        "$defs",
        "definitions",
        "additionalProperties",
        "patternProperties",
        "propertyNames",
    }
    shape = {}
    for key, value in schema.items():
        if key not in keys:
            continue
        if key in {"properties", "$defs", "definitions", "patternProperties"}:
            shape[key] = {name: _schema_shape(item) for name, item in value.items()}
        elif isinstance(value, list):
            shape[key] = [_schema_shape(item) for item in value]
        else:
            shape[key] = _schema_shape(value)
    return shape


def _compatible_argument_types(actual: dict[str, Any], registered: dict[str, Any]):
    """Unannotated arguments are open; explicit Python argument types must agree."""
    actual_properties, registered_properties = actual.get("properties", {}), registered.get("properties", {})
    if actual_properties.keys() != registered_properties.keys():
        return False
    return all(
        not _schema_shape(value) or _schema_shape(value) == _schema_shape(registered_properties[name])
        for name, value in actual_properties.items()
    )


def _restore_schema(tool: BaseTool, schema: dict[str, Any], *, mode: str) -> BaseTool:
    """Enforce saved JSON constraints without discarding inferred Python argument types."""
    actual = tool_input_schema(tool)
    if not _compatible_argument_types(actual, schema):
        raise InvalidResource("Runtime function argument types differ from the registered Schema")
    validator = schema_validator(schema)

    def arguments(values):
        validator.validate(values)
        result = dict(values)
        if mode == "pydantic":
            for name, definition in schema.get("properties", {}).items():
                if name not in result and "default" in definition:
                    result[name] = deepcopy(definition["default"])
            validator.validate(result)
        return result

    implementation = getattr(tool, "func", None) or getattr(tool, "coroutine", None)
    if implementation is None:
        raise InvalidResource("Only plain reloadable functions are supported in this phase")
    if mode == "json":
        # Dictionary args_schema has no Pydantic default insertion or coercion.
        if inspect.iscoroutinefunction(implementation):

            async def call(**values):
                prepared = await asyncio.to_thread(arguments, values)
                return await implementation(**prepared)

            options = {"coroutine": call}
        else:

            def call(**values):
                return implementation(**arguments(values))

            options = {"func": call}
    elif getattr(tool, "coroutine", None):

        async def call(**values):
            prepared = await asyncio.to_thread(arguments, values)
            return await tool.ainvoke(prepared)

        options = {"coroutine": call}
    else:

        def call(**values):
            return tool.invoke(arguments(values))

        options = {"func": call}
    return StructuredTool.from_function(
        **options,
        name=tool.name,
        description=tool.description,
        args_schema=deepcopy(schema),
    )


class PythonToolRegistration(ResourceDefinition):
    entrypoint: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    input_schema: dict[str, Any]
    output_schema: dict[str, Any] | None = None
    source_path: Path | None = None
    source_code: str | None = None
    module: str | None = None

    @model_validator(mode="after")
    def one_source(self):
        if sum(value is not None for value in (self.source_path, self.source_code, self.module)) != 1:
            raise ValueError("Supply exactly one of source_path, source_code and module")
        return self


def validate_source(source: str, entrypoint: str, schema: dict[str, Any]):
    """Check source syntax and parameter names without importing/executing user code."""
    check_schema(schema)
    tree = ast.parse(source)
    function = next(
        (
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entrypoint
        ),
        None,
    )
    if function is None:
        raise InvalidResource("The source must define the requested top-level function")
    arguments = function.args
    if arguments.posonlyargs or arguments.vararg or arguments.kwarg:
        raise InvalidResource("Tool functions must use explicit named parameters")
    positional = [item.arg for item in arguments.args]
    keyword = [item.arg for item in arguments.kwonlyargs]
    names = set(positional + keyword)
    required = set(positional[: len(positional) - len(arguments.defaults)])
    required.update(
        item.arg
        for item, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)
        if default is None
    )
    if set(schema.get("properties", {})) != names or set(schema.get("required", [])) != required:
        raise InvalidResource("Tool Schema parameters do not match the source signature")


def as_langchain_tool(
    function: Callable | BaseTool, *, name: str | None = None, description: str | None = None
):
    if isinstance(function, BaseTool):
        return function.model_copy(
            update={
                "name": name or function.name,
                "description": description or function.description,
            }
        )
    # Extension modules commonly expose positional-only functions. The public
    # Tool protocol remains JSON keywords; adapt by the real inspected signature.
    signature = inspect.signature(function)
    positional = [parameter for parameter in signature.parameters.values()
        if parameter.kind == inspect.Parameter.POSITIONAL_ONLY]
    if positional:
        original = function
        @wraps(original)
        def function(**arguments):
            values = dict(arguments)
            args = [values.pop(parameter.name, parameter.default) for parameter in positional]
            return original(*args, **values)
        function.__signature__ = signature.replace(parameters=[parameter.replace(kind=inspect.Parameter.POSITIONAL_OR_KEYWORD)
            if parameter.kind == inspect.Parameter.POSITIONAL_ONLY else parameter for parameter in signature.parameters.values()])
        function.__bioagent_original__ = original
    options = {"name": name or function.__name__, "description": description or inspect.getdoc(function)}
    if not options["description"]:
        raise InvalidResource("Provide a description or a function docstring")
    if inspect.iscoroutinefunction(function):
        return StructuredTool.from_function(coroutine=function, **options)
    return StructuredTool.from_function(func=function, **options)


class PythonToolAdapter:
    def __init__(self, storage: LocalStorage):
        self.storage = storage

    async def prepare(
        self,
        function: Callable | BaseTool | PythonToolRegistration,
        *,
        owner_id: str,
        name: str | None = None,
        description: str | None = None,
        version: str | None = None,
        source: str | None = None,
        conflict_key: str | None = None,
    ):
        if isinstance(function, PythonToolRegistration):
            specification = function
            if specification.module is not None:
                raise InvalidResource(
                    "Importable module bindings are generated only from inspected local callables"
                )
            code = specification.source_code
            if code is None:
                code = await asyncio.to_thread(specification.source_path.read_text, encoding="utf-8")
            validate_source(code, specification.entrypoint, specification.input_schema)
            if specification.output_schema is not None:
                check_schema(specification.output_schema, require_object=False)
            artifact = await self.storage.save_bytes(owner_id, "tool.py", code.encode("utf-8"))
            try:
                metadata = specification.model_dump(
                    exclude={
                        "entrypoint",
                        "input_schema",
                        "output_schema",
                        "source_path",
                        "source_code",
                        "module",
                    }
                )
                metadata.update(
                    {
                        key: value
                        for key, value in {
                            "name": name,
                            "description": description,
                            "version": version,
                            "conflict_key": conflict_key,
                        }.items()
                        if value is not None
                    }
                )
                metadata["source"] = source if source is not None else "user"
                definition = ToolDefinition(
                    **metadata,
                    binding=PythonBinding(
                        entrypoint=specification.entrypoint,
                        artifact=artifact,
                        args_schema=specification.input_schema,
                        args_schema_mode="pydantic",
                    ),
                    input_schema=specification.input_schema,
                    output_schema=specification.output_schema,
                )
            except BaseException as primary:
                try:
                    await self.storage.discard_unregistered(artifact, owner_id=owner_id)
                except Exception as error:
                    from execution_evidence import record_cleanup_failure
                    record_cleanup_failure(primary, error, source='Tool source artifact cleanup')
                raise
            return definition
        tool = as_langchain_tool(function, name=name, description=description)
        implementation = getattr(tool, "func", None) or getattr(tool, "coroutine", None)
        implementation = getattr(implementation, '__bioagent_original__', implementation)
        if implementation is None or inspect.ismethod(implementation):
            raise InvalidResource("Only plain reloadable functions are supported in this phase")
        if "<locals>" in implementation.__qualname__ or getattr(implementation, '__closure__', None):
            raise InvalidResource(
                "Closures and process-local function state cannot be restored by another Worker"
            )
        schema = tool_input_schema(tool)
        check_schema(schema)
        schema_mode = None
        if isinstance(function, BaseTool) and not _source_wraps_tool(implementation, tool):
            if tool.response_format != "content" or tool.handle_tool_error or tool.handle_validation_error:
                raise InvalidResource(
                    "External Tool response/error behavior must be preserved in source @tool"
                )
            if isinstance(tool.args_schema, dict):
                inferred = as_langchain_tool(implementation, name=tool.name, description=tool.description)
                if not _compatible_argument_types(tool_input_schema(inferred), schema):
                    raise InvalidResource("External JSON Schema argument types must match the function")
                schema_mode = "json"
            elif isinstance(tool.args_schema, type):
                _check_external_model(tool.args_schema)
                inferred = as_langchain_tool(implementation, name=tool.name, description=tool.description)
                _check_external_model(inferred.get_input_schema())
                if not _compatible_argument_types(tool_input_schema(inferred), schema):
                    raise InvalidResource("External args_schema argument types must match the function")
                schema_mode = "pydantic"
        try:
            path = inspect.getsourcefile(implementation)
        except TypeError:
            path = None  # Native image module; no source file exists to persist.
        if path is not None and Path(path).is_file():
            code = await asyncio.to_thread(Path(path).read_text, encoding="utf-8")
            validate_source(code, implementation.__name__, schema)
            artifact = await self.storage.save_bytes(owner_id, Path(path).name, code.encode("utf-8"))
            binding = PythonBinding(
                entrypoint=implementation.__name__,
                artifact=artifact,
                args_schema=schema if schema_mode is not None else None,
                args_schema_mode=schema_mode,
            )
        else:
            module = implementation.__module__
            if module == "__main__":
                raise InvalidResource("An interactive function needs a persisted source file")
            binding = PythonBinding(
                entrypoint=implementation.__name__,
                module=module,
                args_schema=schema if schema_mode is not None else None,
                args_schema_mode=schema_mode,
            )
        try:
            return ToolDefinition(
                name=tool.name,
                description=tool.description,
                version=version if version is not None else "1",
                source=source if source is not None else "user",
                conflict_key=conflict_key,
                binding=binding,
                input_schema=schema,
            )
        except BaseException as primary:
            if binding.artifact:
                try:
                    await self.storage.discard_unregistered(binding.artifact, owner_id=owner_id)
                except Exception as error:
                    from execution_evidence import record_cleanup_failure
                    record_cleanup_failure(primary, error, source='Tool binding artifact cleanup')
            raise


class PythonToolRuntime:
    """Instantiate in an execution worker. Uses the DB for availability and ownership on every load."""

    def __init__(
        self, repository, storage: LocalStorage, context: UserContext, *, max_cached_tools: int = 128
    ):
        if max_cached_tools < 1:
            raise ValueError("max_cached_tools must be positive")
        self.repository, self.storage, self.context = repository, storage, context
        self.max_cached_tools = max_cached_tools
        self._cache: OrderedDict[tuple[str, int], BaseTool] = OrderedDict()
        self._loading: dict[tuple[str, int], asyncio.Task[BaseTool]] = {}

    async def load(self, resource_id: str, *, revision: int | None = None) -> BaseTool:
        current = await self.repository.get(self.context, resource_id)
        if not current.enabled:
            raise ResourceNotFound("Tool has been disabled")
        record: ResourceRecord = (
            current
            if revision is None
            else await self.repository.get(
                self.context,
                resource_id,
                revision=revision,
            )
        )
        if not record.enabled:
            raise ResourceNotFound("This tool revision was disabled")
        definition = record.definition
        if not isinstance(definition, ToolDefinition) or definition.binding.backend != "python":
            raise InvalidResource("This resource is not a Python tool")
        key = (record.id, record.revision)
        binding = definition.binding
        path = (
            await self.storage.verify(binding.artifact, owner_id=record.owner_id)
            if binding.artifact
            else None
        )
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        def load():
            if path:
                namespace = {
                    "__name__": f"bioagent_tool_{record.id.replace('-', '_')}",
                    "__file__": str(path),
                }
                exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
                function = namespace.get(binding.entrypoint)
            else:
                function = getattr(importlib.import_module(binding.module), binding.entrypoint, None)
            if function is None:
                raise InvalidResource("Tool entrypoint is missing")
            tool = as_langchain_tool(function, name=definition.name, description=definition.description)
            actual = tool_input_schema(tool)
            if binding.args_schema is not None:
                check_schema(binding.args_schema)
                if canonical_schema(binding.args_schema) != canonical_schema(definition.input_schema):
                    raise InvalidResource("Saved argument Schema differs from the registered Schema")
                if canonical_schema(actual) != canonical_schema(binding.args_schema):
                    return _restore_schema(tool, binding.args_schema, mode=binding.args_schema_mode or "json")
                if binding.args_schema_mode == "json":
                    return _restore_schema(tool, binding.args_schema, mode="json")
            # Titles/descriptions may be set by a source decorator; argument definitions must agree.
            if canonical_schema(actual) != canonical_schema(definition.input_schema):
                raise InvalidResource("Runtime function Schema differs from the registered Schema")
            return tool

        async def load_once():
            tool = await asyncio.to_thread(load)
            tool = _output_guard(tool, record)
            self._cache[key] = tool
            while len(self._cache) > self.max_cached_tools:
                self._cache.popitem(last=False)
            return tool

        if key not in self._loading:
            task = asyncio.create_task(load_once())
            self._loading[key] = task

            def finished(done):
                self._loading.pop(key, None)
                if not done.cancelled():
                    done.exception()  # Retrieve errors even when every waiting caller was cancelled.

            task.add_done_callback(finished)
        # Cancelling one caller must not cancel initialization shared with another caller.
        return await asyncio.shield(self._loading[key])

    async def ainvoke(self, resource_id: str, arguments: dict[str, Any], *, revision: int | None = None):
        """Use this entry for every execution so a cached callable cannot bypass a later revocation."""
        record = await self.repository.get(self.context, resource_id, revision=revision)
        tool = await self.load(resource_id, revision=record.revision)
        await asyncio.to_thread(lambda: schema_validator(record.definition.input_schema).validate(arguments))
        return await tool.ainvoke(arguments)


def validate_argument_schema(arguments, schema, *, field_path=(), stage='tool.arguments'):
    """Use the existing validator and InvalidResource diagnostics at the input boundary."""
    errors = list(schema_validator(schema).iter_errors(arguments))
    if not errors:
        return
    issues = [dict(code='parameter_schema_validation', stage=stage,
        field_path=[*field_path,*item.absolute_path], actual=item.instance,
        allowed=list(item.validator_value) if item.validator in {'enum','required'} else [],
        reason=item.message, validator=item.validator, schema_path=list(item.absolute_schema_path),
        schema=schema) for item in errors]
    error = InvalidResource('Tool arguments violate input Schema: ' + str(issues))
    error.issues = issues
    raise error from errors[0]
