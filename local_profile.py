"""On-demand local integration profile. No weights, downloads or paid model calls.

SQLite and embedded Qdrant are real persistent stores. The default model is an
explicit offline test double; its responses cannot validate scientific reasoning.
Only the operator-authored script below may execute on the desktop.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import warnings
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from agent_types import (
    ApprovalPolicy,
    PlanDraft,
    PlanStep,
    ReviewSelection,
    RunLimits,
    RunRequest,
    UserDecision,
)
from bioagent1 import BioAgent1, BioAgentConfig
from local_execution import LocalProcessExecutor
from local_mcp import start_local_mcp
from local_memory import DevelopmentHashEmbedding, DevelopmentLexicalReranker
from mcp_adapter import MCPManager
from memory import MemorySystem
from memory_providers import LocalQdrantClient, QdrantEpisodeIndex
from memory_repository import MemoryRepository
from memory_types import FactCandidate, MemoryExtraction, MemoryScope, TraceMessage
from model_defaults import AsyncEmbeddingAdapter, DefaultRetrievalModels
from rag import RAGWorkflow
from rag_factory import assemble_rag
from rag_types import RAGConfig
from repository import ResourceRepository
from resources import (
    DataRegistration,
    HTTPConnection,
    InvalidResource,
    MCPServiceDefinition,
    SoftwareDefinition,
    ToolDefinition,
    UserContext,
)
from runtime_store import RuntimeStore
from storage import LocalStorage
from tool_adapter import PythonToolRegistration, PythonToolRuntime

LOCAL_CHECK_CODE = (
    "import json\n"
    "metrics = local_sequence_stats(sequence=_bioagent_parameters['sequence'])\n"
    "print(json.dumps(metrics, ensure_ascii=False, sort_keys=True))"
)
LOCAL_SEQUENCE = "ACGTACGT"


def offline_check_model():
    """A deterministic protocol fixture, deliberately without real model providers."""
    async def respond(prompt):
        messages = prompt.to_messages()
        text = "\n".join(str(message.content) for message in messages)
        if "BACKEND PROCESS STATE:" not in text:
            return AIMessage(content="离线演示回答：已读取当前问题与相关记忆。此响应仅检查接口。")
        if '"active_step": null' in text:
            return AIMessage(content="<solution>本地链路检查完成；实际字母统计见执行回执。本结果不构成生信分析。</solution>")
        if any(isinstance(message, HumanMessage) and isinstance(message.content, str)
               and message.content.startswith("<observation>\n") for message in messages):
            return AIMessage(content="<solution>固定示例步骤已收到实际执行结果，提交过程检查。</solution>")
        return AIMessage(content=f"<execute>{LOCAL_CHECK_CODE}</execute>")

    return RunnableLambda(respond)


@dataclass
class LocalProfile:
    root: Path
    agent: BioAgent1
    rag: RAGWorkflow
    store: RuntimeStore
    executor: LocalProcessExecutor
    mcp_endpoint: str

    def runtime(self):
        # New instances share SQL checkpoints/leases rather than process-local memory.
        return self.agent.create_runtime(store=self.store, executor=self.executor, rag_workflow=self.rag)


@asynccontextmanager
async def open_local_profile(root: str | Path | None = None):
    """Single local session, persistent files; all connections/children close on exit.

    Embedded Qdrant holds a directory lock. Open this directory from one process
    at a time; this profile is for local checks, not a multi-worker deployment.
    Importing this module starts nothing. User-controlled remote services should
    use the normal MCP registration path, not this fixture server.
    """
    directory = Path(root or Path(__file__).parent / "runtime" / "local-lite").resolve()
    await asyncio.to_thread(directory.mkdir, parents=True, exist_ok=True)
    async with AsyncExitStack() as cleanup:
        repository = ResourceRepository(f"sqlite+aiosqlite:///{(directory / 'local.db').as_posix()}", pool_size=1)
        cleanup.push_async_callback(repository.close)
        await repository.initialize(create_tables=True)
        storage = LocalStorage(directory / "files", max_file_bytes=2 * 1024 * 1024)
        cleanup.push_async_callback(storage.wait_for_pending_writes)
        client = await LocalQdrantClient.open(path=str(directory / "qdrant"))
        cleanup.push_async_callback(client.close)
        embeddings = DevelopmentHashEmbedding()
        reranker = DevelopmentLexicalReranker()
        memory = MemorySystem(MemoryRepository(repository.engine), embeddings=embeddings,
            index=QdrantEpisodeIndex(client, embedding_model_id=embeddings.model_id, dimension=embeddings.dimension),
            reranker=reranker)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Payload indexes have no effect.*")
            await memory.initialize(create_tables=True, create_collection=True)
        endpoint = await cleanup.enter_async_context(start_local_mcp())
        manager = MCPManager(storage, max_sessions=2, idle_seconds=10)
        cleanup.push_async_callback(manager.close)
        config = BioAgentConfig(database_url=str(repository.engine.url), storage_root=storage.root,
            environment_ids={"local-python"}, max_file_bytes=storage.max_file_bytes)
        agent = BioAgent1(config, UserContext(user_id="local-dev"), repository=repository,
            storage=storage, mcp_manager=manager, memory_system=memory, llm=offline_check_model())
        rag = assemble_rag(agent, retrieval=DefaultRetrievalModels(embeddings, reranker, AsyncEmbeddingAdapter(embeddings)),
            config=RAGConfig(parent_chars=600, child_chars=160, child_overlap=20,
                max_parents=3, max_source_chars=10000),
            use_dense=False, include_know_how=False)
        await rag.index.initialize(create_tables=True)
        store = RuntimeStore(repository.engine)

        async def call_tool(name, arguments, execution):
            if execution.owner_id != agent.context.user_id:
                raise InvalidResource("Execution owner does not match this local profile")
            if await agent.task_binding_revision(execution.task_id) != execution.binding_revision:
                raise InvalidResource("Execution resource binding changed")
            records = await agent.task_resources(execution.task_id)
            tool = next((record for record in records if isinstance(record.definition, ToolDefinition)
                and record.definition.name == name and record.id in execution.allowed_resource_ids), None)
            if tool is None or tool.definition.binding.backend != "mcp":
                raise InvalidResource("Local execution callbacks only dispatch task-authorized MCP tools")
            result = await manager.call(repository, agent.context, tool.id, arguments, revision=tool.revision)
            if result.is_error:
                raise InvalidResource(result.preview or "MCP tool returned an error")
            return result.structured_content if result.structured_content is not None else result.model_dump(mode="json")

        executor = LocalProcessExecutor(store=store, root=directory / "execution",
            allowed_code=(LOCAL_CHECK_CODE,), tool_callback=call_tool, max_sessions=1)
        cleanup.push_async_callback(executor.close)
        profile = LocalProfile(directory, agent, rag, store, executor, endpoint)
        await profile.runtime().initialize(create_tables=True)
        yield profile


def _require(condition, message):
    if not condition:
        raise RuntimeError(f"Local check failed: {message}")


async def run_local_check(root: str | Path | None = None) -> dict:
    """Run tiny, real adapters with known demo inputs and simulated review replies.

    Review replies below belong only to this hardcoded fixture, not a production
    approval policy. No arbitrary model-generated/user-uploaded code runs here.
    """
    async with open_local_profile(root) as profile:
        agent = profile.agent
        identifier = "local-check-" + uuid4().hex[:12]
        service = await agent.add_mcp(MCPServiceDefinition(name="local-check-mcp",
            description="Temporary loopback-only integration fixture",
            connection=HTTPConnection(url=profile.mcp_endpoint, max_concurrency=2, timeout_seconds=5)))
        try:
            tools = {record.definition.name: record for record in service.tools}
            _require(set(tools) == {"local_echo", "local_sequence_stats"}, "MCP paginated discovery")
            echo = await agent.mcp_manager.call(agent.repository, agent.context, tools["local_echo"].id,
                {"text": "local check"})
            _require(echo.structured_content == {"text": "local check"}, "MCP structured result")
            tool = await agent.add_tool(PythonToolRegistration(name="local_text_length",
                description="Trusted local fixture: count characters", entrypoint="local_text_length",
                source_code='def local_text_length(text: str) -> int:\n    """Count characters locally."""\n    return len(text)\n',
                input_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}))
            python_tools = PythonToolRuntime(agent.repository, agent.storage, agent.context, max_cached_tools=2)
            _require(await python_tools.ainvoke(tool.id, {"text": LOCAL_SEQUENCE}) == 8, "Python tool reloading and schema")
            data = await agent.add_data(DataRegistration(name="local-check-input", description="Synthetic tiny sequence",
                filename="sequence.txt", content=LOCAL_SEQUENCE, format="txt", conflict_key="local-check-input"))
            await agent.add_software(SoftwareDefinition(name="local-python", description="Current Python; no installation",
                environment_id="local-python", executable="python"))
            skill_directory = profile.root / "sample-skill"
            await asyncio.to_thread(skill_directory.mkdir, parents=True, exist_ok=True)
            instructions = ("---\nname: local-sequence-check\ndescription: Small local protocol fixture\n"
                "bioagent:\n  tool_refs: [local_sequence_stats]\n  environment_ids: [local-python]\n---\n"
                "Count the letters using the supplied tool. Keep the actual receipt; make no biological claims.\n")
            await asyncio.to_thread((skill_directory / "SKILL.md").write_text, instructions, encoding="utf-8")
            skill = await agent.add_skill(skill_directory)
            selection = await agent.prepare_task(identifier)
            _require(not selection.conflicts, "ordinary resource selection")
            plan = PlanDraft(goal="Check local execution/MCP feedback only", steps=(PlanStep(id="count",
                goal="Count the known sequence", method="local_sequence_stats", parameters={"sequence": LOCAL_SEQUENCE},
                resource_ids=(tools["local_sequence_stats"].id, data.id), skill_ids=(skill.id,),
                checks=("execution_success", "nonempty_observation"), automatic_review=False),))
            request = RunRequest(task_id=identifier, query="Sequence demo: count letters", mode="skill",
                plan=plan, skill_ids=(skill.id,),
                approval=ApprovalPolicy(plan="confirm", result_review=ReviewSelection(mode="all")),
                update_working_memory=True, limits=RunLimits(max_generations=5, max_executions=2,
                    max_model_calls=12, max_input_chars=60000, execution_timeout_seconds=10, run_timeout_seconds=60))
            runtime = profile.runtime()
            result = await runtime.arun(request)
            decisions = []
            # all-result review covers the step and then the final report.
            for expected_kind in ("plan", "result", "result"):
                pending = result.pending_decision
                _require(result.status == "blocked" and pending is not None and pending.kind == expected_kind,
                    f"durable {expected_kind} pause (status={result.status}, error={result.error_code})")
                decisions.append(expected_kind)
                # A fresh Runtime reads the SQL checkpoint rather than a local MemorySaver.
                runtime = profile.runtime()
                result = await runtime.aresume(task_id=request.task_id, run_id=request.run_id,
                    decision=UserDecision(decision_id=pending.id, fingerprint=pending.fingerprint, action="accept"))
            _require(result.status == "complete" and len(result.executions) == 1, "generation/execution/feedback completion")
            metrics = json.loads(result.executions[0].result.stdout)
            _require(metrics == {"length": 8, "counts": {"A": 2, "C": 2, "G": 2, "T": 2}}, "actual MCP metrics")
            cached = await profile.runtime().aresume(task_id=request.task_id, run_id=request.run_id)
            _require(cached == result, "completed checkpoint returns without repeating side effects")
            _require(await agent.memory.load_state(identifier) is not None, "working-memory persistence")
            scope = MemoryScope(kind="task", id=identifier)
            await agent.memory.store_episode(MemoryExtraction(summary="Sequence demo used ACGTACGT.", task_status="complete",
                facts=(FactCandidate(entity="Sequence demo", relation="input", value=LOCAL_SEQUENCE,
                    confidence=1, source="user", evidence_ids=("fixture-input",)),)),
                (TraceMessage(id="fixture-input", type="human", content=f"Use {LOCAL_SEQUENCE} for Sequence demo."),),
                task_id=identifier, run_id=request.run_id, scope=scope)
            recalled = await agent.memory.retrieve("Sequence demo", scopes=(scope,), include_episodes=True)
            _require(bool(recalled.facts) and bool(recalled.episodes), "SQL facts and embedded Qdrant recall")
            answer = await runtime.arun(RunRequest(task_id=identifier, query="Sequence demo input?", mode="answer"))
            _require(answer.status == "complete" and not answer.executions, "memory-aware direct-answer route")
            await profile.executor.cancel(owner_id=agent.context.user_id, task_id=identifier, run_id=request.run_id)
            # Exercise agent mode with the same fixed script, without an active Skill.
            agent_task = identifier + "-agent"
            await agent.prepare_task(agent_task)
            agent_plan = PlanDraft(goal=plan.goal, steps=(plan.steps[0].model_copy(update={"skill_ids": ()}),))
            ordinary = await runtime.arun(RunRequest(task_id=agent_task, query="Sequence demo", mode="agent",
                use_memory=False, plan=agent_plan, approval=ApprovalPolicy(plan="automatic",
                    result_review=ReviewSelection(mode="selected")), limits=request.limits))
            _require(ordinary.status == "complete" and len(ordinary.executions) == 1, "automatic agent route")
            reports = []
            for format_name in ("markdown", "json"):
                report = await runtime.reports.export(result, format=format_name, include_execution=True)
                reports.append(str(agent.storage.path(report.original, owner_id=agent.context.user_id)))
            summary = {"status": "passed", "profile": "local-lite", "checked_at": datetime.now(UTC).isoformat(),
                "offline_model": "deterministic test double",
                "database": str(profile.root / "local.db"), "vector_store": str(profile.root / "qdrant"),
                "mcp_transport": "streamable-http", "mcp_tools": sorted(tools), "metrics": metrics,
                "modes": {item.mode: item.status for item in (result, answer, ordinary)},
                "demo_review_replies": decisions, "working_memory": "persisted", "episode_recall": "passed",
                "checkpoint_resume": "passed", "python_tool": "passed",
                "reports": reports, "summary_path": str(profile.root / "check-result.json"),
                "limits": ["No real LLM or scientific assessment", "No weights/downloads or cloud services",
                    "Operator-authored Python only; local execution is not a security sandbox"]}
        finally:
            # Expired loopback endpoints must not remain enabled as usable capabilities.
            await agent.manage_resource("remove", resource_id=service.service.id, expected_revision=service.service.revision)
    # Report success only after clients, child processes and listeners close.
    await asyncio.to_thread(Path(summary["summary_path"]).write_text,
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="BioAgent on-demand offline local check; no downloads")
    parser.add_argument("command", choices=("check",))
    parser.add_argument("--root", type=Path, default=None, help="Persistent local data directory")
    options = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    # Disable tracing only for this offline demo command, not the host application.
    # No tracing context is entered. LANGSMITH_TRACING is overridden locally so an
    # ambient developer setting cannot turn this fixture into an external call.
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    print(json.dumps(asyncio.run(run_local_check(options.root)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
