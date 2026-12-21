"""Deterministic report exports. Export failure does not change analysis status."""

from __future__ import annotations

import asyncio
import hashlib
from uuid import NAMESPACE_URL, uuid5

from agent_types import RunArtifact, RunResult
from execution_steps import result_artifacts
from media import ArtifactManager
from planning import fingerprint
from report_content import read_report_content, render_html
from report_content import render_markdown as render_illustrated_markdown
from resources import ResourceNotFound
from result_projection import result_view, validate_result_citations


def render_markdown(result: RunResult, *, include_execution: bool = False) -> str:
    return render_illustrated_markdown(result, include_execution=include_execution)


class ReportExporter:
    def __init__(self, artifacts: ArtifactManager, *, owner_id: str):
        self.artifacts = artifacts
        self.owner_id = owner_id

    async def export(
        self, result: RunResult, *, format: str = "markdown", include_execution: bool = False
    ) -> RunArtifact:
        if result.owner_id != self.owner_id:
            raise ResourceNotFound("Run not found")
        if format not in {"markdown", "html", "json"}:
            raise ValueError("Supported report formats: markdown, html, json")
        # Audit JSON retains history, but cannot label an inconsistent new run complete.
        view = result_view(result)
        if view is not None:
            validate_result_citations(result, view=view)
        paths = {}
        for artifact in view.artifacts if view is not None else ():
            await self.artifacts.verify(
                artifact, owner_id=result.owner_id, task_id=result.task_id, run_id=result.run_id
            )
            paths[artifact.id] = self.artifacts.storage.path(artifact.original, owner_id=result.owner_id)
        if format == "json":
            content = await asyncio.to_thread(lambda: result.model_dump_json(indent=2).encode("utf-8"))
            filename, mime = f"{result.run_id}.json", "application/json"
        else:
            prepared = await asyncio.to_thread(read_report_content, result, result_artifacts(result), paths)
            renderer = render_html if format == "html" else render_illustrated_markdown
            content = await asyncio.to_thread(
                lambda: renderer(result, include_execution=include_execution, content=prepared).encode("utf-8")
            )
            filename, mime = ((f"{result.run_id}.html", "text/html") if format == "html"
                              else (f"{result.run_id}.md", "text/markdown"))
        cache_key = fingerprint([result.owner_id, result.task_id, result.run_id, format, include_execution,
                                 hashlib.sha256(content).hexdigest()])
        reference = await self.artifacts.storage.save_cached_report(
            result.owner_id, filename, content, cache_key=cache_key)
        return RunArtifact(
            id=uuid5(NAMESPACE_URL, "bioagent-report:" + cache_key).hex,
            owner_id=result.owner_id,
            task_id=result.task_id,
            run_id=result.run_id,
            original=reference,
            media_type=mime,
            role="report",
            source="output",
        )
