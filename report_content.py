"""Bounded, owner-verified report figures and tables, without model calls."""

from __future__ import annotations

import base64
import csv
import html
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

from markdown_it import MarkdownIt

from artifact_preview import content_kind, read_artifact_content
from artifact_quality import RASTER_TYPES, inspect_raster, is_raster
from resources import InvalidResource
from result_projection import result_view, validate_result_citations

FIGURE_TITLES = {
    "qc-before.png": "质控筛选前", "qc-after.png": "质控筛选后", "qc-scatter.png": "质控指标关系",
    "variable-genes.png": "高变基因", "pca.png": "PCA 降维", "pca-elbow.png": "PCA 肘部图",
    "pca-heatmap.png": "PCA 热图", "umap-clusters.png": "UMAP 聚类", "tsne-clusters.png": "t-SNE 聚类",
    "umap-condition.png": "UMAP 样本条件", "umap-samples.png": "UMAP 样本来源",
    "marker-dotplot.png": "Marker 表达点图", "marker-features.png": "Marker 空间表达",
    "marker-heatmap.png": "Marker 热图", "marker-violin.png": "Marker 表达分布",
    "umap-provisional-annotation.png": "候选细胞类型注释",
}
CSV_TITLES = {"annotation-candidates.csv": "候选注释及证据", "top-markers.csv": "各簇代表性 Marker"}
STEP_TITLES = {"qc": "质控", "cluster": "降维与聚类", "markers": "Marker 与候选注释", "analysis": "分析产物"}


@dataclass(frozen=True)
class ReportFigure:
    artifact_id: str
    step_id: str
    title: str
    caption: str
    source: str


@dataclass(frozen=True)
class ReportTable:
    artifact_id: str
    step_id: str
    title: str
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    note: str = ""


@dataclass(frozen=True)
class ReportContent:
    figures: tuple[ReportFigure, ...] = ()
    tables: tuple[ReportTable, ...] = ()
    notes: tuple[str, ...] = ()


def read_report_content(result, artifacts, paths: dict[str, Path]) -> ReportContent:
    """Read only local, hash-verified files, in a thread and within fixed budgets."""
    figures, tables, notes = [], [], []
    steps = {r.request.execution_id: r.request.step_id or "analysis" for r in result.executions}
    embedded_bytes = 0
    for artifact in artifacts:
        if artifact.role != "result":
            continue
        path = paths[artifact.id]
        name = artifact.original.filename
        step = steps.get(artifact.execution_id, "analysis")
        if is_raster(name, artifact.media_type):
            if len(figures) >= 24 or embedded_bytes + artifact.original.size_bytes > 24 * 1024**2:
                notes.append(f"{name} [artifact:{artifact.id}]：超过报告图片内嵌预算，原文件仍保留。")
                continue
            checked = inspect_raster(path, media_type=artifact.media_type)
            if not checked.valid:
                notes.append(f"{name} [artifact:{artifact.id}]：图片内容检查失败（{checked.reason}），未嵌入正文；原产物保留。")
                continue
            mime = next(key for key, value in RASTER_TYPES.items() if value == checked.format)
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            embedded_bytes += artifact.original.size_bytes
            figures.append(ReportFigure(artifact.id, step, artifact.title or FIGURE_TITLES.get(name, name),
                artifact.caption or f"实际执行产物：{name}；{checked.width} × {checked.height} 像素。",
                f"data:{mime};base64,{encoded}"))
        elif name == "metrics.json" or name in CSV_TITLES:
            if artifact.original.size_bytes > 256 * 1024 or len(tables) >= 12:
                notes.append(f"{name} [artifact:{artifact.id}]：结果表超过正文读取预算，原文件仍保留。")
                continue
            try:
                text = path.read_text(encoding="utf-8-sig")
                if name == "metrics.json":
                    values = json.loads(text)
                    if not isinstance(values, dict):
                        raise ValueError("Expected an object")
                    rows = tuple((str(key), str(value)) for key, value in values.items()
                                 if not isinstance(value, (dict, list)))
                    tables.append(ReportTable(artifact.id, step, "实际执行指标", ("指标", "值"), rows[:40],
                        "仅展示前 40 项；完整指标见原文件。" if len(rows) > 40 else ""))
                else:
                    reader = csv.DictReader(io.StringIO(text))
                    headers = tuple(reader.fieldnames or ())
                    if not headers or len(headers) > 20:
                        raise ValueError("Unexpected table columns")
                    rows = list(reader)
                    if len(rows) > 2000 or any(None in row for row in rows):
                        raise ValueError("Unexpected table shape")
                    note = ""
                    if name == "top-markers.csv" and "cluster" in headers:
                        selected, counts = [], {}
                        for row in rows:
                            cluster = row["cluster"]
                            if counts.get(cluster, 0) < 3:
                                selected.append(row)
                                counts[cluster] = counts.get(cluster, 0) + 1
                        rows = selected
                        note = "按原文件顺序，每簇最多展示 3 条；完整结果见 top-markers.csv。"
                    if len(rows) > 60:
                        note += " 正文最多展示 60 行。"
                    tables.append(ReportTable(artifact.id, step, CSV_TITLES[name], headers,
                        tuple(tuple(str(row.get(key, ""))[:1000] for key in headers) for row in rows[:60]), note))
            except (ValueError, UnicodeError, csv.Error):
                notes.append(f"{name} [artifact:{artifact.id}]：无法安全读取为结果表，原文件保留供检查。")
        elif content_kind(name, artifact.media_type) == "table":
            if len(tables) >= 12:
                notes.append(f"{name} [artifact:{artifact.id}]：超过报告表格数量预算，原文件保留。")
                continue
            try:
                page = read_artifact_content(path, filename=name, media_type=artifact.media_type,
                    artifact_id=artifact.id, limit=60, max_bytes=256 * 1024, max_columns=20)
                note = "按原文件顺序预览，最多展示 60 行；完整结果见原文件。"
                if page["warnings"]:
                    note += " " + " ".join(page["warnings"])
                tables.append(ReportTable(artifact.id, step, artifact.title or name,
                    page["columns"], page["rows"], note))
            except (ValueError, InvalidResource):
                notes.append(f"{name} [artifact:{artifact.id}]：无法安全读取为结果表，原文件保留供检查。")
    return ReportContent(tuple(figures), tuple(tables), tuple(notes))


def _cell(value) -> str:
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _table(headers, rows):
    return ["| " + " | ".join(_cell(v) for v in headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(_cell(v) for v in row) + " |" for row in rows)]


def _fenced(text, language=""):
    fence = "`" * max(3, max((len(part) for part in re.findall(r"`+", text)), default=0) + 1)
    return [fence + language, text, fence]


def _sections(result, *, include_execution: bool, content: ReportContent):
    view = result_view(result)
    validate_result_citations(result, view=view)
    body = [result.markdown or result.candidate, "",
        f"任务：{result.task_id} · 运行：{result.run_id}",
        f"状态：{result.status} · 输出整理：{result.formatting_status}"]
    if result.result_protocol == "legacy-v0" and result.plan is None:
        body += ["", "兼容历史结果视图：原始记录未建立当前步骤提交关系，不标记为当前或已提交结果。"]
    if result.warnings:
        body += ["", "## 限制与提示", "", *(f"- {item}" for item in result.warnings)]
    if content.notes:
        body += ["", "## 产物检查提示", "", *(f"- {note}" for note in content.notes)]
    stages = dict.fromkeys([*(r.request.step_id or "analysis" for r in result.executions),
                           *(t.step_id for t in content.tables), *(f.step_id for f in content.figures)])
    if content.figures or content.tables:
        body += ["", "## 图表与实际结果", ""]
    for stage in stages:
        tables = [t for t in content.tables if t.step_id == stage]
        figures = [f for f in content.figures if f.step_id == stage]
        if not tables and not figures:
            continue
        body += [f"### {STEP_TITLES.get(stage, stage)}", ""]
        for table in tables:
            body += [f"#### {table.title}", "", *_table(table.headers, table.rows), ""]
            if table.note:
                body += [table.note, ""]
            body += [f"来源：[artifact:{table.artifact_id}]", ""]
        for figure in figures:
            title = re.sub(r"([\\\[\]])", r"\\\1", figure.title.replace("\n", " "))
            body += [f"#### {figure.title}", "", f"![{title}]({figure.source})", "",
                     figure.caption, "", f"来源：[artifact:{figure.artifact_id}]", ""]
    if result.evidence:
        body += ["", "## 证据来源", ""]
        for key, value in result.evidence.items():
            body += [f"- [evidence:{key}] " + json.dumps(value, ensure_ascii=False)]

    appendix = []
    if result.artifacts:
        appendix += ["## 附录 A 产物目录与完整性信息", "",
                     "图表已嵌入正文；其他原文件可通过本运行的产物下载接口取得。", ""]
        stage_map = {r.request.execution_id: r.request.step_id or "legacy" for r in result.executions}
        for artifact in view.artifacts:
            appendix += [f"- [artifact:{artifact.id}] {artifact.original.filename} · "
                f"步骤：{stage_map.get(artifact.execution_id, 'external')} · "
                f"{artifact.media_type} · {artifact.original.size_bytes} bytes · sha256={artifact.original.sha256}"]
            appendix += [f"  - {note}" for note in artifact.notes]
    if include_execution:
        appendix += ["", "## 附录 B 执行审计记录", "", "### 用户请求与补充", ""]
        for index, message in enumerate(result.user_messages, 1):
            appendix += [f"#### 用户消息 {index}", "", message, ""]
        if result.steps:
            appendix += ["### 步骤状态与用户确认", "", *_table(
                ("步骤", "状态", "尝试", "用户接受"),
                ((s.step_id, s.status, s.attempt, s.user_accepted) for s in result.steps)), ""]
        if result.resource_manifest:
            appendix += ["### 任务绑定资源", "", *_fenced(
                json.dumps(result.resource_manifest, ensure_ascii=False, indent=2), "json"), ""]
        appendix += ["### 实际执行记录", ""]
        current_ids = {r.request.execution_id for r in view.current_records}
        committed_ids = {r.request.execution_id for r in view.committed_records}
        for item in result.executions:
            scope = ("已提交步骤记录" if item.request.execution_id in committed_ids else
                     "当前步骤记录，尚未提交" if item.request.execution_id in current_ids else "历史记录，当前流程不采用")
            appendix += [f"#### {item.request.execution_id} ({item.result.status})", "",
                f"步骤：{item.request.step_id or 'legacy'} · 计划修订：{item.request.plan_revision} · "
                f"尝试：{item.request.step_context.attempt if item.request.step_context else 'legacy'} · "
                + scope, "",
                *_table(("参数", "值"), ((key, json.dumps(value, ensure_ascii=False))
                    for key, value in item.request.parameters.items())), "",
                *_fenced(item.request.code, item.request.language), "", *_fenced(item.observation, "text"), ""]
        if result.budget:
            appendix += ["### 运行用量", "", *_fenced(json.dumps(result.budget, ensure_ascii=False, indent=2), "json"), ""]
    return "\n".join(body).strip(), "\n".join(appendix).strip()


def render_markdown(result, *, include_execution: bool = False, content: ReportContent | None = None):
    body, appendix = _sections(result, include_execution=include_execution, content=content or ReportContent())
    return body + ("\n\n" + appendix if appendix else "") + "\n"


def render_html(result, *, include_execution: bool = False, content: ReportContent | None = None):
    content = content or ReportContent()
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    image_sources = {figure.source for figure in content.figures}
    original_image_rule = parser.renderer.rules["image"]

    def passive_image(tokens, index, options, env):
        if tokens[index].attrGet("src") not in image_sources:
            return html.escape(tokens[index].content)
        return original_image_rule(tokens, index, options, env)

    parser.renderer.rules["image"] = passive_image
    body, appendix = _sections(result, include_execution=include_execution, content=content)
    rendered = parser.render(body)
    if appendix:
        rendered += '<details class="audit"><summary>附录：产物完整性与执行审计记录</summary>' + parser.render(appendix) + "</details>"
    title = html.escape(f"分析报告 {result.task_id}")
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{title}</title><style>
body{{margin:0;background:#fff;color:#222;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}}
main{{max-width:1080px;margin:auto;padding:32px 24px}}h1,h2,h3,h4{{color:#000;line-height:1.35}}
h2{{margin-top:2.2em}}img{{display:block;max-width:100%;height:auto;margin:18px auto;background:white}}
table{{border-collapse:collapse;width:100%;margin:18px 0;font-size:14px;overflow-wrap:anywhere}}
th,td{{border:1px solid #d9d9d9;padding:9px 12px;text-align:left}}th{{background:#edf1f5}}
pre{{background:#f5f6f7;padding:16px;white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}}
code{{overflow-wrap:anywhere}}li{{overflow-wrap:anywhere}}summary{{cursor:pointer;font-weight:600}}
.audit{{margin-top:40px;padding-top:20px;border-top:1px solid #d9d9d9}}
@media print{{main{{max-width:none;padding:0}}img{{max-height:85vh;object-fit:contain}}pre{{font-size:10px}}}}
</style></head><body><main>{rendered}</main></body></html>'''
