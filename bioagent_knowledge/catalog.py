"""Small bundled resources, registered through the project's existing services."""

from bioagent_knowledge.offline_tools import TOOL_FUNCTIONS
from know_how_types import KnowHowSchema
from resources import ResourceKind


async def install_tools(agent):
    """Called under the shared bootstrap lease; preserve operator changes/revocations.

    No imports from BIOMNI, downloads, model calls or software installation.
    Existing names are never overwritten or re-enabled. Task bindings are untouched.
    """
    installed = []
    for function in TOOL_FUNCTIONS:
        existing = await agent.repository.list(agent.context, kind=ResourceKind.TOOL,
                                              name=function.__name__, enabled=None, limit=1000)
        if any(record.owner_id == "@system" for record in existing):
            continue
        installed.append(await agent.add_tool(function, system=True, version="biomni-offline-1"))
    return installed


def selection_schemas(identifier):
    """Reviewed cards for the two adapted guides; original documents keep their loader."""
    if identifier == "aligned_sequence_comparison":
        return (KnowHowSchema(id="substitutions", title="已对齐序列差异比较 / aligned sequence comparison",
            summary="用 find_sequence_mutations 比较已对齐的 DNA、RNA 或蛋白质序列；只报告替换，跳过缺口，核对坐标。",
            keywords=("序列差异", "替换", "已对齐", "aligned", "substitution", "find_sequence_mutations"),
            inputs=("等长已对齐序列", "query_start"), outputs=("替换列表", "跳过的缺口列数"),
            tool_refs=("find_sequence_mutations",), category_paths=("object/dna", "object/protein"),
            section_refs=("前置条件与限制", "执行流程", "结果检查", "来源")),)
    if identifier == "rna_structure_features":
        return (KnowHowSchema(id="dot-bracket", title="RNA 二级结构统计 / dot-bracket",
            summary="对已有 RNA dot-bracket 二级结构统计碱基对、茎和发夹；不预测折叠或自由能。",
            keywords=("RNA二级结构", "dot-bracket", "hairpin", "stem", "analyze_rna_secondary_structure_features"),
            inputs=("dot_bracket_structure", "可选 RNA 序列"), outputs=("碱基对数", "茎统计", "发夹统计"),
            tool_refs=("analyze_rna_secondary_structure_features",), category_paths=("object/rna", "method/structure"),
            section_refs=("前置条件与限制", "执行流程", "结果检查", "来源")),)
    return None
