"""Run from the project directory: python examples/basic_usage.py."""

import asyncio
import platform
from pathlib import Path

from bioagent1 import BioAgent1, BioAgentConfig
from resources import DataRegistration, ResourcePatch, SoftwareDefinition, UserContext
from tool_adapter import PythonToolRuntime


def search_gene(gene: str) -> dict:
    """Return a demo gene identifier; this example does not perform a network search."""
    return {"gene": gene, "source": "demo"}


async def main():
    root = Path(__file__).resolve().parents[1] / "runtime" / "example"
    root.mkdir(parents=True, exist_ok=True)
    agent = BioAgent1(
        BioAgentConfig(
            database_url=f"sqlite+aiosqlite:///{(root / 'resources.db').as_posix()}",
            storage_root=root / "files",
            environment_ids={"analysis"},
        ),
        UserContext(user_id="demo-user"),
    )
    await agent.start(create_tables=True)
    try:
        tool = await agent.add_tool(search_gene)
        data = await agent.add_data(
            DataRegistration(
                name="gene_counts",
                description="Example counts",
                content="gene,count\nBRCA1,10\n",
                filename="counts.csv",
                purpose="both",
            )
        )
        await agent.add_software(
            SoftwareDefinition(
                name="python",
                description="Configured analysis interpreter",
                version=platform.python_version(),
                environment_id="analysis",
                executable="python",
            )
        )
        selected = await agent.prepare_task("demo-task")
        print("Selected resources:", len(selected.resources))
        print("Data preview:", await agent.get_data_content(data.id, preview=True))
        runtime = PythonToolRuntime(agent.repository, agent.storage, agent.context)
        print("Tool result:", await runtime.ainvoke(tool.id, {"gene": "BRCA1"}, revision=tool.revision))
        updated = await agent.update_custom_data(
            data.id, ResourcePatch(description="Updated metadata"), expected_revision=1
        )
        print("New resource revision:", updated.revision)
    finally:
        await agent.close()


if __name__ == "__main__":
    asyncio.run(main())
