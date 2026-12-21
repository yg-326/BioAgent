"""Run with explicitly supplied local BGE model directories. No model downloads or paid LLM calls."""

import argparse
import asyncio
import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memory import MemorySystem  # noqa: E402
from memory_providers import LocalQdrantClient, QdrantEpisodeIndex, load_local_bge  # noqa: E402
from memory_repository import MemoryRepository  # noqa: E402
from memory_types import FactCandidate, MemoryExtraction, TraceMessage, WorkingMemoryState  # noqa: E402
from repository import ResourceRepository  # noqa: E402
from resources import UserContext  # noqa: E402


async def main(args):
    from qdrant_client import AsyncQdrantClient

    directory = Path(__file__).resolve().parents[1] / "runtime" / "memory-example"
    directory.mkdir(parents=True, exist_ok=True)
    repository = ResourceRepository(f"sqlite+aiosqlite:///{(directory / 'memory.db').as_posix()}")
    client = AsyncQdrantClient(url=args.qdrant_url) if args.qdrant_url else await LocalQdrantClient.open(
        path=str(directory / "qdrant"))
    try:
        embeddings, reranker = await load_local_bge(args.embedding_dir, args.reranker_dir,
                                                   embedding_model_id=args.model_id)
        system = MemorySystem(MemoryRepository(repository.engine), embeddings=embeddings,
            index=QdrantEpisodeIndex(client, embedding_model_id=embeddings.model_id,
                                    dimension=embeddings.dimension), reranker=reranker)
        await system.initialize(create_tables=True, create_collection=True)
        memory = system.for_user(UserContext(user_id="example-user"))
        run_id = str(uuid4())
        state = await memory.save_state(WorkingMemoryState(task_id=run_id, current_step="configure"),
                                        expected_revision=0)
        trace = [TraceMessage(id="example-message", type="human", content="我的默认分析语言是 Python。")]
        episode = await memory.store_episode(MemoryExtraction(summary="用户明确默认分析语言为 Python。",
            task_status="complete", facts=(FactCandidate(entity="user", relation="preferred_language",
                value="Python", confidence=1, source="user", evidence_ids=("example-message",)),)),
            trace, task_id=run_id, run_id=run_id)
        result = await memory.retrieve("用户偏好哪种分析语言？")
        print("Episode:", episode.id, episode.index_state)
        print("Working revision:", state.revision)
        print(result.to_prompt() or "No fact passed the relevance/budget filter.")
        await memory.update_state(run_id, expected_revision=state.revision, status="complete", next_action="")
    finally:
        await client.close()
        await repository.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-dir", required=True, help="Predownloaded BGE-M3 directory")
    parser.add_argument("--reranker-dir", required=True, help="Predownloaded bge-reranker-v2-m3 directory")
    parser.add_argument("--model-id", required=True, help="Embedding model ID including deployed revision")
    parser.add_argument("--qdrant-url", help="Optional server URL; otherwise use explicit local persistent Qdrant")
    asyncio.run(main(parser.parse_args()))
