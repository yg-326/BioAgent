"""Know-how Schema vectors on the existing Qdrant client, never full Markdown."""

from uuid import UUID

from memory_providers import QdrantEpisodeIndex, validate_vectors


class QdrantSchemaIndex(QdrantEpisodeIndex):
    def __init__(self, client, *, embedding_model_id, dimension):
        super().__init__(client, embedding_model_id=embedding_model_id, dimension=dimension,
                         collection_prefix="bioagent_know_how_schemas")

    async def initialize(self, *, create_collection=False):
        await super().initialize(create_collection=create_collection)
        if create_collection:
            await self.client.create_payload_index(self.collection_name, "source_key",
                field_schema=self.models.PayloadSchemaType.KEYWORD, wait=True)

    async def upsert_schemas(self, children, vectors, *, source_key):
        vectors = validate_vectors(vectors, len(children), self.dimension)
        points = [self.models.PointStruct(id=str(UUID(child.key[:32])), vector=vector,
            payload={"node_key": child.key, "source_key": source_key, "profile": self.profile})
            for child, vector in zip(children, vectors, strict=True)]
        for start in range(0, len(points), 64):
            await self.client.upsert(self.collection_name, points=points[start:start + 64], wait=True)

    async def search_schemas(self, vector, source_keys, *, limit):
        if not source_keys:
            return []
        vector = validate_vectors([vector], 1, self.dimension)[0]
        filters = self.models.Filter(must=[
            self.models.FieldCondition(key="source_key", match=self.models.MatchAny(any=list(source_keys))),
            self.models.FieldCondition(key="profile", match=self.models.MatchValue(value=self.profile))])
        result = await self.client.query_points(self.collection_name, query=vector, query_filter=filters,
            limit=limit, with_payload=True, with_vectors=False, score_threshold=0.0)
        return [point.payload["node_key"] for point in result.points
                if point.payload.get("source_key") in source_keys and point.payload.get("profile") == self.profile]
