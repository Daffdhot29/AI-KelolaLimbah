"""Regression checks with real in-memory Qdrant and mocked model inference."""

import importlib.util
import io
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import qdrant_client
from qdrant_client.models import Distance, PointStruct, VectorParams


def load_engine():
    # Avoid downloading models, opening the project DB, or loading FAISS assets.
    models = types.ModuleType("sentence_transformers")
    models.SentenceTransformer = Mock()
    models.CrossEncoder = Mock()
    router = types.ModuleType("core.retrieval.router")
    router.get_router = Mock()
    client = qdrant_client.QdrantClient(":memory:")
    spec = importlib.util.spec_from_file_location(
        "_engine_under_test",
        Path(__file__).resolve().parents[1] / "core/retrieval/engine.py",
    )
    module = importlib.util.module_from_spec(spec)
    try:
        with patch.dict(sys.modules, {
            "sentence_transformers": models, "core.retrieval.router": router,
        }), patch.object(qdrant_client, "QdrantClient", return_value=client):
            spec.loader.exec_module(module)
    finally:
        client.close()
    return module


class EngineTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine_module = load_engine()

    def setUp(self):
        self.output = redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)
        self.engine = object.__new__(self.engine_module.RAGEngine)
        self.engine.client = qdrant_client.QdrantClient(":memory:")
        self.addCleanup(self.engine.client.close)
        self.engine.text_model = Mock()
        self.engine.text_model.encode.return_value = np.array([1.0, 0.0])
        self.engine.query_image_model = Mock()
        self.engine.query_image_model.encode.return_value = np.array([1.0, 0.0])
        self.engine.image_model = Mock()
        self.engine.image_model.encode.return_value = np.array([1.0, 0.0])
        self.engine.reranker = Mock()
        self.engine.reranker.predict.side_effect = lambda pairs: np.arange(len(pairs), dtype=float)
        self.engine.router = Mock()
        self.engine.router.route_query = AsyncMock(return_value=[{"name": "waste_report"}])
        for name in self.engine_module.COLLECTION_NAME_MAP.values():
            self.engine.client.create_collection(name, vectors_config={
                "text": VectorParams(size=2, distance=Distance.COSINE),
                "image": VectorParams(size=2, distance=Distance.COSINE),
            })

    def insert(self, point_id=1, collection="waste_reports", kind="text", **payload):
        self.engine.client.upsert(collection, points=[PointStruct(
            id=point_id,
            vector={
                "text": payload.pop("text_vector", [1.0, 0.0]),
                "image": payload.pop("image_vector", [1.0, 0.0] if kind != "text" else [0.0, 0.0]),
            },
            payload={"type": kind, "document": f"Dokumen {point_id}", **payload},
        )])

    async def pipeline(self, query="pengelolaan limbah", **kwargs):
        return [event async for event in self.engine.pipeline(query, **kwargs)]

    async def test_text_normalization_and_short_query(self):
        for query, expected in (
            ("sampah plastik", "sampah plastik"),
            ([{"text": "sampah"}, {"image": "x"}, "plastik"], "sampah  plastik"),
            (None, ""),
        ):
            await self.engine.embed_text(query)
            self.engine.text_model.encode.assert_called_with(expected, normalize_embeddings=True)
        self.insert()
        events = await self.pipeline("B3")
        self.engine.router.route_query.assert_awaited_once_with("B3", llm_callback=None)
        self.assertEqual(events[-1]["status"], "Context ready.")

    async def test_alias_and_canonical_collection_access(self):
        self.insert()
        for role in ("user", "admin"):
            for name in ("waste_report", "waste_reports"):
                result = await self.engine.fetch_text_from_collection("sampah", name, role)
                self.assertFalse(result["denied"])
                self.assertEqual(len(result["docs"]), 1)
        with patch.object(self.engine.client, "query_points") as search:
            for role in ("guest", "unknown"):
                result = await self.engine.fetch_text_from_collection("sampah", "waste_report", role)
                self.assertTrue(result["denied"])
            search.assert_not_called()

    async def test_text_query_retrieves_visual_vectors(self):
        self.insert(1)
        self.insert(2, kind="video", text_vector=[0.0, 1.0], caption="Pemilahan sampah")
        with patch.object(self.engine_module, "TOP_K_RETRIEVE", 1):
            result = await self.engine.fetch_text_from_collection("pemilahan", "waste_report", "user")
        self.assertEqual({doc["id"] for doc in result["docs"]}, {1, 2})
        self.assertEqual(result["docs"][1]["sources"], ["visual_match"])
        self.engine.query_image_model.encode.assert_called_with("pemilahan", normalize_embeddings=True)

    async def test_legacy_unnamed_vector_fallback(self):
        self.engine.client.create_collection(
            "legacy", vectors_config=VectorParams(size=2, distance=Distance.COSINE),
        )
        self.engine.client.upsert("legacy", points=[PointStruct(
            id=1, vector=[1.0, 0.0], payload={"document": "Panduan lama"},
        )])
        result = await self.engine.fetch_text_from_collection("sampah", "legacy", "admin")
        self.assertEqual(result["docs"][0]["payload"]["document"], "Panduan lama")

    async def test_visual_search_excludes_text_and_denied_collections(self):
        self.insert(1, kind="text")
        self.insert(2, kind="image")
        self.insert(3, collection="waste_regulations", kind="image")
        self.engine.embed_image = AsyncMock(return_value=np.array([1.0, 0.0]))
        with patch.dict(self.engine_module.ROLE_PERMISSIONS, {"limited": {"waste_reports"}}):
            with patch.object(self.engine.client, "query_points", wraps=self.engine.client.query_points) as search:
                hits = await self.engine.search_image_globally("query.png", "limited")
            self.assertEqual([hit["id"] for hit in hits], [2])
            self.assertEqual(search.call_count, 1)
            self.assertEqual(search.call_args.kwargs["collection_name"], "waste_reports")

    async def test_multiple_query_images_are_searched(self):
        self.insert(1, kind="image", image_vector=[1.0, 0.0])
        self.insert(2, kind="video", image_vector=[0.0, 1.0])
        self.engine.embed_image = AsyncMock(side_effect=[np.array([1.0, 0.0]), np.array([0.0, 1.0])])
        with patch.object(self.engine_module, "TOP_K_RETRIEVE", 1):
            events = await self.pipeline(None, query_images=["a.png", Path("b.png")])
        self.assertEqual(self.engine.embed_image.await_count, 2)
        self.assertEqual({doc["id"] for doc in events[-1]["metadata"]["reranked_docs"]}, {1, 2})
        self.assertEqual(events[-1]["metadata"]["modality"], "image")
        self.engine.router.route_query.assert_not_awaited()

    async def test_final_limit_deduplication_and_stream_steps(self):
        for point_id in range(1, 7):
            self.insert(point_id, kind="image")
        self.engine.embed_image = AsyncMock(return_value=np.array([1.0, 0.0]))
        with patch.object(self.engine_module, "FINAL_TOP_K", 4):
            events = await self.pipeline(query_images=["query.png"])
        docs = events[-1]["metadata"]["reranked_docs"]
        self.assertEqual(len(docs), 4)
        self.assertEqual(len({doc["id"] for doc in docs}), 4)
        self.assertTrue(any(set(doc["sources"]) == {"text_match", "visual_match"} for doc in docs))
        self.assertTrue(all("visual_match" in doc["sources"] for doc in docs))
        self.assertEqual([event["step"] for event in events], [0, 1, 2, -1])
        self.assertEqual(events[-1]["metadata"]["modality"], "multimodal")

    async def test_partial_permissions_preserve_allowed_results(self):
        self.insert(1, kind="image")
        self.engine.embed_image = AsyncMock(return_value=np.array([1.0, 0.0]))
        with patch.dict(self.engine_module.ROLE_PERMISSIONS, {"limited": {"waste_reports"}}):
            events = await self.pipeline(None, query_images=["query.png"], user_role="limited")
        self.assertEqual(events[-1]["status"], "Context ready.")
        self.assertNotIn("access_denied", events[-1])
        self.assertTrue(events[-1]["metadata"]["denied_collections"])

    async def test_guest_and_unknown_roles_receive_no_documents(self):
        self.insert(1, kind="image")
        self.engine.embed_image = AsyncMock(return_value=np.array([1.0, 0.0]))
        for role in ("guest", "unknown"):
            with patch.object(self.engine.client, "query_points") as search:
                events = await self.pipeline(query_images=["query.png"], user_role=role)
            search.assert_not_called()
            self.assertTrue(events[-1]["access_denied"])
            self.assertEqual(events[-1]["metadata"]["retrieved_docs"], [])

    async def test_context_uses_ingestion_metadata_and_nested_image_path(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "output_images" / "panduan" / "frame.png"
            image_path.parent.mkdir(parents=True)
            image_path.touch()
            self.insert(
                1, kind="video", filename="output_images/panduan/frame.png",
                document_name="panduan", document_title="Panduan Limbah",
                source_file="panduan.mp4", source_path="data/panduan.mp4",
                page="2", section="Pemilahan", timestamp_seconds=0.0,
                caption="Pisahkan plastik",
            )
            with patch.object(self.engine_module, "BASE_DIR", Path(directory)):
                events = await self.pipeline()
            context = events[-1]["context"]
            for expected in (
                "Judul: Panduan Limbah", "File sumber: panduan.mp4", "Halaman: 2",
                "Bagian: Pemilahan", "Waktu video (detik): 0.0", "Deskripsi: Pisahkan plastik",
                f"[IMG_DISPLAY: {image_path.resolve()}]",
            ):
                self.assertIn(expected, context)

    async def test_empty_input_skips_retrieval(self):
        with patch.object(self.engine.client, "query_points") as search:
            events = await self.pipeline(None)
        self.engine.router.route_query.assert_not_awaited()
        search.assert_not_called()
        self.assertEqual(events[-1]["context"], "")


if __name__ == "__main__":
    unittest.main()
