"""Check ingestion contracts with in-memory Qdrant and fake document/model input."""

import io
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from core import config


class DocItem:
    def __init__(self, label):
        self.label = types.SimpleNamespace(value=label)
        self.prov = [types.SimpleNamespace(page_no=1)]
        self.self_ref = label


class TextItem(DocItem):
    def __init__(self):
        super().__init__("section_header")
        self.text = "Pemilahan"


class TableItem(DocItem):
    def __init__(self):
        super().__init__("table")

    def caption_text(self, doc):
        return "Tabel 1. Pemilahan sampah"


class PictureItem(DocItem):
    def __init__(self):
        super().__init__("picture")

    def caption_text(self, doc):
        return "Gambar 1. Sampah plastik"

    def get_image(self, doc):
        return Image.new("RGB", (2, 2))


class Document:
    def __init__(self):
        self.tables = [TableItem()]

    def iterate_items(self):
        return [(item, 0) for item in (TextItem(), self.tables[0], PictureItem())]

    def export_to_markdown(self):
        return "# Pemilahan\n\nPisahkan sampah plastik.\n\n|Jenis|Tindakan|\n|---|---|\n|Plastik|Daur ulang|"


class Encoder:
    def __init__(self, name, **kwargs):
        self.dimension = 3 if name == config.TEXT_EMBEDDING_MODEL else 4

    def get_embedding_dimension(self):
        return self.dimension

    def encode(self, inputs, **kwargs):
        # A list also exercises conversion to a typed NumPy array.
        return [[1.0] + [0.0] * (self.dimension - 1) for _ in inputs]


class Splitter:
    def __init__(self, **kwargs):
        pass

    def split_text(self, text):
        return [text] if text.strip() else []


class Clip:
    duration = 20.0

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def get_frame(self, timestamp):
        return np.zeros((2, 2, 3), dtype=np.uint8)


class IngestionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "data").mkdir()
        for name in ("contoh.pdf", "contoh.mp4"):
            (self.root / "data" / name).touch()
        self.client = QdrantClient(":memory:")
        self.addCleanup(self.client.close)
        self.script = Path(__file__).resolve().parents[1] / "vectorstore/qdrant_vector.py"
        self.factory = Mock(return_value=self.client)
        self.options = Mock(side_effect=lambda **kwargs: types.SimpleNamespace(**kwargs))
        self.converter = Mock()
        self.converter.convert.return_value = types.SimpleNamespace(status="success", document=Document())

    def run_ingestion(self, encoder=Encoder):
        modules = {}

        def module(name, **attributes):
            parts = name.split(".")
            for index in range(1, len(parts) + 1):
                key = ".".join(parts[:index])
                if key not in modules and key not in sys.modules:
                    modules[key] = types.ModuleType(key)
            result = types.ModuleType(name)
            result.__dict__.update(attributes)
            modules[name] = result
            return result

        settings = module("core.config", **{
            name: value for name, value in vars(config).items() if name.isupper()
        })
        settings.QDRANT_PATH = self.root / "configured_db"
        module("docling.document_converter", DocumentConverter=Mock(return_value=self.converter), PdfFormatOption=lambda **kw: kw)
        module("docling.datamodel.pipeline_options", PdfPipelineOptions=self.options)
        module("docling.datamodel.base_models", InputFormat=types.SimpleNamespace(PDF="pdf"), ConversionStatus=types.SimpleNamespace(SUCCESS="success"))
        module("docling_core.types.doc.items.node", DocItem=DocItem)
        module("docling_core.types.doc.items.table.table", TableItem=TableItem)
        module("docling_core.types.doc.items.picture.picture", PictureItem=PictureItem)
        module("docling_core.types.doc.items.text", TextItem=TextItem)
        module("sentence_transformers", SentenceTransformer=encoder)
        module("langchain_text_splitters", RecursiveCharacterTextSplitter=Splitter)
        module("torch", cuda=types.SimpleNamespace(is_available=lambda: False))
        module("langdetect", detect=lambda text: "id", DetectorFactory=types.SimpleNamespace())
        module("dotenv", load_dotenv=lambda *args: None)
        module("moviepy.video.io.VideoFileClip", VideoFileClip=Clip)
        namespace = {"__file__": str(self.root / "vectorstore/qdrant_vector.py"), "__name__": "__main__"}
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {"HF_TOKEN": "test-token"}), \
                patch.object(sys, "path", sys.path.copy()), \
                patch("qdrant_client.QdrantClient", self.factory), \
                patch.object(self.client, "close"), redirect_stdout(io.StringIO()):
            exec(compile(self.script.read_text(encoding="utf-8"), str(self.script), "exec"), namespace)
        return namespace

    def test_pdf_video_payload_and_repeat_ingestion(self):
        result = self.run_ingestion()
        self.assertEqual(result["failed_files"], [])
        self.factory.assert_called_with(path=str(self.root / "configured_db"))
        self.assertTrue(self.options.call_args.kwargs["do_ocr"])
        points = []
        initial_counts = {}
        for collection in (config.COLLECTION_NAME_MAP["waste_report"], config.COLLECTION_NAME_MAP["waste_video"]):
            records, _ = self.client.scroll(collection, limit=100, with_vectors=True)
            points.extend(records)
            initial_counts[collection] = len(records)
            vectors = self.client.get_collection(collection).config.params.vectors
            self.assertEqual(vectors["text"].size, 3)
            self.assertEqual(vectors["image"].size, 4)
        self.assertEqual({point.payload["type"] for point in points}, {"text", "table", "image", "video"})
        for point in points:
            self.assertEqual(len(point.vector["text"]), 3)
            self.assertEqual(len(point.vector["image"]), 4)
            self.assertIn("source_file", point.payload)
            self.assertIn("source_path", point.payload)
            if point.payload["type"] in ("image", "video"):
                self.assertTrue(Path(point.payload["filename"]).is_file())
        timestamps = sorted(point.payload["timestamp_seconds"] for point in points if point.payload["type"] == "video")
        self.assertEqual(timestamps, list(np.arange(0, Clip.duration, config.VIDEO_FRAME_INTERVAL_SECONDS)))
        self.assertEqual(result["image_embeddings_raw"].shape[1], 4)
        self.assertEqual(result["image_embeddings_raw"].dtype, np.float32)
        self.run_ingestion()
        for collection, count in initial_counts.items():
            self.assertEqual(self.client.count(collection).count, count)

    def test_existing_incompatible_collection_is_preserved(self):
        collection = config.COLLECTION_NAME_MAP["waste_report"]
        self.client.create_collection(collection, vectors_config={
            "text": VectorParams(size=2, distance=Distance.COSINE),
            "image": VectorParams(size=4, distance=Distance.COSINE),
        })
        self.client.upsert(collection, [PointStruct(
            id=1, vector={"text": [1.0, 0.0], "image": [1.0, 0.0, 0.0, 0.0]},
            payload={"document": "Data sebelumnya"},
        )])
        result = self.run_ingestion()
        self.assertEqual(result["failed_files"], ["contoh.pdf"])
        records, _ = self.client.scroll(collection)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].payload["document"], "Data sebelumnya")

    def test_wrong_embedding_shape_prevents_writes(self):
        class WrongEncoder(Encoder):
            def encode(self, inputs, **kwargs):
                return [[1.0] for _ in inputs]

        result = self.run_ingestion(encoder=WrongEncoder)
        self.assertEqual(set(result["failed_files"]), {"contoh.pdf", "contoh.mp4"})
        self.assertEqual(self.client.get_collections().collections, [])


if __name__ == "__main__":
    unittest.main()
