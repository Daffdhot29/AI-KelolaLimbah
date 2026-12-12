import asyncio
import time
from pathlib import Path
from typing import AsyncGenerator, Any
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchAny
from sentence_transformers import SentenceTransformer, CrossEncoder
import numpy as np
from PIL import Image
from threading import Lock

from core.config import *
from core.access.access_control import validate_access, ROLE_PERMISSIONS, generate_no_access_response
from core.retrieval.router import get_router

class RAGEngine :
    def __init__(self) :
        if not (QDRANT_PATH / "meta.json").is_file():
            raise FileNotFoundError("Basis data Qdrant belum tersedia. Jalankan ingestion terlebih dahulu.")
        self.router = get_router()
        self.text_model = SentenceTransformer(TEXT_EMBEDDING_MODEL)
        self.image_model = SentenceTransformer(IMAGE_EMBEDDING_MODEL)
        self.query_image_model = SentenceTransformer(IMAGE_QUERY_EMBEDDING_MODEL)
        self.reranker = CrossEncoder(RERANKER_MODEL)
        # Engine dimuat pada worker UI, sedangkan retrieval berjalan di event loop.
        self.client = QdrantClient(path=str(QDRANT_PATH), force_disable_check_same_thread=True)

    @staticmethod
    def _normalize_text(text: Any) -> str:
        if text is None:
            return ""
        if isinstance(text, list):
            text = " ".join(
                str(item.get("text") or "") if isinstance(item, dict) else str(item)
                for item in text if item is not None
            )
        return str(text).strip()

    async def embed_text(self, text: Any) -> np.ndarray:
        text = self._normalize_text(text)
        return await asyncio.to_thread(self.text_model.encode, text, normalize_embeddings=True)

    async def embed_image(self, image_path: str) -> np.ndarray | None:
        try:
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            try:
                return await asyncio.to_thread(self.image_model.encode, image, normalize_embeddings=True)
            finally:
                image.close()
        except Exception as e:
            print(f"[Engine] Error embedding image {image_path}: {e}")
            return None

    def normalize_scores(self, scores: list) -> np.ndarray:
        score_array: np.ndarray = np.array(scores)
        if len(score_array) == 0:
            return score_array
        try:
            if score_array.max() == score_array.min():
                return np.ones_like(score_array)
            return (score_array - score_array.min()) / (score_array.max() - score_array.min())
        except Exception:
            return score_array

    async def search_image_globally(self, image_path: str, user_role: str = "user") -> list[dict]:

        img_vec = await self.embed_image(image_path)
        if img_vec is None:
            print("[Engine] Image embedding failed, skipping global image search.")
            return []

        all_image_docs = []

        for faiss_name, qdrant_name in COLLECTION_NAME_MAP.items():
            if not validate_access(user_role, qdrant_name):
                continue
            try:
                hits = self.client.query_points(
                    collection_name=qdrant_name,
                    query=img_vec.tolist(),
                    using="image",
                    query_filter=Filter(must=[FieldCondition(
                        key="type", match=MatchAny(any=["image", "video"])
                    )]),
                    limit=TOP_K_RETRIEVE
                )
                for h in hits.points:
                    all_image_docs.append({
                        "id": h.id,
                        "payload": h.payload or {},
                        "score": float(h.score),
                        "collection": faiss_name,
                        "sources": ["visual_match"]
                    })
            except Exception as e:
                print(f"[Engine] Visual search unavailable in {qdrant_name}: {e}")

        all_image_docs.sort(key=lambda x: x["score"], reverse=True)
        return all_image_docs[:FINAL_TOP_K]


    async def fetch_text_from_collection(self, query_text: str, col_name: str, user_role: str) -> dict:
        qdrant_col_name = COLLECTION_NAME_MAP.get(col_name) or col_name
        if not validate_access(user_role, qdrant_col_name):
            return {"name": col_name, "denied": True, "docs": []}

        try:
            formatted_query = f"Section: unknown\nLanguage: unknown\nContent:\n{query_text}"
            query_vec = await self.embed_text(formatted_query)
            try:
                result = self.client.query_points(
                    collection_name=qdrant_col_name,
                    query=query_vec.tolist(),
                    using="text",
                    limit=TOP_K_RETRIEVE
                )
            except Exception as e:
                if "vector text is not found" in str(e).lower():
                    print(f"[Engine] Vector 'text' missing in {col_name}, falling back to default vector.")
                    result = self.client.query_points(
                        collection_name=qdrant_col_name,
                        query=query_vec.tolist(),
                        limit=TOP_K_RETRIEVE
                    )
                else:
                    raise e

            docs = []
            for h in result.points:
                docs.append({
                    "id": h.id,
                    "payload": h.payload or {},
                    "score": float(h.score),
                    "collection": col_name,
                    "sources": ["text_match"]
                })

            # Query teks multibahasa juga dapat mencari gambar dan frame video.
            try:
                visual_vec = await asyncio.to_thread(
                    self.query_image_model.encode, query_text, normalize_embeddings=True
                )
                visual_hits = self.client.query_points(
                    collection_name=qdrant_col_name,
                    query=visual_vec.tolist(),
                    using="image",
                    query_filter=Filter(must=[FieldCondition(
                        key="type", match=MatchAny(any=["image", "video"])
                    )]),
                    limit=TOP_K_RETRIEVE,
                )
                by_id = {doc["id"]: doc for doc in docs}
                for hit in visual_hits.points:
                    if hit.id in by_id:
                        by_id[hit.id]["sources"].append("visual_match")
                        continue
                    doc = {
                        "id": hit.id, "payload": hit.payload or {},
                        "score": float(hit.score), "collection": col_name,
                        "sources": ["visual_match"],
                    }
                    docs.append(doc)
                    by_id[hit.id] = doc
            except Exception as e:
                print(f"[Engine] Text-to-image search unavailable in {col_name}: {e}")

            return {"name": col_name, "denied": False, "docs": docs}

        except Exception as e:
            print(f"[Engine] Critical error querying {col_name} for text: {e}")
            return {"name": col_name, "denied": False, "docs": []}

    # Main Pipeline
    async def pipeline(self,query: Any, query_images: list[str | Path] | None = None,user_role: str = "user", llm_router_callback=None) -> AsyncGenerator[dict, None]:

        if query_images is None:
            query_images = []

        # Normalisasi teks
        query_text = self._normalize_text(query)

        # Filter resolved_images: pastikan ini adalah list path yang valid
        resolved_images = []
        if query_images:
            for f in query_images:
                if isinstance(f, (str, Path)) and str(f).strip():
                    resolved_images.append(str(f))

        has_text = bool(query_text)
        has_image = len(resolved_images) > 0

        # Tentukan Mode Modality
        if has_text and has_image:
            current_modality = "multimodal"
        elif has_image:
            current_modality = "image"
        else:
            current_modality = "text"

        metadata = {
            "top_collections": [],
            "retrieved_docs": [],
            "reranked_docs": [],
            "denied_collections": [],
            "modality": current_modality
        }

        # Jalur Text & Jalur Image Independen (Dual-Stream)

        # Step 0: Routing (Hanya jika ada teks)
        routed_cols = []
        if has_text:
            print(f"[Engine] Routing text query: {query_text[:50]}...")
            routed_cols = await self.router.route_query(query_text, llm_callback=llm_router_callback)
            metadata["top_collections"] = routed_cols

        yield {"step": 0, "status": "Routing completed.", "metadata": metadata}

        async def text_stream(cols):
            """Stream 1: Retrieval -> Text Reranking"""
            if not has_text or not cols:
                return [], []

            print(f"[Stream:Text] Starting retrieval across {len(cols)} collections...")
            # Step 1: Retrieval
            text_tasks = [
                self.fetch_text_from_collection(query_text, col["name"], user_role)
                for col in cols
            ]
            text_results = await asyncio.gather(*text_tasks)

            local_all_text_docs = []
            denied_list = []
            for r in text_results:
                if r["denied"]:
                    denied_list.append(r["name"])
                else:
                    local_all_text_docs.extend(r["docs"])

            if not local_all_text_docs:
                return [], denied_list

            # Step 2: Reranking Text
            pairs = [
                (query_text, d["payload"].get("document", "") or d["payload"].get("description", ""))
                for d in local_all_text_docs
            ]
            rerank_scores = await asyncio.to_thread(self.reranker.predict, pairs)
            for d, s in zip(local_all_text_docs, rerank_scores):
                d["rerank_score"] = float(s)

            # Batas hasil mengikuti konfigurasi proyek.
            top = sorted(local_all_text_docs, key=lambda x: x["rerank_score"], reverse=True)[:FINAL_TOP_K]
            print(f"[Stream:Text] Done. Top {len(top)} text matches after reranking.")
            return top, denied_list

        async def image_stream():
            """Stream 2: Global Visual Search -> Distance-based ranking"""
            if not has_image:
                return [], []

            print("[Stream:Image] Starting global visual search...")
            # Global Visual Retrieval
            results = await asyncio.gather(*(
                self.search_image_globally(path, user_role) for path in resolved_images
            ))
            visual_hits = [hit for hits in results for hit in hits]

            # Access Control Filter
            filtered_hits = []
            denied_list = [
                name for name, qdrant_name in COLLECTION_NAME_MAP.items()
                if not validate_access(user_role, qdrant_name)
            ]

            for h in visual_hits:
                col = h["collection"]
                if not isinstance(col, str):
                    continue
                qdrant_col_name = COLLECTION_NAME_MAP.get(col) or col
                if validate_access(user_role, qdrant_col_name):
                    filtered_hits.append(h)
                else:
                    if col not in denied_list:
                        denied_list.append(col)

            # Simpan skor visual pada field hasil yang dipakai UI.
            for h in filtered_hits:
                h["rerank_score"] = h.get("score", 0.0)

            # Gabungkan gambar query yang berbeda sebelum mengambil hasil teratas.
            unique_hits = {}
            for hit in sorted(filtered_hits, key=lambda x: x["rerank_score"], reverse=True):
                unique_hits.setdefault((hit["collection"], hit["id"]), hit)
            top = list(unique_hits.values())[:FINAL_TOP_K]
            print(f"[Stream:Image] Done. Top {len(top)} visual matches. (Denied: {len(denied_list)})")
            return top, denied_list

        print("[Engine] Launching dual-stream search...")
        t_start = time.perf_counter()

        text_result, image_result = await asyncio.gather(
            text_stream(routed_cols),
            image_stream()
        )

        # Unpack results
        top_text_docs, text_denied   = text_result if isinstance(text_result, tuple) else ([], [])
        top_image_docs, image_denied = image_result if isinstance(image_result, tuple) else ([], [])

        t_end = time.perf_counter()

        # Gabungkan daftar koleksi yang ditolak dari kedua jalur
        combined_denied = sorted(set((text_denied or []) + (image_denied or [])))
        metadata["denied_collections"] = combined_denied

        # Gabungkan hasil (Independent Fusion)
        fused_docs = {}
        for rank in range(max(len(top_text_docs), len(top_image_docs))):
            for stream_docs in (top_text_docs, top_image_docs):
                if rank >= len(stream_docs):
                    continue
                doc = stream_docs[rank]
                key = (COLLECTION_NAME_MAP.get(doc["collection"], doc["collection"]), doc["id"])
                if key in fused_docs:
                    fused_docs[key]["sources"] = list(dict.fromkeys(
                        fused_docs[key]["sources"] + doc["sources"]
                    ))
                else:
                    fused_docs[key] = dict(doc)
        reranked = list(fused_docs.values())[:FINAL_TOP_K]

        metadata["retrieved_docs"] = reranked 
        metadata["reranked_docs"] = reranked

        yield {"step": 1, "status": f"Dual-Stream Retrieval selesai ({t_end-t_start:.2f}s)", "metadata": metadata}

        if combined_denied and not reranked:
            allowed = ROLE_PERMISSIONS.get(user_role, set())
            denied_msg = generate_no_access_response(query_text, user_role, allowed)
            yield {
                "step": -1, "status": "Access Denied",
                "metadata": metadata, "context": denied_msg, "access_denied": True,
            }
            return

        if not reranked:
            yield {"step": -1, "status": "No documents found.", "metadata": metadata, "context": ""}
            return

        yield {"step": 2, "status": "Independent path fusion complete.", "metadata": metadata}

        # Context Builder
        context_parts = []
        for i, d in enumerate(reranked, 1):
            p = d["payload"]

            # Buka konten dokumen
            doc_text = p.get("document", "")
            description = p.get("description") or p.get("caption", "")

            # Ingestion menyimpan gambar/frame pada field filename.
            file_path = p.get("filename") or p.get("file_path", "")
            if not file_path and p.get("file_name"):
                file_path = p.get("file_name")

            chunk_lines = [f"[{i}] SOURCE: {d['collection']} | {p.get('type', 'DOC')}"]
            for field, label in (
                ("document_title", "Judul"), ("source_file", "File sumber"),
                ("source_path", "Path sumber"), ("page", "Halaman"),
                ("section", "Bagian"), ("timestamp_seconds", "Waktu video (detik)"),
            ):
                value = p.get(field)
                if value is not None and value != "" and value != "unknown":
                    chunk_lines.append(f"{label}: {value}")
            if doc_text:
                chunk_lines.append(doc_text)
            if description:
                chunk_lines.append(f"Deskripsi: {description}")

            if file_path and p.get("type") in ("image", "video"):
                image_path = Path(file_path)
                if not image_path.is_absolute():
                    image_path = BASE_DIR / image_path
                if not image_path.is_file():
                    image_path = BASE_DIR / "output_images" / p.get("document_name", "") / Path(file_path).name
                if image_path.is_file():
                    chunk_lines.append(f"[IMG_DISPLAY: {image_path.resolve()}]")

            context_parts.append("\n".join(chunk_lines))

        full_context = "\n\n---\n\n".join(context_parts)
        yield {"step": -1, "status": "Context ready.", "metadata": metadata, "context": full_context}



engine = None
_engine_lock = Lock()


def get_engine():
    global engine
    with _engine_lock:
        if engine is None:
            engine = RAGEngine()
    return engine
