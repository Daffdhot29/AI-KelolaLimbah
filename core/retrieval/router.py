import json
import numpy as np
import faiss
import re 
from sentence_transformers import SentenceTransformer
from core.config import *
from langfuse import Langfuse
from threading import Lock


class CollectionRouter : 
    def __init__(self) : 
        for path in (COLLECTION_METADATA_PATH, COLLECTION_INDEX_PATH, COLLECTION_NAMES_PATH):
            if not path.is_file():
                raise FileNotFoundError("Indeks koleksi belum lengkap. Jalankan python -m vectorstore.build_index")
        self.metadata = self._load_metadata()
        self.model = SentenceTransformer(COLLECTION_RETRIEVAL_MODEL)
        self.index = faiss.read_index(str(COLLECTION_INDEX_PATH))
        with open(COLLECTION_NAMES_PATH,"r", encoding ="utf-8") as f : 
            self.names = json.load(f)
    
    def _load_metadata(self) : 
        if COLLECTION_METADATA_PATH.exists() : 
            with open(COLLECTION_METADATA_PATH, "r", encoding="utf-8") as f :
                return json.load(f)
        return {}
    
    def get_top_collections(self, query:str,top_k: int = TOP_K_COLLECTIONS) -> list[dict] : 
        if not isinstance(query,str) : 
            query = str(query)
        query_lower = query.lower()

        keyword_boosts = {}

        for name, meta in self.metadata.items() : 
            keywords = meta.get("keywords",[])

            all_keywords = set([name.lower()] + [k.lower() for k in keywords])

            match_count = 0 

            for kw in all_keywords: 
                if re.search(rf"\b{re.escape(kw)}\b", query_lower): 
                    match_count += 1 
            if match_count > 0 : 
                keyword_boosts[name] = match_count * 1.5
        
        query_vec = self.model.encode([query], normalize_embeddings=True)
        query_vec = np.array(query_vec, dtype="float32")
        scores, indices = self.index.search(query_vec, top_k)

        results = []
        seen_names = set()
        
        if indices is not None and len(indices)>0 : 
            for rank,(idx, base_score) in enumerate(zip(indices[0], scores[0]), start=1): 
                if idx == -1 or idx >= len(self.names) : 
                    continue 
                name = self.names[idx]
                seen_names.add(name)

                boost = keyword_boosts.get(name, 0.0)
                final_score = float(base_score) + boost
                
                results.append({
                    "rank": rank,
                    "name": name,
                    "score": final_score,
                    "base_score": float(base_score),
                    "boost": boost,
                    "routing_method": "keyword_boosted" if boost > 0 else "semantic",
                    "description": self.metadata.get(name, {}).get("description", "")
                })
        for name, boost in keyword_boosts.items():
            if name not in seen_names:
                results.append({
                    "rank": len(results) + 1,
                    "name": name,
                    "score": boost, # Base score 0, hanya boost
                    "base_score": 0.0,
                    "boost": boost,
                    "routing_method": "keyword_only",
                    "description": self.metadata.get(name, {}).get("description", "")
                })


        results = sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]
        return results   
    
    async def route_query(self, query:str, llm_callback=None) -> list[dict] : 
        candidates = self.get_top_collections(query)

        if not candidates : 
            return []
        
        BOTTOM_FLOOR_THRESHOLD = 0.28 
        if candidates[0]["score"] < BOTTOM_FLOOR_THRESHOLD:
            print(f"[Router] Rejected: Score {candidates[0]['score']:.2f} is too low even for semantic match.")
            return []

     
        if candidates[0]["score"] > 1.2:
            print(f"[Router] High confidence match: {candidates[0]['name']} (Method: {candidates[0]['routing_method']})")
            return [candidates[0]]

        is_ambiguous = len(candidates) > 1 and (candidates[0]["score"] - candidates[1]["score"] < 0.2)
        is_low_confidence = candidates[0]["score"] < ROUTING_CONFIDENCE_THRESHOLD

        if (is_ambiguous or is_low_confidence) and llm_callback:
            print(f"[Router] Ambiguous or Low Confidence ({candidates[0]['score']:.2f}). Triggering LLM Judge...")
            
            coll_info = "\n".join([f"- {c['name']}: {c['description']}" for c in candidates])
            prompt = (
                f"Tugas: Analisa apakah pertanyaan user cocok dengan salah satu atau beberapa koleksi dokumen kami.\n\n"
                f"Pertanyaan: \"{query}\"\n\n"
                f"Kandidat Koleksi & Deskripsi:\n{coll_info}\n\n"
                f"Aturan Ketat:\n"
                f"1. Jika pertanyaan BENAR-BENAR berkaitan dengan salah satu atau beberapa koleksi (termasuk sinonim dalam Bahasa Indonesia), balas dengan nama koleksi tersebut (maksimal 3), dipisahkan koma.\n"
                f"2. Jika pertanyaan bersifat umum (salam, tanya kabar, dll), atau BENAR-BENAR TIDAK ADA koleksi yang cocok, balas HANYA kata 'NONE'.\n"
                f"3. Jangan pelit. Jika query relevan tapi beda bahasa, tetap pilih koleksi yang paling mendekati maksudnya.\n"
                f"4. Balas tanpa penjelasan apapun."
            )
            
            refined_names_raw = await llm_callback(prompt)
            if refined_names_raw and "NONE" in refined_names_raw.upper():
                print(f"[Router] LLM Judge rejected all candidates (NONE).")
                return []
                
            if refined_names_raw:
                chosen_cols = []
                for c in candidates:
                    if c["name"].lower() in refined_names_raw.lower():
                        c["routing_method"] = "llm_verified"
                        chosen_cols.append(c)
                
                if chosen_cols:
                    print(f"[Router] LLM selected: {[c['name'] for c in chosen_cols]}")
                    return chosen_cols[:TOP_K_COLLECTIONS]
    
        if candidates[0]["score"] < ROUTING_CONFIDENCE_THRESHOLD:

             print(f"[Router] Final safety rejection for low confidence.")
             return []

        return candidates[:TOP_K_COLLECTIONS]

router = None
_router_lock = Lock()

def get_router():
    global router
    with _router_lock:
        if router is None:
            router = CollectionRouter()
    return router
