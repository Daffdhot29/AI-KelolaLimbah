import json 
import numpy as np 
import faiss 
from sentence_transformers import SentenceTransformer

INDEX_PATH  = "storage/collections.index"
NAMES_PATH  = "storage/collections_names.json"
MODEL_NAME  = "multi-qa-MiniLM-L6-cos-v1"
TOP_K       = 3

print(f"[Retrieval] Loading Model '{MODEL_NAME}'...")
model = SentenceTransformer(MODEL_NAME)

print(f"[retrieval] Loading FAISS index from '{INDEX_PATH}'...")
index = faiss.read_index(INDEX_PATH)

with open(NAMES_PATH, "r", encoding="utf-8") as f: 
    names = json.load(f)

print(f"[retrieval] Ready — {index.ntotal} vectors, {len(names)} collections.")

def retrieve_top_collections(query:str, top_k:int = TOP_K) -> list[dict] : 
    if isinstance(query,list) : 
        query = " ".join([str(q) for q in query])
    
    query_vec = model.encode([str(query)], normalize_embeddings=True)
    query_vec = np.array(query_vec,dtype="float32")
    
    scores, indices = index.search(query_vec, top_k)

    results = []

    try : 
        if len(indices) > 0 and len(scores) > 0 : 
            for rank, (idx,scores) in enumerate(zip(indices[0], scores[0]), start=1):
                if idx == -1:           
                    break
                if 0 <= idx < len(names):
                    results.append({
                        "rank" : rank,
                        "name" : names[idx],
                        "score": float(scores),
                    })
                else:
                    print(f"[retrieval] Warning: Index {idx} out of range for names list.")
    except (IndexError, TypeError) as e : 
        print(f"[retrieval] Error parsing search results: {e}")
    
    return results

def collections() -> list[str] : 
    return names
