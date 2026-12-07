import json 
import numpy as np 
import faiss 
from sentence_transformers import SentenceTransformer

INDEX_PATH  = "storage/collections.index"
NAMES_PATH  = "storage/collections_names.json"
MODEL_NAME  = "multi-qa-MiniLM-L6-cos-v1"
TOP_K       = 3

# Config 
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
    query_vec - np.array(query_vec,dtype="float32")
    