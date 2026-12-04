import json 
import os 
import numpy as np 
import faiss 
from sentence_transformers import SentenceTransformer 

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STORAGE_DIR = os.path.join(BASE_DIR, "storage")
JSON_PATH = os.path.join(STORAGE_DIR, "collections.json")
INDEX_PATH = os.path.join(STORAGE_DIR,"collections.index")
NAMES_PATH = os.path.join(STORAGE_DIR," collections_names.json")
MODEL_NAME = "multi-qa-MiniLM-L6-cos-v1"

def load_collections(json_path:str = JSON_PATH) -> dict: 
    with open(json_path,"r",encoding="utf-8") as f : 
        collections = json.load(f)
        return collections 

def build_collection_text(name:str, data:dict) -> str : 
    keywords = " ".join(data["keywords"])
    description = data["description"]
    return f"Collection: {name}. Keywords: {keywords}. Description: {description}"

def build_and_save_index(json_path:str = JSON_PATH, index_path:str = INDEX_PATH, names_path:str = NAMES_PATH) -> None : 
    os.makedirs(STORAGE_DIR, exist_ok=True)
    collections = load_collections(json_path)

    texts = []
    names = []

    for name, data in collections.items(): 
        texts.append(build_collection_text(name, data))
        names.append(name)
    
    print(f"[Build Index] Encoding {len(texts)} collections")
    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(np.array(embeddings, dtype="float32"))
    faiss.write_index(index, index_path)

    print(f"[Build Index] FAISS index saved  → {index_path}  ({index.ntotal} vectors, dim={dim})")

    with open(names_path,"w",encoding="utf-8") as f : 
        json.dump(names,f, indent=2)
    
    print(f"[Build Index] Collection names saved → {names_path}")

if __name__ == "__main__": 
    build_and_save_index()