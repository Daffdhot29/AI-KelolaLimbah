from pathlib import Path 
import os
from dotenv import load_dotenv 

load_dotenv()

BASE_DIR  = Path(__file__).parent.parent 
QDRANT_PATH = BASE_DIR/"qdrant_db"
STORAGE_DIR = BASE_DIR/"storage"

COLLECTION_METADATA_PATH = STORAGE_DIR/"collections.json"
COLLECTION_INDEX_PATH = STORAGE_DIR/"collection.index"
COLLECTION_NAMES_PATH = STORAGE_DIR/"collection_names.json"
COLLECTION_RETRIEVAL_MODEL = "multi-qa-MiniLM-L6-cos-v1"

TEXT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

IMAGE_EMBEDDING_MODEL = "sentence-transformers/clip-ViT-B-32"
IMAGE_QUERY_EMBEDDING_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"

VIDEO_FRAME_INTERVAL_SECONDS = 10


RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


MAIN_MODEL_LLM = "Qwen/Qwen2.5-3B-Instruct"
LLM_BACKEND = os.getenv("LLM_BACKEND", "llama_cpp").strip().lower()
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:18080/v1").rstrip("/")
LLM_SERVER_MODEL = os.getenv("LLM_SERVER_MODEL", "kelola-qwen")
LLM_MAX_NEW_TOKENS = int(os.getenv("LLM_MAX_NEW_TOKENS", "256"))
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "180"))
if LLM_BACKEND not in {"llama_cpp", "transformers"}:
    raise ValueError("LLM_BACKEND harus llama_cpp atau transformers")
if LLM_MAX_NEW_TOKENS <= 0 or LLM_TIMEOUT_SECONDS <= 0:
    raise ValueError("Batas token dan timeout LLM harus positif")

TOP_K_COLLECTIONS = 3
TOP_K_RETRIEVE = 10
FINAL_TOP_K = 5
ROUTING_CONFIDENCE_THRESHOLD = 0.6 

APP_TITLE = "AI KelolaLimbah"
APP_DESCRIPTION = "An AI-powered waste management assistant with intelligent search across documents, images, and videos"
APP_THEME_COLOR = "#50648f"

COLLECTION_NAME_MAP = {
    "waste_report"     : "waste_reports",
    "waste_regulation" : "waste_regulations",
    "waste_guide"      : "waste_guides",
    "waste_research"   : "waste_research",
    "waste_image"      : "waste_images",
    "waste_video"      : "waste_videos",
}
