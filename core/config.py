from pathlib import Path 
from dotenv import load_dotenv 

load_dotenv()

BASE_DIR  = Path(__file__).parent.parent 
QDRANT_PATH = BASE_DIR/"qdrant_db"
STORAGE_DIR = BASE_DIR/"storage"

COLLECTION_METADATA_PATH = STORAGE_DIR/"collections.json"
COLLECTION_INDEX_PATH = STORAGE_DIR/"collection.index"
COLLECTION_NAMES_PATH = STORAGE_DIR/"collection_names.json"


TEXT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

IMAGE_EMBEDDING_MODEL = "sentence-transformers/clip-ViT-B-32"

IMAGE_QUERY_EMBEDDING_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"


VIDEO_EMBEDDING_MODEL = "sentence-transformers/clip-ViT-B-32"
VIDEO_QUERY_EMBEDDING_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
VIDEO_FRAME_INTERVAL_SECONDS = 10


RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


MAIN_MODEL_LLM = "Qwen/Qwen2.5-3B-Instruct"

TOP_K_COLLECTIONS = 3
TOP_K_RETRIEVE = 50
FINAL_TOP_K = 15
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
