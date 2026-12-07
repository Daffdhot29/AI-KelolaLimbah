import json 
import numpy as np 
import faiss 
from sentence_transformers import SentenceTransformer

INDEX_PATH  = "storage/collections.index"
NAMES_PATH  = "storage/collections_names.json"
MODEL_NAME  = "multi-qa-MiniLM-L6-cos-v1"
TOP_K       = 3

