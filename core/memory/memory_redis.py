import os 
import uuid 
import datetime 
import threading 
from pathlib import Path 
from dotenv import load_dotenv

import numpy as np 
import redis 

load_dotenv()

INDEX_NAME = "idx:memory"
VECTOR_DIM = 384
TTL_SECONDS = 86400
RESET_INTERVAL = 1200
LOG_FILE = Path(__file__).parent/"memory_log.txt"

_r : redis.Redis | None = None 

def get_Redis() -> redis.Redis | None : 

    global _r 

    if _r is not None : 
        return _r 

    try : 
        client = redis.Redis(
            host='',
            port=15454,
            username="default",
            password="",
            ssl=False,
            socket_connect_timeout=5,
            socket_timeout=5,
            decode_responses=False
        )

        client.ping()
        _r = client
        print("[Memory] Redis Connected")
    except Exception as e : 
        print(f"[Memory] Redis unavailable: {e}. Memory Disabled")
        _r = None
    return _r

def log_event(message:str) : 
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = f"[{ts}] {message}"

    try : 
        with open(LOG_FILE,"a", encoding="utf-8") as f : 
            f.write(entry + "\n")
            f.flush()
    except Exception as e : 
        pass 
    print(f"\n{entry}", flush=True)

def create_index() : 
    r = get_Redis()
    if r is None : 
        return 
    
    try : 
        r.execute_command("FT.DROPINDEX",INDEX_NAME)
        print(f"[Memory] Old Index '{INDEX_NAME}'dropped — will recreate")
    except Exception : 
        pass 
    
    try : 
        r.execute_command(
            "FT.CREATE", INDEX_NAME,
            "ON", "HASH",
            "PREFIX", "1", "memory:",
            "SCHEMA",
            "user_id",   "TAG",
            "text",      "TEXT",
            "timestamp", "TEXT",
            "embedding", "VECTOR", "HNSW", "6",
            "TYPE",   "FLOAT32",
            "DIM",    VECTOR_DIM,
            "DISTANCE_METRIC", "COSINE", 
        )

        print(f"[Memory] Index '{INDEX_NAME}' created with updated schema")
        log_event(f"[INDEX CREATED] {INDEX_NAME}")
    except Exception as e : 
        print(f"[Memory] Index creation error : {e}")
    
def save_memory(user_id : str, user_text: str, answer:str, embedding:np.ndarray):
    r = get_Redis()
    if _r is None : 
        return 
    
    key = f"memory:{user_id}:{uuid.uuid4().hex}"
    ts = datetime.datetime.now().isoformat()
    combined = f"Q: {user_text}\n A: {answer}"

    emb_bytes = embedding.astype(np.float32).tobytes()

    try : 
        r.hset(key,mapping={
            "user_id"  : user_id,
            "text"     : combined,
            "user_text": user_text,
            "answer"   : answer[:500],   
            "timestamp": ts,
            "embedding": emb_bytes
            }
        )
        r.expire(key, TTL_SECONDS)
        msg = f"[SAVED] {user_id} | key={key} | q={user_text[:60]}"
        log_event(msg)
    except Exception as e : 
        print(f"[Memory] save_memory error: {e}")

def search_memory(query_vec: np.ndarray, user_id: str, k: int = 3, threshold: float = 0.6) -> list[str] : 
    r = get_Redis()
    if r is None : 
        return []
    emb
