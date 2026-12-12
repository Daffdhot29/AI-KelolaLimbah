import os 
import uuid 
import datetime 
import threading 
import re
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

    if not os.getenv("REDIS_URL") and not os.getenv("REDIS_HOST"):
        return None
    try : 
        options = dict(
            socket_connect_timeout=5,
            socket_timeout=5,
            decode_responses=False
        )
        if os.getenv("REDIS_URL"):
            client = redis.Redis.from_url(os.environ["REDIS_URL"], **options)
        else:
            client = redis.Redis(
                host=os.environ["REDIS_HOST"],
                port=int(os.getenv("REDIS_PORT", "6379")),
                username=os.getenv("REDIS_USERNAME", "default"),
                password=os.getenv("REDIS_PASSWORD") or None,
                ssl=os.getenv("REDIS_SSL", "false").lower() in {"1", "true", "yes"},
                **options,
            )

        client.ping()
        _r = client
        create_index()
        print("[Memory] Redis Connected")
    except Exception as e : 
        print(f"[Memory] Redis unavailable ({type(e).__name__}). Memory Disabled")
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
        r.execute_command("FT.INFO", INDEX_NAME)
        return
    except redis.ResponseError as exc:
        if "unknown index" not in str(exc).lower() and "no such index" not in str(exc).lower():
            raise
    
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
    if r is None : 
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
    emb_bytes = query_vec.astype(np.float32).tobytes()

    try:
        escaped_user = re.sub(r"([^\w])", r"\\\1", user_id)
        query_str = f"(@user_id:{{{escaped_user}}})=>[KNN {k*2} @embedding $vec AS score]"
        
        res = r.execute_command(
            "FT.SEARCH", INDEX_NAME,
            query_str,
            "PARAMS", "2", "vec", emb_bytes,
            "SORTBY", "score", "ASC",  
            "RETURN", "4", "text", "score", "timestamp", "user_id",
            "DIALECT", "2",
        )
    except Exception as e:
        log_event(f"[Memory] Search Error: {e}")
        return []

    memories = []
    if not res or res[0] == 0:
        return []

    
    for i in range(1, len(res), 2):
        fields_raw = res[i + 1]
        data = {}
        
        for j in range(0, len(fields_raw), 2):
            k_name = fields_raw[j].decode() if isinstance(fields_raw[j], bytes) else fields_raw[j]
            v = fields_raw[j + 1]
            data[k_name] = v.decode("utf-8") if isinstance(v, bytes) else v

        score = float(data.get("score", 1.0))
        text = data.get("text", "")

        if score <= threshold: 
            memories.append(text)
            print(f"[Memory] MATCH: dist={score:.4f} | {text[:50]}...")
        else:
            print(f"[Memory] DROPPED: dist={score:.4f} (Too far)")

        if len(memories) >= k:
            break

    return memories

def reset_memory(user_id: str, source: str = "manual"):
    r = get_Redis()
    if r is None:
        return
    cursor, keys = 0, []

    while True:
        cursor, batch = r.scan(cursor, match=f"memory:{user_id}:*", count=100)
        keys.extend(batch)
        if cursor == 0:
            break

    if keys:
        r.delete(*keys)
    log_event(f"[{source.upper()} RESET] {user_id} → deleted {len(keys)} memories")

def start_auto_reset(user_id: str) -> threading.Event:
    stop_event = threading.Event()

    def _runner():
        log_event(f"[AUTO RESET SCHEDULER] Started for '{user_id}' — interval: {RESET_INTERVAL}s")
        while not stop_event.wait(RESET_INTERVAL):
            reset_memory(user_id, source="auto")

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    return stop_event
