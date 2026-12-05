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

def get_Redis() -> redis.Redis | None : 

    global _r 

    if _r is not None : 
        return _r 

    try : 
        client = redis.Redis(
            host='',
            port=15454,
            decode_responses=True,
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
