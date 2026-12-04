import os 
import uuid 
from langfuse import Langfuse 
from dotenv import load_dotenv

_BASE_DIR = os.path.join(os.path.dirname(__file__),"..")
load_dotenv(os.path.join(_BASE_DIR,".env"))

_langfuse_client : Langfuse | None = None
_initialized : bool = False 

def get_langfuse() -> Langfuse | None : 

    global _langfuse_client, _initialized 

    if _initialized : 
        return _langfuse_client 
    
    _initialized = True 

    secret_key = os.getenv("LANGFUSE_SECRET_KEY","").strip()
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY","").strip()
    host = os.getenv("LANGFUSE_BASE_URL","https://cloud.langfuse.com").strip()

    if not secret_key or not public_key : 
        print("[Langfuse] LANGFUSE_SECRET_KEY atau LANGFUSE_PUBLIC_KEY tidak "
            "ditemukan di .env, Observability dinonaktifkan.")
        return None 
    
    try : 
        client = Langfuse( 
            secret_key=secret_key,
            public_key=public_key,
            host=host
        )
        client.auth_check()
        _langfuse_client = client 
        print(f"[Langfuse] Terhubung Ke - {host}")
    except Exception as e  : 
        print(f"[Langfuse] Koneksi Gagal : {e},  Observability dinonaktifkan")
        _langfuse_client = None 
    return _langfuse_client

def new_session_id() -> str : 
    return str(uuid.uuid4())