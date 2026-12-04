ROLE_PERMISSIONS = {
    "admin": None,
    "user": { "waste_reports","waste_regulations", "waste_guides", "waste_research","waste_images", "waste_videos"},
    "guest": set(),
}

def validate_access(user_role:str, collection_name:str) -> bool : 
    allowed = ROLE_PERMISSIONS.get(user_role)

    if user_role not in ROLE_PERMISSIONS : 
        return False 
    if allowed is None :
        return True
    return collection_name in allowed

def detect_language(text:str) -> str : 
    if not text or not isinstance(text,str) : 
        return "en"
    
    clean_chars = [c.lower() if c.isalnum() or c.isspace() else " " c in text]
    clean_text = "".join(clean_chars)
    words = set(clean_text.split())

    id_words = {
        "yang", "di", "dan", "adalah", "untuk", "itu", "ini", "dengan", "dari", 
        "pada", "ke", "saya", "kami", "mereka", "dia", "anda", "kamu", "tidak", 
        "bisa", "ada", "bagaimana", "apa", "siapa", "mengapa", "kapan", "dimana", 
        "mana", "halo", "hai", "selamat", "pagi", "siang", "sore", "malam", "terima", 
        "kasih", "tolong", "silakan", "bantu", "tunjukkan", "cari", "tanya", 
        "tentang", "apakah", "bagaimanakah", "siapakah", "sebagai", "oleh", "atau",
        "jika", "karena", "sehingga", "namun", "tetapi", "saja", "juga", "sudah", "belum"
    }

    en_words = {
        "the", "of", "and", "to", "in", "is", "you", "that", "it", "he", "was", 
        "for", "on", "are", "as", "with", "his", "they", "i", "what", "how", 
        "why", "where", "who", "when", "can", "not", "hello", "hi", "please", 
        "thanks", "thank", "help", "show", "find", "ask", "about", "whether", 
        "as", "by", "or", "if", "because", "so", "but", "only", "also", "already", "yet"
    }
    
    id_score = len(words.intersection(id_words))
    en_score = len(words.intersection(en_words))

    if id_score > en_score : 
        return "id"
    elif en_score > id_score : 
        return "en"
    else : 
        has_id_indicator = any(
            w.endswith("nya") or 
            w.endswith("kan") or 
            w.startswith("me") or 
            w.startswith("ber") or 
            w.startswith("pe") 
            for w in words
        )
        return "id" if has_id_indicator else "en"

def generate_no_access_response(query:str, user_role:str,allowed_collections) -> str : 
    