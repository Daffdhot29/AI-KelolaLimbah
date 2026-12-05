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

    clean_chars = [c.lower() if c.isalnum() or c.isspace() else " " for c in text]
    clean_text = "".join(clean_chars)
    words = set(clean_text.split())

    id_words = {
        "yang", "di", "dan", "adalah", "untuk", "itu", "ini", "dengan",
        "dari", "pada", "ke", "saya", "kami", "mereka", "dia", "anda",
        "kamu", "tidak", "bisa", "ada", "bagaimana", "apa", "siapa", "mengapa",
        "kapan", "dimana", "mana", "halo", "hai", "selamat", "pagi", "siang",
        "sore", "malam", "terima", "kasih", "tolong", "silakan", "bantu", "tunjukkan",
        "cari", "tanya", "tentang", "apakah", "bagaimanakah", "siapakah", "sebagai", "oleh",
        "atau", "jika", "karena", "sehingga", "namun", "tetapi", "saja", "juga",
        "sudah", "belum", "adanya", "adapun", "agar", "akan", "aku", "antara",
        "apabila", "apapun", "atas", "bagai", "bagi", "bahkan", "bahwa", "berarti",
        "bersama", "bila", "bukan", "dalam", "dapat", "daripada", "demi", "demikian",
        "dirinya", "dong", "dulu", "hanya", "hendak", "hingga", "ia", "ialah",
        "jadi", "jangan", "justru", "kah", "kala", "kalau", "kalian", "kan",
        "kecuali", "kemudian", "kepada", "ketika", "kita", "kok", "lagi", "lah",
        "lain", "lalu", "lebih", "loh", "maka", "malah", "maupun", "masih",
        "masing", "melalui", "memang", "mengenai", "menurut", "menjadi", "meski", "meskipun",
        "misalnya", "mungkin", "nanti", "nih", "nya", "padahal", "paling", "para",
        "perlu", "pernah", "pun", "saling", "sama", "sampai", "sangat", "sebab",
        "sebelum", "sebenarnya", "secara", "sedang", "sedangkan", "segala", "sejak", "sejumlah",
        "sekarang", "sekalian", "sekitar", "selain", "selama", "seluruh", "semakin", "sementara",
        "semua", "sendiri", "seperti", "serta", "sesudah", "setiap", "suatu", "supaya",
        "tak", "tanpa", "telah", "tentu", "terhadap", "tersebut", "tiap", "toh",
        "walau", "walaupun", "yakni", "yaitu", "makasih", "silahkan", "mohon", "bantuan",
        "membantu", "mencari", "bertanya", "jelaskan", "menjelaskan", "penjelasan", "berikan", "memberikan",
        "ingin", "mau", "butuh", "tahu", "cara", "contoh", "jenis", "jumlah",
        "berapa", "kenapa", "gimana", "kemana", "begini", "begitu", "iya", "ya",
        "nggak", "gak", "enggak", "ga", "deh", "yuk", "ayo", "boleh",
        "baik", "bagus", "benar", "salah", "mudah", "sulit", "aman", "bahaya",
        "berbahaya", "penting", "baru", "lama", "besar", "kecil", "banyak", "sedikit",
        "tinggi", "rendah", "akses", "izin", "akun", "pengguna", "tersedia", "ditolak",
        "sampah", "limbah", "pengelolaan", "mengelola", "kelola", "pengolahan", "mengolah", "olah",
        "pembuangan", "membuang", "buang", "pemilahan", "memilah", "pilah", "pengumpulan", "pengangkutan",
        "penanganan", "pengurangan", "mengurangi", "daur", "ulang", "mendaur", "kompos", "pengomposan",
        "pupuk", "organik", "anorganik", "plastik", "kertas", "kaca", "logam", "kemasan",
        "kantong", "botol", "wadah", "sisa", "makanan", "rumah", "tangga", "lingkungan",
        "kebersihan", "bersih", "pencemaran", "mencemari", "emisi", "lindi", "beracun", "racun",
        "berkelanjutan", "keberlanjutan", "peraturan", "panduan", "laporan", "penelitian",
        "sebuah", "seorang", "seseorang", "sesuatu", "sesama", "beberapa", "berbagai", "kedua",
        "pertama", "terakhir", "berikut", "berikutnya", "sebagian", "keduanya", "kapanpun", "siapapun",
        "berapakah", "kapankah", "mengapakah", "dimanakah", "manakah", "bukankah", "benarkah", "bisakah",
        "dapatkah", "bolehkah", "harus", "haruslah", "seharusnya", "sebaiknya", "seolah",
        "seakan", "asalkan", "kendati", "melainkan", "sebaliknya", "selanjutnya", "sebelumnya", "nantinya",
        "segera", "saat", "saatnya", "tadi", "kemarin", "besok", "terlalu", "cukup",
        "amat", "hampir", "kurang", "kembali", "tetap", "terus", "cuma", "doang",
        "ngga", "gitu", "gini", "makasi", "minta",
        "jelasin", "carikan", "beritahu", "informasi", "dokumen", "petunjuk", "langkah", "prosedur",
    }

    en_words = {
        "the", "of", "and", "to", "in", "is", "you", "that",
        "it", "he", "was", "for", "on", "are", "as", "with",
        "his", "they", "i", "what", "how", "why", "where", "who",
        "when", "can", "not", "hello", "hi", "please", "thanks", "thank",
        "help", "show", "find", "ask", "about", "whether", "by", "or",
        "if", "because", "so", "but", "only", "also", "already", "yet",
        "a", "above", "after", "again", "against", "all", "am", "an",
        "any", "at", "be", "been", "before", "being", "below", "between",
        "both", "cannot", "could", "did", "do", "does", "doing", "down",
        "during", "each", "either", "else", "even", "ever", "every", "few",
        "from", "further", "had", "has", "have", "having", "her", "here",
        "hers", "herself", "him", "himself", "into", "its", "itself", "just",
        "least", "less", "many", "may", "me", "might", "more", "most",
        "much", "must", "my", "myself", "neither", "no", "nor", "now",
        "off", "once", "other", "ought", "our", "ours", "ourselves", "out",
        "over", "own", "same", "shall", "she", "should", "since", "some",
        "such", "than", "their", "theirs", "them", "themselves", "then", "there",
        "these", "this", "those", "through", "too", "under", "until", "up",
        "upon", "us", "very", "we", "were", "which", "while", "whom",
        "whose", "will", "would", "your", "yours", "yourself", "yourselves", "hey",
        "greetings", "morning", "afternoon", "evening", "night", "welcome", "helping", "search",
        "explain", "explanation", "give", "tell", "want", "need", "know", "use",
        "using", "example", "examples", "type", "types", "amount", "quantity", "yes",
        "yeah", "okay", "ok", "good", "bad", "easy", "difficult", "safe",
        "unsafe", "dangerous", "important", "new", "old", "big", "small", "large",
        "little", "high", "low", "access", "permission", "account", "user", "available",
        "denied", "waste", "wastes", "garbage", "rubbish", "trash", "management", "manage",
        "managing", "treatment", "treat", "processing", "process", "disposal", "dispose", "sorting",
        "sort", "separation", "separate", "collection", "collect", "transport", "transportation", "handling",
        "reduction", "reduce", "reuse", "reusable", "recycle", "recycled", "recycling", "compost",
        "composting", "fertilizer", "fertiliser", "organic", "inorganic", "plastic", "plastics", "paper",
        "glass", "metal", "packaging", "bag", "bottle", "container", "food", "household",
        "environment", "environmental", "sanitation", "clean", "pollution", "pollute", "emissions", "leachate",
        "toxic", "hazardous", "sustainable", "sustainability", "regulation", "regulations", "guide", "guides",
        "report", "reports", "research",
        "across", "along", "around", "among", "amongst", "within", "without", "beyond",
        "behind", "beside", "besides", "toward", "towards", "onto", "throughout", "although",
        "though", "unless", "whereas", "whenever", "wherever", "whatever", "whoever", "otherwise",
        "however", "therefore", "thus", "hence", "still", "always", "often", "sometimes",
        "never", "usually", "perhaps", "maybe", "really", "quite", "rather", "enough",
        "another", "others", "several", "anybody", "anyone", "anything", "everybody", "everyone",
        "everything", "nobody", "nothing", "somebody", "someone", "something", "first", "last",
        "next", "previous", "able", "get", "let", "provide", "describe", "information",
        "document", "documents", "instruction", "instructions", "step", "steps", "procedure", "procedures",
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
    lang = detect_language(query)

    if user_role == "guest":
        if lang == "id":
            return (
                "🔒 **Akses Terbatas**\n\n"
                "Maaf, akun **Guest** tidak memiliki akses ke konten apapun.\n\n"
                "Silakan hubungi administrator untuk mendapatkan akses atau gunakan akun dengan peran yang lebih tinggi."
            )
        else:
            return (
                "🔒 **Access Restricted**\n\n"
                "Sorry, the **Guest** account does not have access to any content.\n\n"
                "Please contact an administrator to request access, or use an account with a higher role."
            )

    if allowed_collections:
        allowed_str = ", ".join(f"`{c}`" for c in sorted(allowed_collections))
    else:
        allowed_str = " no collections"

    if lang == "id":
        return (
            f"🔒 **Akses Ditolak**\n\n"
            f"Role **{user_role}** tidak memiliki izin untuk mengakses informasi yang diminta.\n\n"
            f"Koleksi yang tersedia untuk role Anda: {allowed_str}.\n\n"
            f"Coba ajukan pertanyaan yang relevan dengan topik-topik di atas."
        )
    else:
        return (
            f"🔒 **Access Denied**\n\n"
            f"The **{user_role}** role does not have permission to access the requested information.\n\n"
            f"Collections available for your role: {allowed_str}.\n\n"
            f"Please ask a question related to the topics listed above."
        )
