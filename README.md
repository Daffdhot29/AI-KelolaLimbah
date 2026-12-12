# AI KelolaLimbah

AI KelolaLimbah adalah proyek asisten AI berbahasa Indonesia untuk membantu pengguna memahami pengelolaan sampah dan limbah. Sistem dirancang menggunakan Retrieval-Augmented Generation (RAG) agar jawaban mengacu pada dokumen, gambar, dan video yang tersedia dalam basis pengetahuan.

Topik yang dituju meliputi pemilahan sampah, pengurangan limbah, daur ulang, pengomposan, pengolahan limbah, serta penelusuran laporan, panduan, penelitian, dan regulasi. Riwayat percakapan dan memori digunakan untuk menjaga kesinambungan tanya jawab, sementara Langfuse dan TruLens disiapkan untuk observabilitas serta evaluasi jawaban.

## Status proyek

Proyek menyediakan antarmuka chatbot Gradio yang menghubungkan retrieval teks/gambar, model jawaban, dan memori Redis opsional. Basis pengetahuan dan indeks koleksi harus disiapkan sebelum pertanyaan berbasis referensi dapat diproses. Pemilihan peran pada antarmuka merupakan simulasi akses lokal, bukan sistem login.

| Komponen | Implementasi saat ini |
| --- | --- |
| Ingestion PDF | Ekstraksi teks, tabel, dan gambar dengan Docling, lalu penyimpanan embedding ke Qdrant lokal. OCR dinonaktifkan. |
| Ingestion video | Pengambilan frame MP4 setiap 10 detik sesuai konfigurasi, beserta metadata waktu. Belum ada transkripsi audio. |
| Model jawaban | Qwen2.5-3B-Instruct, dengan fungsi jawaban biasa dan streaming. |
| Deskripsi gambar | BLIP mengubah gambar menjadi deskripsi teks untuk digunakan sebagai konteks. |
| Pemilihan koleksi | Metadata ada di `storage/collections.json`; pembuat indeks dan router memakai path yang sama dari `core/config.py`. |
| Retrieval dokumen | Router memilih koleksi, engine mencari teks/gambar di Qdrant lalu menggabungkan hasil relevan sesuai izin. |
| Akses | Fungsi izin berdasarkan peran `admin`, `user`, dan `guest`; belum merupakan sistem login. |
| Memori | Simpan, cari, dan hapus per sesi; koneksi opsional melalui variabel lingkungan Redis. |
| Langfuse | Klien observabilitas dan pengambilan prompt `main_prompt`; prompt lokal digunakan jika layanan atau prompt tidak tersedia. |
| TruLens | Konfigurasi evaluasi dan peluncur dashboard tersedia di `evaluate/`. |
| Antarmuka | Chatbot Gradio 6 pada `app/interface.py`, dengan CSS responsif di `app/interface.css`. |

## Alur yang dituju

1. PDF dan MP4 dimasukkan ke folder `data/`.
2. Ingestion mengekstrak teks, tabel, gambar, dan frame video, lalu menyimpan embedding beserta metadata sumber ke Qdrant.
3. Pertanyaan pengguna diarahkan ke koleksi yang relevan dengan mempertimbangkan izin akses.
4. Retrieval mengambil referensi yang relevan. Gambar atau frame dapat diubah menjadi deskripsi teks melalui BLIP.
5. `build_messages()` menyusun prompt dari pertanyaan, konteks referensi, riwayat singkat, dan memori relevan.
6. Qwen menghasilkan jawaban. Sumber, halaman, atau waktu video dicantumkan hanya jika informasinya tersedia dalam konteks.
7. Percakapan dapat disimpan sebagai memori, lalu diobservasi dan dievaluasi setelah integrasinya selesai.

Qwen yang digunakan merupakan model teks. Gambar dan video tidak dikirim langsung sebagai input visual ke Qwen; jalur visual menggunakan embedding untuk pencarian dan deskripsi teks untuk penyusunan jawaban. Pemanggil masih perlu menghubungkan hasil retrieval dan deskripsi gambar ke `context`.

## Model dan penyimpanan

| Kebutuhan | Model atau teknologi |
| --- | --- |
| Pembangkitan jawaban | `Qwen/Qwen2.5-3B-Instruct` |
| Deskripsi gambar | `Salesforce/blip-image-captioning-base` |
| Embedding teks dokumen | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Embedding gambar dan frame video | `sentence-transformers/clip-ViT-B-32` |
| Embedding pemilihan koleksi | `multi-qa-MiniLM-L6-cos-v1` pada skrip FAISS |
| Basis vektor | Qdrant lokal dengan named vector `text` dan `image` |
| Indeks koleksi | FAISS |
| Memori percakapan | Redis dengan dukungan pencarian vektor |
| Prompt dan observabilitas | Langfuse |
| Evaluasi | TruLens dan SQLite |

Engine menggunakan model query visual multibahasa dan reranker `BAAI/bge-reranker-v2-m3` dari konfigurasi proyek.

## Struktur proyek

```text
AIKelolaLimbah/
├── app/
│   └── ai_config.py                # Qwen, BLIP, prompt, dan pembangkitan jawaban
├── core/
│   ├── config.py                   # Konfigurasi model, path, dan koleksi
│   ├── observability.py            # Klien Langfuse
│   ├── access/access_control.py    # Izin akses koleksi dan respons akses ditolak
│   ├── memory/memory_redis.py      # Memori percakapan per pengguna
│   └── retrieval/
│       ├── collection_retrieval.py # Pencarian koleksi melalui FAISS
│       ├── router.py               # Routing koleksi FAISS dan keyword
│       └── engine.py               # Retrieval teks/gambar dan fusion
├── vectorstore/
│   ├── qdrant_vector.py            # Ingestion PDF dan MP4
│   ├── inspect_qdrant.py           # Pemeriksaan koleksi dan metadata
│   ├── dummy_collection.py         # Pembuatan koleksi kosong
│   └── build_index.py              # Pembuatan indeks koleksi FAISS
├── evaluate/
│   ├── evaluation.py               # Konfigurasi provider evaluasi TruLens
│   ├── run_trulens_dashboard.py    # Peluncur dashboard TruLens
│   └── custom_dashboard.py         # Dashboard evaluasi Streamlit
├── data/                           # PDF, MP4, dan database evaluasi lokal
└── README.md
```

Folder `qdrant_db/` dan `output_images/` dibuat saat ingestion dijalankan. Data dan `.env` tidak disertakan dalam Git sesuai `.gitignore` saat ini.

## Persiapan lingkungan

Jalankan perintah dari direktori utama proyek. Gunakan Python 3.10 atau lebih baru sesuai sintaks kode dan kompatibilitas dependensi yang dipakai. GPU CUDA disarankan untuk pemrosesan model; Qwen menggunakan float32 jika CUDA tidak tersedia. Qwen dan BLIP dimuat saat diperlukan; embedding dan reranker dimuat saat engine pertama kali digunakan.

Contoh persiapan di PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch transformers accelerate pillow langfuse python-dotenv
python -m pip install docling sentence-transformers langchain-text-splitters qdrant-client numpy langdetect moviepy faiss-cpu
python -m pip install redis trulens-core trulens-feedback trulens-dashboard streamlit pandas "gradio>=6,<7"
```

Daftar tersebut diturunkan dari import kode; proyek belum menyediakan berkas dependensi dengan versi yang dikunci. Sesuaikan instalasi PyTorch dengan lingkungan CUDA yang digunakan. Akses unduhan model diperlukan pada pemakaian pertama.

Buat `.env` di direktori utama menggunakan nilai milik sendiri:

```dotenv
HF_TOKEN=token_hugging_face_anda
LANGFUSE_PUBLIC_KEY=public_key_anda
LANGFUSE_SECRET_KEY=secret_key_anda
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Ingestion saat ini membaca `HF_TOKEN` sebagai variabel wajib. Langfuse bersifat opsional untuk penyusunan prompt: jika dikonfigurasi, buat prompt bertipe teks bernama `main_prompt`, dengan placeholder `{{query}}` dan `{{context}}` sesuai kebutuhan. Jika tidak tersedia, aturan asisten lokal tetap digunakan.

Koneksi Redis bersifat opsional. Salin pengaturan yang diperlukan dari `.env.example` ke `.env`: gunakan `REDIS_URL` atau kombinasi `REDIS_HOST`, `REDIS_PORT`, `REDIS_USERNAME`, `REDIS_PASSWORD`, dan `REDIS_SSL`. Gunakan Redis yang mendukung pencarian vektor. Tanpa konfigurasi atau saat koneksi gagal, chat tetap berjalan tanpa memori Redis. Indeks diperiksa saat koneksi pertama dan dibuat hanya jika belum ada; indeks yang tersedia tidak dihapus. Memori memiliki TTL 24 jam. Antarmuka menggunakan ID sesi terpisah untuk setiap percakapan.

## Menjalankan modul yang tersedia

### Ingestion dan pemeriksaan data

Letakkan PDF dan MP4 dalam `data/`, lalu jalankan secara berurutan:

```powershell
python -m vectorstore.qdrant_vector
python -m vectorstore.inspect_qdrant
```

Ingestion membuat koleksi yang belum tersedia dan memeriksa kesesuaian dimensi koleksi yang sudah ada. Nama file yang dikenal mengikuti pemetaan `document_metadata` dalam skrip; PDF lain masuk ke `waste_reports`, sedangkan MP4 masuk ke `waste_videos`. Gambar mandiri belum dipindai sebagai input ingestion; jalur gambar saat ini berasal dari PDF dan frame video.

Metadata meliputi nama dan judul dokumen, file sumber, halaman, bagian, bahasa, jenis chunk, serta waktu untuk frame video. PDF hasil scan memerlukan penyesuaian OCR sebelum teksnya dapat diekstrak dengan baik.

### Menggunakan fungsi model

Contoh berikut memakai konteks yang disediakan pemanggil, belum melakukan retrieval otomatis:

```python
from app.ai_config import build_messages, generate_answer

context = "Panduan kompos, halaman 2: Pisahkan sisa makanan dari plastik sebelum pengomposan."
messages = build_messages(
    query="Apa yang perlu dipisahkan sebelum membuat kompos?",
    context=context,
    chat_history=[],
    redis_memories=[],
)
answer = generate_answer(messages)
print(answer)
```

`describe_image(image_path)` menghasilkan caption gambar. `generate_answer_stream(messages)` menyediakan keluaran bertahap melalui async iterator. Riwayat dibatasi sampai 12 pesan pengguna/asisten, dengan maksimal 300 karakter per pesan yang disisipkan ke prompt. Memori Redis harus dicari dan diteruskan oleh pemanggil; `build_messages()` tidak mengambilnya secara otomatis.

### Dashboard evaluasi

Jika database evaluasi beserta skema TruLens sudah tersedia, jalankan salah satu dashboard:

```powershell
python -m evaluate.run_trulens_dashboard
```

Peluncur TruLens menggunakan port `8506` dan database `data/trulens_eval.sqlite`. Alternatif dashboard khusus:

```powershell
python -m streamlit run evaluate/custom_dashboard.py
```

Dashboard khusus masih memerlukan perbaikan pembacaan feedback sebelum digunakan sebagai laporan evaluasi. Provider lokal pada `evaluate/evaluation.py` memanggil Qwen untuk evaluasi; kompatibilitas dashboard perlu diperiksa terhadap versi TruLens yang digunakan.

## Antarmuka

Jalankan antarmuka dari root proyek:

```powershell
python app/interface.py
```

Antarmuka dapat dibuka sebelum model dan data disiapkan. Untuk jawaban berbasis referensi, jalankan ingestion dan bangun indeks routing terlebih dahulu:

```powershell
python -m vectorstore.qdrant_vector
python -m vectorstore.build_index
```

Hentikan aplikasi sebelum ingestion atau diagnostik Qdrant karena penyimpanan lokal tidak dapat dibuka beberapa proses bersamaan. File gambar yang ditampilkan berasal dari `output_images/`; unggahan pengguna dibatasi ke PNG, JPG, JPEG, atau WEBP, maksimal 10 MB per file.

Panduan setiap skrip diagnostik tersedia di [scripts/README.md](scripts/README.md).

Jawaban bergantung pada kualitas dan kelengkapan referensi yang dimasukkan. Deskripsi visual merupakan perkiraan; identifikasi jenis atau bahaya limbah memerlukan informasi pendukung yang memadai.
