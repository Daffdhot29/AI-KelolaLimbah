# AI KelolaLimbah

AI KelolaLimbah adalah proyek asisten AI berbahasa Indonesia untuk membantu pengguna memahami pengelolaan sampah dan limbah. Sistem dirancang menggunakan Retrieval-Augmented Generation (RAG) agar jawaban mengacu pada dokumen, gambar, dan video yang tersedia dalam basis pengetahuan.

Topik yang dituju meliputi pemilahan sampah, pengurangan limbah, daur ulang, pengomposan, pengolahan limbah, serta penelusuran laporan, panduan, penelitian, dan regulasi. Riwayat percakapan dan memori digunakan untuk menjaga kesinambungan tanya jawab, sementara Langfuse dan TruLens disiapkan untuk observabilitas serta evaluasi jawaban.

## Status proyek

Backend jawaban default memakai Qwen GGUF Q4_K_M resmi dari Hugging Face melalui server lokal llama.cpp.
Lihat [panduan instalasi, konfigurasi, pengujian, dan troubleshooting](#qwen-dari-hugging-face-dengan-gguf-4-bit)
sebelum menjalankan interface. Server model perlu dijalankan terpisah.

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

Jalankan perintah dari direktori utama proyek. Gunakan Python 3.10 atau lebih baru sesuai sintaks kode dan kompatibilitas dependensi yang dipakai. Backend jawaban default memakai Qwen GGUF melalui llama.cpp pada CPU. Jika memilih backend Transformers, Qwen menggunakan float32 ketika CUDA tidak tersedia. GPU CUDA dapat digunakan untuk model pendukung sesuai kompatibilitas dependensi. Qwen dan BLIP dimuat saat diperlukan; embedding dan reranker dimuat saat engine pertama kali digunakan.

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

## Qwen dari Hugging Face dengan GGUF 4-bit

Panduan Windows untuk menjalankan Qwen lokal pada komputer RAM 16 GB dengan CPU.
Model jawaban berasal dari repositori resmi [Qwen/Qwen2.5-3B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF), file `qwen2.5-3b-instruct-q4_k_m.gguf`.
Runtime yang menjalankannya adalah llama.cpp. Tidak perlu Ollama atau API cloud.

### Mengapa diubah

Kode sebelumnya memuat Qwen 3B memakai Transformers float32 ketika CUDA tidak tersedia.
Bobot saja membutuhkan kira-kira 12 GB, belum termasuk konteks, cache generasi, embedding,
reranker, BLIP, sistem operasi, dan aplikasi lain. Log pengguna menunjukkan offload ke disk
diikuti `Segmentation fault`. Tekanan memori adalah indikasi kuat, tetapi log itu belum
membuktikan penyebab crash native secara pasti.

GGUF Q4_K_M menyimpan bobot dalam format terkuantisasi sekitar 2 GB. RAM saat inferensi
lebih besar daripada ukuran file dan bergantung pada panjang konteks. Quantization dapat
mengubah kualitas jawaban; ukur kembali pada pertanyaan dan sumber proyek.
Layanan model dipisahkan dari proses Gradio agar Qwen tidak dimuat sebagai float32 di Python.
Transformers tetap dipakai untuk embedding, reranker dan BLIP.

### Instalasi

Jalankan dari folder utama proyek menggunakan environment Python aplikasi yang sudah ada:

```powershell
python -m pip install -r requirements-gguf.txt
winget install llama.cpp
```

Tutup dan buka kembali terminal jika `llama-server` belum dikenali di PATH.
Alternatif: unduh paket CPU Windows x64 dari [rilis resmi llama.cpp](https://github.com/ggml-org/llama.cpp/releases)
dan ekstrak seluruh paket (termasuk DLL) ke `.runtime/llama-cpp/`, sehingga
`.runtime/llama-cpp/llama-server.exe` tersedia. Sesuaikan arsitektur dengan komputer;
paket x64 ditujukan untuk Windows Intel/AMD 64-bit. Folder `.runtime/` diabaikan Git.

Tidak perlu memasang `llama-cpp-python`, mengompilasi binding Python, atau mengunduh ulang
model Transformers yang lama. File GGUF berbeda dari bobot Transformers sehingga
download awal GGUF tetap diperlukan. Cache lama tidak dihapus oleh perubahan ini.

Tambahkan atau sesuaikan baris berikut dalam `.env` (jangan menimpa token dan konfigurasi lain):

```dotenv
LLM_BACKEND=llama_cpp
LLM_BASE_URL=http://127.0.0.1:18080/v1
LLM_SERVER_MODEL=kelola-qwen
LLM_MAX_NEW_TOKENS=256
LLM_TIMEOUT_SECONDS=180
```

Nilai itu juga menjadi default jika variabel belum diisi. Klien HTTP tambahan memakai
`httpx` dan mendukung jawaban biasa untuk evaluasi serta streaming untuk interface.
Tidak ada fallback otomatis yang diam-diam memuat Qwen float32 ketika server tidak aktif.

### Menjalankan dan mencoba

Terminal pertama:

```powershell
python -m scripts.run_gguf_server
```

Launcher memakai GGUF di `.runtime/models/` jika tersedia. Jika belum, llama.cpp
mengunduh file yang sama dari Hugging Face dan menyimpannya di cache runtime.
Tunggu proses download dan pemuatan selesai; jangan kirim pertanyaan saat server masih memuat.
Server hanya mendengarkan pada `127.0.0.1:18080`, memakai CPU, satu slot generasi,
dan konteks 4096 token untuk membatasi konsumsi memori. Cache prompt RAM dinonaktifkan.

Port 8080 ditolak Windows (`WinError 10013`) pada mesin pengujian, sehingga default
dipilih 18080. Jika port tersebut juga tidak tersedia, gunakan `--port 18081` dan
sesuaikan `LLM_BASE_URL` di `.env` menjadi `http://127.0.0.1:18081/v1`.

Coba model secara terpisah dari Redis, router, dan Qdrant di terminal kedua:

```powershell
python -c "from app.gguf_backend import generate_answer; print(generate_answer([{'role':'user','content':'Jawab singkat dalam bahasa Indonesia: apa itu kompos?'}]))"
```

Setelah model menghasilkan jawaban, jalankan interface dari terminal kedua:

```powershell
python -m app.interface
```

Buka `http://127.0.0.1:7860`. Biarkan terminal server dan interface tetap berjalan.
Untuk restart interface, tekan Ctrl+C di terminal interface lalu jalankan ulang perintahnya.
Server model dapat tetap berjalan sehingga model tidak perlu dimuat ulang. Untuk menghentikan
semuanya, tekan Ctrl+C di masing-masing terminal.

Jangan jalankan inspect atau ingestion bersamaan dengan interface karena database Qdrant
masih memakai mode lokal dengan satu pemegang lock.

### Konfigurasi dan batas

- `core/config.py`: default backend `llama_cpp`, kandidat retrieval 10 per pencarian,
  dan hasil akhir 5 untuk mengurangi beban reranking dan konteks. Dimensi embedding tidak berubah;
  tidak perlu melakukan ingestion ulang karena perubahan backend jawaban.
- `app/ai_config.py`: fungsi jawaban dan streaming diarahkan ke client GGUF. BLIP dan penyusunan prompt tetap tersedia.
- `app/gguf_backend.py`: request chat, parsing streaming SSE, timeout, deteksi stream terputus,
  serta pesan error jika server belum aktif. Request lokal mengabaikan proxy dari environment.
- `LLM_MAX_NEW_TOKENS` membatasi output, bukan total input. Batas konteks server mencakup
  instruksi, referensi, memori, riwayat, pertanyaan, serta output.

Jika prompt terlalu panjang, server dapat menolak request. Klien menampilkan error dan log
server menjadi acuan; kode tidak memangkas sumber secara diam-diam. Kurangi jumlah/panjang
referensi dan riwayat terlebih dahulu. Jika RAM masih cukup, naikkan konteks secara terukur:

```powershell
python -m scripts.run_gguf_server --ctx-size 8192
```

Jika respons terlalu lambat, bandingkan waktu token pertama dan kecepatan token berikutnya,
pantau RAM/CPU, dan coba `--threads 4`. Waktu timeout 180 detik adalah batas menunggu respons
atau data berikutnya, bukan jaminan durasi total generasi. CPU tidak dijamin memberi respons
secepat GPU. Pemuatan reranker dan model gambar masih bisa memakan RAM di proses Python.

Error Redis `KeyError: 0`, penolakan router untuk query relevan, dan prompt Langfuse 404
adalah masalah terpisah. Backend baru tidak memperbaiki parsing Redis atau pemilihan koleksi.
Jika router tidak memilih referensi, model tetap tidak boleh mengarang sumber hukum.

Backend lama dapat dipilih dengan `LLM_BACKEND=transformers`, tetapi Qwen float32 tetap
memiliki kebutuhan memori besar; pilihan ini bukan solusi crash di mesin yang sama.

### Validasi

Hasil uji implementasi pada mesin ini (CPU, RAM total sekitar 16 GB):

- Model resmi berhasil diunduh dan SHA256 cocok dengan metadata Hugging Face:
  `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`.
- Empat tes kontrak backend lulus.
- Uji nyata melalui `app.ai_config.generate_answer()` menghasilkan jawaban dalam 10,61 detik.
- Uji `generate_answer_stream()` menghasilkan 37 potongan teks; potongan pertama sekitar
  1,95 detik dan selesai dalam 7,43 detik. Batas output uji adalah 64 token.
- RSS proses `llama-server.exe` sesudah uji sekitar 3338 MiB. Ini bukan pemakaian RAM
  seluruh aplikasi RAG atau pengukuran puncak memori.
- Bobot Qwen Transformers tidak dimuat dalam proses Python. Server uji dihentikan setelah selesai.

Pengukuran memakai dua pertanyaan pendek tentang kompos dan contoh sampah organik.
Hasil tersebut memverifikasi bahwa jalur jawaban dan streaming berjalan, bukan evaluasi
akurasi jawaban, latensi seluruh RAG, atau jaminan kecepatan pada pertanyaan lain.
Integrasi penuh dengan retrieval, gambar, dan Redis belum diuji ulang pada perubahan ini.

```powershell
python -m unittest scripts.test_gguf_backend
```

Tes kontrak memakai server tiruan untuk memeriksa payload, jawaban, streaming Unicode,
koneksi gagal, status HTTP, dan stream terputus. Tes ini tidak membuktikan kualitas atau
kinerja model asli. Gunakan uji jawaban terpisah di atas untuk memverifikasi inferensi nyata,
lalu uji interface dengan referensi dan sesi Redis.

### Dokumentasi resmi

- [Model resmi Qwen GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF)
- [File Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/blob/main/qwen2.5-3b-instruct-q4_k_m.gguf)
- [Konsep quantization](https://huggingface.co/docs/transformers/quantization/overview)
- [Instalasi llama.cpp Windows](https://github.com/ggml-org/llama.cpp/blob/master/docs/install.md)
- [Server llama.cpp dan API chat](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- [Perilaku offload CPU/disk Accelerate](https://huggingface.co/docs/accelerate/concept_guides/big_model_inference)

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

Permintaan teks diperiksa topiknya sebelum retrieval. Permintaan di luar pengelolaan
sampah dan limbah, termasuk pembuatan kode program bertema limbah, ditolak langsung.
Salam dijawab singkat; pertanyaan lanjutan diperiksa memakai empat pesan terakhir.
Pemeriksaan memakai satu panggilan tambahan ke model dan masih dapat salah klasifikasi.
Unggahan tanpa teks tetap mengikuti alur analisis gambar yang tersedia.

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

Panduan setiap skrip diagnostik tersedia di bagian [Diagnostik AI KelolaLimbah](#diagnostik-ai-kelolalimbah).

Jawaban bergantung pada kualitas dan kelengkapan referensi yang dimasukkan. Deskripsi visual merupakan perkiraan; identifikasi jenis atau bahaya limbah memerlukan informasi pendukung yang memadai.

## Diagnostik AI KelolaLimbah

Jalankan dari root proyek. Semua CLI menyediakan `--help`, tidak menjalankan pemeriksaan saat diimpor, dan mengembalikan kode keluar bukan nol jika pemeriksaan gagal. Berkas `test_*.py` merupakan CLI integrasi.

| Perintah | Pemeriksaan dan kebutuhan |
| --- | --- |
| `python -m scripts.test_router` | Kandidat koleksi dari FAISS; memerlukan indeks dan model routing. |
| `python -m scripts.test_retrieval --query "Cara membuat kompos"` | Event pipeline dan konteks Qdrant; konteks kosong dinyatakan gagal. `--role guest` memeriksa penolakan akses. |
| `python -m scripts.test_clip --image gambar.png` | Embedding gambar 512 dimensi, finite; tanpa `--image` memakai gambar sintetis sementara. Memerlukan backend embedding. |
| `python -m scripts.test_llm_vision --image gambar.png --stream` | BLIP, penyusunan konteks, dan jawaban Qwen. Gambar bersifat opsional. |
| `python -m scripts.test_complete_pipeline --generate` | Routing, retrieval, penolakan Guest, lalu generasi Qwen. Tanpa `--generate`, hanya tahap retrieval dan akses yang diuji. |
| `python -m scripts.test_qdrant_vector` | Koleksi lokal, named vector `text`/`image`, dimensi 384/512, dan keberadaan data. Tidak membuat database baru. |
| `python -m scripts.test_sqlite` | Integritas SQLite dan jumlah baris tabel secara read-only; tidak membuat file kosong jika database belum ada. |
| `python -m scripts.test_redis_memory --stats` | Jumlah memori Redis dari konfigurasi proyek; tidak menampilkan isi percakapan atau kredensial. |

Siapkan indeks dengan `python -m vectorstore.build_index` dan data dengan `python -m vectorstore.qdrant_vector`. Model dapat diunduh pada pemeriksaan integrasi pertama. Hentikan aplikasi sebelum membuka penyimpanan Qdrant lokal dari proses diagnostik.

Redis memakai `REDIS_URL` atau `REDIS_HOST` beserta pengaturan terkait dari `.env.example`. Penghapusan memori hanya dijalankan secara eksplisit dengan `python -m scripts.test_redis_memory --clear USER_ID --yes`; wildcard pada user ID ditolak. Antarmuka menyimpan user ID sebagai `peran_idSesi`, bukan hanya nama peran.
