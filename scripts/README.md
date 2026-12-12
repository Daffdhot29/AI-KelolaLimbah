# Diagnostik AI KelolaLimbah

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
