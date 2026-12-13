from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat, ConversionStatus
from docling_core.types.doc.items.node import DocItem
from docling_core.types.doc.items.table.table import TableItem
from docling_core.types.doc.items.picture.picture import PictureItem
from docling_core.types.doc.items.text import TextItem
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from PIL import Image
import numpy as np
import re
import torch
from langdetect import detect, DetectorFactory
import os
import sys
from dotenv import load_dotenv
import uuid
import argparse
from moviepy.video.io.VideoFileClip import VideoFileClip
from core.config import *

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

# Image and video frames share the "image" named vector and its encoder.
if VIDEO_FRAME_INTERVAL_SECONDS <= 0:
    raise ValueError("VIDEO_FRAME_INTERVAL_SECONDS must be positive")

load_dotenv(os.path.join(base_dir, ".env"))
HF_TOKEN = os.environ["HF_TOKEN"]
file_path = os.path.join(base_dir, "data")
file_paths = [
    os.path.join(file_path, name)
    for name in sorted(os.listdir(file_path))
    if name.lower().endswith((".pdf", ".mp4"))
    and os.path.isfile(os.path.join(file_path, name))
]
if not file_paths:
    raise ValueError(f"Tidak ada PDF/MP4 di {file_path}")

parser = argparse.ArgumentParser(description="Ingest PDF/MP4 ke Qdrant lokal")
parser.add_argument("--files", nargs="+", help="Nama file di data/ yang akan diproses")
args = parser.parse_args()
if args.files:
    missing = set(args.files) - {os.path.basename(path) for path in file_paths}
    if missing:
        parser.error(f"File tidak ditemukan: {sorted(missing)}")
    file_paths = [path for path in file_paths if os.path.basename(path) in args.files]


document_metadata: dict[str, tuple[str, str, str | None]] = {
    "9789241548564_eng.pdf": ("Safe management of wastes from health-care activities, Second edition", "waste_guides", "2014"),
    "CHAPTER 1.pdf": ("IPCC: Biological Treatment of Solid Waste", "waste_guides", "2006"),
    "food_waste_index_report_2024.pdf": ("Food Waste Index Report 2024", "waste_reports", "2024"),
    "global_waste_management_outlook_2024.pdf": ("Global Waste Management Outlook 2024", "waste_reports", "2024"),
    "Microsoft Word - V2_Ch2_Stationary_Combustion_Final.doc.pdf": ("IPCC: Stationary Combustion", "waste_guides", "2006"),
    "panduan_membuat_kompos1.pdf": ("Panduan Cara Membuat Kompos di Compost Bag", "waste_guides", None),
    "pp81-2012bt.pdf": ("PP Nomor 81 Tahun 2012: Pengelolaan Sampah Rumah Tangga dan Sampah Sejenis Sampah Rumah Tangga", "waste_regulations", "2012"),
    "UNEP-CHW.16-6-Add.3-Rev.1.English.pdf": ("Technical guidelines on the environmentally sound management of plastic wastes", "waste_guides", "2023"),
    "What a Waste 3.0.pdf": ("What a Waste 3.0: Global Snapshot of Solid Waste Management toward Circularity until 2050", "waste_reports", "2026"),
    "video.mp4": ("video", "waste_videos", None),
}
company_name = None
video_frame_interval = VIDEO_FRAME_INTERVAL_SECONDS

DetectorFactory.seed = 0


pipeline_options = PdfPipelineOptions(
    do_ocr=True,
    generate_picture_images=True,
    do_table_structure=True,
    do_code_enrichment=True,
    do_formula_enrichment=True
)

converter = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
)
device = "cuda" if torch.cuda.is_available() else "cpu"
text_model = SentenceTransformer(
    TEXT_EMBEDDING_MODEL,
    device=device,
    token=HF_TOKEN,
)
image_model = SentenceTransformer(IMAGE_EMBEDDING_MODEL, device=device, token=HF_TOKEN)
VECTOR_SIZE_TEXT = text_model.get_embedding_dimension()
VECTOR_SIZE_IMAGE = image_model.get_embedding_dimension()
if VECTOR_SIZE_TEXT is None or VECTOR_SIZE_TEXT <= 0:
    raise ValueError("Dimensi embedding teks tidak valid")
if VECTOR_SIZE_IMAGE is None or VECTOR_SIZE_IMAGE <= 0:
    raise ValueError("Dimensi embedding gambar tidak valid")

client = QdrantClient(path=str(QDRANT_PATH))
failed_files = []

try:
    for file_path in file_paths:
        try:
            file_name = os.path.basename(file_path)
            document_name = os.path.splitext(file_name)[0]
            is_video = file_name.lower().endswith(".mp4")
            document_title, collection_name, document_year = document_metadata.get(
                file_name, (document_name, COLLECTION_NAME_MAP["waste_video" if is_video else "waste_report"], None)
            )
            collection_name = COLLECTION_NAME_MAP.get(collection_name, collection_name)
            image_dir = os.path.join(base_dir, "output_images", document_name)
            os.makedirs(image_dir, exist_ok=True)
            print(f"Memproses: {file_name} => {collection_name}", flush=True)
            result = converter.convert(file_path) if not is_video else None
            if result is not None and result.status != ConversionStatus.SUCCESS:
                raise ValueError(f"Konversi dokumen tidak lengkap: {result.status}")
            doc = result.document if result is not None else None

           
            def clean_text(t):
                return re.sub(r"\s+", " ", t).strip()

            image_chunks = []      
            table_captions = {}    
            img_count = 0           
            pending_image_caption = False
            last_was_table = False  

            current_section = "unknown"

            if doc is not None:
                for item, _ in doc.iterate_items():
                    if not isinstance(item, DocItem):
                        continue
                    page = item.prov[0].page_no if item.prov else None
                    if page is None:
                        continue

                    if item.label.value in {"title", "section_header"}:
                        current_section = clean_text(getattr(item, "text", "") or "") or current_section

                    # IMAGE
                    if isinstance(item, PictureItem):
                        try:
                            img = item.get_image(doc)
                            if img is None:
                                raise ValueError(f"Gambar tidak tersedia: {item.self_ref}")
                            filename = f"{document_name}_figure_{img_count}_p{page}.png"
                            path = os.path.join(image_dir, filename)
                            abs_path = os.path.abspath(path)
                            img.save(path)

                            caption = clean_text(item.caption_text(doc))

                            image_chunks.append({
                                "content": f"[IMAGE] Page {page} | File: {filename}" + (f" | Caption: {caption}" if caption else ""),
                                "type": "image",
                                "section": current_section,
                                "page": str(page),
                                "chunk_id": -1,
                                "language": "unknown",
                                "filename": abs_path,
                                "caption": caption
                            })

                            pending_image_caption = True
                            img_count += 1
                            last_was_table = False
                        except Exception as e:
                            raise RuntimeError(f"Ekstraksi gambar gagal: {item.self_ref}") from e

                    # TABLE ITEM - capture caption from surrounding text
                    elif isinstance(item, TableItem):
                        try:
                            caption = clean_text(item.caption_text(doc))
                            if caption:
                                table_captions.setdefault(page, []).append(caption)
                            last_was_table = True
                        except Exception as e:
                            raise RuntimeError(f"Ekstraksi caption tabel gagal: {item.self_ref}") from e

                    # TEXT - detect figure/table captions
                    elif isinstance(item, TextItem) and item.text:
                        txt = clean_text(item.text)

                        if last_was_table and re.match(r"^(Table|Tabel)\s*\d+", txt, re.IGNORECASE):
                            last_was_table = False
                            continue

                        if pending_image_caption and len(txt) < 200 and re.match(r"^(Figure|Fig\.?|Gambar)\s*\d+", txt, re.IGNORECASE):
                            image_chunks[-1]["caption"] = txt
                            image_chunks[-1]["content"] += f" | Caption: {txt}"
                            pending_image_caption = False
                            continue

                        if re.match(r"^(Table|Tabel)\s*\d+", txt, re.IGNORECASE):
                            table_captions.setdefault(page, []).append(txt)
                            last_was_table = False
                            continue

                        last_was_table = False

            print(f"Images extracted: {img_count}")
            print(f"Table captions found on pages: {list(table_captions.keys())}")

            # PAGE MAP
            def build_page_map(doc):
                page_map = {} # Dictionary hasil pemetaan
                if doc is None:
                    return page_map
                for item, _ in doc.iterate_items(): 
                    if not isinstance(item, DocItem):
                        continue
                    if item.label.value in {"page_header", "page_footer"}:
                        continue
                    try:
                        prov = item.prov
                        if prov:
                            page_no = prov[0].page_no # Dapatkan nomor halaman elemen
                            text = clean_text(item.text) if isinstance(item, TextItem) and item.text else None
                            if text and page_no:
                                page_map.setdefault(text[:120], page_no) # Petakan 120 karakter awal teks ke nomor halaman
                    except:
                        continue
                return page_map

            page_map = build_page_map(doc)

            # CLEAN MARKDOWN
            docling_md = doc.export_to_markdown() if doc is not None else ""

            def clean_docling(md):
                md = re.sub(r"<!--.*?-->", "", md, flags=re.DOTALL)
                md = re.sub(r"\n{3,}", "\n\n", md)
                return md.strip()

            docling_clean = clean_docling(docling_md)

            def is_table_like(line):
                return line.strip().startswith("|") and line.strip().endswith("|")

            def extract_tables(md, table_captions_map, max_rows_per_chunk=5):
                lines = md.split("\n") + [""]  # Flush tabel terakhir pada akhir dokumen.
                table_captions_map = {page: list(caps) for page, caps in table_captions_map.items()}
                doc_tables = list(doc.tables) if doc is not None else []

                text_lines = []
                tables = []
                table = []
                current_section = "unknown"
                table_section = "unknown"
                table_id = 0

                for line in lines:
                    if re.match(r"^#{1,6}\s+", line):
                        current_section = re.sub(r"^#{1,6}\s+", "", line).strip()

                    if is_table_like(line):
                        if not table:
                            table_section = current_section or "unknown"

                        row = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip()[1:-1])]
                        if all(re.fullmatch(r":?-+:?", c) for c in row):
                            continue

                        if len(row) >= 2:
                            table.append(row)
                        continue

                    if table:
                        headers = table[0]
                        rows = table[1:] if len(table) > 1 else table
                        width = max(len(row) for row in table)
                        headers = headers + [f"column_{k + 1}" for k in range(len(headers), width)]
                        table_page = None
                        if table_id < len(doc_tables):
                            table_item = doc_tables[table_id]
                            table_page = table_item.prov[0].page_no if table_item.prov else None

                        # find caption from table_captions_map by page
                        cap = ""
                        caps = table_captions_map.get(table_page, [])
                        if caps:
                            cap = caps.pop(0)  # consume one caption per table

                        for i in range(0, len(rows), max_rows_per_chunk):
                            chunk_rows = rows[i:i+max_rows_per_chunk]

                            content_lines = []
                            for j, r in enumerate(chunk_rows, 1):
                                kv = "; ".join([
                                    f"{headers[k]}={r[k]}"
                                    for k in range(min(len(headers), len(r)))
                                ])
                                content_lines.append(f"Row {i+j}: {kv}")

                            content_str = "\n".join(content_lines)
                            if cap:
                                content_str = f"Caption: {cap}\n{content_str}"

                            tables.append({
                                "content": content_str,
                                "page": str(table_page) if table_page is not None else "unknown",
                                "headers": headers,
                                "rows": chunk_rows,
                                "section": table_section,
                                "table_id": f"table_{table_id}_chunk_{i}",
                                "caption": cap,
                                "raw_text": " ".join([" ".join(r) for r in table])
                            })

                        table_id += 1
                        table = []

                    text_lines.append(line)

                return "\n".join(text_lines), tables

            text_md, table_chunks = extract_tables(docling_clean, table_captions)

            # SECTION INDEX
            def build_section_line_index(md):
                lines = md.split("\n") 
                indexed = []
                current_section = "unknown" 

                for idx, line in enumerate(lines):
                    # Deteksi dan simpan nama bab baru
                    if re.match(r"^#{1,6}\s+", line):
                        current_section = re.sub(r"^#{1,6}\s+", "", line).strip()

                    if line.strip():
                        indexed.append({
                            "line": line.strip(),
                            "section": current_section,
                            "idx": idx
                        })

                return indexed

            section_index = build_section_line_index(text_md)

            # LANGUAGE
            def detect_lang_line(line):
                try:
                    lang = detect(line)
                    if lang.startswith("en"):
                        return "en"
                    elif lang.startswith("id"):
                        return "id"
                except:
                    return None

            def detect_language_block(chunk):
                langs = []
                for line in chunk.split("\n"):
                    l = detect_lang_line(line)
                    if l:
                        langs.append(l)
                return max(sorted(set(langs)), key=langs.count) if langs else "unknown"

            # SPLIT
            def is_valid_chunk(text):
                return bool(text.strip())  # Pertahankan judul, pasal, dan instruksi pendek.

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50,
                separators=["\n\n", "\n", ".", " ", ""]
            )

            raw_chunks = splitter.split_text(text_md)

            def find_section_by_position(chunk, section_index):
                chunk_lines = [l.strip() for l in chunk.split("\n") if l.strip()]

                for cl in chunk_lines:
                    for item in section_index:
                        if cl in item["line"]:
                            return item["section"]

                return "unknown"

            def find_page_by_chunk(chunk, page_map):
               
                chunk = clean_text(chunk)
                if chunk in page_map:
                    return str(page_map[chunk])
                for snippet, page_no in page_map.items():
                    if len(snippet) >= 30 and snippet in chunk: 
                        return str(page_no) 
                matches = {page_no for snippet, page_no in page_map.items()
                           if len(chunk) >= 30 and chunk in snippet}
                if len(matches) == 1:
                    return str(matches.pop())
                return "unknown" 

            # BUILD CHUNKS
            chunks = []
            chunk_id = 0

            for chunk in raw_chunks:
                if not is_valid_chunk(chunk):
                    continue

                section = find_section_by_position(chunk, section_index)
                page = find_page_by_chunk(chunk, page_map)

                chunks.append({
                    "content": chunk.strip(),
                    "type": "text",
                    "section": section,
                    "page": page,
                    "chunk_id": chunk_id,
                    "language": detect_language_block(chunk)
                })
                chunk_id += 1

            for t in table_chunks:
                chunks.append({
                    "content": f"[TABLE]\n{t['content']}",
                    "type": "table",
                    "section": t["section"],
                    "page": t["page"],
                    "chunk_id": chunk_id,
                    "language": detect_language_block(t["content"]),
                    "headers": t["headers"],
                    "rows": t["rows"],
                    "table_id": t["table_id"],
                    "caption": t["caption"]
                })
                chunk_id += 1

            if is_video:
                with VideoFileClip(file_path, audio=False) as clip:
                    if not clip.duration or clip.duration <= 0:
                        raise ValueError(f"Durasi video tidak valid: {file_name}")
                    for idx, timestamp in enumerate(np.arange(0, clip.duration, video_frame_interval)):
                        filename = f"{document_name}_frame_{idx:06d}.png"
                        path = os.path.abspath(os.path.join(image_dir, filename))
                        Image.fromarray(clip.get_frame(float(timestamp))).save(path)
                        image_chunks.append({
                            "content": f"[VIDEO FRAME] {file_name} | Timestamp: {timestamp:g} seconds",
                            "type": "video", "section": "video", "page": "unknown",
                            "language": "unknown", "filename": path, "caption": "",
                            "timestamp_seconds": float(timestamp), "duration_seconds": float(clip.duration),
                        })
                img_count = len(image_chunks)

            for image_chunk in image_chunks:
                image_chunk["chunk_id"] = chunk_id
                chunks.append(image_chunk)
                chunk_id += 1

            print("TOTAL CHUNKS:", len(chunks))
      

            # ENCODE TEXT CHUNKS (text + table)
            text_chunks = [c for c in chunks if c["type"] in ("text", "table")]
            img_only_chunks = [c for c in chunks if c["type"] in ("image", "video")]

            text_inputs = [
                f"Section: {c['section']}\nLanguage: {c['language']}\nContent:\n{c['content']}"
                for c in text_chunks
            ]

            text_embeddings: np.ndarray = np.asarray(text_model.encode(
                text_inputs,
                batch_size=32,
                convert_to_numpy=True,
                normalize_embeddings=True
            ), dtype=np.float32) if text_inputs else np.empty((0, VECTOR_SIZE_TEXT), dtype=np.float32)

            # ENCODE IMAGE CHUNKS
            image_pil_list = []

            try:
                for c in img_only_chunks:
                    path = c["filename"]
                    try:
                        with Image.open(path) as source_image:
                            pil_img = source_image.convert("RGB")
                        image_pil_list.append(pil_img)
                    except Exception as e:
                        raise RuntimeError(f"Pembacaan gambar gagal: {c['filename']}") from e

                image_embeddings_raw: np.ndarray = np.asarray(image_model.encode(
                    image_pil_list,
                    batch_size=16,
                    convert_to_numpy=True,
                    normalize_embeddings=True
                ), dtype=np.float32) if image_pil_list else np.empty((0, VECTOR_SIZE_IMAGE), dtype=np.float32)
            finally:
                for pil_img in image_pil_list:
                    pil_img.close()

         
            img_caption_inputs = [
                f"Title: {document_title}\nCaption: {c.get('caption', '')}\nContent: {c['content']}"
                for c in img_only_chunks
            ]
            img_caption_embeddings: np.ndarray = np.asarray(text_model.encode(
                img_caption_inputs,
                batch_size=32,
                convert_to_numpy=True,
                normalize_embeddings=True
            ), dtype=np.float32) if img_caption_inputs else np.empty((0, VECTOR_SIZE_TEXT), dtype=np.float32)

            if text_embeddings.shape != (len(text_chunks), VECTOR_SIZE_TEXT):
                raise ValueError("Dimensi/jumlah embedding teks tidak sesuai")
            if img_caption_embeddings.shape != (len(img_only_chunks), VECTOR_SIZE_TEXT):
                raise ValueError("Dimensi/jumlah embedding caption tidak sesuai")
            if image_embeddings_raw.shape != (len(img_only_chunks), VECTOR_SIZE_IMAGE):
                raise ValueError("Dimensi/jumlah embedding gambar tidak sesuai")

            # QDRANT
            collections = [col.name for col in client.get_collections().collections]

            if collection_name not in collections:
                client.create_collection(
                    collection_name=collection_name,
                    vectors_config={
                        "text": VectorParams(size=VECTOR_SIZE_TEXT, distance=Distance.COSINE),
                        "image": VectorParams(size=VECTOR_SIZE_IMAGE, distance=Distance.COSINE),
                    }
                )

            else:
                vectors_config = client.get_collection(collection_name).config.params.vectors
                for name, size in {"text": VECTOR_SIZE_TEXT, "image": VECTOR_SIZE_IMAGE}.items():
                    if not isinstance(vectors_config, dict) or name not in vectors_config:
                        raise ValueError(f"Collection {collection_name} tidak memiliki named vector {name}; collection dipertahankan")
                    if vectors_config[name].size != size or vectors_config[name].distance != Distance.COSINE:
                        raise ValueError(f"Konfigurasi vector {name} pada {collection_name} tidak sesuai; collection dipertahankan")

            points: list[PointStruct] = []

            # text / table chunks
            for i, c in enumerate(text_chunks):
                payload = {
                    "document": c["content"],
                    "document_name": document_name,
                    "document_title": document_title,
                    "source_file": file_name,
                    "source_path": os.path.abspath(file_path),
                    "company_name": company_name,
                    "document_year": document_year,
                    "type": c["type"],
                    "page": c["page"],
                    "section": c["section"],
                    "language": c["language"],
                    "chunk_id": c["chunk_id"],
                    "table_id": c.get("table_id", ""),
                    "caption": c.get("caption", ""),
                    "headers": str(c.get("headers", "")),
                    "rows": str(c.get("rows", "")),
                    "filename": ""
                }

               
                points.append(
                    PointStruct(
                        id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{os.path.relpath(file_path, base_dir).replace(os.sep, chr(47))}:{c['type']}:{c['chunk_id']}")),
                        vector={
                            "text": text_embeddings[i].tolist(),
                            "image": [0.0] * VECTOR_SIZE_IMAGE
                        },
                        payload=payload
                    )
                )

            # image chunks
            for idx, c in enumerate(img_only_chunks):
                payload = {
                    "document": c["content"],
                    "document_name": document_name,
                    "document_title": document_title,
                    "source_file": file_name,
                    "source_path": os.path.abspath(file_path),
                    "company_name": company_name,
                    "document_year": document_year,
                    "type": c["type"],
                    "page": c["page"],
                    "section": c["section"],
                    "language": c["language"],
                    "chunk_id": c["chunk_id"],
                    "table_id": "",
                    "caption": c.get("caption", ""),
                    "headers": "",
                    "rows": "",
                    "filename": c.get("filename", "")
                }

                if c["type"] == "video":
                    payload["timestamp_seconds"] = c["timestamp_seconds"]
                    payload["duration_seconds"] = c["duration_seconds"]
                img_vec = image_embeddings_raw[idx].tolist()

                points.append(
                    PointStruct(
                        id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{os.path.relpath(file_path, base_dir).replace(os.sep, chr(47))}:{c['type']}:{c['chunk_id']}")),
                        vector={
                            "text": img_caption_embeddings[idx].tolist(),
                            "image": img_vec
                        },
                        payload=payload
                    )
                )

            for start in range(0, len(points), 64):
                client.upsert(
                    collection_name=collection_name,
                    points=points[start:start + 64],
                    wait=True,
                )

            print("DONE SAFE UPSERT")
            print(f"Text/table points: {len(text_chunks)}")
            print(f"Image points: {len(img_only_chunks)}")
            print(f"Total points: {len(points)}")

        except Exception as e:
            failed_files.append(file_name)
            print(f"Gagal memproses {file_name}: {e}", flush=True)
finally:
    client.close()

if failed_files:
    print(f"File gagal: {', '.join(failed_files)}", flush=True)
    sys.exit(1)
