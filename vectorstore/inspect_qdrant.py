from pathlib import Path
from qdrant_client import QdrantClient 
from qdrant_client.models import Filter, FieldCondition, MatchValue

base_dir = Path(__file__).resolve().parent.parent
qdrant_path = base_dir / "qdrant_db"
if not qdrant_path.is_dir():
    raise SystemExit(f"Database Qdrant belum tersedia: {qdrant_path}")

client = QdrantClient(path=str(qdrant_path))

try:
    print("=" * 60)
    print("COLLECTION KELOLA SUMMARY")
    print("=" * 60)

    collections = client.get_collections().collections 

    for col in collections : 
        collection_name = col.name
        info = client.get_collection(collection_name) 

        print()
        print(f"Collection Name: {collection_name}")
        print(f"Total Data : {info.points_count}")
        vectors_config = info.config.params.vectors
        if isinstance(vectors_config, dict):
            for name, params in vectors_config.items():
                print(f"Vector {name}: size={params.size}, distance={params.distance}")
            if not {"text", "image"}.issubset(vectors_config):
                print("Named vector text/image belum lengkap untuk pipeline multimodal.")
        else:
            print("Collection menggunakan vector tanpa nama; pipeline membutuhkan text dan image.")

        all_points = []
        offset = None

        while True : 
            points, offset = client.scroll(collection_name=collection_name,limit=100, offset=offset,with_payload=True, with_vectors=False)
            all_points.extend(points)

            if offset is None : 
                break 
        doc_count = {}

        for p in all_points :
            payload = p.payload or {}
            name = str(payload.get("document_name") or "Unknown")
            doc_count[name] = doc_count.get(name,0) + 1

        print("Document : \n")

        for name in sorted(doc_count.keys()) : 
            print(f" - {name} :{doc_count[name]}")
        print()
        print("Sample Data : \n")

        for chunk_type in ["text","table","image","video"] : 
            results, _ = client.scroll(collection_name = collection_name, scroll_filter= Filter(must=[FieldCondition(key="type", match=MatchValue(value=chunk_type))]),limit=1,with_payload=True, with_vectors=False)

            if results:
                p = results[0].payload or {}
                print()
                print(f"Type : {chunk_type}")
                print(f"document_name : {p.get('document_name')}")
                print(f"document_title : {p.get('document_title')}")
                print(f"source_file : {p.get('source_file')}")
                print(f"source_path : {p.get('source_path')}")
                print(f"document_year : {p.get('document_year')}")
                print(f"Chunk_id : {p.get('chunk_id')}")
                print(f"page : {p.get('page')}")
                print(f"section : {p.get('section')}")
                print(f"language : {p.get('language')}")

                if chunk_type == "table" :
                    print(f"table_id : {p.get('table_id')}")
                    print(f"headers : {p.get('headers')}")
            
                if chunk_type == "image" :
                    print(f"filename : {p.get('filename')}")
                    print(f"caption : {p.get('caption')}")
                if chunk_type == "video" :
                    print(f"filename : {p.get('filename')}")
                    print(f"caption : {p.get('caption')}")
                    print(f"timestamp_seconds : {p.get('timestamp_seconds')}")
                    print(f"duration_seconds : {p.get('duration_seconds')}")
                text_preview = str(p.get("document",""))[:120]
                print(f"content : {text_preview} ...")
        
            else : 
                print()
                print(f"Type : {chunk_type}")
                print("No data found for this type.")
        print()
        print("=" * 60)
    print("END OF COLLECTION SUMMARY")
finally:
    client.close()
