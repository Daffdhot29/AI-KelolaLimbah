"""Periksa Qdrant lokal tanpa membuat basis data baru."""
import argparse
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description='periksa koleksi Qdrant')
    cli.add_argument('--path', default=str(Path(__file__).resolve().parents[1] / 'qdrant_db'))
    args = cli.parse_args()
    path = Path(args.path).resolve()
    if not (path / 'meta.json').is_file():
        cli.error('Basis data Qdrant belum tersedia; jalankan ingestion terlebih dahulu')
    from qdrant_client import QdrantClient
    from core.config import COLLECTION_NAME_MAP
    client = QdrantClient(path=str(path))
    try:
        collections = client.get_collections().collections
        if not collections:
            raise AssertionError('Tidak ada koleksi')
        populated = False
        for collection in collections:
            info = client.get_collection(collection.name)
            print(f'{collection.name}: {info.points_count} points')
            if collection.name in COLLECTION_NAME_MAP.values():
                vectors = info.config.params.vectors
                if not isinstance(vectors, dict) or not {'text', 'image'} <= vectors.keys():
                    raise AssertionError('Named vector text/image belum sesuai')
                if vectors['text'].size != 384 or vectors['image'].size != 512:
                    raise AssertionError('Dimensi embedding belum sesuai')
                populated |= bool(info.points_count)
        if not populated:
            raise AssertionError('Koleksi KelolaLimbah belum memiliki data')
    finally:
        client.close()


if __name__ == '__main__':
    main()
