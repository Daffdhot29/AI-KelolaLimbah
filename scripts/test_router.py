"""Uji routing koleksi KelolaLimbah, tanpa menjalankan retrieval."""
import argparse


def main():
    cli = argparse.ArgumentParser(description='uji router koleksi')
    cli.add_argument('--query', default='Panduan memilah sampah organik dan membuat kompos')
    cli.add_argument('--top-k', type=int, default=3)
    args = cli.parse_args()
    if args.top_k < 1:
        cli.error('--top-k harus positif')
    from core.retrieval.router import get_router
    from core.config import COLLECTION_NAME_MAP
    candidates = get_router().get_top_collections(args.query, top_k=args.top_k)
    if not candidates:
        raise AssertionError('Router tidak menghasilkan kandidat')
    for candidate in candidates:
        if candidate['name'] not in COLLECTION_NAME_MAP:
            raise AssertionError('Koleksi tidak dikenal')
        print(f"{candidate['name']}: {candidate['score']:.4f} ({candidate['routing_method']})")


if __name__ == '__main__':
    main()
