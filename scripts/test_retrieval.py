"""Uji retrieval teks/gambar menggunakan basis pengetahuan lokal."""
import argparse
import asyncio


async def check_pipeline(engine, query, role='user', images=None):
    final = None
    async for state in engine.pipeline(query, query_images=images or [], user_role=role):
        print(f"Langkah {state['step']}: {state['status']}")
        if state['step'] == -1:
            final = state
    if final is None:
        raise RuntimeError('Pipeline tidak menghasilkan event akhir')
    if role == 'guest':
        if not final.get('access_denied'):
            raise AssertionError('Guest harus ditolak')
    elif not final.get('context', '').strip():
        raise AssertionError('Tidak ditemukan konteks; lakukan ingestion terlebih dahulu')
    print(f"Konteks: {len(final.get('context', ''))} karakter")
    return final


async def main():
    cli = argparse.ArgumentParser(description='uji retrieval')
    cli.add_argument('--query', default='Bagaimana cara memilah sampah rumah tangga?')
    cli.add_argument('--role', choices=['admin', 'user', 'guest'], default='user')
    cli.add_argument('--image', action='append', default=[])
    args = cli.parse_args()
    from pathlib import Path
    if any(not Path(p).is_file() for p in args.image):
        cli.error('File gambar tidak ditemukan')
    from core.retrieval.engine import get_engine
    await check_pipeline(get_engine(), args.query, args.role, args.image)


if __name__ == '__main__':
    asyncio.run(main())
