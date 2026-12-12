"""Uji routing, retrieval, dan generasi jawaban; tidak mengubah memori pengguna."""
import argparse
import asyncio
from scripts.test_retrieval import check_pipeline


async def main():
    cli = argparse.ArgumentParser(description='uji pipeline lengkap')
    cli.add_argument('--query', default='Bagaimana cara mengolah sampah organik menjadi kompos?')
    cli.add_argument('--generate', action='store_true', help='Jalankan Qwen setelah retrieval')
    args = cli.parse_args()
    from core.retrieval.router import get_router
    from core.retrieval.engine import get_engine
    candidates = get_router().get_top_collections(args.query)
    if not candidates:
        raise AssertionError('Tidak ditemukan koleksi kandidat')
    print('Koleksi:', ', '.join(c['name'] for c in candidates))
    final = await check_pipeline(get_engine(), args.query)
    await check_pipeline(get_engine(), args.query, 'guest')
    if args.generate:
        from app.ai_config import build_messages, generate_answer_stream
        messages = build_messages(args.query, final['context'])
        answer = ''
        async for chunk in generate_answer_stream(messages):
            answer += chunk
            print(chunk, end='', flush=True)
        print()
        if not answer.strip():
            raise AssertionError('Jawaban model kosong')
    print('LULUS: seluruh tahap yang dipilih.')


if __name__ == '__main__':
    asyncio.run(main())
