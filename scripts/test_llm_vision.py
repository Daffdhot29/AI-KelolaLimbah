"""Uji BLIP dan Qwen dengan pertanyaan pengelolaan limbah."""
import argparse
import asyncio


async def main():
    cli = argparse.ArgumentParser(description='uji model teks dan visual')
    cli.add_argument('--image', help='Gambar limbah untuk diuji dengan BLIP')
    cli.add_argument('--stream', action='store_true', help='Gunakan keluaran bertahap')
    args = cli.parse_args()
    from pathlib import Path
    if args.image and not Path(args.image).is_file():
        cli.error('File gambar tidak ditemukan')
    from app.ai_config import build_messages, generate_answer, generate_answer_stream
    messages = build_messages('Bagaimana memilah sampah organik sebelum pengomposan?',
                              'Panduan uji: Pisahkan plastik dan logam dari sisa makanan sebelum pengomposan.',
                              query_images=[args.image] if args.image else [])
    if args.stream:
        parts = []
        async for chunk in generate_answer_stream(messages):
            parts.append(chunk)
            print(chunk, end='', flush=True)
        answer = ''.join(parts)
        print()
    else:
        answer = generate_answer(messages)
        print(answer)
    if not answer.strip():
        raise AssertionError('Model tidak menghasilkan jawaban')


if __name__ == '__main__':
    asyncio.run(main())
