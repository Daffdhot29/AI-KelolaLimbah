"""Uji embedding CLIP. Gambar sintetis hanya untuk pemeriksaan dimensi."""
import argparse
import asyncio


async def main():
    cli = argparse.ArgumentParser(description='uji embedding gambar')
    cli.add_argument('--image', help='Gambar sampah/limbah; default gambar sintetis sementara')
    args = cli.parse_args()
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from PIL import Image
    import numpy as np
    from core.retrieval.engine import get_engine
    engine = get_engine()
    with TemporaryDirectory(prefix='kelola-clip-') as directory:
        path = Path(args.image) if args.image else Path(directory) / 'sample.png'
        if not args.image:
            with Image.new('RGB', (100, 100), color='green') as image:
                image.save(path)
        if not path.is_file():
            cli.error('File gambar tidak ditemukan')
        vector = await engine.embed_image(str(path))
        if vector is None or vector.shape != (512,) or not np.isfinite(vector).all():
            raise AssertionError('Embedding CLIP harus 512 dimensi dan finite')
        print(f'Embedding gambar valid: {vector.shape}')


if __name__ == '__main__':
    asyncio.run(main())
