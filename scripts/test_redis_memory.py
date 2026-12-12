"""Periksa memori Redis; konfigurasi dibaca dari .env oleh modul proyek."""
import re
import argparse


def valid_user(value):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', value):
        raise ValueError('User ID hanya boleh berisi huruf, angka, garis bawah, dan tanda minus')
    return value


def clear_user(client, user_id):
    valid_user(user_id)
    keys = list(client.scan_iter(match=f'memory:{user_id}:*', count=200))
    removed = client.delete(*keys) if keys else 0
    print(f'{removed} memori dihapus untuk user yang dipilih.')


def main():
    cli = argparse.ArgumentParser(description='diagnostik memori Redis')
    cli.add_argument('--user', type=valid_user, help='User ID atau ID sesi untuk difilter')
    cli.add_argument('--stats', action='store_true', help='Tampilkan jumlah entri saja')
    cli.add_argument('--clear', type=valid_user, help='Hapus memori user tertentu')
    cli.add_argument('--yes', action='store_true', help='Konfirmasi penghapusan dengan --clear')
    args = cli.parse_args()
    if args.clear and not args.yes:
        cli.error('Penghapusan memerlukan --clear USER_ID --yes')
    from core.memory.memory_redis import get_Redis
    client = get_Redis()
    if client is None:
        raise ConnectionError('Atur REDIS_URL atau REDIS_HOST dalam .env')
    if args.clear:
        clear_user(client, args.clear)
        return
    pattern = f'memory:{args.user}:*' if args.user else 'memory:*'
    count = 0
    for key in client.scan_iter(match=pattern, count=200):
        count += 1
        if not args.stats:
            print(f"{key.decode('utf-8', errors='replace') if isinstance(key, bytes) else key}: TTL={client.ttl(key)}s")
    print(f'Total memori: {count}')


if __name__ == '__main__':
    main()
