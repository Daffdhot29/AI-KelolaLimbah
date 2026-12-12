"""Diagnostik SQLite read-only, mendukung nama tabel TruLens yang berubah."""
import sqlite3
from pathlib import Path
import argparse

DB_PATH = Path(__file__).resolve().parents[1] / 'data' / 'trulens_eval.sqlite'


def check_db(path=DB_PATH):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError('Database evaluasi belum tersedia')
    connection = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
    try:
        integrity = connection.execute('PRAGMA quick_check').fetchone()[0]
        if integrity != 'ok':
            raise AssertionError('Integritas database gagal')
        tables = connection.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
        if not tables:
            raise AssertionError('Database belum memiliki tabel')
        for (name,) in tables:
            quoted = '"' + name.replace('"', '""') + '"'
            count = connection.execute(f'SELECT COUNT(*) FROM {quoted}').fetchone()[0]
            print(f'{name}: {count} baris')
        print('LULUS: integritas SQLite valid.')
    finally:
        connection.close()


def main():
    cli = argparse.ArgumentParser(description='periksa database evaluasi SQLite (read-only)')
    cli.add_argument('--path', default=str(DB_PATH))
    args = cli.parse_args()
    check_db(args.path)


if __name__ == '__main__':
    main()
