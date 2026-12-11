import os 
import subprocess
import sys

from trulens.core import TruSession
from trulens.core.database.connector.default import DefaultDBConnector 
from trulens.dashboard.run import run_dashboard

_BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_DB_PATH  = os.path.join(_BASE_DIR, "data", "trulens_eval.sqlite")

if __name__ == "__main__":
    print(f"Menyiapkan TruLens Dashboard...")
    print(f"Menggunakan Data: {_DB_PATH}")
    
    try:
        connector = DefaultDBConnector(database_url=f"sqlite:///{_DB_PATH}")
        session = TruSession(connector=connector)
    except Exception as e:
        print(f"Gagal menghubungkan ke database: {e}")
        sys.exit(1)

    print(f"Membuka dashboard di port 8506...\n")
    
    try:
        proc = run_dashboard(session=session, port=8506)
        if not isinstance(proc, subprocess.Popen):
            raise TypeError("TruLens tidak mengembalikan proses subprocess.Popen.")

        proc.wait()
    except KeyboardInterrupt:
        print("\nDashboard dihentikan oleh user.")
    except Exception as e:
        print(f"\nTerjadi kesalahan: {e}")
