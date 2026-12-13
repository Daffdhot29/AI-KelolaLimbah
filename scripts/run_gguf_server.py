"""Run official llama.cpp with the official Hugging Face Qwen GGUF model."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--threads", type=int, default=max(1, min(8, (os.cpu_count() or 4) // 2)))
    args = parser.parse_args()
    if args.ctx_size <= 256 or args.threads < 1:
        parser.error("ctx-size harus > 256 dan threads harus >= 1")
    if not 1 <= args.port <= 65535:
        parser.error("port harus antara 1 dan 65535")
    portable = ROOT / ".runtime/llama-cpp/llama-server.exe"
    executable = str(portable) if portable.is_file() else shutil.which("llama-server")
    if not executable:
        raise SystemExit("llama-server belum tersedia. Instal: winget install llama.cpp. Lihat README.md")
    model = ROOT / ".runtime/models/qwen2.5-3b-instruct-q4_k_m.gguf"
    model_args = ["-m", str(model)] if model.is_file() else [
        "-hf", "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "-hff", "qwen2.5-3b-instruct-q4_k_m.gguf",
    ]
    command = [
        executable, *model_args, "--alias", "kelola-qwen",
        "--host", "127.0.0.1", "--port", str(args.port),
        "-c", str(args.ctx_size), "-t", str(args.threads),
        "-ngl", "0", "-np", "1", "-b", "256", "-ub", "128", "--cache-ram", "0",
    ]
    print("Menjalankan Qwen GGUF Q4_K_M (CPU). Tunggu server siap sebelum membuka interface.", flush=True)
    try:
        return subprocess.call(command, cwd=ROOT)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
