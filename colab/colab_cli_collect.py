"""Wait for an already-running Colab GPU session (`roomfit-gpu`) to finish,
download all outputs from `/content/out/`, and stop the session to save compute units.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colab_cli_run import COLAB_EXE, OUT_DIR, SESSION, download_maybe_chunked, run_colab


def main() -> None:
    keep_alive = "--keep-alive" in sys.argv[1:]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Waiting for remote Colab GPU session '{SESSION}' to finish...", flush=True)
    t0 = time.time()
    for _ in range(120):  # up to 30 min
        st = subprocess.run([str(COLAB_EXE), "status", "-s", SESSION], capture_output=True, text=True)
        out_ls = subprocess.run([str(COLAB_EXE), "ls", "-s", SESSION, "/content/out"], capture_output=True, text=True)
        elapsed = int(time.time() - t0)
        st_line = (st.stdout or "").strip().splitlines()[0] if (st.stdout or "").strip() else st.stderr.strip()
        out_files = [l.strip() for l in (out_ls.stdout or "").splitlines() if l.strip()]
        print(f"[{elapsed}s] {st_line} | /content/out: {out_files}", flush=True)
        if "colab_gpu_report.json" in out_files or "status: idle" in (st.stdout or "").lower():
            break
        time.sleep(15)

    try:
        files = [
            "colab_gpu_report.json",
            "preview_home_1012.png",
            "preview_arcore_100455.png",
            "home_1012_mesh.glb",
            "arcore_100455_mesh.glb",
            "home_1012_gpu.roomfit.json",
            "arcore_100455_gpu.roomfit.json",
            "home_1012_bundle.zip",
            "arcore_100455_bundle.zip",
        ]
        for fname in files:
            download_maybe_chunked(f"/content/out/{fname}", OUT_DIR / fname)

        rep = OUT_DIR / "colab_gpu_report.json"
        if rep.is_file():
            print("\n=== colab_gpu_report.json ===", flush=True)
            print(rep.read_text(encoding="utf-8"), flush=True)
        else:
            print("WARNING: colab_gpu_report.json not found in /content/out", flush=True)
    finally:
        if not keep_alive:
            print("\n=== Stopping Colab GPU session to save compute units ===", flush=True)
            run_colab(["stop", "-s", SESSION], check=False)
            run_colab(["usage"], check=False)


if __name__ == "__main__":
    main()
