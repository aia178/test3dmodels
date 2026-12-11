"""Local runner to execute Phase 1/2/3 scripts on Colab GPU with automatic chunked upload/download.

Usage:
  experiments/ext/colabenv/Scripts/python.exe experiments/run_colab_1208.py phase1 [--keep-alive] [--reuse-session]
  experiments/ext/colabenv/Scripts/python.exe experiments/run_colab_1208.py exec <script.py> [--reuse-session] [--keep-alive]
  experiments/ext/colabenv/Scripts/python.exe experiments/run_colab_1208.py stop
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COLAB_EXE = REPO / "experiments" / "ext" / "colabenv" / "Scripts" / "colab.exe"
READY_DIR = REPO / "experiments" / "out" / "colab_ready"
OUT_DIR = REPO / "experiments" / "out" / "user_sample_1208"
DATA_DIR = REPO / "experiments" / "data" / "user_sample_1208"
SESSION = "roomfit-1208"
CHUNK_BYTES = 4 * 1024 * 1024


def run_colab(args: list[str], check: bool = True, capture: bool = False, timeout: int | None = 240, retries: int = 2) -> subprocess.CompletedProcess:
    cmd = [str(COLAB_EXE), *args]
    last_res = None
    for attempt in range(retries):
        print(">>>", " ".join(["colab", *args]), flush=True)
        res = subprocess.run(cmd, capture_output=capture, text=True, timeout=timeout)
        last_res = res
        if res.returncode == 0 or not check or attempt + 1 >= retries:
            break
        import time as _t
        print(f"Transient error (rc={res.returncode}), retrying in 4s...", flush=True)
        _t.sleep(4)
    if check and last_res.returncode != 0:
        if capture and last_res.stderr:
            print(last_res.stderr.strip(), flush=True)
        raise RuntimeError(f"colab {' '.join(args)} failed with exit code {last_res.returncode}")
    return last_res


def exec_code(code: str, timeout: int = 120, capture: bool = False) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as td:
        script = Path(td) / "cmd.py"
        script.write_text(code, encoding="utf-8")
        return run_colab(["exec", "-s", SESSION, "--timeout", str(timeout), "-f", str(script)], capture=capture, timeout=timeout + 30)


def upload_chunked(local_path: Path, remote_path: str) -> None:
    size = local_path.stat().st_size
    if size <= CHUNK_BYTES:
        run_colab(["upload", "-s", SESSION, str(local_path), remote_path], timeout=120)
        return
    data = local_path.read_bytes()
    n_parts = (len(data) + CHUNK_BYTES - 1) // CHUNK_BYTES
    print(f"Chunked upload {local_path.name} ({size/1024**2:.1f}MB -> {n_parts} parts)", flush=True)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for i in range(n_parts):
            part = tdp / f"{local_path.name}.part{i:03d}"
            part.write_bytes(data[i * CHUNK_BYTES : (i + 1) * CHUNK_BYTES])
            run_colab(["upload", "-s", SESSION, str(part), f"/content/_parts/{part.name}"], timeout=120)
    join_code = (
        f"from pathlib import Path\n"
        f"pdir = Path('/content/_parts')\n"
        f"out = Path({remote_path!r})\n"
        f"with out.open('wb') as f:\n"
        f"    for i in range({n_parts}):\n"
        f"        part = pdir / f'{local_path.name}.part{{i:03d}}'\n"
        f"        f.write(part.read_bytes())\n"
        f"        part.unlink()\n"
        f"print('Assembled', out, out.stat().st_size, flush=True)\n"
    )
    exec_code(join_code, timeout=60)


def download_remote_dir(remote_dir: str, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    probe = (
        "import json\n"
        "from pathlib import Path\n"
        f"out = Path({remote_dir!r})\n"
        "dl = Path('/content/_dlparts'); dl.mkdir(exist_ok=True)\n"
        f"cs = {CHUNK_BYTES}\n"
        "manifest = {}\n"
        "if out.is_dir():\n"
        "    for p in sorted(out.iterdir()):\n"
        "        if not p.is_file(): continue\n"
        "        sz = p.stat().st_size\n"
        "        if sz <= 6 * 1024 * 1024:\n"
        "            manifest[p.name] = {'mode': 'direct', 'size': sz}\n"
        "        else:\n"
        "            data = p.read_bytes()\n"
        "            n = (len(data) + cs - 1) // cs\n"
        "            for i in range(n):\n"
        "                (dl / f'{p.name}.part{i:03d}').write_bytes(data[i*cs:(i+1)*cs])\n"
        "            manifest[p.name] = {'mode': 'chunked', 'parts': n, 'size': sz}\n"
        "print('MANIFEST_JSON:' + json.dumps(manifest), flush=True)\n"
    )
    res = exec_code(probe, timeout=120, capture=True)
    manifest = {}
    for line in (res.stdout or "").splitlines():
        if "MANIFEST_JSON:" in line:
            manifest = json.loads(line.split("MANIFEST_JSON:", 1)[1].strip())
            break
    print(f"Remote {remote_dir} manifest: {manifest}", flush=True)
    for fname, info in manifest.items():
        local_p = local_dir / fname
        if info["mode"] == "direct":
            run_colab(["download", "-s", SESSION, f"{remote_dir}/{fname}", str(local_p)], check=False, timeout=120)
        else:
            parts_n = int(info["parts"])
            print(f"Chunked download {fname} ({info['size']/1024**2:.1f}MB -> {parts_n} parts)", flush=True)
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                with local_p.open("wb") as wf:
                    for i in range(parts_n):
                        lp = tdp / f"{fname}.part{i:03d}"
                        run_colab(["download", "-s", SESSION, f"/content/_dlparts/{lp.name}", str(lp)], timeout=120)
                        wf.write(lp.read_bytes())


def ensure_archives() -> tuple[Path, Path]:
    READY_DIR.mkdir(parents=True, exist_ok=True)
    repo_zip = READY_DIR / "roomfit_repo.zip"
    with zipfile.ZipFile(repo_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for py in sorted((REPO / "server" / "roomfit").glob("*.py")):
            zf.write(py, arcname=f"server/roomfit/{py.name}")
        for name in ("__init__.py", "gpu_pipeline.py", "colab_server.py"):
            p = REPO / "colab" / name
            if p.is_file():
                zf.write(p, arcname=f"colab/{name}")

    sample_zip = READY_DIR / "user_sample_1208.zip"
    with zipfile.ZipFile(sample_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for f in sorted(DATA_DIR.iterdir()):
            if f.is_file():
                zf.write(f, arcname=f.name)
    return repo_zip, sample_zip


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] == "stop":
        run_colab(["stop", "-s", SESSION], check=False, timeout=60)
        run_colab(["usage"], check=False, timeout=60)
        return

    cmd_mode = args[0]
    keep_alive = "--keep-alive" in args
    reuse = "--reuse-session" in args
    gpu_candidates = ["T4", "L4", "A100"]
    remote_out = "/content/out_1208"
    for a in args:
        if a.startswith("--gpu="):
            gpu_candidates = [a.split("=", 1)[1]]
        elif a.startswith("--remote-out="):
            remote_out = a.split("=", 1)[1]

    if cmd_mode == "phase1":
        script_path = REPO / "experiments" / "user_room_1208_phase1.py"
    elif cmd_mode == "exec":
        script_path = Path(args[1]).resolve()
    else:
        raise ValueError(f"Unknown mode: {cmd_mode}")

    repo_zip, sample_zip = ensure_archives()
    print(f"Archives: repo={repo_zip.stat().st_size/1024:.1f}KB, sample={sample_zip.stat().st_size/1024**2:.2f}MB", flush=True)

    if not reuse:
        allocated = None
        for gpu in gpu_candidates:
            res = run_colab(["new", "-s", SESSION, "--gpu", gpu], check=False, timeout=240)
            if res.returncode == 0:
                allocated = gpu
                break
        if allocated is None:
            raise RuntimeError(f"Could not allocate GPU from {gpu_candidates}")
        print(f"Allocated Colab GPU: {allocated}", flush=True)

    try:
        exec_code("from pathlib import Path; Path('/content/_parts').mkdir(exist_ok=True)", timeout=60)
        upload_chunked(repo_zip, "/content/roomfit_repo.zip")
        chk = exec_code(
            "from pathlib import Path; p=Path('/content/user_sample_1208.zip'); print('SZ:', p.stat().st_size if p.is_file() else 0)",
            timeout=60,
            capture=True,
        )
        remote_sz = 0
        for line in (chk.stdout or "").splitlines():
            if line.startswith("SZ:"):
                remote_sz = int(line.split("SZ:", 1)[1].strip())
        if remote_sz != sample_zip.stat().st_size:
            upload_chunked(sample_zip, "/content/user_sample_1208.zip")

        run_colab(["exec", "-s", SESSION, "--timeout", "900", "-f", str(script_path)], timeout=1020)
        download_remote_dir(remote_out, OUT_DIR)
    finally:
        if not keep_alive:
            print("=== Stopping Colab GPU session to protect compute units ===", flush=True)
            run_colab(["stop", "-s", SESSION], check=False, timeout=60)
            run_colab(["usage"], check=False, timeout=60)


if __name__ == "__main__":
    main()
