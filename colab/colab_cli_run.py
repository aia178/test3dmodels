"""Automate RoomFit GPU benchmark on a live Google Colab CLI GPU session (L4/T4/A100).

Uses `-f <temp.py>` for all `colab exec` calls (never stdin, which can hang on Windows),
4MB chunked upload/download over colab-cli, runs `colab_gpu_benchmark.py` on Colab GPU,
downloads 3D meshes (`mesh.glb`), `.roomfit.json`, preview PNGs, and `colab_gpu_report.json`,
then ALWAYS stops the Colab session in `finally` to protect compute units (unless `--keep-alive`).
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COLAB_EXE = REPO / "experiments" / "ext" / "colabenv" / "Scripts" / "colab.exe"
READY_DIR = REPO / "experiments" / "out" / "colab_ready"
OUT_DIR = REPO / "experiments" / "out" / "colab_gpu_test"
SESSION = "roomfit-gpu"
CHUNK_BYTES = 4 * 1024 * 1024  # 4 MB per chunk


def run_colab(
    args: list[str],
    check: bool = True,
    capture: bool = False,
    timeout: int | None = 180,
) -> subprocess.CompletedProcess:
    cmd = [str(COLAB_EXE), *args]
    print(">>>", " ".join(["colab", *args]), flush=True)
    res = subprocess.run(cmd, capture_output=capture, text=True, timeout=timeout)
    if check and res.returncode != 0:
        if capture and res.stderr:
            print(res.stderr.strip(), flush=True)
        raise RuntimeError(f"colab {' '.join(args)} failed with exit code {res.returncode}")
    return res


def exec_code(code: str, timeout: int = 120, capture: bool = False) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as td:
        script = Path(td) / "cmd.py"
        script.write_text(code, encoding="utf-8")
        return run_colab(
            ["exec", "-s", SESSION, "--timeout", str(timeout), "-f", str(script)],
            capture=capture,
            timeout=timeout + 30,
        )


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


def download_all_outputs() -> None:
    # Probe all files in /content/out in ONE fast exec call
    probe = (
        "import json\n"
        "from pathlib import Path\n"
        "out = Path('/content/out')\n"
        "dl = Path('/content/_dlparts'); dl.mkdir(exist_ok=True)\n"
        f"cs = {CHUNK_BYTES}\n"
        "manifest = {}\n"
        "if out.is_dir():\n"
        "    for p in sorted(out.iterdir()):\n"
        "        if not p.is_file(): continue\n"
        "        sz = p.stat().st_size\n"
        "        if sz <= 8 * 1024 * 1024:\n"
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
    import json
    manifest = {}
    for line in (res.stdout or "").splitlines():
        if "MANIFEST_JSON:" in line:
            manifest = json.loads(line.split("MANIFEST_JSON:", 1)[1].strip())
            break
    print(f"Remote /content/out manifest: {manifest}", flush=True)
    for fname, info in manifest.items():
        local_p = OUT_DIR / fname
        if info["mode"] == "direct":
            run_colab(["download", "-s", SESSION, f"/content/out/{fname}", str(local_p)], check=False, timeout=120)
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


def ensure_archives() -> tuple[Path, Path, Path]:
    READY_DIR.mkdir(parents=True, exist_ok=True)
    repo_zip = READY_DIR / "roomfit_repo.zip"
    with zipfile.ZipFile(repo_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for py in sorted((REPO / "server" / "roomfit").glob("*.py")):
            zf.write(py, arcname=f"server/roomfit/{py.name}")
        for name in ("__init__.py", "gpu_pipeline.py", "colab_server.py"):
            p = REPO / "colab" / name
            if p.is_file():
                zf.write(p, arcname=f"colab/{name}")

    home_zip = READY_DIR / "home_1012.zip"
    home_dir = REPO / "experiments" / "data" / "home_1012" / "photos"
    with zipfile.ZipFile(home_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for img in sorted(home_dir.iterdir()):
            if img.is_file() and img.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic"}:
                zf.write(img, arcname=img.name)

    cap_zip = READY_DIR / "capture_100455.zip"
    cap_dir = REPO / "experiments" / "ext" / "captures_1021" / "20261021_100455"
    with zipfile.ZipFile(cap_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for f in sorted(cap_dir.iterdir()):
            if f.is_file():
                zf.write(f, arcname=f.name)
    return repo_zip, home_zip, cap_zip


def main() -> None:
    keep_alive = "--keep-alive" in sys.argv[1:]
    reuse = "--reuse-session" in sys.argv[1:]
    gpu_candidates = ["L4", "T4", "A100"]
    for arg in sys.argv[1:]:
        if arg.startswith("--gpu="):
            gpu_candidates = [arg.split("=", 1)[1]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    repo_zip, home_zip, cap_zip = ensure_archives()
    print(
        f"Prepared archives: repo={repo_zip.stat().st_size/1024:.1f}KB, "
        f"home={home_zip.stat().st_size/1024**2:.1f}MB, cap={cap_zip.stat().st_size/1024**2:.1f}MB",
        flush=True,
    )

    if reuse:
        print(f"Reusing warm Colab GPU session '{SESSION}'...", flush=True)
    else:
        allocated = None
        for gpu in gpu_candidates:
            res = run_colab(["new", "-s", SESSION, "--gpu", gpu], check=False, timeout=240)
            if res.returncode == 0:
                allocated = gpu
                break
            print(f"GPU {gpu} unavailable, trying next accelerator...", flush=True)
        if allocated is None:
            raise RuntimeError(f"Could not allocate any GPU from {gpu_candidates}")
        print(f"Allocated Colab GPU: {allocated}", flush=True)

    try:
        # Check which files already exist on remote VM
        chk = exec_code(
            "from pathlib import Path\n"
            "Path('/content/_parts').mkdir(exist_ok=True)\n"
            "for n in ('home_1012.zip', 'capture_100455.zip'):\n"
            "    p = Path('/content') / n\n"
            "    print(f'HAS:{n}:{p.stat().st_size if p.is_file() else 0}', flush=True)\n",
            timeout=60,
            capture=True,
        )
        remote_sizes: dict[str, int] = {}
        for line in (chk.stdout or "").splitlines():
            if line.startswith("HAS:"):
                _, n, sz = line.split(":", 2)
                remote_sizes[n] = int(sz)
        print("Remote existing zips:", remote_sizes, flush=True)

        # Always upload fresh 98KB repo code; upload data zips only if missing/size mismatch
        upload_chunked(repo_zip, "/content/roomfit_repo.zip")
        if remote_sizes.get("home_1012.zip") != home_zip.stat().st_size:
            upload_chunked(home_zip, "/content/home_1012.zip")
        if remote_sizes.get("capture_100455.zip") != cap_zip.stat().st_size:
            upload_chunked(cap_zip, "/content/capture_100455.zip")

        # Execute full GPU benchmark (stream output, generous 12-min timeout)
        run_colab(
            ["exec", "-s", SESSION, "--timeout", "600", "-f", str(REPO / "colab" / "colab_gpu_benchmark.py")],
            timeout=780,
        )

        # Download all generated outputs via fast manifest
        download_all_outputs()

        rep = OUT_DIR / "colab_gpu_report.json"
        if rep.is_file():
            print("\n=== colab_gpu_report.json ===", flush=True)
            print(rep.read_text(encoding="utf-8"), flush=True)
    finally:
        if not keep_alive:
            print("\n=== Stopping Colab GPU session to save compute units ===", flush=True)
            run_colab(["stop", "-s", SESSION], check=False, timeout=60)
            run_colab(["usage"], check=False, timeout=60)


if __name__ == "__main__":
    main()
