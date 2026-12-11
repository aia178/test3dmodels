"""Push RoomFit code + real test data to a PRIVATE Kaggle Dataset & GPU Kernel,
wait for GPU completion, and download all 3D mesh & benchmark outputs locally.

Usage:
    experiments/ext/kaggleenv/Scripts/python.exe colab/kaggle_push_and_run.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KAGGLE_EXE = REPO / "experiments" / "ext" / "kaggleenv" / "Scripts" / "kaggle.exe"
STAGE = REPO / "experiments" / "out" / "kaggle_stage"
OUT_DIR = REPO / "experiments" / "out" / "kaggle_gpu_test"

DATASET_SLUG = "roomfit-gpu-test-data"
KERNEL_SLUG = "roomfit-gpu-run"


def _kaggle_env() -> tuple[str, dict[str, str]]:
    kj_path = Path.home() / ".kaggle" / "kaggle.json"
    if not kj_path.is_file():
        raise FileNotFoundError(f"Kaggle credentials not found at {kj_path}")
    data = json.loads(kj_path.read_text(encoding="utf-8"))
    username = str(data["username"]).strip()
    key = str(data["key"]).strip()
    env = os.environ.copy()
    env["KAGGLE_USERNAME"] = username
    if key.startswith("KGAT_"):
        env["KAGGLE_API_TOKEN"] = key
    else:
        env["KAGGLE_KEY"] = key
    return username, env


def _run_kaggle(args: list[str], env: dict[str, str], check: bool = True) -> subprocess.CompletedProcess:
    cmd = [str(KAGGLE_EXE), *args]
    print(">>>", " ".join(["kaggle", *args]), flush=True)
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.stdout.strip():
        print(res.stdout.strip(), flush=True)
    if res.stderr.strip():
        print(res.stderr.strip(), flush=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} failed with exit code {res.returncode}")
    return res


def stage_dataset(slug_user: str) -> Path:
    ds_dir = STAGE / "dataset"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    ds_dir.mkdir(parents=True)

    # 1. code.zip (server/roomfit/*.py + colab/__init__.py + colab/gpu_pipeline.py)
    with zipfile.ZipFile(ds_dir / "code.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for py in sorted((REPO / "server" / "roomfit").glob("*.py")):
            zf.write(py, arcname=f"server/roomfit/{py.name}")
        for name in ("__init__.py", "gpu_pipeline.py"):
            p = REPO / "colab" / name
            if p.is_file():
                zf.write(p, arcname=f"colab/{name}")

    # 2. home_1012.zip (13 real smartphone photos)
    home_photos_dir = REPO / "experiments" / "data" / "home_1012" / "photos"
    if home_photos_dir.is_dir():
        with zipfile.ZipFile(ds_dir / "home_1012.zip", "w", compression=zipfile.ZIP_STORED) as zf:
            for img in sorted(home_photos_dir.iterdir()):
                if img.is_file() and img.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic"}:
                    zf.write(img, arcname=img.name)

    # 3. capture_100455.zip (real vivo ARCore capture)
    cap_dir = REPO / "experiments" / "ext" / "captures_1021" / "20261021_100455"
    if cap_dir.is_dir():
        with zipfile.ZipFile(ds_dir / "capture_100455.zip", "w", compression=zipfile.ZIP_STORED) as zf:
            for f in sorted(cap_dir.iterdir()):
                if f.is_file():
                    zf.write(f, arcname=f.name)

    meta = {
        "title": "RoomFit GPU Test Data (Private)",
        "id": f"{slug_user}/{DATASET_SLUG}",
        "licenses": [{"name": "other"}],
    }
    (ds_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sizes = {p.name: f"{p.stat().st_size / (1024**2):.2f} MB" for p in sorted(ds_dir.iterdir())}
    print(f"Staged private dataset ({slug_user}/{DATASET_SLUG}): {sizes}", flush=True)
    return ds_dir


def stage_kernel(slug_user: str) -> Path:
    kn_dir = STAGE / "kernel"
    if kn_dir.exists():
        shutil.rmtree(kn_dir)
    kn_dir.mkdir(parents=True)
    code_text = (REPO / "colab" / "kaggle_test_kernel.py").read_text(encoding="utf-8")
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": code_text.splitlines(keepends=True),
            }
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    (kn_dir / "roomfit_gpu_run.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = {
        "id": f"{slug_user}/{KERNEL_SLUG}",
        "title": "RoomFit GPU Run",
        "code_file": "roomfit_gpu_run.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{slug_user}/{DATASET_SLUG}"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (kn_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return kn_dir


def main() -> None:
    kernel_only = "--kernel-only" in sys.argv[1:]
    username, env = _kaggle_env()
    slug_user = username.lower()
    ds_ref = f"{slug_user}/{DATASET_SLUG}"
    kn_ref = f"{slug_user}/{KERNEL_SLUG}"
    print(f"Authenticated user: {username} (slug: {slug_user})", flush=True)

    if not kernel_only:
        ds_dir = stage_dataset(slug_user)

        # Check if dataset already exists -> version or create (strictly PRIVATE, never --public!)
        st = _run_kaggle(["datasets", "status", ds_ref], env, check=False)
        if st.returncode == 0 and ("ready" in st.stdout.lower() or "pending" in st.stdout.lower()):
            _run_kaggle(["datasets", "version", "-p", str(ds_dir), "-m", "Update RoomFit code & test captures", "--dir-mode", "zip"], env)
        else:
            _run_kaggle(["datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], env)

        print("Waiting for private Kaggle dataset to become ready...", flush=True)
        for _ in range(30):
            st = _run_kaggle(["datasets", "status", ds_ref], env, check=False)
            if "ready" in st.stdout.lower():
                break
            time.sleep(5)

    kn_dir = stage_kernel(slug_user)
    _run_kaggle(["kernels", "push", "-p", str(kn_dir), "--accelerator", "NvidiaTeslaT4"], env)

    print(f"\nKernel {kn_ref} pushed with GPU=True! Polling status...", flush=True)
    final_status = "unknown"
    t0 = time.time()
    for _ in range(90):  # up to ~30 min
        time.sleep(20)
        st = _run_kaggle(["kernels", "status", kn_ref], env, check=False)
        out_l = (st.stdout + "\n" + st.stderr).lower()
        elapsed = int(time.time() - t0)
        print(f"[{elapsed}s] status check done", flush=True)
        if "complete" in out_l:
            final_status = "complete"
            break
        if "error" in out_l or "cancel" in out_l:
            final_status = "error"
            break

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _run_kaggle(["kernels", "output", kn_ref, "-p", str(OUT_DIR)], env, check=False)
    print(f"\nFinished with status={final_status}. Downloaded outputs to {OUT_DIR}:", flush=True)
    for p in sorted(OUT_DIR.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(OUT_DIR)} ({p.stat().st_size / (1024**2):.2f} MB)", flush=True)

    rep_p = OUT_DIR / "kaggle_gpu_report.json"
    if rep_p.is_file():
        print("\n=== kaggle_gpu_report.json ===", flush=True)
        print(rep_p.read_text(encoding="utf-8"), flush=True)
    if final_status != "complete":
        sys.exit(1)


if __name__ == "__main__":
    main()
