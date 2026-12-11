"""RoomFit Colab GPU End-to-End Test Script (runs on Colab L4 / A100 / T4 via colab-cli).

Runs the 100% commercial-safe Gated Hybrid Global BA + Per-View Log-Ratio Depth Alignment
+ 1.5cm Open3D TSDF Mesh (`mesh.glb`) pipeline on real RoomFit captures:
  1. `home_1012` (13 real smartphone photos)
  2. `captures_1021/20261021_100455` (real vivo V2453A Android ARCore capture)

Outputs saved to `/content/out/`:
  - `colab_gpu_report.json`
  - `home_1012_gpu.roomfit.json`, `home_1012_mesh.glb`, `home_1012_bundle.zip`, `preview_home_1012.png`
  - `arcore_100455_gpu.roomfit.json`, `arcore_100455_mesh.glb`, `arcore_100455_bundle.zip`, `preview_arcore_100455.png`
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

WORK = Path("/content/roomfit_work")
OUT = Path("/content/out")


def setup_env() -> dict:
    import torch

    print("=== Colab GPU Environment Check ===", flush=True)
    print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} ({torch.version.cuda})", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available on Colab session!")
    props = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability(0)
    gpu_info = {
        "cuda": True,
        "gpu": props.name,
        "vram_gb": round(props.total_memory / (1024 ** 3), 2),
        "capability": list(cap),
        "bf16": bool(torch.cuda.is_bf16_supported()),
    }
    print(f"GPU: {gpu_info}", flush=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], check=False)

    t0 = time.time()
    need_install = False
    for mod in ("pycolmap", "open3d", "trimesh", "lightglue", "mapanything", "pillow_heif"):
        try:
            __import__(mod)
        except Exception:
            need_install = True
            break
    if need_install:
        print("\n=== Installing commercial-safe dependencies (preserving Colab CUDA PyTorch) ===", flush=True)
        base_pkgs = [
            "pycolmap>=3.12",
            "open3d>=0.19",
            "trimesh>=4.6",
            "pillow-heif>=0.18",
            "plyfile>=1.1",
            "huggingface-hub>=0.29",
            "hydra-core>=1.3",
            "natsort>=8.4",
            "orjson>=3.10",
            "python-box>=7.0",
            "uniception==0.1.7",
            "kornia>=0.7",
            "timm>=1.0",
            "einops>=0.8",
            "safetensors>=0.4",
        ]
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *base_pkgs], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/cvg/LightGlue.git"], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/facebookresearch/map-anything.git"], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"], check=False)
    else:
        print("\n=== Dependencies already installed, skipping pip install ===", flush=True)
    gpu_info["sec_install"] = round(time.time() - t0, 1)
    print(f"Env ready in {gpu_info['sec_install']}s", flush=True)
    return gpu_info


def render_preview(job_dir: Path, room: dict, out_png: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig = plt.figure(figsize=(13, 5.8), dpi=150)
    # Left: 2D Top-down outline + cloud
    ax1 = fig.add_subplot(1, 2, 1)
    cloud_p = job_dir / "cloud.bin"
    if cloud_p.is_file():
        raw_b = cloud_p.read_bytes()
        n = len(raw_b) // 15
        if n > 0:
            arr = np.frombuffer(
                raw_b[: n * 15],
                dtype=np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]),
            )
            band = (arr["y"] >= 0.25) & (arr["y"] <= 1.6)
            sub = arr[band]
            if len(sub) > 45000:
                sub = sub[:: max(1, len(sub) // 45000)]
            cols = np.stack([sub["r"], sub["g"], sub["b"]], axis=1) / 255.0
            ax1.scatter(sub["x"], sub["z"], c=cols, s=1.0, alpha=0.7)
    outline = room.get("outline") or []
    if outline:
        xs = [p[0] for p in outline] + [outline[0][0]]
        zs = [p[1] for p in outline] + [outline[0][1]]
        ax1.plot(xs, zs, color="#e11d48", linewidth=2.0, label="Extracted Outline")
    ax1.set_aspect("equal", "box")
    ax1.set_title(f"{title} — 2D Top View")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Z (m)")
    ax1.grid(True, alpha=0.25)

    # Right: 3D view of TSDF mesh vertices (if present) else cloud
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    mesh_p = job_dir / "mesh.glb"
    plotted_mesh = False
    if mesh_p.is_file():
        try:
            import trimesh
            sc = trimesh.load(str(mesh_p))
            geom = sc if isinstance(sc, trimesh.Trimesh) else trimesh.util.concatenate(list(sc.geometry.values()))
            verts = np.asarray(geom.vertices)
            vcols = None
            if hasattr(geom.visual, "vertex_colors") and geom.visual.vertex_colors is not None and len(geom.visual.vertex_colors) == len(verts):
                vcols = np.asarray(geom.visual.vertex_colors)[:, :3] / 255.0
            step = max(1, len(verts) // 40000)
            ax2.scatter(verts[::step, 0], verts[::step, 2], verts[::step, 1], c=None if vcols is None else vcols[::step], s=0.9, alpha=0.85)
            ax2.set_title(f"3D TSDF Mesh ({len(geom.faces):,} tris)")
            plotted_mesh = True
        except Exception as exc:
            print(f"Mesh preview fallback: {exc}", flush=True)
    if not plotted_mesh and cloud_p.is_file():
        raw_b = cloud_p.read_bytes()
        n = len(raw_b) // 15
        arr = np.frombuffer(
            raw_b[: n * 15],
            dtype=np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]),
        )
        step = max(1, len(arr) // 35000)
        sub = arr[::step]
        cols = np.stack([sub["r"], sub["g"], sub["b"]], axis=1) / 255.0
        ax2.scatter(sub["x"], sub["z"], sub["y"], c=cols, s=0.8, alpha=0.7)
        ax2.set_title("3D Point Cloud")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Z (m)")
    ax2.set_zlabel("Y up (m)")
    ax2.view_init(elev=25, azim=-55)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def summarize_room(room: dict, job_dir: Path, wall_sec: float) -> dict:
    diag = room.get("diagnostics") or {}
    mesh_p = job_dir / "mesh.glb"
    cloud_p = job_dir / "cloud.bin"
    outline = room.get("outline") or []
    edge_lens = []
    for i in range(len(outline)):
        x1, z1 = outline[i]
        x2, z2 = outline[(i + 1) % len(outline)]
        edge_lens.append(round(((x2 - x1) ** 2 + (z2 - z1) ** 2) ** 0.5, 3))
    return {
        "wall_sec": round(wall_sec, 2),
        "pipeline_mode": diag.get("pipeline_mode"),
        "gpu_backend": diag.get("gpu_backend"),
        "scale_source": room.get("scale_source"),
        "ceiling_height_m": room.get("ceiling_height"),
        "n_edges": len(outline),
        "edge_lengths_m": sorted(edge_lens, reverse=True)[:8],
        "has_mesh": bool(room.get("has_mesh")),
        "mesh_mb": round(mesh_p.stat().st_size / (1024 ** 2), 2) if mesh_p.is_file() else 0.0,
        "mesh_stats": diag.get("mesh"),
        "cloud_points": (cloud_p.stat().st_size // 15) if cloud_p.is_file() else 0,
        "ba_registered": diag.get("ba_registered"),
        "ba_reproj_px": diag.get("ba_reproj_px"),
        "ba_stats": diag.get("ba_stats"),
        "capture_quality": room.get("capture_quality"),
        "wall_angle_deg": diag.get("wall_angle_deg"),
        "rectified": diag.get("rectified"),
        "n_surfaces": len((room.get("surfaces") or {}).get("walls") or []),
    }


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"status": "started", "runs": {}}
    try:
        gpu_info = setup_env()
        report["gpu_info"] = gpu_info

        # Unpack repo
        repo_zip = Path("/content/roomfit_repo.zip")
        repo_dir = WORK / "repo"
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        repo_dir.mkdir(parents=True)
        with zipfile.ZipFile(repo_zip) as zf:
            zf.extractall(repo_dir)
        sys.path.insert(0, str(repo_dir))
        sys.path.insert(0, str(repo_dir / "server"))

        from colab.gpu_pipeline import (
            export_roomfit_json,
            package_bundle_zip,
            reconstruct_capture_zip,
            reconstruct_photos,
        )

        # --- Run 1: home_1012 (13 real smartphone photos) ---
        home_zip = Path("/content/home_1012.zip")
        if home_zip.is_file():
            print("\n=== Run 1: home_1012 (13 real smartphone photos) ===", flush=True)
            home_in = WORK / "in_home_1012"
            if home_in.exists():
                shutil.rmtree(home_in)
            home_in.mkdir(parents=True)
            with zipfile.ZipFile(home_zip) as zf:
                zf.extractall(home_in)
            photos = sorted([p for p in home_in.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic"}])
            print(f"Found {len(photos)} photos", flush=True)
            job_dir = WORK / "job_home_1012"
            if job_dir.exists():
                shutil.rmtree(job_dir)
            t0 = time.time()
            room = reconstruct_photos(photos, job_dir, mode="auto")
            dt = time.time() - t0
            summary = summarize_room(room, job_dir, dt)
            report["runs"]["home_1012"] = summary
            print("home_1012 summary:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
            package_bundle_zip(job_dir, OUT / "home_1012_bundle.zip")
            export_roomfit_json(job_dir, "自宅テスト (Colab L4 GPU)", OUT / "home_1012_gpu.roomfit.json")
            if (job_dir / "mesh.glb").is_file():
                shutil.copy2(job_dir / "mesh.glb", OUT / "home_1012_mesh.glb")
            render_preview(job_dir, room, OUT / "preview_home_1012.png", "home_1012 (Colab GPU)")

        # --- Run 2: captures_1021/100455 (real vivo ARCore capture) ---
        cap_zip = Path("/content/capture_100455.zip")
        if cap_zip.is_file():
            print("\n=== Run 2: captures_1021/100455 (real vivo ARCore capture) ===", flush=True)
            job_dir2 = WORK / "job_arcore_100455"
            if job_dir2.exists():
                shutil.rmtree(job_dir2)
            t0 = time.time()
            room2 = reconstruct_capture_zip(cap_zip, job_dir2, mode="auto")
            dt2 = time.time() - t0
            summary2 = summarize_room(room2, job_dir2, dt2)
            report["runs"]["arcore_100455"] = summary2
            print("arcore_100455 summary:", json.dumps(summary2, ensure_ascii=False, indent=2), flush=True)
            package_bundle_zip(job_dir2, OUT / "arcore_100455_bundle.zip")
            export_roomfit_json(job_dir2, "ARCore実機 (Colab L4 GPU)", OUT / "arcore_100455_gpu.roomfit.json")
            if (job_dir2 / "mesh.glb").is_file():
                shutil.copy2(job_dir2 / "mesh.glb", OUT / "arcore_100455_mesh.glb")
            render_preview(job_dir2, room2, OUT / "preview_arcore_100455.png", "arcore_100455 (Colab GPU)")

        report["status"] = "succeeded"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        print("ERROR:", report["traceback"], flush=True)
        raise
    finally:
        (OUT / "colab_gpu_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n=== Final Report Written to /content/out/colab_gpu_report.json ===", flush=True)


if __name__ == "__main__":
    main()
