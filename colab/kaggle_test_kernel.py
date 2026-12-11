"""RoomFit Kaggle GPU Test Kernel (T4 / P100).

Runs the 100% commercial-safe Gated Hybrid Global BA + Per-View Log-Ratio Depth Alignment
+ 1.5cm Open3D TSDF Mesh (`mesh.glb`) pipeline on real RoomFit captures:
  1. `home_1012` (13 real smartphone photos)
  2. `captures_1021/20261021_100455` (real vivo V2453A Android ARCore capture)

Outputs saved to `/kaggle/working/`:
  - `kaggle_gpu_report.json`
  - `home_1012_gpu.roomfit.json`, `home_1012_mesh.glb`, `home_1012_bundle.zip`, `preview_home_1012.png`
  - `arcore_100455_gpu.roomfit.json`, `arcore_100455_mesh.glb`, `arcore_100455_bundle.zip`, `preview_arcore_100455.png`
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
INPUT_ROOT = Path("/kaggle/input")


def find_input_file(name: str) -> Path | None:
    for p in INPUT_ROOT.rglob(name):
        if p.is_file():
            return p
    return None


def setup_env() -> dict:
    import torch

    print("=== Environment Check ===", flush=True)
    print(f"Python: {sys.version}", flush=True)
    print(f"PyTorch: {torch.__version__} | CUDA avail: {torch.cuda.is_available()} | CUDA ver: {torch.version.cuda}", flush=True)
    gpu_info = {"cuda": bool(torch.cuda.is_available()), "gpu": "CPU", "vram_gb": 0.0, "capability": None}
    if torch.cuda.is_available():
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
    else:
        print("WARNING: CUDA GPU not detected!", flush=True)

    # Fast preflight: fail in 2 seconds instead of 200s pip retry if GPU or Internet is disabled
    import socket
    dns_ok = False
    try:
        socket.getaddrinfo("pypi.org", 443)
        dns_ok = True
    except Exception as e:
        print(f"PREFLIGHT DNS FAILED (pypi.org): {e}", flush=True)
    if not gpu_info["cuda"] or not dns_ok:
        raise RuntimeError(
            f"Kaggle preflight failed: cuda={gpu_info['cuda']}, internet_dns={dns_ok}. "
            "Verify Kaggle Phone Verification and GPU/Internet settings on this kernel."
        )

    print("\n=== Installing commercial-safe dependencies (preserving Kaggle CUDA PyTorch) ===", flush=True)
    t0 = time.time()
    # Install deps without clobbering preinstalled torch/torchvision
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
    # Install LightGlue & MapAnything with --no-deps so Kaggle's CUDA torch is never overwritten
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/cvg/LightGlue.git"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/facebookresearch/map-anything.git"], check=True)
    # Optional DA3-BASE (Apache-2.0) for >24 views or fast_da3 mode
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"], check=False)

    print(f"Install finished in {time.time() - t0:.1f}s", flush=True)
    # Verify torch CUDA still intact
    import torch as _t
    print(f"Post-install PyTorch: {_t.__version__} | CUDA: {_t.cuda.is_available()}", flush=True)
    gpu_info["sec_install"] = round(time.time() - t0, 1)
    return gpu_info


def render_preview(job_dir: Path, room: dict, out_png: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig = plt.figure(figsize=(12, 5.5), dpi=140)
    # Left: 2D Top-down outline + cloud
    ax1 = fig.add_subplot(1, 2, 1)
    cloud_p = job_dir / "cloud.bin"
    if cloud_p.is_file():
        raw_b = cloud_p.read_bytes()
        n = len(raw_b) // 15
        if n > 0:
            arr = np.frombuffer(raw_b[: n * 15], dtype=np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]))
            band = (arr["y"] >= 0.25) & (arr["y"] <= 1.6)
            sub = arr[band]
            if len(sub) > 40000:
                sub = sub[:: max(1, len(sub) // 40000)]
            cols = np.stack([sub["r"], sub["g"], sub["b"]], axis=1) / 255.0
            ax1.scatter(sub["x"], sub["z"], c=cols, s=1.0, alpha=0.65)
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
            step = max(1, len(verts) // 35000)
            ax2.scatter(verts[::step, 0], verts[::step, 2], verts[::step, 1], c=None if vcols is None else vcols[::step], s=0.8, alpha=0.8)
            ax2.set_title(f"3D TSDF Mesh ({len(geom.faces):,} tris)")
            plotted_mesh = True
        except Exception as exc:
            print(f"Mesh preview fallback: {exc}", flush=True)
    if not plotted_mesh and cloud_p.is_file():
        raw_b = cloud_p.read_bytes()
        n = len(raw_b) // 15
        arr = np.frombuffer(raw_b[: n * 15], dtype=np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]))
        step = max(1, len(arr) // 30000)
        sub = arr[::step]
        cols = np.stack([sub["r"], sub["g"], sub["b"]], axis=1) / 255.0
        ax2.scatter(sub["x"], sub["z"], sub["y"], c=cols, s=0.8, alpha=0.7)
        ax2.set_title("3D Point Cloud")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Z")
    ax2.set_zlabel("Y (up)")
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
    report: dict = {"status": "started", "runs": {}}
    try:
        gpu_info = setup_env()
        report["gpu_info"] = gpu_info

        # Locate repo code (handles both auto-extracted Kaggle datasets and zip files)
        repo_dir = WORK / "repo"
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        repo_dir.mkdir(parents=True)
        code_zip = find_input_file("code.zip")
        if code_zip is not None:
            with zipfile.ZipFile(code_zip) as zf:
                zf.extractall(repo_dir)
        else:
            gp = find_input_file("gpu_pipeline.py")
            if gp is None:
                raise FileNotFoundError(f"Neither code.zip nor gpu_pipeline.py found under {INPUT_ROOT}")
            # gp is .../colab/gpu_pipeline.py -> parent.parent is repo root
            src_root = gp.parent.parent
            shutil.copytree(src_root / "colab", repo_dir / "colab", dirs_exist_ok=True)
            shutil.copytree(src_root / "server", repo_dir / "server", dirs_exist_ok=True)
        sys.path.insert(0, str(repo_dir))
        sys.path.insert(0, str(repo_dir / "server"))

        from colab.gpu_pipeline import (
            export_roomfit_json,
            package_bundle_zip,
            reconstruct_capture_zip,
            reconstruct_photos,
        )

        # --- Run 1: home_1012 (13 real smartphone photos) ---
        home_photos: list[Path] = []
        home_zip = find_input_file("home_1012.zip")
        if home_zip is not None:
            home_in = WORK / "in_home_1012"
            home_in.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(home_zip) as zf:
                zf.extractall(home_in)
            home_photos = sorted([p for p in home_in.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic"}])
        else:
            for d in INPUT_ROOT.rglob("home_1012"):
                if d.is_dir():
                    home_photos = sorted([p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic"}])
                    if home_photos:
                        break
        if home_photos:
            print(f"\n=== Run 1: home_1012 ({len(home_photos)} real smartphone photos) ===", flush=True)
            job_dir = WORK / "job_home_1012"
            t0 = time.time()
            room = reconstruct_photos(home_photos, job_dir, mode="auto")
            dt = time.time() - t0
            summary = summarize_room(room, job_dir, dt)
            report["runs"]["home_1012"] = summary
            print("home_1012 summary:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
            package_bundle_zip(job_dir, WORK / "home_1012_bundle.zip")
            export_roomfit_json(job_dir, "自宅テスト (Kaggle GPU)", WORK / "home_1012_gpu.roomfit.json")
            if (job_dir / "mesh.glb").is_file():
                shutil.copy2(job_dir / "mesh.glb", WORK / "home_1012_mesh.glb")
            render_preview(job_dir, room, WORK / "preview_home_1012.png", "home_1012 (Kaggle GPU)")

        # --- Run 2: captures_1021/20261021_100455 (real vivo ARCore capture) ---
        cap_zip = find_input_file("capture_100455.zip")
        if cap_zip is None:
            sess = find_input_file("session.json")
            if sess is not None:
                cap_zip = WORK / "repacked_capture_100455.zip"
                with zipfile.ZipFile(cap_zip, "w", compression=zipfile.ZIP_STORED) as zf:
                    for f in sorted(sess.parent.iterdir()):
                        if f.is_file():
                            zf.write(f, arcname=f.name)
        if cap_zip is not None:
            print("\n=== Run 2: captures_1021/100455 (real vivo ARCore capture) ===", flush=True)
            job_dir2 = WORK / "job_arcore_100455"
            t0 = time.time()
            room2 = reconstruct_capture_zip(cap_zip, job_dir2, mode="auto")
            dt2 = time.time() - t0
            summary2 = summarize_room(room2, job_dir2, dt2)
            report["runs"]["arcore_100455"] = summary2
            print("arcore_100455 summary:", json.dumps(summary2, ensure_ascii=False, indent=2), flush=True)
            package_bundle_zip(job_dir2, WORK / "arcore_100455_bundle.zip")
            export_roomfit_json(job_dir2, "ARCore実機 (Kaggle GPU)", WORK / "arcore_100455_gpu.roomfit.json")
            if (job_dir2 / "mesh.glb").is_file():
                shutil.copy2(job_dir2 / "mesh.glb", WORK / "arcore_100455_mesh.glb")
            render_preview(job_dir2, room2, WORK / "preview_arcore_100455.png", "arcore_100455 (Kaggle GPU)")

        # Clean temporary working subdirs so Kaggle output stays clean and fast to download
        for tmp in ("repo", "in_home_1012", "job_home_1012", "job_arcore_100455", "repacked_capture_100455.zip"):
            p = WORK / tmp
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.is_file():
                p.unlink(missing_ok=True)

        report["status"] = "succeeded"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        print("ERROR:", report["traceback"], flush=True)
        raise
    finally:
        (WORK / "kaggle_gpu_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n=== Final Report Written ===", flush=True)


if __name__ == "__main__":
    main()
