"""Phase 1 Colab GPU Script: Baseline vs Next-Gen Multi-Modal Reconstruction on user_sample_1208.

Runs on Google Colab GPU (L4/A100/T4):
  0. Setup dependencies (preserving Colab CUDA PyTorch).
  1. Baseline ("Before"): run existing colab.gpu_pipeline.reconstruct_photos on the 6 still photos.
  2. Smart Video Keyframe Extraction + Portrait Multi-Tile (IMG_1707) + Automatic Person Masking (Mask R-CNN v2).
  3. Unified Multi-Modal Reconstruction:
     - MapAnything-Apache single-pass joint inference on ALL curated views (photos + tiled portrait + 360 video).
     - DA3-BASE comparison on the exact same curated views.
     - Optional Multi-Camera ALIKED+LightGlue+pycolmap BA check.
  4. Deep Geometric Diagnostics:
     - Floor plane & flatness, wall corner angle, ceiling/beam height histogram, per-view agreement,
       360-degree loop closure, height-band top-down slices, person mask verification sheet.
  5. Cache raw outputs in /content/cache_1208/ for rapid Phase 2/3 iteration!
"""
from __future__ import annotations

import gc
import json
import math
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

WORK = Path("/content/roomfit_1208")
CACHE = Path("/content/cache_1208")
OUT = Path("/content/out_1208")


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

    t0 = time.time()
    need_install = False
    for mod in ("pycolmap", "open3d", "trimesh", "lightglue", "mapanything", "pillow_heif", "xatlas"):
        try:
            __import__(mod)
        except Exception:
            need_install = True
            break
    if need_install:
        print("=== Installing commercial-safe dependencies ===", flush=True)
        base_pkgs = [
            "pycolmap>=3.12",
            "open3d>=0.19",
            "trimesh>=4.6",
            "xatlas>=0.0.9",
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
            "shapely>=2.0",
            "scikit-learn>=1.5",
        ]
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *base_pkgs], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/cvg/LightGlue.git"], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/facebookresearch/map-anything.git"], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"], check=False)
    else:
        print("=== Dependencies already installed ===", flush=True)
    gpu_info["sec_install"] = round(time.time() - t0, 1)
    print(f"Env ready in {gpu_info['sec_install']}s", flush=True)
    return gpu_info


def extract_uniform_sharp_keyframes(vid_path: Path, n_frames: int = 24) -> list[tuple[int, np.ndarray, float]]:
    """Extract n_frames uniformly spaced across cumulative visual motion+time, picking locally sharpest."""
    cap = cv2.VideoCapture(str(vid_path))
    frames: list[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    N = len(frames)
    if N == 0:
        return []

    sharp = np.zeros(N, dtype=np.float64)
    grays = []
    for i, fr in enumerate(frames):
        g = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
        grays.append(cv2.resize(g, (320, 180), interpolation=cv2.INTER_AREA))
        gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
        sharp[i] = float(np.mean(gx * gx + gy * gy))

    shifts = [0.0]
    for i in range(1, N):
        (dx, dy), resp = cv2.phaseCorrelate(grays[i - 1].astype(np.float32), grays[i].astype(np.float32))
        spd = float(np.hypot(dx, dy))
        if resp < 0.05 or spd > 40.0:
            spd = float(np.mean(np.abs(grays[i].astype(float) - grays[i - 1].astype(float)))) * 0.5
        shifts.append(spd)
    cum_m = np.cumsum(shifts)
    u = 0.5 * (cum_m / max(cum_m[-1], 1e-6)) + 0.5 * (np.arange(N) / max(N - 1, 1))

    targets = np.linspace(0.0, 1.0, n_frames)
    step = 1.0 / max(n_frames - 1, 1)
    picked: list[int] = []
    for k, t in enumerate(targets):
        if k == 0:
            # Pick sharpest among first 5 frames
            best = int(np.argmax(sharp[: min(6, N)]))
            picked.append(best)
            continue
        if k == n_frames - 1:
            best = int(N - 1 - np.argmax(sharp[max(0, N - 6) :][::-1]))
            picked.append(best)
            continue
        # Stay within middle 60% of each bin to guarantee uniform spacing & strong overlap
        lo = t - 0.30 * step
        hi = t + 0.30 * step
        cands = np.flatnonzero((u >= lo) & (u <= hi))
        if len(cands) == 0:
            cands = np.array([int(np.argmin(np.abs(u - t)))])
        best = int(cands[np.argmax(sharp[cands])])
        if picked and best <= picked[-1]:
            best = min(N - 1, picked[-1] + 1)
        picked.append(best)

    return [(fi, frames[fi], float(sharp[fi])) for fi in picked]


def detect_person_masks(images: list[np.ndarray], names: list[str], score_thresh: float = 0.45, dilate_frac: float = 0.025) -> tuple[list[np.ndarray], dict]:
    """Run torchvision Mask R-CNN ResNet50-FPN v2 (BSD-3) to mask out humans cleanly."""
    import torch
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn_v2(weights=weights).to(dev).eval()

    masks: list[np.ndarray] = []
    summary: dict[str, dict] = {}
    with torch.inference_mode():
        for img, nm in zip(images, names):
            h, w = img.shape[:2]
            ten = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().to(dev) / 255.0
            out = model([ten])[0]
            labels = out["labels"].detach().cpu().numpy()
            scores = out["scores"].detach().cpu().numpy()
            ms = out["masks"].detach().cpu().numpy()  # (N, 1, H, W)
            # Class 1 = person; also mask handbag/backpack/cell phone (27, 31, 77) overlapping person
            person_m = np.zeros((h, w), dtype=bool)
            n_det = 0
            max_sc = 0.0
            for lb, sc, m in zip(labels, scores, ms):
                if lb == 1 and sc >= score_thresh:
                    person_m |= m[0] >= 0.35
                    n_det += 1
                    max_sc = max(max_sc, float(sc))
            if person_m.any():
                # Dilate generously to catch shadows, held phone, clothing edges
                k = max(11, int(round(max(h, w) * dilate_frac)) | 1)
                kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                person_m = cv2.dilate(person_m.astype(np.uint8), kern).astype(bool)
                # Also include cell phones / handbags touching dilated person
                for lb, sc, m in zip(labels, scores, ms):
                    if lb in (27, 28, 31, 33, 77) and sc >= 0.35:
                        obj = m[0] >= 0.35
                        if (obj & person_m).any():
                            person_m |= cv2.dilate(obj.astype(np.uint8), kern).astype(bool)
            frac = float(person_m.mean())
            if n_det > 0:
                summary[nm] = {"n_persons": n_det, "max_score": round(max_sc, 3), "masked_pct": round(frac * 100.0, 2)}
            masks.append(person_m)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return masks, summary


def save_mask_contact_sheet(images: list[np.ndarray], masks: list[np.ndarray], names: list[str], out_png: Path) -> None:
    """Save contact sheet of all curated views with detected person masks overlaid in red."""
    n = len(images)
    cols = 6
    rows = int(math.ceil(n / cols))
    tw, th = 280, 210
    grid = np.full((rows * th, cols * tw, 3), 24, dtype=np.uint8)
    for i, (im, pm, nm) in enumerate(zip(images, masks, names)):
        r, c = divmod(i, cols)
        # Letterbox fit into (tw, th)
        h, w = im.shape[:2]
        sc = min(tw / w, th / h)
        nw, nh = int(round(w * sc)), int(round(h * sc))
        im_r = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        if pm.any():
            pm_r = cv2.resize(pm.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
            im_r = im_r.copy()
            im_r[pm_r] = (im_r[pm_r].astype(float) * 0.45 + np.array([255, 40, 40]) * 0.55).astype(np.uint8)
        ox, oy = (tw - nw) // 2, (th - nh) // 2
        tile = np.full((th, tw, 3), 24, dtype=np.uint8)
        tile[oy : oy + nh, ox : ox + nw] = im_r
        pct = pm.mean() * 100.0
        col = (255, 90, 90) if pct > 0.1 else (120, 255, 160)
        lbl = f"{i:02d}:{nm}" + (f" [P:{pct:.0f}%]" if pct > 0.1 else "")
        cv2.putText(tile, lbl, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(tile, lbl, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        grid[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    Image.fromarray(grid).save(out_png, quality=92)


def analyze_raw_geometry(raw: dict, names: list[str], person_masks_model: list[np.ndarray], label: str, out_dir: Path) -> dict:
    """Compute deep geometric diagnostics + multi-height-band floorplan slices + 3D preview."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial import cKDTree
    from roomfit.structure import (
        StructureParams,
        build_room_structure,
        dominant_yaw,
        estimate_up_from_cameras,
        find_floor_and_ceiling,
        rotation_up_to_y,
        wall_corner_shear,
    )
    from roomfit.worker import view_grids

    grids = view_grids(raw)
    # Build clean point set excluding person pixels and bottom 15% confidence
    pts_all, cols_all, cam_all, conf_all = [], [], [], []
    pt0 = 0
    for vi, (m, xyz) in enumerate(grids):
        k = int(m.sum())
        cf = raw["conf"][pt0 : pt0 + k]
        cl = raw["colors"][pt0 : pt0 + k]
        pt0 += k
        pm = person_masks_model[vi]
        # Map per-pixel person mask to valid mask positions
        keep_p = ~pm[m]
        p_valid = xyz[m][keep_p]
        c_valid = cl[keep_p]
        cf_valid = cf[keep_p]
        pts_all.append(p_valid.astype(np.float64))
        cols_all.append(c_valid)
        conf_all.append(cf_valid)
        cam_all.append(np.full(len(p_valid), vi, dtype=np.int32))

    pts = np.concatenate(pts_all)
    cols = np.concatenate(cols_all)
    conf = np.concatenate(conf_all)
    cam_idx = np.concatenate(cam_all)

    keep_c = conf >= np.percentile(conf, 15)
    pts_k, cols_k, cam_k = pts[keep_c], cols[keep_c], cam_idx[keep_c]
    c2w = raw["cam2world"]

    # Estimate floor, ceiling, level frame
    up0 = estimate_up_from_cameras(c2w)
    n_floor, d_floor, ceil_h, ceil_obs, floor_diag = find_floor_and_ceiling(pts_k, up0)
    R = rotation_up_to_y(n_floor)
    pts_lvl = pts_k @ R.T
    cams_lvl = c2w[:, :3, 3] @ R.T
    cx, cz = float(np.median(pts_lvl[:, 0])), float(np.median(pts_lvl[:, 2]))
    shift = np.array([cx, d_floor, cz], dtype=np.float64)
    pts_c = pts_lvl - shift
    cams_c = cams_lvl - shift

    top_p99 = float(np.percentile(pts_c[:, 1], 99.0))
    top_p995 = float(np.percentile(pts_c[:, 1], 99.5))
    top_ref = ceil_h if ceil_h is not None else top_p99
    band = (pts_c[:, 1] > 0.25) & (pts_c[:, 1] < min(top_ref - 0.10, 2.2))

    # Wall corner angle & dominant yaw
    _, rect_info = wall_corner_shear(pts_c[band][:, [0, 2]])
    yaw = dominant_yaw(pts_c[band][:, [0, 2]])
    c_y, s_y = math.cos(yaw), math.sin(yaw)
    Ryaw = np.array([[c_y, 0.0, -s_y], [0.0, 1.0, 0.0], [s_y, 0.0, c_y]], dtype=np.float64)
    pts_r = pts_c @ Ryaw.T
    cams_r = cams_c @ Ryaw.T

    # Floor flatness RMSE (points within +-8cm of y=0)
    fl_pts = pts_r[np.abs(pts_r[:, 1]) < 0.08]
    floor_rmse_mm = round(float(np.sqrt(np.mean(fl_pts[:, 1] ** 2))) * 1000.0, 2) if len(fl_pts) else None

    # Height distribution by 2cm bins (especially upper range 1.8m..3.2m to inspect ceiling & beam!)
    hi_pts = pts_r[pts_r[:, 1] > 1.8]
    y_hist_peaks = []
    if len(hi_pts) > 100:
        hb, edges = np.histogram(hi_pts[:, 1], bins=np.arange(1.80, 3.22, 0.02))
        centers = 0.5 * (edges[:-1] + edges[1:])
        top_bins = np.argsort(hb)[::-1][:8]
        y_hist_peaks = [(round(float(centers[i]), 3), int(hb[i])) for i in top_bins]

    # Per-view agreement (median nearest-neighbor distance in mm to all other views)
    rng = np.random.default_rng(0)
    per_view_disagree = {}
    for vi in range(len(names)):
        a = pts_r[cam_k == vi]
        o = pts_r[cam_k != vi]
        if len(a) < 200 or len(o) < 500:
            per_view_disagree[names[vi]] = {"n_pts": int(len(a)), "med_mm": None, "share_10cm": 0.0, "y_p98": None}
            continue
        asub = a[rng.choice(len(a), min(len(a), 8000), replace=False)]
        osub = o[rng.choice(len(o), min(len(o), 120000), replace=False)]
        d, _ = cKDTree(osub).query(asub)
        near = d < 0.15
        per_view_disagree[names[vi]] = {
            "n_pts": int(len(a)),
            "med_mm": round(float(np.median(d[near])) * 1000.0, 1) if near.sum() > 50 else None,
            "share_10cm": round(float((d < 0.10).mean()), 3),
            "y_p02": round(float(np.percentile(a[:, 1], 2)), 3),
            "y_p98": round(float(np.percentile(a[:, 1], 98)), 3),
        }

    # Loop closure check between first video frame and last video frame
    vid_indices = [i for i, nm in enumerate(names) if nm.startswith("vid_")]
    loop_mm = None
    if len(vid_indices) >= 2:
        p0 = pts_r[cam_k == vid_indices[0]]
        p1 = pts_r[cam_k == vid_indices[-1]]
        if len(p0) > 200 and len(p1) > 200:
            d_loop, _ = cKDTree(p1).query(p0[rng.choice(len(p0), min(len(p0), 5000), replace=False)])
            loop_mm = round(float(np.median(d_loop)) * 1000.0, 1)

    # Try current build_room_structure for comparison
    struct_info = {}
    outline = []
    try:
        sres = build_room_structure(pts_k, c2w, cam_k, StructureParams())
        outline = sres.outline
        struct_info = {
            "n_edges": len(sres.outline),
            "ceiling_height": sres.ceiling_height,
            "ceiling_observed": sres.ceiling_observed,
            "observed_edge_ratio": round(float(sres.diagnostics.get("observed_edge_ratio", 0)), 3),
            "wall_corner_angle_deg": sres.diagnostics.get("wall_corner_angle_deg"),
            "rectified": sres.diagnostics.get("rectified"),
        }
    except Exception as exc:
        struct_info = {"error": f"{type(exc).__name__}: {exc}"}

    # Plot 4-panel diagnostic figure:
    # (1) Mid-wall slice (0.4..1.7m) + cameras + current outline
    # (2) Floor slice (-0.05..0.15m) colored by RGB
    # (3) Upper/Ceiling slice (1.9..3.0m) colored by height Y
    # (4) 3D Isometric view colored by RGB
    fig = plt.figure(figsize=(16, 12), dpi=150)

    # Filter extreme outdoor points beyond +-6m from median for clean plotting
    in_room = (np.abs(pts_r[:, 0]) < 5.5) & (np.abs(pts_r[:, 2]) < 5.5) & (pts_r[:, 1] > -0.3) & (pts_r[:, 1] < 3.5)
    pr = pts_r[in_room]
    cr = cols_k[in_room] / 255.0
    cmr = cam_k[in_room]

    ax1 = fig.add_subplot(2, 2, 1)
    m_mid = (pr[:, 1] >= 0.4) & (pr[:, 1] <= 1.7)
    sub = pr[m_mid]
    csub = cr[m_mid]
    if len(sub) > 60000:
        idx = rng.choice(len(sub), 60000, replace=False)
        sub, csub = sub[idx], csub[idx]
    ax1.scatter(sub[:, 0], sub[:, 2], c=csub, s=0.8, alpha=0.6)
    ax1.scatter(cams_r[:, 0], cams_r[:, 2], c="#2563eb", s=28, marker="^", label="Cameras", zorder=5)
    for vi in range(len(names)):
        if not names[vi].startswith("vid_"):
            ax1.annotate(names[vi], (cams_r[vi, 0], cams_r[vi, 2]), fontsize=7, color="#1d4ed8", fontweight="bold")
    if outline:
        xs = [p[0] for p in outline] + [outline[0][0]]
        zs = [p[1] for p in outline] + [outline[0][1]]
        ax1.plot(xs, zs, color="#e11d48", linewidth=1.8, label=f"Current Outline ({len(outline)} edges)")
    ax1.set_aspect("equal", "box")
    ax1.set_title(f"{label} — Mid-Wall Slice (0.4–1.7m) | angle={rect_info.get('wall_corner_angle_deg')}")
    ax1.set_xlabel("X (m)"); ax1.set_ylabel("Z (m)"); ax1.grid(True, alpha=0.3); ax1.legend(loc="upper right", fontsize=8)

    ax2 = fig.add_subplot(2, 2, 2)
    m_fl = (pr[:, 1] >= -0.08) & (pr[:, 1] <= 0.12)
    sub_f = pr[m_fl]
    csub_f = cr[m_fl]
    if len(sub_f) > 50000:
        idx = rng.choice(len(sub_f), 50000, replace=False)
        sub_f, csub_f = sub_f[idx], csub_f[idx]
    ax2.scatter(sub_f[:, 0], sub_f[:, 2], c=csub_f, s=1.0, alpha=0.75)
    ax2.set_aspect("equal", "box")
    ax2.set_title(f"Floor Slice (-8..+12cm) | RMSE={floor_rmse_mm}mm")
    ax2.set_xlabel("X (m)"); ax2.set_ylabel("Z (m)"); ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(2, 2, 3)
    m_hi = pr[:, 1] >= 1.9
    sub_h = pr[m_hi]
    if len(sub_h) > 50000:
        idx = rng.choice(len(sub_h), 50000, replace=False)
        sub_h = sub_h[idx]
    if len(sub_h) > 0:
        sc = ax3.scatter(sub_h[:, 0], sub_h[:, 2], c=sub_h[:, 1], cmap="turbo", vmin=1.9, vmax=2.8, s=1.2, alpha=0.8)
        plt.colorbar(sc, ax=ax3, label="Height Y (m)")
    ax3.set_aspect("equal", "box")
    ax3.set_title(f"Upper Wall / Beam / Ceiling (Y >= 1.9m) | ceil={ceil_h} p99={top_p99:.2f}m")
    ax3.set_xlabel("X (m)"); ax3.set_ylabel("Z (m)"); ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    step = max(1, len(pr) // 45000)
    ax4.scatter(pr[::step, 0], pr[::step, 2], pr[::step, 1], c=cr[::step], s=0.8, alpha=0.75)
    ax4.set_xlabel("X (m)"); ax4.set_ylabel("Z (m)"); ax4.set_zlabel("Y up (m)")
    ax4.set_title(f"3D Clean Cloud ({len(pr):,} pts) | loop={loop_mm}mm")
    ax4.view_init(elev=28, azim=-50)

    fig.tight_layout()
    fig.savefig(out_dir / f"diag_{label}.png")
    plt.close(fig)

    # Also save a vertical Y-height histogram plot to visually spot ceiling vs beam heights!
    fig2, ax = plt.subplots(figsize=(10, 4), dpi=130)
    ax.hist(pr[:, 1], bins=np.arange(-0.1, 3.2, 0.02), color="#3b82f6", alpha=0.8)
    if ceil_h is not None:
        ax.axvline(ceil_h, color="#e11d48", linestyle="--", label=f"Detected Ceiling: {ceil_h:.3f}m")
    ax.axvline(0.0, color="#16a34a", linestyle="--", label="Floor y=0")
    ax.set_xlabel("Height Y (m)"); ax.set_ylabel("Point Count"); ax.set_title(f"{label} — Height Distribution (2cm bins)")
    ax.grid(True, alpha=0.3); ax.legend()
    fig2.tight_layout()
    fig2.savefig(out_dir / f"yhist_{label}.png")
    plt.close(fig2)

    return {
        "n_points_clean": int(len(pts_k)),
        "floor_rmse_mm": floor_rmse_mm,
        "floor_tilt_deg": round(float(floor_diag.get("floor_tilt_from_camera_up_deg", 0)), 2),
        "ceiling_detected_m": None if ceil_h is None else round(float(ceil_h), 3),
        "ceiling_observed": bool(ceil_obs),
        "y_p99_m": round(top_p99, 3),
        "y_p995_m": round(top_p995, 3),
        "upper_y_peaks": y_hist_peaks,
        "wall_corner_angle_deg": None if rect_info.get("wall_corner_angle_deg") is None else round(float(rect_info["wall_corner_angle_deg"]), 2),
        "loop_closure_mm": loop_mm,
        "current_structure": struct_info,
        "per_view_agreement": per_view_disagree,
        "bbox_room_p01_p99": {
            "x": [round(float(np.percentile(pr[:, 0], 1)), 3), round(float(np.percentile(pr[:, 0], 99)), 3)],
            "y": [round(float(np.percentile(pr[:, 1], 1)), 3), round(float(np.percentile(pr[:, 1], 99)), 3)],
            "z": [round(float(np.percentile(pr[:, 2], 1)), 3), round(float(np.percentile(pr[:, 2], 99)), 3)],
        },
        "T_level_yaw": {
            "R": (Ryaw @ R).tolist(),
            "t": (-(Ryaw @ shift)).tolist(),
        },
    }


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    report: dict = {"status": "started"}
    try:
        gpu_info = setup_env()
        report["gpu_info"] = gpu_info

        # Unpack repo & sample data
        repo_dir = WORK / "repo"
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        repo_dir.mkdir(parents=True)
        with zipfile.ZipFile("/content/roomfit_repo.zip") as zf:
            zf.extractall(repo_dir)
        sys.path.insert(0, str(repo_dir))
        sys.path.insert(0, str(repo_dir / "server"))

        data_dir = WORK / "data"
        if data_dir.exists():
            shutil.rmtree(data_dir)
        data_dir.mkdir(parents=True)
        with zipfile.ZipFile("/content/user_sample_1208.zip") as zf:
            zf.extractall(data_dir)

        photos = sorted([p for p in data_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        videos = sorted([p for p in data_dir.iterdir() if p.suffix.lower() in {".mov", ".mp4"}])
        print(f"Found {len(photos)} photos and {len(videos)} videos", flush=True)

        # --- 1. BASELINE ("Before"): current pipeline on 6 still photos ---
        print("\n=== [1/4] Running Baseline (current colab/gpu_pipeline.py on 6 photos) ===", flush=True)
        from colab.gpu_pipeline import reconstruct_photos
        base_dir = WORK / "job_baseline"
        if base_dir.exists():
            shutil.rmtree(base_dir)
        t0 = time.time()
        try:
            base_room = reconstruct_photos(photos, base_dir, mode="auto")
            base_diag = base_room.get("diagnostics") or {}
            report["baseline_6photos"] = {
                "status": "ok",
                "wall_sec": round(time.time() - t0, 2),
                "pipeline_mode": base_diag.get("pipeline_mode"),
                "n_edges": len(base_room.get("outline") or []),
                "ceiling_height": base_room.get("ceiling_height"),
                "ceiling_observed": base_room.get("ceiling_observed"),
                "has_mesh": bool(base_room.get("has_mesh")),
                "cloud_points": base_room.get("cloud_points"),
                "capture_quality": base_room.get("capture_quality"),
                "wall_corner_angle_deg": base_diag.get("wall_corner_angle_deg"),
                "n_surfaces": len((base_room.get("surfaces") or {}).get("walls") or []),
            }
            # Render baseline 2D + 3D preview properly (planar cloud.bin!)
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=(13, 5.5), dpi=140)
            ax1 = fig.add_subplot(1, 2, 1)
            cb = (base_dir / "cloud.bin").read_bytes()
            n_pts = len(cb) // 15
            xyz_b = np.frombuffer(cb[: n_pts * 12], dtype="<f4").reshape(n_pts, 3)
            rgb_b = np.frombuffer(cb[n_pts * 12 : n_pts * 15], dtype=np.uint8).reshape(n_pts, 3) / 255.0
            band_b = (xyz_b[:, 1] >= 0.25) & (xyz_b[:, 1] <= 1.8)
            sub_b = xyz_b[band_b]; csub_b = rgb_b[band_b]
            if len(sub_b) > 40000:
                step = max(1, len(sub_b) // 40000)
                sub_b, csub_b = sub_b[::step], csub_b[::step]
            ax1.scatter(sub_b[:, 0], sub_b[:, 2], c=csub_b, s=1.0, alpha=0.7)
            ol = base_room.get("outline") or []
            if ol:
                ax1.plot([p[0] for p in ol] + [ol[0][0]], [p[1] for p in ol] + [ol[0][1]], color="#e11d48", lw=2.0)
            ax1.set_aspect("equal", "box")
            ax1.set_title(f"Baseline (6 photos) — {len(ol)} edges | {base_diag.get('pipeline_mode')}")
            ax1.grid(True, alpha=0.3)
            ax2 = fig.add_subplot(1, 2, 2, projection="3d")
            step3 = max(1, n_pts // 35000)
            ax2.scatter(xyz_b[::step3, 0], xyz_b[::step3, 2], xyz_b[::step3, 1], c=rgb_b[::step3], s=0.8, alpha=0.75)
            ax2.set_title(f"Baseline 3D Cloud ({n_pts:,} pts, has_mesh={base_room.get('has_mesh')})")
            ax2.view_init(elev=25, azim=-50)
            fig.tight_layout()
            fig.savefig(OUT / "baseline_6photos.png")
            plt.close(fig)
        except Exception as exc:
            report["baseline_6photos"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        print("Baseline summary:", json.dumps(report["baseline_6photos"], ensure_ascii=False, indent=2), flush=True)

        # --- 2. CURATE MULTI-MODAL VIEWS + PERSON MASKING ---
        print("\n=== [2/4] Curating Photos + Tiled Portrait + 24 Sharp 360° Video Keyframes + Person Masking ===", flush=True)
        curated_dir = CACHE / "curated_images"
        if curated_dir.exists():
            shutil.rmtree(curated_dir)
        curated_dir.mkdir(parents=True)

        curated_imgs: list[np.ndarray] = []
        curated_names: list[str] = []
        curated_meta: list[dict] = []

        for p in photos:
            im = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
            h, w = im.shape[:2]
            if h > w:
                # Portrait photo -> split into 3 overlapping 4:3 tiles so ceiling, AC, AND floor are 100% preserved!
                th_tile = int(round(w * 3.0 / 4.0))
                ys = [0, (h - th_tile) // 2, h - th_tile]
                tags = ["top", "mid", "bot"]
                for y0, tag in zip(ys, tags):
                    tile = im[y0 : y0 + th_tile, :]
                    nm = f"{p.stem}_{tag}"
                    curated_imgs.append(tile)
                    curated_names.append(nm)
                    curated_meta.append({"name": nm, "source": p.name, "kind": "photo_tile", "crop_y0": int(y0), "crop_y1": int(y0 + th_tile), "orig_wh": [w, h]})
            else:
                nm = p.stem
                curated_imgs.append(im)
                curated_names.append(nm)
                curated_meta.append({"name": nm, "source": p.name, "kind": "photo", "orig_wh": [w, h]})

        if videos:
            kfs = extract_uniform_sharp_keyframes(videos[0], n_frames=24)
            for fi, fr, sh in kfs:
                nm = f"vid_f{fi:03d}"
                curated_imgs.append(fr)
                curated_names.append(nm)
                curated_meta.append({"name": nm, "source": videos[0].name, "kind": "video", "frame_idx": int(fi), "sharpness": round(sh, 1), "orig_wh": [fr.shape[1], fr.shape[0]]})

        print(f"Total curated views: {len(curated_imgs)} ({curated_names})", flush=True)

        t_pm = time.time()
        person_masks, pm_summary = detect_person_masks(curated_imgs, curated_names)
        print(f"Person masking done in {time.time() - t_pm:.1f}s. Detected in: {json.dumps(pm_summary, ensure_ascii=False)}", flush=True)
        report["person_masking"] = pm_summary
        save_mask_contact_sheet(curated_imgs, person_masks, curated_names, OUT / "curated_person_masks.jpg")

        # Save curated full-res images + masks to CACHE for Phase 2/3
        curated_paths: list[Path] = []
        pre_paths: list[Path] = []
        pre_dir = CACHE / "pre_images"
        if pre_dir.exists():
            shutil.rmtree(pre_dir)
        pre_dir.mkdir(parents=True)
        for i, (im, nm) in enumerate(zip(curated_imgs, curated_names)):
            fp = curated_dir / f"{i:03d}_{nm}.jpg"
            Image.fromarray(im).save(fp, "JPEG", quality=95)
            curated_paths.append(fp)
            # Preprocessed <=1024px for MapAnything
            pil = Image.fromarray(im)
            if max(pil.size) > 1024:
                r = 1024.0 / max(pil.size)
                pil = pil.resize((round(pil.width * r), round(pil.height * r)), Image.LANCZOS)
            pp = pre_dir / f"{i:03d}.jpg"
            pil.save(pp, "JPEG", quality=94)
            pre_paths.append(pp)

        # Save masks & metadata to CACHE
        np.savez_compressed(CACHE / "person_masks.npz", **{f"m_{i:03d}": m.astype(np.uint8) for i, m in enumerate(person_masks)})
        (CACHE / "curated_meta.json").write_text(json.dumps(curated_meta, ensure_ascii=False, indent=2), encoding="utf-8")

        # --- 3. UNIFIED MAPANYTHING-APACHE (ALL 32 VIEWS IN SINGLE GLOBAL PASS AT 518x392) ---
        print("\n=== [3/4] Running Unified MapAnything-Apache (32 views single-pass, 4:3 target 518x392) ===", flush=True)
        from roomfit.reconstruct import run_mapanything, save_raw
        t_ma = time.time()
        # Use target_size=(518, 392) -> 4:3 preserves 100% of photos + tiles, and 100% vertical FOV of video!
        raw_ma = run_mapanything(pre_paths, target_size=(518, 392))
        dt_ma = time.time() - t_ma
        print(f"MapAnything 32-view inference done in {dt_ma:.1f}s! points={len(raw_ma['points']):,}, shape={raw_ma['image_hw'][0].tolist()}", flush=True)
        save_raw(raw_ma, CACHE / "raw_ma_all32.npz")

        # Warp person masks to MapAnything's exact model crop/resize grid (center-cropped to 518x392!)
        hm, wm = int(raw_ma["image_hw"][0][0]), int(raw_ma["image_hw"][0][1])
        pm_model_ma: list[np.ndarray] = []
        for pm in person_masks:
            hs, ws = pm.shape
            s = max(wm / ws, hm / hs)
            rw, rh = int(round(ws * s)), int(round(hs * s))
            rs = cv2.resize(pm.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST)
            ox, oy = (rw - wm) // 2, (rh - hm) // 2
            pm_model_ma.append(rs[oy : oy + hm, ox : ox + wm].astype(bool))

        diag_ma = analyze_raw_geometry(raw_ma, curated_names, pm_model_ma, "mapanything_32views", OUT)
        diag_ma["sec_inference_wall"] = round(dt_ma, 2)
        report["mapanything_32views"] = diag_ma
        print("MapAnything 32-view diagnostics:", json.dumps({k: v for k, v in diag_ma.items() if k != "per_view_agreement"}, ensure_ascii=False, indent=2), flush=True)

        # Also check if excluding IMG_1706 (open door) improves anything or if IMG_1706 agrees!
        print("Per-view agreement (photos + key video frames):", flush=True)
        for nm, info in diag_ma["per_view_agreement"].items():
            if not nm.startswith("vid_") or nm in ("vid_f000", "vid_f001", "vid_f156", "vid_f215", "vid_f249", "vid_f309"):
                print(f"  {nm:14s}: {info}", flush=True)

        # --- 4. ALSO RUN DA3-BASE (APACHE-2.0) FOR COMPARISON ---
        print("\n=== [4/4] Running DA3-BASE (Apache-2.0) on same 32 views for comparison ===", flush=True)
        try:
            import torch
            from depth_anything_3.api import DepthAnything3
            t_da3 = time.time()
            dev = torch.device("cuda")
            da3 = DepthAnything3.from_pretrained("depth-anything/DA3-BASE").to(dev).eval()
            with torch.inference_mode():
                # Resize inputs to max 1024px RGB arrays
                da3_imgs = [np.asarray(Image.open(p).convert("RGB")) for p in pre_paths]
                pr_da3 = da3.inference(da3_imgs)
            dt_da3 = time.time() - t_da3
            depth = pr_da3.depth.astype(np.float64)
            conf = (pr_da3.conf if pr_da3.conf is not None else np.ones_like(pr_da3.depth)).astype(np.float32)
            proc = pr_da3.processed_images.astype(np.uint8)
            extr = pr_da3.extrinsics.astype(np.float64)  # (N, 3, 4) or (N, 4, 4) w2c
            intr = pr_da3.intrinsics.astype(np.float64)  # (N, 3, 3)
            N_v, hd, wd = depth.shape
            c2ws_d = []
            pts_l, cols_l, cf_l, ci_l, bits_l, hw_l = [], [], [], [], [], []
            for v in range(N_v):
                E = np.eye(4, dtype=np.float64)
                E[: extr.shape[1], : extr.shape[2]] = extr[v]
                T = np.linalg.inv(E)
                c2ws_d.append(T)
                K = intr[v]
                u, vv = np.meshgrid(np.arange(wd, dtype=np.float64) + 0.5, np.arange(hd, dtype=np.float64) + 0.5)
                d = depth[v]
                pc = np.stack([(u - K[0, 2]) / K[0, 0] * d, (vv - K[1, 2]) / K[1, 1] * d, d], axis=-1)
                pw = pc @ T[:3, :3].T + T[:3, 3]
                ok = np.isfinite(pw).all(axis=-1) & (d > 0.1) & (d < 15.0)
                pts_l.append(pw[ok].astype(np.float32))
                cols_l.append(proc[v][ok].astype(np.uint8))
                cf_l.append(conf[v][ok].astype(np.float32))
                ci_l.append(np.full(int(ok.sum()), v, dtype=np.int32))
                bits_l.append(np.packbits(ok.ravel()))
                hw_l.append([hd, wd])
            raw_da3 = {
                "points": np.concatenate(pts_l),
                "colors": np.concatenate(cols_l),
                "conf": np.concatenate(cf_l),
                "cam_index": np.concatenate(ci_l),
                "cam2world": np.stack(c2ws_d),
                "intrinsics": intr,
                "image_hw": np.array(hw_l, dtype=np.int64),
                "valid_bits": np.concatenate(bits_l),
                "view_images": proc,
                "meta": {"model": "depth-anything/DA3-BASE", "n_views": N_v, "sec_inference": round(dt_da3, 2)},
            }
            save_raw(raw_da3, CACHE / "raw_da3_all32.npz")
            pm_model_da3 = []
            for pm in person_masks:
                hs, ws = pm.shape
                s = max(wd / ws, hd / hs)
                rw, rh = int(round(ws * s)), int(round(hs * s))
                rs = cv2.resize(pm.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST)
                ox, oy = (rw - wd) // 2, (rh - hd) // 2
                pm_model_da3.append(rs[oy : oy + hd, ox : ox + wd].astype(bool))
            diag_da3 = analyze_raw_geometry(raw_da3, curated_names, pm_model_da3, "da3base_32views", OUT)
            diag_da3["sec_inference_wall"] = round(dt_da3, 2)
            report["da3base_32views"] = diag_da3
            print(f"DA3-BASE 32-view done in {dt_da3:.1f}s! Summary:", json.dumps({k: v for k, v in diag_da3.items() if k != "per_view_agreement"}, ensure_ascii=False, indent=2), flush=True)
            del da3, pr_da3
            torch.cuda.empty_cache()
        except Exception as exc:
            report["da3base_32views"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            print("DA3-BASE failed:", exc, flush=True)

        report["status"] = "succeeded"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        print("ERROR:", report["traceback"], flush=True)
        raise
    finally:
        (OUT / "phase1_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("=== Phase 1 Report Written ===", flush=True)


if __name__ == "__main__":
    main()
