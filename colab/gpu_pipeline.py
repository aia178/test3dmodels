"""RoomFit Google Colab GPU Ultra-High-Accuracy Reconstruction Pipeline.

100% commercial-safe open-source stack (Apache-2.0 / MIT / BSD-3 ONLY):
  - ALIKED (BSD-3) + LightGlue (Apache-2.0) local feature matching
  - pycolmap / GLOMAP Global SfM & Ceres Bundle Adjustment (BSD-3) with OPENCV distortion
  - OpenCV AprilTag 36h11 multi-view DLT triangulation (Apache-2.0)
  - MapAnything-Apache (Apache-2.0) & Depth Anything 3 DA3-BASE (Apache-2.0)
  - Open3D ScalableTSDFVolume 1.5cm volumetric fusion & Marching Cubes (MIT)
  - trimesh binary glTF 2.0 (mesh.glb) export (MIT)

Reuses server/roomfit helpers when `server/` is importable so outputs
(`room.json`, `cloud.bin`, `mesh.glb`, `views/`, `surfaces/`, `marker_scale`)
match the RoomFit Web UI & local server contract 100%.
"""
from __future__ import annotations

import base64
import gc
import json
import math
import re
import shutil
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

# Ensure sibling server/ directory is importable when running from repo root or colab/
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SERVER_DIR = _REPO_ROOT / "server"
if _SERVER_DIR.is_dir() and str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))

MAX_PHOTOS = 80
BA_MIN_REG_RATIO = 0.85
BA_MIN_REG_FRAMES = 6
BA_MAX_REPROJ_PX = 1.8
MARKER_SIZE_M = 0.150
MARKER_DICT = "DICT_APRILTAG_36h11"
TSDF_VOXEL_M = 0.015
TSDF_TRUNC_M = 0.06
MESH_TARGET_TRIANGLES = 100_000
ALLOWED_MODES = ("auto", "hybrid", "high_mapanything", "fast_da3", "mapanything")


# ---------------------------------------------------------------------------
# Pure-Math Geometry Helpers (unit-tested independently of GPU / pycolmap)
# ---------------------------------------------------------------------------

def umeyama_sim3(
    src: np.ndarray,
    dst: np.ndarray,
    with_scale: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Closed-form Umeyama Sim(3) solving dst ~ s * R @ src + t (det(R) = +1)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if len(src) < 3 or len(src) != len(dst):
        raise ValueError("umeyama_sim3 requires >= 3 corresponding 3D point pairs")
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd((b.T @ a) / len(src))
    D = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    if with_scale:
        var = float((a ** 2).sum(axis=1).mean())
        if var < 1e-12:
            raise ValueError("Degenerate zero-variance source points in umeyama_sim3")
        s = float(np.trace(np.diag(S) @ D) / var)
    else:
        s = 1.0
    t = md - s * (R @ ms)
    return s, R, t


def ransac_sim3(
    src: np.ndarray,
    dst: np.ndarray,
    inlier_thresh_m: float = 0.08,
    rounds: int = 250,
    seed: int = 0,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """RANSAC-robust Sim(3) alignment auto-rejecting ARCore jump/teleport outliers.

    Returns (s, R, t, inlier_mask, residuals_m).
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = len(src)
    if n < 3:
        raise ValueError("ransac_sim3 requires >= 3 point pairs")
    if n == 3:
        s, R, t = umeyama_sim3(src, dst, with_scale=True)
        res = np.linalg.norm((src @ R.T) * s + t - dst, axis=1)
        return s, R, t, np.ones(n, dtype=bool), res

    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(n, dtype=bool)
    best_score = (-1, float("inf"))
    best_model: tuple[float, np.ndarray, np.ndarray] | None = None

    for _ in range(rounds):
        idx = rng.choice(n, size=3, replace=False)
        try:
            s, R, t = umeyama_sim3(src[idx], dst[idx], with_scale=True)
        except ValueError:
            continue
        if not np.isfinite(s) or s <= 1e-6:
            continue
        res = np.linalg.norm((src @ R.T) * s + t - dst, axis=1)
        inl = res <= inlier_thresh_m
        cnt = int(inl.sum())
        med_err = float(np.median(res[inl])) if cnt >= 3 else float("inf")
        if cnt > best_score[0] or (cnt == best_score[0] and med_err < best_score[1]):
            best_score = (cnt, med_err)
            best_inliers = inl
            best_model = (s, R, t)

    if best_model is None or int(best_inliers.sum()) < 3:
        # Fallback to iterative MAD trimming
        keep = np.ones(n, dtype=bool)
        s, R, t = umeyama_sim3(src, dst, with_scale=True)
        for _ in range(5):
            s, R, t = umeyama_sim3(src[keep], dst[keep], with_scale=True)
            res = np.linalg.norm((src @ R.T) * s + t - dst, axis=1)
            new_keep = res <= max(inlier_thresh_m, 2.5 * float(np.median(res[keep])))
            if int(new_keep.sum()) < max(3, n // 2):
                break
            keep = new_keep
        res = np.linalg.norm((src @ R.T) * s + t - dst, axis=1)
        return s, R, t, keep, res

    # Refit on all RANSAC inliers + one Huber/tightening pass
    s, R, t = umeyama_sim3(src[best_inliers], dst[best_inliers], with_scale=True)
    res = np.linalg.norm((src @ R.T) * s + t - dst, axis=1)
    refined = res <= max(inlier_thresh_m, 2.5 * float(np.median(res[best_inliers])))
    if int(refined.sum()) >= 3:
        s, R, t = umeyama_sim3(src[refined], dst[refined], with_scale=True)
        res = np.linalg.norm((src @ R.T) * s + t - dst, axis=1)
        best_inliers = refined
    return s, R, t, best_inliers, res


def triangulate_multiview_dlt(
    proj_mats: list[np.ndarray],
    pts_2d: list[np.ndarray],
    c2ws: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, float, bool]:
    """Multi-view SVD Direct Linear Transform (DLT) triangulation of one 3D point.

    Args:
        proj_mats: list of (3, 4) projection matrices P_i = K_i [R_cw | t_cw].
        pts_2d: list of (2,) undistorted pixel observations (u_i, v_i).
        c2ws: optional list of (4, 4) cam2world matrices for cheirality (z > 0) check.

    Returns:
        (X_world (3,), mean_reproj_px, valid_cheirality)
    """
    if len(proj_mats) < 2 or len(proj_mats) != len(pts_2d):
        raise ValueError("Need >= 2 views for multi-view triangulation")
    rows = []
    for P, uv in zip(proj_mats, pts_2d):
        u, v = float(uv[0]), float(uv[1])
        rows.append(u * P[2] - P[0])
        rows.append(v * P[2] - P[1])
    A = np.asarray(rows, dtype=np.float64)
    # Row-normalize for numerical conditioning
    norms = np.linalg.norm(A, axis=1, keepdims=True)
    A = A / np.maximum(norms, 1e-12)
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    Xh = Vt[-1]
    if abs(Xh[3]) < 1e-12:
        return np.full(3, np.nan), float("inf"), False
    X = Xh[:3] / Xh[3]

    # Compute reprojection errors & verify positive depth in all observing cameras
    errs = []
    positive_depth = True
    Xh_norm = np.append(X, 1.0)
    for idx, (P, uv) in enumerate(zip(proj_mats, pts_2d)):
        proj = P @ Xh_norm
        if proj[2] <= 1e-6:
            positive_depth = False
        if c2ws is not None:
            T = c2ws[idx]
            zc = float(((X - T[:3, 3]) @ T[:3, :3])[2])
            if zc <= 0.05:
                positive_depth = False
        pred_uv = proj[:2] / max(proj[2], 1e-12)
        errs.append(float(np.linalg.norm(pred_uv - np.asarray(uv, dtype=np.float64))))
    return X, float(np.mean(errs)), positive_depth


def estimate_ba_apriltag_scale(
    undist_images: dict[int, np.ndarray],
    ba_c2w: dict[int, np.ndarray],
    ba_K: np.ndarray | dict[int, np.ndarray],
    size_m: float = MARKER_SIZE_M,
    max_reproj_px: float = 2.5,
    max_side_ratio: float = 1.12,
    max_spread_pct: float = 5.0,
    min_parallax_deg: float = 2.0,
    detections_override: dict[int, list[tuple[int, np.ndarray]]] | None = None,
) -> dict[str, Any] | None:
    """Multi-view BA AprilTag 36h11 scale recovery via DLT corner triangulation.

    Detects 150mm AprilTag 36h11 markers across all registered undistorted views,
    triangulates each of the 4 corners in BA world coordinates using all views that
    observe that tag, checks reprojection error, parallax, and squareness, and returns
    the metric scale factor `size_m / measured_side`.
    """
    if detections_override is not None:
        per_view_dets = detections_override
    else:
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        det = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, MARKER_DICT)),
            params,
        )
        per_view_dets = {}
        for vi, img in undist_images.items():
            if vi not in ba_c2w:
                continue
            gray = img if img.ndim == 2 else cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY)
            corners, ids, _ = det.detectMarkers(gray)
            if ids is not None:
                per_view_dets[vi] = [
                    (int(tid), c.reshape(4, 2).astype(np.float64))
                    for tid, c in zip(ids.ravel(), corners)
                ]

    # Group by tag_id -> list of (view_idx, corners_4x2)
    by_tag: dict[int, list[tuple[int, np.ndarray]]] = {}
    for vi, dets in per_view_dets.items():
        if vi not in ba_c2w:
            continue
        for tid, corners in dets:
            by_tag.setdefault(tid, []).append((vi, corners))

    if not by_tag:
        return None

    def get_K(vi: int) -> np.ndarray:
        return ba_K[vi] if isinstance(ba_K, dict) else ba_K

    def proj_mat(vi: int) -> np.ndarray:
        T = ba_c2w[vi]
        R_cw = T[:3, :3].T
        t_cw = -R_cw @ T[:3, 3]
        return get_K(vi) @ np.hstack([R_cw, t_cw[:, None]])

    tag_rows: list[dict[str, Any]] = []
    valid_factors: list[float] = []

    for tid, obs in sorted(by_tag.items()):
        if len(obs) < 2:
            tag_rows.append({"id": tid, "n_views": len(obs), "reject": "single_view"})
            continue

        Ps = [proj_mat(vi) for vi, _ in obs]
        Ts = [ba_c2w[vi] for vi, _ in obs]
        corners_3d = []
        reproj_errs = []
        ok_tag = True

        for ci in range(4):
            pts_ci = [c[ci] for _, c in obs]
            X, err_px, ok_z = triangulate_multiview_dlt(Ps, pts_ci, Ts)
            if not ok_z or not np.isfinite(X).all() or err_px > max_reproj_px:
                ok_tag = False
                break
            # Check max parallax angle across observing cameras
            rays = [X - T[:3, 3] for T in Ts]
            rays = [r / max(np.linalg.norm(r), 1e-12) for r in rays]
            max_ang = 0.0
            for a in range(len(rays)):
                for b in range(a + 1, len(rays)):
                    ang = float(np.degrees(np.arccos(np.clip(float(rays[a] @ rays[b]), -1.0, 1.0))))
                    if ang > max_ang:
                        max_ang = ang
            if max_ang < min_parallax_deg:
                ok_tag = False
                break
            corners_3d.append(X)
            reproj_errs.append(err_px)

        if not ok_tag:
            tag_rows.append({"id": tid, "n_views": len(obs), "reject": "triangulation_failed"})
            continue

        P4 = np.stack(corners_3d, axis=0)
        sides = np.linalg.norm(P4 - np.roll(P4, -1, axis=0), axis=1)
        if sides.min() < 1e-6 or (sides.max() / sides.min()) > max_side_ratio:
            tag_rows.append({
                "id": tid,
                "n_views": len(obs),
                "reject": "skewed",
                "sides_ba": [round(float(x), 5) for x in sides],
            })
            continue

        mean_side = float(np.mean(sides))
        factor = float(size_m / mean_side)
        valid_factors.append(factor)
        tag_rows.append({
            "id": tid,
            "n_views": len(obs),
            "side_ba": round(mean_side, 5),
            "factor": round(factor, 5),
            "reproj_px": round(float(np.mean(reproj_errs)), 3),
        })

    if not valid_factors:
        return {"factor": None, "n": 0, "size_m": size_m, "method": "ba_multiview_dlt", "detections": tag_rows}

    f_arr = np.asarray(valid_factors, dtype=np.float64)
    med = float(np.median(f_arr))
    spread_pct = float((f_arr.max() - f_arr.min()) / med * 100.0) if len(f_arr) > 1 else 0.0
    if len(f_arr) > 1 and spread_pct > max_spread_pct:
        return {
            "factor": None,
            "n": int(len(f_arr)),
            "spread_pct": round(spread_pct, 2),
            "size_m": size_m,
            "method": "ba_multiview_dlt",
            "reject": "high_spread",
            "detections": tag_rows,
        }

    total_obs = int(sum(r["n_views"] for r in tag_rows if "factor" in r))
    return {
        "factor": round(med, 6),
        "n": total_obs,
        "n_tags": int(len(f_arr)),
        "spread_pct": round(spread_pct, 2),
        "size_m": size_m,
        "method": "ba_multiview_dlt",
        "detections": tag_rows,
    }


def _sample_bilinear(arr: np.ndarray, mask: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = arr.shape[:2]
    x = u - 0.5
    y = v - 0.5
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1, y1 = x0 + 1, y0 + 1
    inb = (x0 >= 0) & (y0 >= 0) & (x1 < w) & (y1 < h)
    val = np.full(len(u), np.nan, dtype=np.float64)
    ok = np.zeros(len(u), dtype=bool)
    idx = np.flatnonzero(inb)
    if len(idx) == 0:
        return val, ok
    x0i, y0i, x1i, y1i = x0[idx], y0[idx], x1[idx], y1[idx]
    m = mask[y0i, x0i] & mask[y0i, x1i] & mask[y1i, x0i] & mask[y1i, x1i]
    idx = idx[m]
    if len(idx) == 0:
        return val, ok
    x0i, y0i, x1i, y1i = x0[idx], y0[idx], x1[idx], y1[idx]
    ax, ay = x[idx] - x0i, y[idx] - y0i
    val[idx] = (
        (1 - ax) * (1 - ay) * arr[y0i, x0i]
        + ax * (1 - ay) * arr[y0i, x1i]
        + (1 - ax) * ay * arr[y1i, x0i]
        + ax * ay * arr[y1i, x1i]
    )
    ok[idx] = np.isfinite(val[idx])
    return val, ok


def align_per_view_depths_log_ratio(
    depths_cam: list[np.ndarray],
    masks: list[np.ndarray],
    obs_by_view: dict[int, list[tuple[float, float, float]]],
    src_wh: tuple[int, int],
    K_undist: np.ndarray | None = None,
    K_dist: np.ndarray | None = None,
    dist: np.ndarray | None = None,
    input_is_undistorted: bool = True,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Per-view median log-ratio depth alignment s_v = exp(median(log(z_BA / z_model))).

    Eliminates OLS Errors-in-Variables shrinkage bias while clamping per-view scale drift.
    """
    ws, hs = src_wh
    n = len(depths_cam)
    scales: list[float | None] = [None] * n
    counts = [0] * n
    all_lr: list[np.ndarray] = []

    for v in range(n):
        obs = obs_by_view.get(v, [])
        if not obs:
            continue
        hm, wm = depths_cam[v].shape
        s_grid = max(wm / ws, hm / hs)
        ox, oy = (ws * s_grid - wm) / 2.0, (hs * s_grid - hm) / 2.0

        pts_uv = np.array([[o[0], o[1]] for o in obs], dtype=np.float64)
        z_ba = np.array([o[2] for o in obs], dtype=np.float64)

        if input_is_undistorted and K_dist is not None and dist is not None and K_undist is not None:
            pts_uv = cv2.undistortPoints(pts_uv.reshape(-1, 1, 2), K_dist, dist, P=K_undist).reshape(-1, 2)

        um = pts_uv[:, 0] * s_grid - ox
        vm = pts_uv[:, 1] * s_grid - oy
        z_mod, ok = _sample_bilinear(depths_cam[v], masks[v], um, vm)
        ok &= (z_ba > 0.15) & (z_mod > 0.05)
        if int(ok.sum()) < 3:
            continue
        lr = np.log(z_ba[ok] / z_mod[ok])
        med = float(np.median(lr))
        mad = float(np.median(np.abs(lr - med)))
        inl = np.abs(lr - med) <= max(0.05, 3.0 * 1.4826 * mad)
        lr = lr[inl]
        counts[v] = int(len(lr))
        if len(lr) >= 5:
            scales[v] = float(np.exp(np.median(lr)))
            all_lr.append(lr)

    global_s = float(np.exp(np.median(np.concatenate(all_lr)))) if all_lr else 1.0
    aligned: list[np.ndarray] = []
    used_scales: list[float] = []
    for v in range(n):
        sv = scales[v] if scales[v] is not None else global_s
        used_scales.append(round(sv, 4))
        aligned.append(np.where(masks[v], depths_cam[v] * sv, np.nan))

    valid_s = [s for s in scales if s is not None]
    spread_pct = round(float((max(valid_s) - min(valid_s)) / np.mean(valid_s) * 100.0), 2) if len(valid_s) >= 2 else 0.0
    return aligned, {
        "global_scale": round(global_s, 5),
        "per_view_scales": used_scales,
        "per_view_obs_counts": counts,
        "n_aligned_views": len(valid_s),
        "scale_spread_pct": spread_pct,
    }


# ---------------------------------------------------------------------------
# Stage 1: High-Res Gated Global BA (ALIKED + LightGlue + pycolmap GLOMAP)
# ---------------------------------------------------------------------------

def _get_device_info() -> dict[str, Any]:
    import torch

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return {
            "device": "cuda",
            "gpu": props.name,
            "vram_gb": round(props.total_memory / (1024 ** 3), 2),
        }
    return {"device": "cpu", "gpu": "CPU", "vram_gb": 0.0}


def _exif_focal_prior(photo_path: Path, width: int, height: int) -> tuple[float, float, float, float] | None:
    try:
        with Image.open(photo_path) as im:
            exif = im.getexif()
            sub = exif.get_ifd(0x8769) if exif else {}
            f35 = sub.get(41989) or (exif.get(41989) if exif else None)
            if f35 and float(f35) > 5.0:
                f = float(f35) / 43.267 * math.hypot(width, height)
                return (f, f, (width - 1) / 2.0, (height - 1) / 2.0)
    except Exception:
        pass
    return None


def run_gated_global_ba(
    image_arrays: list[np.ndarray],
    work_dir: Path,
    focal_prior: tuple[float, float, float, float] | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run ALIKED (BSD-3) + LightGlue (Apache-2.0) + pycolmap GLOMAP Global BA (BSD-3)."""
    import pycolmap
    import torch
    from lightglue import ALIKED, LightGlue
    from lightglue.utils import rbd

    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    img_dir = work_dir / "images"
    sparse_dir = work_dir / "sparse"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    if sparse_dir.exists():
        shutil.rmtree(sparse_dir)
    img_dir.mkdir(parents=True)
    sparse_dir.mkdir(parents=True)
    db_path = work_dir / "database.db"
    if db_path.exists():
        db_path.unlink()

    names: list[str] = []
    for i, arr in enumerate(image_arrays):
        nm = f"{i:03d}.jpg"
        Image.fromarray(arr).save(img_dir / nm, "JPEG", quality=95)
        names.append(nm)

    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = "OPENCV"
    if focal_prior is not None:
        fx, fy, cx, cy = focal_prior
        ro.camera_params = f"{fx},{fy},{cx},{cy},0,0,0,0"

    db_init = pycolmap.Database.open(str(db_path))
    db_init.close()
    pycolmap.import_images(str(db_path), str(img_dir), camera_mode=pycolmap.CameraMode.SINGLE, options=ro)

    use_cuda = device == "cuda" and torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    max_kpts = 4096 if use_cuda else 2048
    max_side = 1600 if use_cuda else 1024

    extractor = ALIKED(max_num_keypoints=max_kpts).to(dev).eval()
    feats = []
    kpts_orig: list[np.ndarray] = []
    with torch.inference_mode():
        for arr in image_arrays:
            h0, w0 = arr.shape[:2]
            scale = min(1.0, max_side / max(h0, w0))
            if scale < 1.0:
                arr_rs = cv2.resize(arr, (int(round(w0 * scale)), int(round(h0 * scale))), interpolation=cv2.INTER_AREA)
            else:
                arr_rs = arr
            hs_r, ws_r = arr_rs.shape[:2]
            ten = torch.from_numpy(np.ascontiguousarray(arr_rs)).permute(2, 0, 1).float().unsqueeze(0).to(dev) / 255.0
            f = extractor.extract(ten)
            # Keep descriptors on CPU for large photo sets (>40) to preserve VRAM
            feats.append({k: (v.cpu() if len(image_arrays) > 40 else v) for k, v in f.items()})
            kp = f["keypoints"][0].detach().cpu().numpy().astype(np.float64)
            kp[:, 0] = kp[:, 0] * (w0 / ws_r) + 0.5
            kp[:, 1] = kp[:, 1] * (h0 / hs_r) + 0.5
            kpts_orig.append(kp.astype(np.float32))
    del extractor
    if use_cuda:
        torch.cuda.empty_cache()

    matcher = LightGlue(features="aliked", filter_threshold=0.25).to(dev).eval()
    n_imgs = len(image_arrays)
    db = pycolmap.Database.open(str(db_path))
    name_to_id = {img.name: img.image_id for img in db.read_all_images()}
    for i, nm in enumerate(names):
        db.write_keypoints(name_to_id[nm], kpts_orig[i])

    pair_lines: list[str] = []
    with torch.inference_mode():
        for i in range(n_imgs):
            fi = {k: v.to(dev) for k, v in feats[i].items()} if len(image_arrays) > 40 else feats[i]
            for j in range(i + 1, n_imgs):
                # For large captures (>35 frames), match sequential window +-8 plus stride-2 loop pairs
                if n_imgs > 35 and (j - i) > 8 and (i % 2 != 0 or j % 2 != 0):
                    continue
                fj = {k: v.to(dev) for k, v in feats[j].items()} if len(image_arrays) > 40 else feats[j]
                m_out = rbd(matcher({"image0": fi, "image1": fj}))
                matches = m_out["matches"].detach().cpu().numpy().astype(np.uint32)
                if len(matches) >= 25:
                    db.write_matches(name_to_id[names[i]], name_to_id[names[j]], matches)
                    pair_lines.append(f"{names[i]} {names[j]}")
    db.close()
    del matcher, feats
    if use_cuda:
        torch.cuda.empty_cache()
    gc.collect()

    if not pair_lines:
        return {"passed": False, "reason": "no_verified_pairs", "stats": {"n_total": n_imgs, "n_registered": 0}}

    pairs_path = work_dir / "pairs.txt"
    pairs_path.write_text("\n".join(pair_lines) + "\n", encoding="utf-8")
    ver_opts = pycolmap.TwoViewGeometryOptions()
    ver_opts.min_num_inliers = 25
    pycolmap.verify_matches(str(db_path), str(pairs_path), options=ver_opts)

    mapper_used = "global_mapping"
    maps = pycolmap.global_mapping(str(db_path), str(img_dir), str(sparse_dir))
    rec = max(maps.values(), key=lambda r: r.num_reg_images()) if maps else None
    glob_ok = (
        rec is not None
        and rec.num_reg_images() >= max(BA_MIN_REG_FRAMES, int(math.ceil(BA_MIN_REG_RATIO * n_imgs)))
        and rec.compute_mean_reprojection_error() < BA_MAX_REPROJ_PX
    )
    if not glob_ok:
        inc_dir = work_dir / "sparse_inc"
        if inc_dir.exists():
            shutil.rmtree(inc_dir)
        inc_dir.mkdir(parents=True)
        inc_opts = pycolmap.IncrementalPipelineOptions()
        inc_opts.min_num_matches = 20
        maps_inc = pycolmap.incremental_mapping(str(db_path), str(img_dir), str(inc_dir), options=inc_opts)
        rec_inc = max(maps_inc.values(), key=lambda r: r.num_reg_images()) if maps_inc else None
        if rec_inc is not None and (
            rec is None
            or rec_inc.num_reg_images() > rec.num_reg_images()
            or (
                rec_inc.num_reg_images() == rec.num_reg_images()
                and rec_inc.compute_mean_reprojection_error() < rec.compute_mean_reprojection_error()
            )
        ):
            rec = rec_inc
            mapper_used = "incremental_mapping"

    if rec is None:
        return {"passed": False, "reason": "sfm_failed", "stats": {"n_total": n_imgs, "n_registered": 0}}

    ba_opts = pycolmap.BundleAdjustmentOptions()
    ba_opts.refine_focal_length = True
    ba_opts.refine_extra_params = True
    pycolmap.bundle_adjustment(rec, ba_opts)

    n_reg = int(rec.num_reg_images())
    reproj = float(rec.compute_mean_reprojection_error())
    reg_ratio = n_reg / max(1, n_imgs)
    passed = (reg_ratio >= BA_MIN_REG_RATIO) and (n_reg >= BA_MIN_REG_FRAMES) and (reproj < BA_MAX_REPROJ_PX)

    cam = next(iter(rec.cameras.values()))
    K_ba = cam.calibration_matrix().astype(np.float64)
    p = np.asarray(cam.params, dtype=np.float64)
    if cam.model == pycolmap.CameraModelId.OPENCV:
        dist_ba = np.array([p[4], p[5], p[6], p[7], 0.0], dtype=np.float64)
    elif cam.model == pycolmap.CameraModelId.RADIAL:
        dist_ba = np.array([p[3], p[4], 0.0, 0.0, 0.0], dtype=np.float64)
    elif cam.model == pycolmap.CameraModelId.SIMPLE_RADIAL:
        dist_ba = np.array([p[3], 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        dist_ba = np.zeros(5, dtype=np.float64)

    name_to_idx = {nm: i for i, nm in enumerate(names)}
    c2w_map: dict[int, np.ndarray] = {}
    obs_by_view: dict[int, list[tuple[float, float, float]]] = {}

    for img in rec.images.values():
        if not img.has_pose:
            continue
        vi = name_to_idx[img.name]
        cfw = img.cam_from_world()
        R_cw = cfw.rotation.matrix().astype(np.float64)
        t_cw = np.asarray(cfw.translation, dtype=np.float64)
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = R_cw.T
        c2w[:3, 3] = -R_cw.T @ t_cw
        c2w_map[vi] = c2w

        obs = []
        for p2d in img.points2D:
            if not p2d.has_point3D():
                continue
            p3d = rec.points3D[p2d.point3D_id]
            if p3d.error > 2.0 or p3d.track.length() < 2:
                continue
            Xc = R_cw @ np.asarray(p3d.xyz, dtype=np.float64) + t_cw
            if Xc[2] <= 0.05:
                continue
            obs.append((float(p2d.xy[0]), float(p2d.xy[1]), float(Xc[2])))
        obs_by_view[vi] = obs

    return {
        "passed": passed,
        "reason": "ok" if passed else f"gate_failed(reg={n_reg}/{n_imgs}, reproj={reproj:.2f}px)",
        "c2w": c2w_map,
        "K": K_ba,
        "dist": dist_ba,
        "obs_by_view": obs_by_view,
        "stats": {
            "mapper": mapper_used,
            "n_total": n_imgs,
            "n_registered": n_reg,
            "registered_ratio": round(reg_ratio, 3),
            "n_points3D": int(rec.num_points3D()),
            "mean_reproj_px": round(reproj, 3),
            "fx": round(float(K_ba[0, 0]), 2),
            "fy": round(float(K_ba[1, 1]), 2),
            "k1": round(float(dist_ba[0]), 5),
            "k2": round(float(dist_ba[1]), 5),
            "sec_ba": round(time.time() - t0, 2),
        },
    }


def _scale_ba_result(ba: dict[str, Any], s: float, R: np.ndarray | None = None, t: np.ndarray | None = None) -> dict[str, Any]:
    R = np.eye(3, dtype=np.float64) if R is None else R
    t = np.zeros(3, dtype=np.float64) if t is None else t
    new_c2w = {}
    for vi, T in ba["c2w"].items():
        Tn = np.eye(4, dtype=np.float64)
        Tn[:3, :3] = R @ T[:3, :3]
        Tn[:3, 3] = s * (R @ T[:3, 3]) + t
        new_c2w[vi] = Tn
    new_obs = {
        vi: [(u, v, z * s) for (u, v, z) in obs]
        for vi, obs in ba["obs_by_view"].items()
    }
    return {**ba, "c2w": new_c2w, "obs_by_view": new_obs}


# ---------------------------------------------------------------------------
# Stage 3: Dense GPU Depth (MapAnything-Apache / DA3-BASE) + Open3D TSDF -> mesh.glb
# ---------------------------------------------------------------------------

def _run_dense_mapanything_posed(
    undist_imgs: list[np.ndarray],
    c2ws: list[np.ndarray],
    K_undist: np.ndarray,
    tmp_dir: Path,
    metric_scale: bool = True,
) -> dict[str, Any]:
    """Run MapAnything-Apache conditioned on undistorted images + BA poses + K_undist."""
    import torch
    from mapanything.utils.image import preprocess_inputs
    from roomfit.reconstruct import MAX_SIDE, run_mapanything
    from roomfit.worker import view_grids

    tmp_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    raw_views: list[dict[str, Any]] = []
    for i, (im, T) in enumerate(zip(undist_imgs, c2ws)):
        pil = Image.fromarray(im)
        full_w, full_h = pil.size
        if max(full_w, full_h) > MAX_SIDE:
            r = MAX_SIDE / max(full_w, full_h)
            pil = pil.resize((round(full_w * r), round(full_h * r)), Image.LANCZOS)
        p = tmp_dir / f"{i:03d}.jpg"
        pil.save(p, "JPEG", quality=92)
        arr = np.asarray(pil)
        sx, sy = arr.shape[1] / full_w, arr.shape[0] / full_h
        K_s = np.array([
            [K_undist[0, 0] * sx, 0.0, (K_undist[0, 2] + 0.5) * sx - 0.5],
            [0.0, K_undist[1, 1] * sy, (K_undist[1, 2] + 0.5) * sy - 0.5],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32)
        vdict: dict[str, Any] = {
            "img": torch.from_numpy(arr.copy()),
            "intrinsics": torch.from_numpy(K_s),
            "camera_poses": torch.from_numpy(T.astype(np.float32)),
            "is_metric_scale": torch.tensor([bool(metric_scale)]),
        }
        paths.append(p)
        raw_views.append(vdict)

    views = preprocess_inputs(raw_views)
    raw = run_mapanything(paths, views=views)
    grids = view_grids(raw)
    depths, masks, confs = [], [], []
    pt0 = 0
    for v, (m, xyz) in enumerate(grids):
        k = int(m.sum())
        c_full = np.zeros(m.shape, dtype=np.float32)
        c_full[m] = raw["conf"][pt0:pt0 + k]
        pt0 += k
        T_out = raw["cam2world"][v]
        pc = (xyz.astype(np.float64) - T_out[:3, 3]) @ T_out[:3, :3]
        z = np.where(m & np.isfinite(pc[..., 2]) & (pc[..., 2] > 0.05), pc[..., 2], np.nan)
        depths.append(z)
        masks.append(m & np.isfinite(z))
        confs.append(c_full)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return {
        "backend": "mapanything-apache",
        "depths": depths,
        "masks": masks,
        "confs": confs,
        "view_images": raw["view_images"],
        "meta": raw["meta"],
    }


def _run_dense_da3_base_posed(
    undist_imgs: list[np.ndarray],
    c2ws: list[np.ndarray],
    K_undist: np.ndarray,
) -> dict[str, Any]:
    """Run Apache-2.0 DA3-BASE conditioned on undistorted images + BA poses + K_undist."""
    import torch
    from depth_anything_3.api import DepthAnything3

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = len(undist_imgs)
    w2c = np.stack([np.linalg.inv(T) for T in c2ws]).astype(np.float32)
    Ks = np.stack([K_undist.astype(np.float32)] * n)

    t0 = time.time()
    model = DepthAnything3.from_pretrained("depth-anything/DA3-BASE").to(dev).eval()
    t_load = time.time() - t0
    t1 = time.time()
    with torch.inference_mode():
        pr = model.inference(undist_imgs, extrinsics=w2c, intrinsics=Ks)
    t_inf = time.time() - t1

    depth = pr.depth.astype(np.float64)
    conf = (pr.conf if pr.conf is not None else np.ones_like(pr.depth)).astype(np.float32)
    proc = pr.processed_images.astype(np.uint8)
    masks = [np.isfinite(depth[v]) & (depth[v] > 0.05) & (conf[v] >= np.percentile(conf[v], 10)) for v in range(n)]

    del model, pr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return {
        "backend": "da3-base-apache",
        "depths": [depth[v] for v in range(n)],
        "masks": masks,
        "confs": [conf[v] for v in range(n)],
        "view_images": proc,
        "meta": {
            "model": "depth-anything/DA3-BASE",
            "device": str(dev),
            "n_views": n,
            "sec_model_load": round(t_load, 1),
            "sec_inference": round(t_inf, 1),
        },
    }


def _build_raw_from_ba_depths(
    depths_m: list[np.ndarray],
    masks: list[np.ndarray],
    confs: list[np.ndarray],
    view_images: np.ndarray,
    c2ws: list[np.ndarray],
    src_wh: tuple[int, int],
    K_undist: np.ndarray,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Pack BA-aligned metric depths + exact BA poses into standard RoomFit `raw` dict."""
    ws, hs = src_wh
    pts_l, cols_l, conf_l, ci_l, intr_l, hw_l, bits_l = [], [], [], [], [], [], []
    for v, (d, m, cf) in enumerate(zip(depths_m, masks, confs)):
        hm, wm = d.shape
        s_grid = max(wm / ws, hm / hs)
        ox, oy = (ws * s_grid - wm) / 2.0, (hs * s_grid - hm) / 2.0
        Km = np.array([
            [K_undist[0, 0] * s_grid, 0.0, K_undist[0, 2] * s_grid - ox],
            [0.0, K_undist[1, 1] * s_grid, K_undist[1, 2] * s_grid - oy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        u, vv = np.meshgrid(np.arange(wm, dtype=np.float64) + 0.5, np.arange(hm, dtype=np.float64) + 0.5)
        pc = np.stack([(u - Km[0, 2]) / Km[0, 0] * d, (vv - Km[1, 2]) / Km[1, 1] * d, d], axis=-1)
        T = c2ws[v]
        pw = pc @ T[:3, :3].T + T[:3, 3]
        ok = m & np.isfinite(pw).all(axis=-1) & (d > 0.1) & (d < 15.0)
        pts_l.append(pw[ok].astype(np.float32))
        cols_l.append(view_images[v][ok].astype(np.uint8))
        conf_l.append(cf[ok].astype(np.float32))
        ci_l.append(np.full(int(ok.sum()), v, dtype=np.int32))
        intr_l.append(Km)
        hw_l.append([hm, wm])
        bits_l.append(np.packbits(ok.ravel()))

    return {
        "points": np.concatenate(pts_l),
        "colors": np.concatenate(cols_l),
        "conf": np.concatenate(conf_l),
        "cam_index": np.concatenate(ci_l),
        "cam2world": np.stack(c2ws).astype(np.float64),
        "intrinsics": np.stack(intr_l).astype(np.float64),
        "image_hw": np.array(hw_l, dtype=np.int64),
        "valid_bits": np.concatenate(bits_l),
        "view_images": view_images.astype(np.uint8),
        "meta": meta,
    }


def fuse_tsdf_to_mesh_glb(
    depths_m: list[np.ndarray],
    masks: list[np.ndarray],
    rgbs_undist: list[np.ndarray],
    c2ws: list[np.ndarray],
    src_wh: tuple[int, int],
    K_undist: np.ndarray,
    T_room_from_world: np.ndarray,
    out_glb: Path,
    voxel_length: float = TSDF_VOXEL_M,
    sdf_trunc: float = TSDF_TRUNC_M,
    target_triangles: int = MESH_TARGET_TRIANGLES,
) -> dict[str, Any]:
    """Fuse BA-aligned metric depths via Open3D ScalableTSDFVolume -> clean mesh -> binary mesh.glb."""
    import open3d as o3d
    import trimesh

    t0 = time.time()
    ws, hs = src_wh
    hm, wm = depths_m[0].shape
    s_grid = max(wm / ws, hm / hs)
    ox, oy = (ws * s_grid - wm) / 2.0, (hs * s_grid - hm) / 2.0
    Km = np.array([
        [K_undist[0, 0] * s_grid, 0.0, K_undist[0, 2] * s_grid - ox],
        [0.0, K_undist[1, 1] * s_grid, K_undist[1, 2] * s_grid - oy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    o3d_intr = o3d.camera.PinholeCameraIntrinsic(wm, hm, Km[0, 0], Km[1, 1], Km[0, 2], Km[1, 2])

    # Sanity-normalize depth scale if depths are far outside realistic room range (0.2m..12m)
    valid_vals = np.concatenate([d[m & np.isfinite(d) & (d > 0.01)] for d, m in zip(depths_m, masks)])
    if len(valid_vals) == 0:
        return {"ok": False, "reason": "no_valid_depths", "triangles": 0}
    med_depth = float(np.median(valid_vals))
    if med_depth < 0.25 or med_depth > 15.0:
        return {"ok": False, "reason": f"depth_out_of_metric_range({med_depth:.3f}m)", "triangles": 0}

    # Use modern Open3D Tensor VoxelBlockGrid (CUDA-accelerated on Colab GPU, reliable on Open3D >=0.18)
    # with graceful fallback to legacy ScalableTSDFVolume if o3d.t is unavailable.
    mesh = None
    backend_used = "voxel_block_grid"
    use_vbg = hasattr(o3d, "t") and hasattr(o3d.t.geometry, "VoxelBlockGrid")
    if use_vbg:
        # Use CPU:0 for Open3D VoxelBlockGrid (~1s for 15-80 room views, avoids CUDA 13.x PTX-JIT hangs
        # on Turing/T4 and keeps GPU VRAM free for PyTorch inference).
        o3d_dev = o3d.core.Device("CPU:0")
        vbg = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"),
            attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
            attr_channels=((1,), (1,), (3,)),
            voxel_size=float(voxel_length),
            block_resolution=16,
            block_count=50000,
            device=o3d_dev,
        )
        K_t = o3d.core.Tensor(Km, dtype=o3d.core.float64)
        trunc_mult = float(max(2.0, sdf_trunc / max(voxel_length, 1e-4)))
        for d_v, m_v, rgb_v, T_v in zip(depths_m, masks, rgbs_undist, c2ws):
            d_clean = np.where(m_v & np.isfinite(d_v) & (d_v > 0.15) & (d_v < 10.0), d_v, 0.0)
            d_mm = np.clip(np.round(d_clean * 1000.0), 0.0, 65000.0).astype(np.uint16)
            if rgb_v.shape[:2] != (hm, wm):
                w_rs, h_rs = int(round(ws * s_grid)), int(round(hs * s_grid))
                rgb_rs = cv2.resize(rgb_v, (w_rs, h_rs), interpolation=cv2.INTER_AREA)
                x0, y0 = int(round((w_rs - wm) / 2.0)), int(round((h_rs - hm) / 2.0))
                rgb_crop = np.ascontiguousarray(rgb_rs[y0:y0 + hm, x0:x0 + wm], dtype=np.uint8)
            else:
                rgb_crop = np.ascontiguousarray(rgb_v, dtype=np.uint8)

            t_depth = o3d.t.geometry.Image(o3d.core.Tensor(np.ascontiguousarray(d_mm), device=o3d_dev))
            t_color = o3d.t.geometry.Image(o3d.core.Tensor(rgb_crop, device=o3d_dev))
            w2c = o3d.core.Tensor(np.ascontiguousarray(np.linalg.inv(T_v), dtype=np.float64))
            frustum = vbg.compute_unique_block_coordinates(
                t_depth, K_t, w2c, depth_scale=1000.0, depth_max=8.0, trunc_voxel_multiplier=trunc_mult
            )
            if frustum.shape[0] == 0:
                continue
            vbg.integrate(
                frustum, t_depth, t_color, K_t, K_t, w2c,
                depth_scale=1000.0, depth_max=8.0, trunc_voxel_multiplier=trunc_mult,
            )

        w_thresh = 1.5 if len(depths_m) >= 3 else 0.5
        mesh = vbg.extract_triangle_mesh(weight_threshold=w_thresh).to_legacy()
        if len(mesh.triangles) == 0 and w_thresh > 0.5:
            mesh = vbg.extract_triangle_mesh(weight_threshold=0.5).to_legacy()
    else:
        backend_used = "scalable_tsdf"
        vol = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_length,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )
        for d_v, m_v, rgb_v, T_v in zip(depths_m, masks, rgbs_undist, c2ws):
            d_clean = np.where(m_v & np.isfinite(d_v) & (d_v > 0.15) & (d_v < 10.0), d_v, 0.0).astype(np.float32)
            if rgb_v.shape[:2] != (hm, wm):
                w_rs, h_rs = int(round(ws * s_grid)), int(round(hs * s_grid))
                rgb_rs = cv2.resize(rgb_v, (w_rs, h_rs), interpolation=cv2.INTER_AREA)
                x0, y0 = int(round((w_rs - wm) / 2.0)), int(round((h_rs - hm) / 2.0))
                rgb_crop = np.ascontiguousarray(rgb_rs[y0:y0 + hm, x0:x0 + wm])
            else:
                rgb_crop = np.ascontiguousarray(rgb_v)

            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(rgb_crop),
                o3d.geometry.Image(np.ascontiguousarray(d_clean)),
                depth_scale=1.0,
                depth_trunc=8.0,
                convert_rgb_to_intensity=False,
            )
            w2c = np.ascontiguousarray(np.linalg.inv(T_v), dtype=np.float64)
            vol.integrate(rgbd, o3d_intr, w2c)
        mesh = vol.extract_triangle_mesh()

    if mesh is None or len(mesh.triangles) == 0:
        return {"ok": False, "reason": "empty_tsdf", "triangles": 0, "tsdf_backend": backend_used}

    # Remove tiny disconnected floating noise clusters
    tri_clusters, cluster_n_tris, _ = mesh.cluster_connected_triangles()
    tri_clusters = np.asarray(tri_clusters)
    cluster_n_tris = np.asarray(cluster_n_tris)
    if len(cluster_n_tris) > 1:
        min_keep = max(200, int(0.01 * cluster_n_tris.max()))
        remove_mask = cluster_n_tris[tri_clusters] < min_keep
        mesh.remove_triangles_by_mask(remove_mask)
        mesh.remove_unreferenced_vertices()

    if len(mesh.triangles) > target_triangles:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_triangles)

    # Transform strictly into RoomFit room coordinates (SO(3) T_room_from_world)
    mesh.transform(np.asarray(T_room_from_world, dtype=np.float64))
    mesh.compute_vertex_normals()

    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.triangles, dtype=np.int32)
    vcols = np.asarray(mesh.vertex_colors, dtype=np.float32)
    if len(vcols) == len(verts):
        rgba = np.concatenate([
            np.clip(np.round(vcols * 255.0), 0, 255).astype(np.uint8),
            np.full((len(verts), 1), 255, dtype=np.uint8),
        ], axis=1)
    else:
        rgba = None

    tm = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=rgba, process=False)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    tm.export(str(out_glb), file_type="glb")

    return {
        "ok": True,
        "vertices": int(len(verts)),
        "triangles": int(len(faces)),
        "size_mb": round(out_glb.stat().st_size / (1024 * 1024), 2),
        "voxel_length_m": voxel_length,
        "sec_tsdf": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Packaging & Export Helpers (bundle.zip + Standalone .roomfit.json)
# ---------------------------------------------------------------------------

_ALLOWED_BUNDLE_MEMBER = re.compile(
    r"^(room\.json|cloud\.bin|mesh\.glb|views/views\.json|views/\d{3}\.(jpg|xyz)|surfaces/(wall_\d{1,3}|floor)\.jpg)$"
)


def package_bundle_zip(job_dir: Path, out_zip: Path) -> Path:
    """Package RoomFit job outputs into `bundle.zip` matching remote_gpu.py's strict whitelist."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
        for top in ("room.json", "cloud.bin", "mesh.glb"):
            p = job_dir / top
            if p.is_file() and _ALLOWED_BUNDLE_MEMBER.fullmatch(top):
                zf.write(p, arcname=top)
        for sub in ("views", "surfaces"):
            sdir = job_dir / sub
            if sdir.is_dir():
                for f in sorted(sdir.iterdir()):
                    arc = f"{sub}/{f.name}"
                    if f.is_file() and _ALLOWED_BUNDLE_MEMBER.fullmatch(arc):
                        zf.write(f, arcname=arc)
    return out_zip


def export_roomfit_json(
    job_dir: Path,
    room_name: str,
    out_path: Path,
    max_views: int = 8,
) -> Path:
    """Export standalone offline `.roomfit.json` (kind='recon') for direct Web UI import.

    Includes `cloudB64`, `views` (jpgB64 + xyzB64), `surfacesB64`, and optional `meshGlbB64`
    (base64 binary glTF 2.0) when `mesh.glb` exists.
    """
    room = json.loads((job_dir / "room.json").read_text(encoding="utf-8"))
    if (job_dir / "surfaces" / "surfaces.json").exists():
        room["surfaces"] = json.loads((job_dir / "surfaces" / "surfaces.json").read_text(encoding="utf-8"))
    cloud_bytes = (job_dir / "cloud.bin").read_bytes() if (job_dir / "cloud.bin").is_file() else b""

    views_payload = []
    vdir = job_dir / "views"
    if (vdir / "views.json").is_file():
        meta = json.loads((vdir / "views.json").read_text(encoding="utf-8"))
        pick = (
            meta
            if len(meta) <= max_views
            else [meta[round(i * (len(meta) - 1) / (max_views - 1))] for i in range(max_views)]
        )
        for v in pick:
            jpg_p = vdir / f"{v['n']:03d}.jpg"
            xyz_p = vdir / f"{v['n']:03d}.xyz"
            if jpg_p.is_file() and xyz_p.is_file():
                views_payload.append({
                    "n": v["n"],
                    "w": v["w"],
                    "h": v["h"],
                    "jpgB64": base64.b64encode(jpg_p.read_bytes()).decode("ascii"),
                    "xyzB64": base64.b64encode(xyz_p.read_bytes()).decode("ascii"),
                })

    surfaces_b64 = {}
    sdir = job_dir / "surfaces"
    if sdir.is_dir():
        for f in sorted(sdir.glob("*.jpg")):
            surfaces_b64[f.name] = base64.b64encode(f.read_bytes()).decode("ascii")

    mesh_p = job_dir / "mesh.glb"
    mesh_b64 = base64.b64encode(mesh_p.read_bytes()).decode("ascii") if mesh_p.is_file() else None

    payload: dict[str, Any] = {
        "app": "roomfit",
        "kind": "recon",
        "version": 1,
        "exportedAt": datetime.now(timezone.utc).isoformat(),
        "name": room_name,
        "note": "RoomFit Colab GPU 復元結果（元の高解像度写真は含みません）。",
        "jobResult": {
            **room,
            "has_mesh": bool(mesh_b64),
            "views": [{k: v[k] for k in ("n", "w", "h")} for v in views_payload],
        },
        "views": views_payload,
        "cloudB64": base64.b64encode(cloud_bytes).decode("ascii") if cloud_bytes else None,
        "surfacesB64": surfaces_b64,
    }
    if mesh_b64 is not None:
        payload["meshGlbB64"] = mesh_b64

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# End-to-End Entrypoints (Photos & Android ARCore .zip)
# ---------------------------------------------------------------------------

def _finalize_outputs(
    raw: dict[str, Any],
    job_dir: Path,
    src_photos: list[Path],
    pre_images: list[Path],
    pipeline_mode: str,
    gpu_info: dict[str, Any],
    scale_src: str,
    ba_stats: dict[str, Any] | None = None,
    ba_marker: dict[str, Any] | None = None,
    tsdf_inputs: dict[str, Any] | None = None,
    up_hint: np.ndarray | None = None,
    ar_photo_rotated: bool = False,
) -> dict[str, Any]:
    """Generate room.json, cloud.bin, views/, surfaces/, marker_scale, and optional mesh.glb."""
    from roomfit.textures import ViewData, make_surfaces, photo_mapping
    from roomfit.worker import add_marker_scale, save_surfaces, structure_from_raw, view_grids

    if up_hint is not None:
        raw.setdefault("meta", {})["ar_up_world"] = np.asarray(up_hint, dtype=float).tolist()

    room = structure_from_raw(raw, job_dir)
    room["scale_source"] = scale_src

    # Build ViewData list directly from provided photo paths (no dependency on job_dir/upload)
    T_room = np.asarray(room["T_room_from_world"], dtype=np.float64)
    grids = view_grids(raw)
    loaded_photos: list[tuple[np.ndarray, tuple[int, int]]] = []
    for vi in range(min(len(grids), len(src_photos), len(pre_images))):
        with Image.open(src_photos[vi]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            if ar_photo_rotated:
                im = im.rotate(-90, expand=True)
            photo = np.asarray(im)
        with Image.open(pre_images[vi]) as im:
            pre_wh = im.size
        loaded_photos.append((photo, pre_wh))

    def _build_views(T_mat: np.ndarray) -> list[ViewData]:
        out: list[ViewData] = []
        for vi, (photo, pre_wh) in enumerate(loaded_photos):
            m, xyz = grids[vi]
            grid_room = xyz.astype(np.float64) @ T_mat[:3, :3].T + T_mat[:3, 3]
            grid_room[~m] = np.nan
            c2r = T_mat @ raw["cam2world"][vi]
            out.append(
                ViewData(
                    cam2room=c2r,
                    K=raw["intrinsics"][vi],
                    grid_room=grid_room,
                    photo=photo,
                    to_photo=photo_mapping(m.shape, pre_wh, (photo.shape[1], photo.shape[0])),
                )
            )
        return out

    views_room = _build_views(T_room)

    if ba_marker is not None and ba_marker.get("factor") is not None:
        # Scale has already been locked into BA coordinates; record factor=1.0 verification metadata
        room["marker_scale"] = {**ba_marker, "applied_in_ba": True, "factor": 1.0}
    else:
        add_marker_scale(room, job_dir, views_room if views_room else None)

    # Render photo surfaces using T_plan_from_world when rectified, without looking up job_dir/upload
    T_plan_raw = (room.get("diagnostics") or {}).get("T_plan_from_world")
    surf_views = _build_views(np.asarray(T_plan_raw, dtype=np.float64)) if T_plan_raw is not None else views_room
    if surf_views:
        room["surfaces"] = save_surfaces(
            make_surfaces(room["outline"], room["edge_status"], room["ceiling_height"], surf_views),
            job_dir,
        )

    mesh_stats: dict[str, Any] = {"ok": False, "triangles": 0}
    if tsdf_inputs is not None:
        try:
            mesh_stats = fuse_tsdf_to_mesh_glb(
                depths_m=tsdf_inputs["depths_m"],
                masks=tsdf_inputs["masks"],
                rgbs_undist=tsdf_inputs["rgbs_undist"],
                c2ws=tsdf_inputs["c2ws"],
                src_wh=tsdf_inputs["src_wh"],
                K_undist=tsdf_inputs["K_undist"],
                T_room_from_world=T_room,
                out_glb=job_dir / "mesh.glb",
            )
        except Exception as exc:
            mesh_stats = {"ok": False, "reason": f"tsdf_error: {exc}", "triangles": 0}

    has_mesh = bool(mesh_stats.get("ok")) and (job_dir / "mesh.glb").is_file()
    room["has_mesh"] = has_mesh
    diag = room.setdefault("diagnostics", {})
    diag["gpu_backend"] = f"{gpu_info['gpu']} ({gpu_info['vram_gb']}GB)"
    diag["pipeline_mode"] = pipeline_mode
    if ba_stats is not None:
        diag["ba_registered"] = f"{ba_stats.get('n_registered', 0)}/{ba_stats.get('n_total', 0)}"
        diag["ba_reproj_px"] = ba_stats.get("mean_reproj_px")
        diag["ba_stats"] = ba_stats
    diag["mesh"] = mesh_stats

    (job_dir / "room.json").write_text(json.dumps(room, ensure_ascii=False, indent=1), encoding="utf-8")
    return room


def _run_fallback_mapanything_photos(
    sorted_photos: list[Path],
    job_dir: Path,
    gpu_info: dict[str, Any],
    ba_stats: dict[str, Any] | None = None,
    ba_reason: str = "fallback",
) -> dict[str, Any]:
    """GPU fallback: MapAnything-Apache (+ chunked stitching if >24) + photo-only mvconf >= 0.25."""
    from roomfit.reconstruct import choose_target_size, preprocess_images, run_mapanything
    from roomfit.stitch import merge_raws, plan_chunks

    pre_dir = job_dir / "images"
    imgs = preprocess_images(sorted_photos, pre_dir)
    # On GPU, single-pass up to 24 frames (vs 16 on 16GB CPU)
    single_max = 24 if gpu_info["device"] == "cuda" else 16
    chunks = plan_chunks(len(imgs), size=min(20, single_max), shared=3, single_max=single_max)
    if len(chunks) == 1:
        raw = run_mapanything(imgs)
    else:
        target_size = choose_target_size(imgs)
        raws = [run_mapanything([imgs[i] for i in ch], target_size=target_size) for ch in chunks]
        raw = merge_raws(raws, shared=3)

    return _finalize_outputs(
        raw=raw,
        job_dir=job_dir,
        src_photos=sorted_photos,
        pre_images=imgs,
        pipeline_mode=f"fallback_mapanything({ba_reason})",
        gpu_info=gpu_info,
        scale_src="model",
        ba_stats=ba_stats,
        tsdf_inputs=None,
    )


def reconstruct_photos(
    photo_paths: list[Path],
    work_dir: Path,
    mode: str = "auto",
) -> dict[str, Any]:
    """Reconstruct a room from 2..80 photos using the Gated Hybrid BA + Dense GPU + TSDF pipeline."""
    from roomfit.reconstruct import sort_paths_by_exif

    if mode not in ALLOWED_MODES:
        mode = "auto"
    if len(photo_paths) < 2 or len(photo_paths) > MAX_PHOTOS:
        raise ValueError(f"Expected 2..{MAX_PHOTOS} photos, got {len(photo_paths)}")

    work_dir.mkdir(parents=True, exist_ok=True)
    gpu_info = _get_device_info()
    sorted_photos = sort_paths_by_exif(list(photo_paths))

    if mode == "mapanything":
        return _run_fallback_mapanything_photos(sorted_photos, work_dir, gpu_info, ba_reason="requested_mapanything")

    # Load EXIF-oriented RGB photos; verify consistent dimensions for shared-camera OPENCV BA
    loaded_imgs = [np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB")) for p in sorted_photos]
    shapes = {im.shape[:2] for im in loaded_imgs}
    if len(shapes) > 1:
        # Mixed resolutions/orientations -> resize to median orientation or fallback
        return _run_fallback_mapanything_photos(sorted_photos, work_dir, gpu_info, ba_reason="mixed_resolution")

    hs, ws = loaded_imgs[0].shape[:2]
    focal_prior = _exif_focal_prior(sorted_photos[0], ws, hs)
    ba = run_gated_global_ba(loaded_imgs, work_dir / "ba_work", focal_prior=focal_prior, device=gpu_info["device"])
    if not ba.get("passed"):
        return _run_fallback_mapanything_photos(
            sorted_photos, work_dir, gpu_info, ba_stats=ba.get("stats"), ba_reason=str(ba.get("reason", "ba_gate"))
        )

    reg_idx = sorted(ba["c2w"].keys())
    K_undist, _ = cv2.getOptimalNewCameraMatrix(ba["K"], ba["dist"], (ws, hs), alpha=0.0)
    undist_map = {vi: cv2.undistort(loaded_imgs[vi], ba["K"], ba["dist"], None, K_undist) for vi in reg_idx}

    # Stage 2: Priority 1 — Multi-view BA AprilTag 36h11 metric scale lock
    ba_marker = estimate_ba_apriltag_scale(undist_map, ba["c2w"], K_undist, size_m=MARKER_SIZE_M)
    scale_src = "ba_model"
    if ba_marker is not None and ba_marker.get("factor") is not None:
        ba = _scale_ba_result(ba, float(ba_marker["factor"]))
        scale_src = "ba_marker"

    reg_undist = [undist_map[vi] for vi in reg_idx]
    reg_c2w = [ba["c2w"][vi] for vi in reg_idx]
    reg_photos = [sorted_photos[vi] for vi in reg_idx]
    reg_obs = {k: ba["obs_by_view"].get(vi, []) for k, vi in enumerate(reg_idx)}

    # Stage 3: Dense GPU Depth (MapAnything-Apache for <=24 views or high_mapanything; DA3-BASE for 25..80 or fast_da3)
    use_da3 = (mode == "fast_da3") or (len(reg_idx) > 24 and mode != "high_mapanything")
    if scale_src == "ba_model":
        # Need metric surface scale anchor from MapAnything-Apache (first <=16 views) BEFORE aligning BA
        probe_n = min(len(reg_idx), 16)
        probe_idx = np.round(np.linspace(0, len(reg_idx) - 1, probe_n)).astype(int).tolist()
        ma_probe = _run_dense_mapanything_posed(
            [reg_undist[i] for i in probe_idx],
            [reg_c2w[i] for i in probe_idx],
            K_undist,
            work_dir / "dense_probe",
            metric_scale=False,
        )
        # Scale BA to match MapAnything's metric surface depth (NOT compressed camera centers!)
        probe_obs = {k: reg_obs[orig_i] for k, orig_i in enumerate(probe_idx)}
        _, al_probe = align_per_view_depths_log_ratio(
            ma_probe["depths"], ma_probe["masks"], probe_obs, (ws, hs),
            K_undist=K_undist, K_dist=ba["K"], dist=ba["dist"], input_is_undistorted=True,
        )
        s_to_metric = 1.0 / max(al_probe["global_scale"], 1e-6)
        ba = _scale_ba_result(ba, s_to_metric)
        reg_c2w = [ba["c2w"][vi] for vi in reg_idx]
        reg_obs = {k: ba["obs_by_view"].get(vi, []) for k, vi in enumerate(reg_idx)}
        if not use_da3 and len(reg_idx) == probe_n:
            dense = ma_probe
        else:
            dense = None
    else:
        dense = None

    if dense is None:
        if use_da3:
            dense = _run_dense_da3_base_posed(reg_undist, reg_c2w, K_undist)
        else:
            dense = _run_dense_mapanything_posed(
                reg_undist, reg_c2w, K_undist, work_dir / "dense_ma", metric_scale=(scale_src == "ba_marker")
            )

    aligned_depths, al_info = align_per_view_depths_log_ratio(
        dense["depths"], dense["masks"], reg_obs, (ws, hs),
        K_undist=K_undist, K_dist=ba["K"], dist=ba["dist"], input_is_undistorted=True,
    )

    # Save undistorted pre-images for RoomFit view/texture mapping
    pre_dir = work_dir / "images"
    pre_dir.mkdir(parents=True, exist_ok=True)
    pre_paths: list[Path] = []
    for k, im in enumerate(reg_undist):
        p = pre_dir / f"{k:03d}.jpg"
        Image.fromarray(im).save(p, "JPEG", quality=92)
        pre_paths.append(p)

    meta = {
        **dense["meta"],
        "pipeline": f"hybrid_ba_{dense['backend']}",
        "depth_alignment": al_info,
        "ba": ba["stats"],
    }
    raw = _build_raw_from_ba_depths(
        aligned_depths, dense["masks"], dense["confs"], dense["view_images"], reg_c2w, (ws, hs), K_undist, meta
    )
    return _finalize_outputs(
        raw=raw,
        job_dir=work_dir,
        src_photos=pre_paths,
        pre_images=pre_paths,
        pipeline_mode=f"hybrid_ba_{dense['backend']}_tsdf",
        gpu_info=gpu_info,
        scale_src=scale_src,
        ba_stats=ba["stats"],
        ba_marker=ba_marker,
        tsdf_inputs={
            "depths_m": aligned_depths,
            "masks": dense["masks"],
            "rgbs_undist": reg_undist,
            "c2ws": reg_c2w,
            "src_wh": (ws, hs),
            "K_undist": K_undist,
        },
    )


def reconstruct_capture_zip(
    zip_path: Path,
    work_dir: Path,
    mode: str = "auto",
) -> dict[str, Any]:
    """Reconstruct a room from an Android ARCore capture `.zip` on Colab GPU."""
    from roomfit.ar_views import _frames, _load_session_dist, _rotated, _undistort_K, build_views, extract_capture, plan_views
    from roomfit.reconstruct import run_mapanything

    if mode not in ALLOWED_MODES:
        mode = "auto"
    work_dir.mkdir(parents=True, exist_ok=True)
    gpu_info = _get_device_info()
    cap_dir = extract_capture(zip_path, work_dir / "capture")
    frames = _frames(cap_dir)
    if len(frames) < 3:
        raise ValueError("Capture zip contains fewer than 3 valid frames")

    # Select up to 60 evenly/overlap-covered frames for GPU BA (all frames if <=60)
    if len(frames) > 60:
        idx_sub = np.round(np.linspace(0, len(frames) - 1, 60)).astype(int).tolist()
        frames = [frames[i] for i in idx_sub]

    # Check Camera2 lensDistortion & hardware ToF gate
    dist_cv = _load_session_dist(cap_dir)
    sess_path = cap_dir / "session.json"
    sess_meta = json.loads(sess_path.read_text(encoding="utf-8")) if sess_path.is_file() else {}
    has_hw_depth = sess_meta.get("hasHardwareDepth") is True

    ar_imgs: list[np.ndarray] = []
    ar_c2w: list[np.ndarray] = []
    ar_Ks: list[np.ndarray] = []
    for f in frames:
        with Image.open(cap_dir / f"{f['id']}.jpg") as im:
            arr_raw = np.asarray(im.convert("RGB"))
        K_use = None
        if dist_cv is not None:
            K_orig, K_use = _undistort_K(f, dist_cv)
            arr_raw = cv2.undistort(arr_raw, K_orig, dist_cv, None, K_use)
        arr_rot = np.asarray(Image.fromarray(arr_raw).rotate(-90, expand=True))
        K_rot, c2w = _rotated(f, K_override=K_use)
        ar_imgs.append(arr_rot)
        ar_c2w.append(c2w)
        ar_Ks.append(K_rot)

    ar_c2w_arr = np.stack(ar_c2w)
    hs, ws = ar_imgs[0].shape[:2]

    # Run Gated Global BA unless explicit mapanything fallback requested
    ba = {"passed": False, "reason": "requested_mapanything", "stats": None}
    if mode != "mapanything":
        K0 = ar_Ks[0]
        ba = run_gated_global_ba(
            ar_imgs,
            work_dir / "ba_work",
            focal_prior=(float(K0[0, 0]), float(K0[1, 1]), float(K0[0, 2]), float(K0[1, 2])),
            device=gpu_info["device"],
        )

    if not ba.get("passed"):
        # Clean fallback to hardened server ARCore MapAnything pipeline on GPU
        from roomfit.worker import _ar_up_in_world

        plan = plan_views(cap_dir)
        imgs, views = build_views(cap_dir, work_dir / "images", plan)
        raw = run_mapanything(imgs, views=views)
        raw["meta"]["ar_frames"] = {"ids": plan["ids"], "posed": plan["posed"]}
        raw["meta"]["pose_check"] = plan["pose_check"]
        up_hint = _ar_up_in_world(raw["cam2world"], plan["c2w"]) if "cam2world" in raw else None
        src_paths = [cap_dir / f"{fid}.jpg" for fid in plan["ids"]]
        return _finalize_outputs(
            raw=raw,
            job_dir=work_dir,
            src_photos=src_paths,
            pre_images=imgs,
            pipeline_mode=f"fallback_ar_mapanything({ba.get('reason', 'ba_gate')})",
            gpu_info=gpu_info,
            scale_src="ar_pose" if any(plan["posed"]) else "model",
            ba_stats=ba.get("stats"),
            up_hint=up_hint,
            ar_photo_rotated=True,
        )

    reg_idx = sorted(ba["c2w"].keys())
    K_undist, _ = cv2.getOptimalNewCameraMatrix(ba["K"], ba["dist"], (ws, hs), alpha=0.0)
    undist_map = {vi: cv2.undistort(ar_imgs[vi], ba["K"], ba["dist"], None, K_undist) for vi in reg_idx}

    # Priority 1: Multi-view BA AprilTag 36h11 metric scale lock
    ba_marker = estimate_ba_apriltag_scale(undist_map, ba["c2w"], K_undist, size_m=MARKER_SIZE_M)
    ar_sim3_info: dict[str, Any] = {}
    if ba_marker is not None and ba_marker.get("factor") is not None:
        ba = _scale_ba_result(ba, float(ba_marker["factor"]))
        # Align orientation/gravity only (rigid) to ARCore so Y-up matches gravity cleanly
        ba_pts = np.stack([ba["c2w"][vi][:3, 3] for vi in reg_idx])
        ar_pts = ar_c2w_arr[reg_idx, :3, 3]
        _, R_g, t_g = umeyama_sim3(ba_pts, ar_pts, with_scale=False)
        ba = _scale_ba_result(ba, 1.0, R_g, t_g)
        scale_src = "ba_marker"
    else:
        # Priority 2: RANSAC-robust Sim(3) fit of BA camera centers to ARCore trajectory
        ba_pts = np.stack([ba["c2w"][vi][:3, 3] for vi in reg_idx])
        ar_pts = ar_c2w_arr[reg_idx, :3, 3]
        s_ar, R_ar, t_ar, inl, res = ransac_sim3(ba_pts, ar_pts, inlier_thresh_m=0.08)
        ba = _scale_ba_result(ba, s_ar, R_ar, t_ar)
        scale_src = "ba_ar_sim3"
        ar_sim3_info = {
            "inliers": f"{int(inl.sum())}/{len(reg_idx)}",
            "ate_cm_med": round(float(np.median(res[inl])) * 100.0, 2),
        }

    reg_undist = [undist_map[vi] for vi in reg_idx]
    reg_c2w = [ba["c2w"][vi] for vi in reg_idx]
    reg_obs = {k: ba["obs_by_view"].get(vi, []) for k, vi in enumerate(reg_idx)}

    use_da3 = (mode == "fast_da3") or (len(reg_idx) > 24 and mode != "high_mapanything")
    if use_da3:
        dense = _run_dense_da3_base_posed(reg_undist, reg_c2w, K_undist)
    else:
        dense = _run_dense_mapanything_posed(reg_undist, reg_c2w, K_undist, work_dir / "dense_ma", metric_scale=True)

    aligned_depths, al_info = align_per_view_depths_log_ratio(
        dense["depths"], dense["masks"], reg_obs, (ws, hs),
        K_undist=K_undist, K_dist=ba["K"], dist=ba["dist"], input_is_undistorted=True,
    )

    pre_dir = work_dir / "images"
    pre_dir.mkdir(parents=True, exist_ok=True)
    pre_paths = []
    for k, im in enumerate(reg_undist):
        p = pre_dir / f"{k:03d}.jpg"
        Image.fromarray(im).save(p, "JPEG", quality=92)
        pre_paths.append(p)

    from roomfit.worker import ARCORE_UP

    # BA poses are already aligned to ARCore world where +Y is exact gravity up
    up_hint = ARCORE_UP
    meta = {
        **dense["meta"],
        "pipeline": f"hybrid_ar_ba_{dense['backend']}",
        "depth_alignment": al_info,
        "ar_sim3": ar_sim3_info,
        "has_hardware_depth": has_hw_depth,
        "ba": ba["stats"],
    }
    raw = _build_raw_from_ba_depths(
        aligned_depths, dense["masks"], dense["confs"], dense["view_images"], reg_c2w, (ws, hs), K_undist, meta
    )
    return _finalize_outputs(
        raw=raw,
        job_dir=work_dir,
        src_photos=pre_paths,
        pre_images=pre_paths,
        pipeline_mode=f"hybrid_ar_ba_{dense['backend']}_tsdf",
        gpu_info=gpu_info,
        scale_src=scale_src,
        ba_stats=ba["stats"],
        ba_marker=ba_marker,
        up_hint=up_hint,
        tsdf_inputs={
            "depths_m": aligned_depths,
            "masks": dense["masks"],
            "rgbs_undist": reg_undist,
            "c2ws": reg_c2w,
            "src_wh": (ws, hs),
            "K_undist": K_undist,
        },
    )
