"""Experiment 2: Commercial-Safe Hybrid SOTA 3D Reconstruction Benchmark.

Pipeline (100% Apache-2.0 / MIT / BSD-3):
  1. pycolmap SIFT (tuned for indoor) + Exhaustive Matching + GLOMAP Global BA
     (fallback incremental_mapping) with OPENCV radial/tangential distortion & shared K.
  2. Metric Scale Lock:
     - TUM (half16, loop20): Sim(3) align BA camera centers to GT trajectory & noisy AR-like trajectory.
     - Real vivo ARCore (captures_1021/20261021_100455 & 100404): Sim(3) align BA camera centers to ARCore poses.
     - Real Home Corner (home_1012, 13 photos): relative geometry + wall corner angle (no shear!) + 4-item scale spread & LOO 1-point error.
  3. Dense Depth + Per-View BA Scale Alignment (ZERO EIV shrinkage bias!):
     - Align each view's depth map against BA-triangulated sparse 3D points via
       s_v = exp(median(log(z_BA / z_model))) (also compare 2-DOF affine).
     - Test BOTH existing MapAnything-Apache depths (0s inference!) AND fresh
       DA3-BASE (Apache-2.0, undistorted + BA-pose-conditioned, ~68s CPU!).
  4. Open3D ScalableTSDFVolume (1.5cm voxel) -> Marching Cubes 3D Mesh -> CPU Raycast eval
     using exact tum_cross_eval / tum_size_eval / home_1012 / wall-corner metrics.

Run with:
  experiments/ext/da3env/Scripts/python.exe experiments/bench_sota_hybrid.py [all|tum_half16|tum_loop20|home_1012|arcore_1021]
"""
from __future__ import annotations

import contextlib
import gc
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import pycolmap
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OUT_ROOT = EXP / "out" / "sota_bench"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXP / "ext" / "da3" / "src"))
sys.path.insert(0, str(EXP))

# Disable autocast on CPU for deterministic fp32 precision (matches tum_da3.py)
torch.autocast = lambda *a, **k: contextlib.nullcontext()

# TUM freiburg1 ground-truth camera calibration
TUM_FX, TUM_FY, TUM_CX, TUM_CY = 517.3, 516.5, 318.6, 255.3
TUM_DIST = np.array([0.262383, -0.953104, -0.005358, 0.002628, 1.163314], dtype=np.float64)
TUM_K = np.array([[TUM_FX, 0.0, TUM_CX], [0.0, TUM_FY, TUM_CY], [0.0, 0.0, 1.0]], dtype=np.float64)


def peak_rss_mb() -> float:
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 1)
    except Exception:
        pass
    return -1.0


def quat_to_rot(q) -> np.ndarray:
    x, y, z, w = q
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def rot_vec(v: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def read_list(path: Path) -> list[tuple[float, str]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            parts = line.split()
            out.append((float(parts[0]), parts[1]))
    return out


def associate(a, b, max_diff=0.02):
    bt = np.array([t for t, _ in b])
    out = []
    for t, name in a:
        k = int(np.argmin(np.abs(bt - t)))
        if abs(bt[k] - t) <= max_diff:
            out.append((t, name, b[k][1]))
    return out


def pick_evenly(pairs, n, t0=0.0, t1=None):
    base = pairs[0][0]
    sub = [p for p in pairs if p[0] - base >= t0 and (t1 is None or p[0] - base <= t1)]
    idx = np.round(np.linspace(0, len(sub) - 1, n)).astype(int)
    return [sub[i] for i in idx]


def load_raw_npz(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    out = {k: z[k] for k in z.files if k != "meta"}
    out["meta"] = json.loads(str(z["meta"]))
    return out


def view_grids_from_raw(raw: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    if "valid_bits" in raw:
        bit0, pt0 = 0, 0
        for v, (h, w) in enumerate(raw["image_hw"]):
            h, w = int(h), int(w)
            nbytes = (h * w + 7) // 8
            mask = np.unpackbits(raw["valid_bits"][bit0:bit0 + nbytes])[: h * w].reshape(h, w).astype(bool)
            k = int(mask.sum())
            xyz = np.full((h, w, 3), np.nan, dtype=np.float64)
            xyz[mask] = raw["points"][pt0:pt0 + k].astype(np.float64)
            out.append((mask, xyz))
            bit0 += nbytes
            pt0 += k
        return out
    # Legacy raw.npz without valid_bits: project each view's points back to its exact (u, v) pixel grid via K & cam2world
    pts_all = raw["points"].astype(np.float64)
    ci = raw["cam_index"]
    for v, (h, w) in enumerate(raw["image_hw"]):
        h, w = int(h), int(w)
        p = pts_all[ci == v]
        T = raw["cam2world"][v]
        K = raw["intrinsics"][v]
        pc = (p - T[:3, 3]) @ T[:3, :3]
        u = np.round(K[0, 0] * pc[:, 0] / np.maximum(pc[:, 2], 1e-6) + K[0, 2] - 0.5).astype(int)
        vv = np.round(K[1, 1] * pc[:, 1] / np.maximum(pc[:, 2], 1e-6) + K[1, 2] - 0.5).astype(int)
        inb = (u >= 0) & (u < w) & (vv >= 0) & (vv < h) & (pc[:, 2] > 0.05)
        mask = np.zeros((h, w), dtype=bool)
        xyz = np.full((h, w, 3), np.nan, dtype=np.float64)
        mask[vv[inb], u[inb]] = True
        xyz[vv[inb], u[inb]] = p[inb]
        out.append((mask, xyz))
    return out


def model_grid_to_source(hm: int, wm: int, hs: int, ws: int):
    s = max(wm / ws, hm / hs)
    ox, oy = (ws * s - wm) / 2.0, (hs * s - hm) / 2.0
    u, v = np.meshgrid(np.arange(wm) + 0.5, np.arange(hm) + 0.5)
    return (u + ox) / s, (v + oy) / s


def sample_nearest(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    ix = np.clip(np.round(xs - 0.5).astype(int), 0, w - 1)
    iy = np.clip(np.round(ys - 0.5).astype(int), 0, h - 1)
    return arr[iy, ix]


def sample_bilinear(arr: np.ndarray, mask: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear sample at continuous coordinates u, v (0-indexed pixel centers at i+0.5 -> subtract 0.5)."""
    h, w = arr.shape[:2]
    x = u - 0.5
    y = v - 0.5
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = x0 + 1
    y1 = y0 + 1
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
    ax = x[idx] - x0i
    ay = y[idx] - y0i
    v00 = arr[y0i, x0i]
    v10 = arr[y0i, x1i]
    v01 = arr[y1i, x0i]
    v11 = arr[y1i, x1i]
    val[idx] = (1 - ax) * (1 - ay) * v00 + ax * (1 - ay) * v10 + (1 - ax) * ay * v01 + ax * ay * v11
    ok[idx] = np.isfinite(val[idx])
    return val, ok


def umeyama_sim3(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """Find dst ~ s * R @ src + t."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    if with_scale:
        var = float((a ** 2).sum(1).mean())
        s = float(np.trace(np.diag(S) @ D) / max(var, 1e-12))
    else:
        s = 1.0
    t = md - s * R @ ms
    return s, R, t


def robust_sim3(src: np.ndarray, dst: np.ndarray, rounds: int = 5) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    keep = np.ones(len(src), dtype=bool)
    s, R, t = umeyama_sim3(src, dst)
    for _ in range(rounds):
        s, R, t = umeyama_sim3(src[keep], dst[keep])
        res = np.linalg.norm((src @ R.T) * s + t - dst, axis=1)
        med = float(np.median(res[keep]))
        new_keep = res < max(0.03, 2.5 * med)
        if new_keep.sum() < max(4, len(src) // 2):
            break
        keep = new_keep
    res = np.linalg.norm((src @ R.T) * s + t - dst, axis=1)
    return s, R, t, res


def rot_err_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    dR = R1.T @ R2
    return float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))


def run_pycolmap_ba(image_arrays: list[np.ndarray], work_dir: Path, camera_model: str = "OPENCV",
                    max_image_size: int = 1024, focal_prior: tuple[float, float, float, float] | None = None,
                    max_kpts: int = 2048) -> dict:
    """Run commercial-safe ALIKED (BSD-3) + LightGlue (Apache-2.0) -> pycolmap verify_matches ->
    GLOMAP global_mapping (BSD-3, fallback incremental_mapping) + Ceres BA with OPENCV radial distortion."""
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

    names = []
    for i, arr in enumerate(image_arrays):
        name = f"{i:03d}.jpg"
        Image.fromarray(arr).save(img_dir / name, "JPEG", quality=95)
        names.append(name)

    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = camera_model
    if focal_prior is not None:
        fx, fy, cx, cy = focal_prior
        if camera_model == "OPENCV":
            ro.camera_params = f"{fx},{fy},{cx},{cy},0,0,0,0"
        elif camera_model == "SIMPLE_RADIAL":
            ro.camera_params = f"{0.5 * (fx + fy)},{cx},{cy},0"
    db_init = pycolmap.Database.open(str(db_path))
    db_init.close()
    pycolmap.import_images(str(db_path), str(img_dir), camera_mode=pycolmap.CameraMode.SINGLE, options=ro)

    # Extract ALIKED (BSD-3) keypoints & descriptors on CPU
    t_ext0 = time.time()
    extractor = ALIKED(max_num_keypoints=max_kpts).eval()
    feats = []
    kpts_orig = []
    with torch.inference_mode():
        for arr in image_arrays:
            h0, w0 = arr.shape[:2]
            scale = min(1.0, max_image_size / max(h0, w0))
            if scale < 1.0:
                arr_rs = cv2.resize(arr, (int(round(w0 * scale)), int(round(h0 * scale))), interpolation=cv2.INTER_AREA)
            else:
                arr_rs = arr
            hs_r, ws_r = arr_rs.shape[:2]
            ten = torch.from_numpy(arr_rs).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            f = extractor.extract(ten)
            feats.append(f)
            kp = f["keypoints"][0].cpu().numpy().astype(np.float64)
            kp[:, 0] = kp[:, 0] * (w0 / ws_r) + 0.5
            kp[:, 1] = kp[:, 1] * (h0 / hs_r) + 0.5
            kpts_orig.append(kp.astype(np.float32))
    del extractor
    gc.collect()
    t_ext = time.time() - t_ext0

    # Match all pairs with LightGlue (Apache-2.0) on CPU
    t_mat0 = time.time()
    matcher = LightGlue(features="aliked", filter_threshold=0.3).eval()
    n_imgs = len(image_arrays)
    db = pycolmap.Database.open(str(db_path))
    name_to_id = {img.name: img.image_id for img in db.read_all_images()}
    for i, nm in enumerate(names):
        db.write_keypoints(name_to_id[nm], kpts_orig[i])

    pair_lines = []
    n_matched_pairs = 0
    with torch.inference_mode():
        for i in range(n_imgs):
            for j in range(i + 1, n_imgs):
                if n_imgs > 20 and (j - i) > 6 and (i % 2 != 0 or j % 2 != 0):
                    continue
                m_out = rbd(matcher({"image0": feats[i], "image1": feats[j]}))
                matches = m_out["matches"].cpu().numpy().astype(np.uint32)
                if len(matches) >= 25:
                    db.write_matches(name_to_id[names[i]], name_to_id[names[j]], matches)
                    pair_lines.append(f"{names[i]} {names[j]}")
                    n_matched_pairs += 1
    db.close()
    del matcher, feats
    gc.collect()

    pairs_path = work_dir / "pairs.txt"
    pairs_path.write_text("\n".join(pair_lines) + "\n", encoding="utf-8")
    ver_opts = pycolmap.TwoViewGeometryOptions()
    ver_opts.min_num_inliers = 25
    pycolmap.verify_matches(str(db_path), str(pairs_path), options=ver_opts)
    t_mat = time.time() - t_mat0

    t_map0 = time.time()
    mapper_used = "global_mapping"
    maps = pycolmap.global_mapping(str(db_path), str(img_dir), str(sparse_dir))
    rec = max(maps.values(), key=lambda r: r.num_reg_images()) if maps else None
    glob_ok = rec is not None and rec.num_reg_images() == len(image_arrays) and rec.compute_mean_reprojection_error() < 2.5

    # Fallback to incremental if global_mapping dropped any image or diverged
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
            or (rec_inc.num_reg_images() == rec.num_reg_images() and rec_inc.compute_mean_reprojection_error() < rec.compute_mean_reprojection_error())
        ):
            rec = rec_inc
            mapper_used = "incremental_mapping"
    t_map = time.time() - t_map0

    if rec is None:
        raise RuntimeError("pycolmap failed to produce any reconstruction")

    # Final strict Ceres BA pass with focal + radial/tangential distortion refinement
    ba_opts = pycolmap.BundleAdjustmentOptions()
    ba_opts.refine_focal_length = True
    ba_opts.refine_extra_params = True
    pycolmap.bundle_adjustment(rec, ba_opts)

    cam = next(iter(rec.cameras.values()))
    K_ba = cam.calibration_matrix().astype(np.float64)
    p = np.asarray(cam.params, dtype=np.float64)
    if cam.model == pycolmap.CameraModelId.OPENCV:
        dist_ba = np.array([p[4], p[5], p[6], p[7], 0.0], dtype=np.float64)
    elif cam.model == pycolmap.CameraModelId.SIMPLE_RADIAL:
        dist_ba = np.array([p[3], 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    elif cam.model == pycolmap.CameraModelId.RADIAL:
        dist_ba = np.array([p[3], p[4], 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        dist_ba = np.zeros(5, dtype=np.float64)

    c2w_map = {}
    obs_by_view = {}
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    for img_id, img in rec.images.items():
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
            X = np.asarray(p3d.xyz, dtype=np.float64)
            Xc = R_cw @ X + t_cw
            if Xc[2] <= 0.05:
                continue
            u, v = float(p2d.xy[0]), float(p2d.xy[1])
            obs.append((u, v, float(Xc[2]), X, p3d.track.length(), float(p3d.error)))
        obs_by_view[vi] = obs

    return {
        "rec": rec,
        "c2w": c2w_map,
        "K": K_ba,
        "dist": dist_ba,
        "width": int(cam.width),
        "height": int(cam.height),
        "obs_by_view": obs_by_view,
        "stats": {
            "matcher": "ALIKED+LightGlue",
            "mapper": mapper_used,
            "n_total": len(image_arrays),
            "n_registered": int(rec.num_reg_images()),
            "n_matched_pairs": n_matched_pairs,
            "n_points3D": int(rec.num_points3D()),
            "mean_reproj_px": round(float(rec.compute_mean_reprojection_error()), 3),
            "fx": round(float(K_ba[0, 0]), 2),
            "fy": round(float(K_ba[1, 1]), 2),
            "k1": round(float(dist_ba[0]), 5),
            "k2": round(float(dist_ba[1]), 5),
            "sec_extract": round(t_ext, 2),
            "sec_match": round(t_mat, 2),
            "sec_map_ba": round(t_map, 2),
            "sec_total": round(time.time() - t0, 2),
        },
    }


def apply_sim3_to_ba(ba: dict, s: float, R: np.ndarray, t: np.ndarray) -> dict:
    new_c2w = {}
    for vi, T in ba["c2w"].items():
        Tn = np.eye(4, dtype=np.float64)
        Tn[:3, :3] = R @ T[:3, :3]
        Tn[:3, 3] = s * (R @ T[:3, 3]) + t
        new_c2w[vi] = Tn
    new_obs = {}
    for vi, obs in ba["obs_by_view"].items():
        new_obs[vi] = [(u, v, z * s, s * (R @ X) + t, tl, err) for (u, v, z, X, tl, err) in obs]
    return {**ba, "c2w": new_c2w, "obs_by_view": new_obs, "sim3_scale": float(s)}


def align_per_view_depths(
    depths_cam: list[np.ndarray],
    masks: list[np.ndarray],
    obs_by_view: dict[int, list],
    src_wh: tuple[int, int],
    K_undist: np.ndarray | None = None,
    K_dist: np.ndarray | None = None,
    dist: np.ndarray | None = None,
    input_is_undistorted: bool = False,
    mode: str = "log_scale",
) -> tuple[list[np.ndarray], dict]:
    """Align per-view depth maps to BA sparse 3D points via median log-ratio (zero EIV bias!).

    If input_is_undistorted=True, obs (u, v) from distorted BA image are first mapped into undistorted pixel coords.
    """
    ws, hs = src_wh
    n = len(depths_cam)
    scales = [None] * n
    affines = [None] * n
    counts = [0] * n
    all_log_r = []
    per_view_log_r = {}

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
        z_mod, ok = sample_bilinear(depths_cam[v], masks[v], um, vm)
        ok &= (z_ba > 0.25) & (z_mod > 0.25)
        if ok.sum() < 3:
            continue
        zb, zm = z_ba[ok], z_mod[ok]
        lr = np.log(zb / zm)
        med = float(np.median(lr))
        mad = float(np.median(np.abs(lr - med)))
        inl = np.abs(lr - med) <= max(0.05, 3.0 * 1.4826 * mad)
        zb, zm, lr = zb[inl], zm[inl], lr[inl]
        counts[v] = int(len(lr))
        if len(lr) >= 5:
            scales[v] = float(np.exp(np.median(lr)))
            per_view_log_r[v] = lr
            all_log_r.append(lr)
            if mode == "affine" and len(lr) >= 12 and np.std(zm) > 0.15:
                # Robust IRLS Huber fit z_ba ~ a * z_mod + b (only if depth spans enough range)
                # Regularize b toward 0 and a toward scales[v]
                s0 = scales[v]
                w_irls = np.ones(len(zm))
                a_f, b_f = s0, 0.0
                for _ in range(8):
                    A = np.vstack([np.c_[w_irls * zm, w_irls], np.array([[0.5, 0.0], [0.0, 2.0]])])
                    rhs = np.concatenate([w_irls * zb, np.array([0.5 * s0, 0.0])])
                    a_f, b_f = np.linalg.lstsq(A, rhs, rcond=None)[0]
                    res = np.abs(a_f * zm + b_f - zb)
                    c = 1.345 * max(0.02, float(np.median(res)))
                    w_irls = np.where(res <= c, 1.0, np.sqrt(c / np.maximum(res, 1e-9)))
                affines[v] = (float(a_f), float(b_f))

    global_s = float(np.exp(np.median(np.concatenate(all_log_r)))) if all_log_r else 1.0
    aligned = []
    final_scales = []
    for v in range(n):
        sv = scales[v] if scales[v] is not None else global_s
        final_scales.append(round(sv, 4))
        if mode == "affine" and affines[v] is not None:
            a_f, b_f = affines[v]
            d_new = np.where(masks[v], np.maximum(0.1, a_f * depths_cam[v] + b_f), np.nan)
        elif mode == "global_log_scale":
            d_new = np.where(masks[v], depths_cam[v] * global_s, np.nan)
        else:
            d_new = np.where(masks[v], depths_cam[v] * sv, np.nan)
        aligned.append(d_new)

    return aligned, {
        "mode": mode,
        "global_scale": round(global_s, 4),
        "per_view_scales": final_scales,
        "per_view_obs_counts": counts,
        "n_aligned_views": sum(1 for x in scales if x is not None),
    }


def run_da3_base_posed(undist_imgs: list[np.ndarray], ba_c2w: dict[int, np.ndarray], K_undist: np.ndarray) -> dict:
    """Run Apache-2.0 DA3-BASE conditioned on undistorted images + BA-exact poses + K_undist."""
    from depth_anything_3.api import DepthAnything3

    n = len(undist_imgs)
    w2c = np.stack([np.linalg.inv(ba_c2w[v]) for v in range(n)]).astype(np.float32)
    Ks = np.stack([K_undist.astype(np.float32)] * n)

    t0 = time.time()
    model = DepthAnything3.from_pretrained("depth-anything/DA3-BASE").to(torch.device("cpu")).eval()
    t_load = time.time() - t0
    t1 = time.time()
    with torch.inference_mode():
        pr = model.inference(undist_imgs, extrinsics=w2c, intrinsics=Ks)
    t_inf = time.time() - t1

    depth = pr.depth.astype(np.float64)
    conf = (pr.conf if pr.conf is not None else np.ones_like(pr.depth)).astype(np.float64)
    proc = pr.processed_images.astype(np.uint8)
    masks = [np.isfinite(depth[v]) & (depth[v] > 0.1) & (conf[v] >= np.percentile(conf[v], 10)) for v in range(n)]

    del model, pr
    gc.collect()
    return {
        "depths": [depth[v] for v in range(n)],
        "masks": masks,
        "conf": [conf[v] for v in range(n)],
        "proc": proc,
        "sec_load": round(t_load, 1),
        "sec_inf": round(t_inf, 1),
    }


def unproject_views_to_world(
    depths: list[np.ndarray],
    masks: list[np.ndarray],
    ba_c2w: dict[int, np.ndarray],
    src_wh: tuple[int, int],
    K_cam: np.ndarray,
    dist: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Unproject per-view depths into BA world coordinates using exact (undistorted) rays."""
    ws, hs = src_wh
    out = []
    for v, (d, m) in enumerate(zip(depths, masks)):
        hm, wm = d.shape
        xs, ys = model_grid_to_source(hm, wm, hs, ws)
        if dist is not None and np.any(dist != 0):
            pts = np.stack([xs.ravel(), ys.ravel()], axis=-1).reshape(-1, 1, 2)
            und = cv2.undistortPoints(pts, K_cam, dist).reshape(hm, wm, 2)
            xn, yn = und[..., 0], und[..., 1]
        else:
            xn = (xs - K_cam[0, 2]) / K_cam[0, 0]
            yn = (ys - K_cam[1, 2]) / K_cam[1, 1]
        pc = np.stack([xn * d, yn * d, d], axis=-1)
        T = ba_c2w[v]
        pw = pc @ T[:3, :3].T + T[:3, 3]
        ok = m & np.isfinite(pw).all(axis=-1) & (d > 0.1)
        pw[~ok] = np.nan
        out.append((ok, pw))
    return out


def tsdf_fuse_and_render(
    depths_undist: list[np.ndarray],
    masks: list[np.ndarray],
    rgbs_undist: list[np.ndarray],
    ba_c2w: dict[int, np.ndarray],
    src_wh: tuple[int, int],
    K_undist: np.ndarray,
    ply_path: Path | None = None,
    voxel_length: float = 0.015,
    sdf_trunc: float = 0.06,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict]:
    """Fuse undistorted BA-aligned depth maps into Open3D ScalableTSDFVolume, extract mesh,
    and raycast back into each camera view for exact apples-to-apples evaluation."""
    t0 = time.time()
    ws, hs = src_wh
    vol = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    hm, wm = depths_undist[0].shape
    s_grid = max(wm / ws, hm / hs)
    ox, oy = (ws * s_grid - wm) / 2.0, (hs * s_grid - hm) / 2.0
    Km = np.array([
        [K_undist[0, 0] * s_grid, 0.0, K_undist[0, 2] * s_grid - ox],
        [0.0, K_undist[1, 1] * s_grid, K_undist[1, 2] * s_grid - oy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    o3d_intr = o3d.camera.PinholeCameraIntrinsic(wm, hm, Km[0, 0], Km[1, 1], Km[0, 2], Km[1, 2])

    for v in range(len(depths_undist)):
        if v not in ba_c2w:
            continue
        d = np.where(masks[v] & np.isfinite(depths_undist[v]) & (depths_undist[v] > 0.15) & (depths_undist[v] < 8.0),
                     depths_undist[v], 0.0).astype(np.float32)
        rgb = rgbs_undist[v]
        if rgb.shape[:2] != (hm, wm):
            # Apply the exact same scale + center crop as model_grid_to_source
            w_rs = int(round(ws * s_grid))
            h_rs = int(round(hs * s_grid))
            rgb_rs = cv2.resize(rgb, (w_rs, h_rs), interpolation=cv2.INTER_AREA)
            x0 = int(round((w_rs - wm) / 2.0))
            y0 = int(round((h_rs - hm) / 2.0))
            rgb = np.ascontiguousarray(rgb_rs[y0:y0 + hm, x0:x0 + wm])
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(rgb)),
            o3d.geometry.Image(np.ascontiguousarray(d)),
            depth_scale=1.0,
            depth_trunc=6.0,
            convert_rgb_to_intensity=False,
        )
        w2c = np.ascontiguousarray(np.linalg.inv(ba_c2w[v]), dtype=np.float64)
        vol.integrate(rgbd, o3d_intr, w2c)

    mesh = vol.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    n_verts = len(mesh.vertices)
    n_tris = len(mesh.triangles)
    if ply_path is not None and n_tris > 0:
        o3d.io.write_triangle_mesh(str(ply_path), mesh)

    if n_tris == 0:
        empty = [(np.zeros((hm, wm), dtype=bool), np.full((hm, wm, 3), np.nan)) for _ in depths_undist]
        return empty, {"voxel_length_m": voxel_length, "n_vertices": 0, "n_triangles": 0, "sec_tsdf_raycast": round(time.time() - t0, 2)}

    # Raycast mesh back into each view using Open3D CPU RaycastingScene
    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)

    rendered_grids = []
    u, vv = np.meshgrid(np.arange(wm, dtype=np.float64) + 0.5, np.arange(hm, dtype=np.float64) + 0.5)
    rays_cam = np.stack([(u - Km[0, 2]) / Km[0, 0], (vv - Km[1, 2]) / Km[1, 1], np.ones_like(u)], axis=-1)
    rays_dir_norm = rays_cam / np.linalg.norm(rays_cam, axis=-1, keepdims=True)
    cos_z = rays_dir_norm[..., 2]

    for v in range(len(depths_undist)):
        T = ba_c2w[v]
        R = T[:3, :3]
        C = T[:3, 3]
        dirs_w = (rays_dir_norm @ R.T).astype(np.float32)
        origs_w = np.broadcast_to(C.astype(np.float32), dirs_w.shape)
        rays = o3d.core.Tensor(np.concatenate([origs_w, dirs_w], axis=-1), dtype=o3d.core.Dtype.Float32)
        ans = scene.cast_rays(rays)
        t_hit = ans["t_hit"].numpy().astype(np.float64)
        ok = np.isfinite(t_hit) & (t_hit > 0.15) & (t_hit < 8.0)
        z = np.where(ok, t_hit * cos_z, np.nan)
        pc = np.stack([(u - Km[0, 2]) / Km[0, 0] * z, (vv - Km[1, 2]) / Km[1, 1] * z, z], axis=-1)
        pw = pc @ R.T + C
        pw[~ok] = np.nan
        rendered_grids.append((ok, pw))

    stats = {
        "voxel_length_m": voxel_length,
        "n_vertices": int(n_verts),
        "n_triangles": int(n_tris),
        "sec_tsdf_raycast": round(time.time() - t0, 2),
    }
    return rendered_grids, stats


def eval_tum_grids(grids: list[tuple[np.ndarray, np.ndarray]], src: Path, pairs: list, gt_arr: np.ndarray,
                   input_is_undistorted: bool = False, K_undist: np.ndarray | None = None,
                   K_dist: np.ndarray | None = None, dist: np.ndarray | None = None) -> dict:
    """Exact same metric protocol as tum_cross_eval.py + tum_size_eval.py!
    If input_is_undistorted=True, maps undistorted grid pixels back to original distorted TUM depth map."""
    rng = np.random.default_rng(0)
    P_all, Q_all, V_all = [], [], []
    per_view_scale, all_inview_r = [], []

    for v, ((mask, xyz), (t, _, dname)) in enumerate(zip(grids, pairs)):
        k = int(np.argmin(np.abs(gt_arr[:, 0] - t)))
        R_gt, tr_gt = quat_to_rot(gt_arr[k, 4:8]), gt_arr[k, 1:4]
        d_gt = np.asarray(Image.open(src / dname)).astype(np.float64) / 5000.0
        hs, ws = d_gt.shape
        hm, wm = xyz.shape[:2]
        xs, ys = model_grid_to_source(hm, wm, hs, ws)

        if input_is_undistorted and K_undist is not None and K_dist is not None and dist is not None:
            # Map undistorted pixel (xs, ys) -> normalized -> distorted pixel on TUM depth image
            xn = (xs - K_undist[0, 2]) / K_undist[0, 0]
            yn = (ys - K_undist[1, 2]) / K_undist[1, 1]
            r2 = xn * xn + yn * yn
            k1, k2, p1, p2, k3 = dist
            radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            xd = xn * radial + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
            yd = yn * radial + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
            xs_d = K_dist[0, 0] * xd + K_dist[0, 2]
            ys_d = K_dist[1, 1] * yd + K_dist[1, 2]
            inb = (xs_d >= 0) & (xs_d < ws) & (ys_d >= 0) & (ys_d < hs)
            z = np.where(inb, sample_nearest(d_gt, xs_d, ys_d), 0.0)
            # Note: TUM depth image is aligned with TUM RGB (pinhole TUM_K in tum_cross_eval)
            Qc = np.stack([(xs_d - TUM_CX) / TUM_FX * z, (ys_d - TUM_CY) / TUM_FY * z, z], axis=-1)
        else:
            z = sample_nearest(d_gt, xs, ys)
            Qc = np.stack([(xs - TUM_CX) / TUM_FX * z, (ys - TUM_CY) / TUM_FY * z, z], axis=-1)

        ok = mask & (z > 0.3) & (z < 4.0) & np.isfinite(xyz).all(axis=-1)
        idx = np.argwhere(ok)
        if len(idx) < 500:
            continue
        sel = idx[rng.integers(0, len(idx), 3000)]
        P_all.append(xyz[sel[:, 0], sel[:, 1]])
        Q_all.append(Qc[sel[:, 0], sel[:, 1]] @ R_gt.T + tr_gt)
        V_all.append(np.full(len(sel), v))

        # Per-view size scale (tum_size_eval)
        if len(idx) >= 2000:
            a = idx[rng.integers(0, len(idx), 40000)]
            b = idx[rng.integers(0, len(idx), 40000)]
            dp = np.linalg.norm(xyz[a[:, 0], a[:, 1]] - xyz[b[:, 0], b[:, 1]], axis=1)
            dq = np.linalg.norm(Qc[a[:, 0], a[:, 1]] - Qc[b[:, 0], b[:, 1]], axis=1)
            far = dq > 0.5
            if far.sum() > 200:
                r = dp[far] / dq[far]
                per_view_scale.append(float(np.median(r)))
                all_inview_r.append(r)

    P, Q, V = np.concatenate(P_all), np.concatenate(Q_all), np.concatenate(V_all)
    i, j = rng.integers(0, len(P), 400000), rng.integers(0, len(P), 400000)
    dp = np.linalg.norm(P[i] - P[j], axis=1)
    dq = np.linalg.norm(Q[i] - Q[j], axis=1)
    same = V[i] == V[j]

    out = {}
    for name, m in (
        ("same_>0.5m", same & (dq > 0.5)),
        ("cross_0.5-1.5m", ~same & (dq > 0.5) & (dq <= 1.5)),
        ("cross_1.5-3m", ~same & (dq > 1.5) & (dq <= 3.0)),
        ("cross_>3m", ~same & (dq > 3.0)),
    ):
        if m.sum() >= 500:
            r = dp[m] / dq[m]
            g = float(np.median(r))
            out[name] = {
                "error_pct": round((g - 1.0) * 100.0, 2),
                "abs_cm_med": round(float(np.median(np.abs(dp[m] - dq[m]))) * 100.0, 2),
                "p90_cm": round(float(np.percentile(np.abs(dp[m] - dq[m]), 90)) * 100.0, 2),
            }

    r_all = np.concatenate(all_inview_r)
    g_sz = float(np.median(r_all))
    pv = np.array(per_view_scale)
    out["size"] = {
        "scale_err_pct": round((g_sz - 1.0) * 100.0, 2),
        "per_view_spread_pct": round(float((pv.max() - pv.min()) / pv.mean() * 100.0), 2),
        "pair_err_after_global_pct": round(float(np.median(np.abs(r_all / g_sz - 1.0))) * 100.0, 2),
    }
    return out


def extract_cam_depths_from_raw(raw: dict) -> tuple[list[np.ndarray], list[np.ndarray]]:
    grids = view_grids_from_raw(raw)
    depths, masks = [], []
    for v, (m, xyz) in enumerate(grids):
        T = raw["cam2world"][v]
        pc = (xyz - T[:3, 3]) @ T[:3, :3]
        z = np.where(m & np.isfinite(pc[..., 2]) & (pc[..., 2] > 0.1), pc[..., 2], np.nan)
        depths.append(z)
        masks.append(m & np.isfinite(z))
    return depths, masks


def bench_tum(case_name: str, n: int, t0: float, t1: float | None, existing_ma_dir: Path,
              existing_da3_dir: Path | None = None, ba_extra_midframes: bool = False) -> dict:
    print(f"\n================ TUM: {case_name} (n={n}, midframes={ba_extra_midframes}) ================", flush=True)
    src = EXP / "data" / "tum" / "rgbd_dataset_freiburg1_room"
    all_assoc = associate(read_list(src / "rgb.txt"), read_list(src / "depth.txt"))
    pairs = pick_evenly(all_assoc, n, t0, t1)
    if ba_extra_midframes:
        # Build dense BA sequence including 1 midpoint frame between consecutive keyframes (2n-1 frames)
        # Keyframes sit at even indices 0, 2, 4, ..., 2n-2
        base_t = all_assoc[0][0]
        sub_all = [p for p in all_assoc if p[0] - base_t >= t0 and (t1 is None or p[0] - base_t <= t1)]
        kf_pos = np.round(np.linspace(0, len(sub_all) - 1, n)).astype(int)
        ba_pos = []
        kf_in_ba = []
        for idx_i, pos in enumerate(kf_pos):
            kf_in_ba.append(len(ba_pos))
            ba_pos.append(int(pos))
            if idx_i + 1 < len(kf_pos):
                mid = (int(pos) + int(kf_pos[idx_i + 1])) // 2
                if mid != int(pos) and mid != int(kf_pos[idx_i + 1]):
                    ba_pos.append(mid)
        ba_pairs = [sub_all[p] for p in ba_pos]
    else:
        ba_pairs = pairs
        kf_in_ba = list(range(n))

    gt_arr = np.array([[float(x) for x in line.split()] for line in (src / "groundtruth.txt").read_text().splitlines() if not line.startswith("#")])
    imgs = [np.asarray(Image.open(src / rgb).convert("RGB")) for _, rgb, _ in pairs]
    ba_imgs = [np.asarray(Image.open(src / rgb).convert("RGB")) for _, rgb, _ in ba_pairs]
    hs, ws = imgs[0].shape[:2]

    # Ground-truth poses & noisy AR-like poses (exact tum_posed.py noise: scale=1.03, jit_t=0.02, jit_r=1.0, drift=0.005)
    gt_c2w = []
    noisy_c2w = []
    rng = np.random.default_rng(0)
    drift_dir = rng.normal(size=3)
    drift_dir /= np.linalg.norm(drift_dir)
    p0 = None
    for t, _, _ in pairs:
        k = int(np.argmin(np.abs(gt_arr[:, 0] - t)))
        R, tr = quat_to_rot(gt_arr[k, 4:8]), gt_arr[k, 1:4].copy()
        T = np.eye(4); T[:3, :3], T[:3, 3] = R, tr
        gt_c2w.append(T)
        if p0 is None:
            p0 = tr.copy()
        tr_n = p0 + (tr - p0) * 1.03 + drift_dir * 0.005 * (t - pairs[0][0]) + rng.normal(scale=0.02, size=3)
        R_n = R @ rot_vec(np.radians(1.0) * rng.normal(size=3))
        Tn = np.eye(4); Tn[:3, :3], Tn[:3, 3] = R_n, tr_n
        noisy_c2w.append(Tn)
    gt_c2w = np.stack(gt_c2w)
    noisy_c2w = np.stack(noisy_c2w)

    case_out = OUT_ROOT / case_name
    ba_full = run_pycolmap_ba(ba_imgs, case_out / "colmap", camera_model="OPENCV", max_image_size=640,
                              focal_prior=(TUM_FX, TUM_FY, TUM_CX, TUM_CY), max_kpts=2048)
    print("BA stats:", ba_full["stats"], flush=True)
    # Remap BA results to keyframe indices 0..n-1
    ba = {
        **ba_full,
        "c2w": {k: ba_full["c2w"][bi] for k, bi in enumerate(kf_in_ba) if bi in ba_full["c2w"]},
        "obs_by_view": {k: ba_full["obs_by_view"][bi] for k, bi in enumerate(kf_in_ba) if bi in ba_full["obs_by_view"]},
    }
    reg_idx = sorted(ba["c2w"].keys())
    if len(reg_idx) < n:
        print(f"WARNING: registered {len(reg_idx)}/{n} keyframes!", flush=True)

    # Align BA to GT camera centers (Sim3)
    ba_centers = np.stack([ba["c2w"][i][:3, 3] for i in reg_idx])
    gt_centers = np.stack([gt_c2w[i][:3, 3] for i in reg_idx])
    noisy_centers = np.stack([noisy_c2w[i][:3, 3] for i in reg_idx])

    s_gt, R_gt, t_gt, res_gt = robust_sim3(ba_centers, gt_centers)
    ba_gt = apply_sim3_to_ba(ba, s_gt, R_gt, t_gt)
    rot_errs_gt = [rot_err_deg(ba_gt["c2w"][i][:3, :3], gt_c2w[i][:3, :3]) for i in reg_idx]

    s_noisy, R_noisy, t_noisy, res_noisy = robust_sim3(ba_centers, noisy_centers)
    ba_noisy = apply_sim3_to_ba(ba, s_noisy, R_noisy, t_noisy)
    # Compare BA-aligned-to-noisy against TRUE GT
    ate_noisy_vs_gt = np.linalg.norm(np.stack([ba_noisy["c2w"][i][:3, 3] for i in reg_idx]) - gt_centers, axis=1)
    rot_errs_noisy = [rot_err_deg(ba_noisy["c2w"][i][:3, :3], gt_c2w[i][:3, :3]) for i in reg_idx]

    results = {
        "case": case_name,
        "ba": ba["stats"],
        "pose_gt_sim3": {
            "ate_cm_med": round(float(np.median(res_gt)) * 100, 2),
            "ate_cm_rmse": round(float(np.sqrt(np.mean(res_gt ** 2))) * 100, 2),
            "rot_deg_med": round(float(np.median(rot_errs_gt)), 3),
        },
        "pose_noisy_sim3_vs_gt": {
            "scale_vs_true": round(float(s_noisy / s_gt), 4),
            "ate_cm_med": round(float(np.median(ate_noisy_vs_gt)) * 100, 2),
            "rot_deg_med": round(float(np.median(rot_errs_noisy)), 3),
        },
        "variants": {},
    }
    print("Pose Sim3 vs GT:", results["pose_gt_sim3"], "Noisy Sim3 vs GT:", results["pose_noisy_sim3_vs_gt"], flush=True)

    # Undistort images using BA's recovered OPENCV camera model
    K_undist, _ = cv2.getOptimalNewCameraMatrix(ba["K"], ba["dist"], (ws, hs), alpha=0.0)
    undist_imgs = [cv2.undistort(im, ba["K"], ba["dist"], None, K_undist) for im in imgs]

    # Variant A: Existing MapAnything-Apache depth re-anchored onto BA-GT poses + per-view BA log-ratio alignment (0s inference!)
    if (existing_ma_dir / "raw.npz").exists() and len(reg_idx) == n:
        raw_ma = load_raw_npz(existing_ma_dir / "raw.npz")
        ma_depths, ma_masks = extract_cam_depths_from_raw(raw_ma)
        for label, ba_ref in (("MA_existing_BA_GT_logscale", ba_gt), ("MA_existing_BA_Noisy_logscale", ba_noisy)):
            aligned_d, al_info = align_per_view_depths(
                ma_depths, ma_masks, ba_ref["obs_by_view"], (ws, hs), input_is_undistorted=False, mode="log_scale"
            )
            grids = unproject_views_to_world(aligned_d, ma_masks, ba_ref["c2w"], (ws, hs), ba["K"], ba["dist"])
            ev = eval_tum_grids(grids, src, pairs, gt_arr, input_is_undistorted=False)
            results["variants"][label] = {"align": al_info, "eval": ev}
            print(f"  [{label}] {ev}", flush=True)

        # Also test 2-DOF affine on MA + BA_GT
        aligned_aff, al_aff = align_per_view_depths(
            ma_depths, ma_masks, ba_gt["obs_by_view"], (ws, hs), input_is_undistorted=False, mode="affine"
        )
        grids_aff = unproject_views_to_world(aligned_aff, ma_masks, ba_gt["c2w"], (ws, hs), ba["K"], ba["dist"])
        ev_aff = eval_tum_grids(grids_aff, src, pairs, gt_arr, input_is_undistorted=False)
        results["variants"]["MA_existing_BA_GT_affine"] = {"align": al_aff, "eval": ev_aff}
        print(f"  [MA_existing_BA_GT_affine] {ev_aff}", flush=True)

        # Undistort MA aligned depth maps into K_undist frame and TSDF-fuse!
        map1, map2 = cv2.initUndistortRectifyMap(ba["K"], ba["dist"], None, K_undist, (ws, hs), cv2.CV_32FC1)
        aligned_gt, _ = align_per_view_depths(
            ma_depths, ma_masks, ba_gt["obs_by_view"], (ws, hs), input_is_undistorted=False, mode="log_scale"
        )
        ma_d_und, ma_m_und = [], []
        hm, wm = aligned_gt[0].shape
        for v in range(n):
            # Remap depth to undistorted full-res then downsample/crop to (hm, wm)
            d_full = cv2.resize(np.nan_to_num(aligned_gt[v], nan=0.0).astype(np.float32), (ws, hs), interpolation=cv2.INTER_NEAREST)
            d_und_full = cv2.remap(d_full, map1, map2, interpolation=cv2.INTER_NEAREST, borderValue=0.0)
            s_g = max(wm / ws, hm / hs)
            w_rs, h_rs = int(round(ws * s_g)), int(round(hs * s_g))
            d_rs = cv2.resize(d_und_full, (w_rs, h_rs), interpolation=cv2.INTER_NEAREST)
            x0, y0 = int(round((w_rs - wm) / 2.0)), int(round((h_rs - hm) / 2.0))
            d_crop = d_rs[y0:y0 + hm, x0:x0 + wm].astype(np.float64)
            ma_d_und.append(d_crop)
            ma_m_und.append(d_crop > 0.15)
        tsdf_grids, tsdf_stats = tsdf_fuse_and_render(
            ma_d_und, ma_m_und, undist_imgs, ba_gt["c2w"], (ws, hs), K_undist,
            ply_path=case_out / "mesh_ma_ba_tsdf.ply", voxel_length=0.015,
        )
        ev_tsdf = eval_tum_grids(tsdf_grids, src, pairs, gt_arr, input_is_undistorted=True, K_undist=K_undist, K_dist=ba["K"], dist=ba["dist"])
        results["variants"]["MA_existing_BA_GT_TSDF15mm"] = {"tsdf": tsdf_stats, "eval": ev_tsdf}
        print(f"  [MA_existing_BA_GT_TSDF15mm] {tsdf_stats} -> {ev_tsdf}", flush=True)

    # Variant B: Existing DA3-BASE depth (if present) + BA log-ratio alignment
    if existing_da3_dir is not None and (existing_da3_dir / "raw.npz").exists() and len(reg_idx) == n:
        raw_d3 = load_raw_npz(existing_da3_dir / "raw.npz")
        d3_depths, d3_masks = extract_cam_depths_from_raw(raw_d3)
        al_d3, info_d3 = align_per_view_depths(d3_depths, d3_masks, ba_gt["obs_by_view"], (ws, hs), input_is_undistorted=False, mode="log_scale")
        grids_d3 = unproject_views_to_world(al_d3, d3_masks, ba_gt["c2w"], (ws, hs), ba["K"], ba["dist"])
        ev_d3 = eval_tum_grids(grids_d3, src, pairs, gt_arr, input_is_undistorted=False)
        results["variants"]["DA3BASE_existing_BA_GT_logscale"] = {"align": info_d3, "eval": ev_d3}
        print(f"  [DA3BASE_existing_BA_GT_logscale] {ev_d3}", flush=True)

    # Variant C: Fresh DA3-BASE (Apache-2.0) conditioned on undistorted images + BA-GT poses + K_undist -> Raw vs Log-Scale vs TSDF!
    if len(reg_idx) == n:
        print(f"  Running fresh DA3-BASE (Apache-2.0) on undistorted + BA-GT poses ({n} imgs)...", flush=True)
        da3_out = run_da3_base_posed(undist_imgs, ba_gt["c2w"], K_undist)
        print(f"  DA3-BASE done: load={da3_out['sec_load']}s, inf={da3_out['sec_inf']}s, peak_rss={peak_rss_mb()}MB", flush=True)

        # C1: Raw DA3-BASE output (no per-view alignment)
        grids_raw = unproject_views_to_world(da3_out["depths"], da3_out["masks"], ba_gt["c2w"], (ws, hs), K_undist, None)
        ev_raw = eval_tum_grids(grids_raw, src, pairs, gt_arr, input_is_undistorted=True, K_undist=K_undist, K_dist=ba["K"], dist=ba["dist"])
        results["variants"]["DA3BASE_fresh_BA_GT_raw"] = {"sec_inf": da3_out["sec_inf"], "eval": ev_raw}
        print(f"  [DA3BASE_fresh_BA_GT_raw] {ev_raw}", flush=True)

        # C2: Per-view BA log-ratio aligned DA3-BASE
        al_d, al_info = align_per_view_depths(
            da3_out["depths"], da3_out["masks"], ba_gt["obs_by_view"], (ws, hs),
            K_undist=K_undist, K_dist=ba["K"], dist=ba["dist"], input_is_undistorted=True, mode="log_scale",
        )
        grids_al = unproject_views_to_world(al_d, da3_out["masks"], ba_gt["c2w"], (ws, hs), K_undist, None)
        ev_al = eval_tum_grids(grids_al, src, pairs, gt_arr, input_is_undistorted=True, K_undist=K_undist, K_dist=ba["K"], dist=ba["dist"])
        results["variants"]["DA3BASE_fresh_BA_GT_logscale"] = {"sec_inf": da3_out["sec_inf"], "align": al_info, "eval": ev_al}
        print(f"  [DA3BASE_fresh_BA_GT_logscale] {ev_al}", flush=True)

        # C3: Per-view BA log-ratio aligned DA3-BASE + Open3D TSDF 1.5cm Mesh!
        tsdf_grids, tsdf_stats = tsdf_fuse_and_render(
            al_d, da3_out["masks"], undist_imgs, ba_gt["c2w"], (ws, hs), K_undist,
            ply_path=case_out / "mesh_da3base_ba_tsdf.ply", voxel_length=0.015,
        )
        ev_tsdf = eval_tum_grids(tsdf_grids, src, pairs, gt_arr, input_is_undistorted=True, K_undist=K_undist, K_dist=ba["K"], dist=ba["dist"])
        results["variants"]["DA3BASE_fresh_BA_GT_TSDF15mm"] = {"sec_inf": da3_out["sec_inf"], "tsdf": tsdf_stats, "eval": ev_tsdf}
        print(f"  [DA3BASE_fresh_BA_GT_TSDF15mm] {tsdf_stats} -> {ev_tsdf}", flush=True)

        # C4: Same DA3-BASE depth aligned to NOISY AR-like Sim3 BA poses + TSDF
        al_dn, al_infon = align_per_view_depths(
            da3_out["depths"], da3_out["masks"], ba_noisy["obs_by_view"], (ws, hs),
            K_undist=K_undist, K_dist=ba["K"], dist=ba["dist"], input_is_undistorted=True, mode="log_scale",
        )
        tsdf_gn, tsdf_sn = tsdf_fuse_and_render(
            al_dn, da3_out["masks"], undist_imgs, ba_noisy["c2w"], (ws, hs), K_undist,
            ply_path=None, voxel_length=0.015,
        )
        ev_tsdf_n = eval_tum_grids(tsdf_gn, src, pairs, gt_arr, input_is_undistorted=True, K_undist=K_undist, K_dist=ba["K"], dist=ba["dist"])
        results["variants"]["DA3BASE_fresh_BA_Noisy_TSDF15mm"] = {"tsdf": tsdf_sn, "align": al_infon, "eval": ev_tsdf_n}
        print(f"  [DA3BASE_fresh_BA_Noisy_TSDF15mm] {ev_tsdf_n}", flush=True)

    results["peak_rss_mb"] = peak_rss_mb()
    (case_out / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    return results


def wall_shape_metrics(points: np.ndarray, up_hint: np.ndarray) -> dict:
    """Measure wall-to-wall angle (90 deg truth, NO FAKE SHEAR!), wall/floor planarity (mm)."""
    up = up_hint / np.linalg.norm(up_hint)
    # Rotate up to +Y
    y_axis = np.array([0.0, 1.0, 0.0])
    v = np.cross(up, y_axis)
    s = np.linalg.norm(v)
    c = float(up @ y_axis)
    if s < 1e-8:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))
    P = points @ R.T
    # Floor at low percentile
    y0 = float(np.percentile(P[:, 1], 5))
    P[:, 1] -= y0
    rng = np.random.default_rng(0)
    S = P[rng.choice(len(P), min(len(P), 150000), replace=False)]

    def fit_plane(pts):
        ctr = pts.mean(0)
        _, sv, vt = np.linalg.svd(pts - ctr, full_matrices=False)
        return vt[2], float(np.sqrt(sv[2] ** 2 / len(pts)))

    def ransac_vert(pts, iters=400, th=0.015):
        best, bn, ba = 0, None, None
        for _ in range(iters):
            a, b, c_ = pts[rng.choice(len(pts), 3, replace=False)]
            n = np.cross(b - a, c_ - a)
            ln = np.linalg.norm(n)
            if ln < 1e-9:
                continue
            n /= ln
            if abs(n[1]) > 0.2:
                continue
            cnt = int((np.abs((pts - a) @ n) < th).sum())
            if cnt > best:
                best, bn, ba = cnt, n, a
        inl = pts[np.abs((pts - ba) @ bn) < th]
        n, res = fit_plane(inl)
        return n, res, inl

    W = S[(S[:, 1] > 0.3) & (S[:, 1] < 2.0)]
    n1, r1, in1 = ransac_vert(W)
    rest = W[np.abs((W - in1.mean(0)) @ n1) > 0.06]
    n2, r2, in2 = ransac_vert(rest)
    F = S[np.abs(S[:, 1]) < 0.05]
    nf, rf = fit_plane(F)
    ang = lambda a, b: round(float(np.degrees(np.arccos(np.clip(abs(a @ b), 0.0, 1.0)))), 2)
    return {
        "wall_wall_deg": ang(n1, n2),
        "wall1_floor_deg": ang(n1, nf),
        "wall2_floor_deg": ang(n2, nf),
        "wall1_rms_mm": round(r1 * 1000, 2),
        "wall2_rms_mm": round(r2 * 1000, 2),
        "floor_rms_mm": round(rf * 1000, 2),
    }


def measure_home_1012_grids(grids: list[tuple[np.ndarray, np.ndarray]], view_imgs: np.ndarray, c2w: np.ndarray) -> dict:
    """Measure the exact 4 tape-measured items of home_1012 (using measure_home_1012.py's exact edge/extrapolation logic!)."""
    # Fit floor plane cleanly with orthogonal R (NO SHEAR!)
    pts = np.concatenate([xyz[m] for m, xyz in grids])
    up0 = -np.mean(c2w[:, :3, 1], axis=0)
    up0 /= np.linalg.norm(up0)
    # Rotate up0 -> +Y
    y_ax = np.array([0.0, 1.0, 0.0])
    v = np.cross(up0, y_ax); s = np.linalg.norm(v); c = float(up0 @ y_ax)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R0 = np.eye(3) + vx + vx @ vx * ((1 - c) / max(s * s, 1e-12)) if s > 1e-8 else np.eye(3)
    P0 = pts @ R0.T
    # Refine floor normal via lowest-height histogram peak
    h = P0[:, 1]
    bins = np.arange(h.min(), h.max() + 0.02, 0.02)
    hist, edges = np.histogram(h, bins=bins)
    low_limit = np.percentile(h, 25)
    cand = np.flatnonzero(edges[:-1] <= low_limit)
    fy0 = float(edges[cand[int(np.argmax(hist[cand]))]] + 0.01)
    floor_pts = P0[np.abs(h - fy0) < 0.03]
    ctr = floor_pts.mean(0)
    _, _, vt = np.linalg.svd(floor_pts - ctr, full_matrices=False)
    nf = vt[2]
    if nf[1] < 0:
        nf = -nf
    # Rotate nf -> +Y (strictly SO(3)!)
    v2 = np.cross(nf, y_ax); s2 = np.linalg.norm(v2); c2 = float(nf @ y_ax)
    vx2 = np.array([[0, -v2[2], v2[1]], [v2[2], 0, -v2[0]], [-v2[1], v2[0], 0]])
    R1 = np.eye(3) + vx2 + vx2 @ vx2 * ((1 - c2) / max(s2 * s2, 1e-12)) if s2 > 1e-8 else np.eye(3)
    R_orth = R1 @ R0
    floor_y = float(np.median((floor_pts @ R1.T)[:, 1]))

    def room_grid(vi):
        m, xyz = grids[vi]
        r = xyz @ R_orth.T
        r[..., 1] -= floor_y
        r[~m] = np.nan
        im = view_imgs[vi].astype(np.float64)
        return {"room": r, "wood": im[..., 0] - im[..., 2], "lum": im @ np.array([0.299, 0.587, 0.114])}

    def crossing(profile, rising):
        n = len(profile)
        k = max(2, n // 4)
        a, b = np.median(profile[:k]), np.median(profile[-k:])
        lo, hi = (a, b) if rising else (b, a)
        if hi - lo < 30:
            return None
        mid = (lo + hi) / 2
        s_ = (profile - mid) if rising else (mid - profile)
        idx = np.flatnonzero((s_[:-1] < 0) & (s_[1:] >= 0))
        if len(idx) != 1:
            return None
        i = idx[0]
        return i + (-s_[i]) / (s_[i + 1] - s_[i])

    def extrapolate(xyz_line, f, inside, n_fit):
        if inside > 0:
            ks = np.arange(int(np.ceil(f + n_fit[0])), int(np.floor(f + n_fit[1])) + 1)
        else:
            ks = np.arange(int(np.floor(f - n_fit[0])), int(np.ceil(f - n_fit[1])) - 1, -1)
        ks = ks[(ks >= 0) & (ks < len(xyz_line))]
        P = xyz_line[ks]
        ok = np.isfinite(P[:, 0])
        if ok.sum() < 3:
            return None
        coef = np.polyfit(ks[ok], P[ok], 1)
        return coef[0] * f + coef[1]

    def width_in(vi, rows, x_left, x_right):
        g = room_grid(vi)
        ws_cm = []
        for y in rows:
            fl = crossing(g["wood"][y, x_left[0]:x_left[1]], True)
            fr = crossing(g["wood"][y, x_right[0]:x_right[1]], False)
            if fl is None or fr is None:
                continue
            pl = extrapolate(g["room"][y], x_left[0] + fl, +1, (3, 18))
            pr = extrapolate(g["room"][y], x_right[0] + fr, -1, (3, 18))
            if pl is not None and pr is not None:
                ws_cm.append(float(np.linalg.norm(pr - pl)) * 100.0)
        return float(np.median(ws_cm)) if ws_cm else None

    def top_height_in(vi, cols, y_range):
        g = room_grid(vi)
        hs_cm = []
        for x in cols:
            ft = crossing(g["wood"][y_range[0]:y_range[1], x], True)
            if ft is None:
                continue
            pt = extrapolate(g["room"][:, x], y_range[0] + ft, +1, (3, 18))
            if pt is not None:
                hs_cm.append(float(pt[1]) * 100.0)
        return float(np.median(hs_cm)) if hs_cm else None

    def span_height_in(vi, cols, y_top, y_bot):
        g = room_grid(vi)
        hs_cm = []
        for x in cols:
            ft = crossing(g["wood"][y_top[0]:y_top[1], x], True)
            fb = crossing(g["wood"][y_bot[0]:y_bot[1], x], False)
            if ft is None or fb is None:
                continue
            pt = extrapolate(g["room"][:, x], y_top[0] + ft, +1, (3, 18))
            pb = extrapolate(g["room"][:, x], y_bot[0] + fb, -1, (3, 18))
            if pt is not None and pb is not None:
                hs_cm.append(float(np.linalg.norm(pt - pb)) * 100.0)
        return float(np.median(hs_cm)) if hs_cm else None

    # Exact regions from measure_home_1012.py!
    dw_list = [x for x in (width_in(12, range(120, 400, 15), (5, 45), (195, 235)),
                           width_in(5, range(120, 420, 15), (40, 80), (220, 270))) if x]
    cw_list = [x for x in (width_in(0, range(100, 420, 15), (5, 50), (220, 265)),
                           width_in(1, range(100, 420, 15), (50, 100), (255, 305))) if x]
    dh_list = [x for x in (top_height_in(12, range(60, 190, 10), (15, 70)),
                           top_height_in(5, range(85, 210, 10), (20, 75))) if x]
    cp_list = [x for x in (span_height_in(0, range(50, 210, 10), (25, 80), (445, 510)),
                           span_height_in(1, range(100, 240, 10), (30, 85), (445, 510))) if x]

    meas_gt = {"door_width": 85.0, "door_height": 219.0, "closet_width": 102.0, "closet_panel": 226.0}
    vals = {
        "door_width": float(np.mean(dw_list)) if dw_list else None,
        "door_height": float(np.mean(dh_list)) if dh_list else None,
        "closet_width": float(np.mean(cw_list)) if cw_list else None,
        "closet_panel": float(np.mean(cp_list)) if cp_list else None,
    }
    ratios = {k: vals[k] / meas_gt[k] for k in meas_gt if vals[k] is not None}
    raw_abs = [abs(vals[k] - meas_gt[k]) for k in ratios]
    # Leave-one-out 1-point calibration error (true relative shape fidelity!)
    loo_errs = []
    for k_cal in ratios:
        s_cal = meas_gt[k_cal] / vals[k_cal]
        for k_eval in ratios:
            if k_eval != k_cal:
                loo_errs.append(abs(vals[k_eval] * s_cal - meas_gt[k_eval]))
    rv = np.array(list(ratios.values()))
    return {
        "items_cm": {k: round(v, 2) if v else None for k, v in vals.items()},
        "ratios_pred_over_true": {k: round(v, 4) for k, v in ratios.items()},
        "raw_mean_abs_cm": round(float(np.mean(raw_abs)), 2) if raw_abs else None,
        "ratio_spread_pct": round(float((rv.max() - rv.min()) / rv.mean() * 100.0), 2) if len(rv) >= 2 else None,
        "loo_1pt_mean_abs_cm": round(float(np.mean(loo_errs)), 2) if loo_errs else None,
        "loo_1pt_max_abs_cm": round(float(np.max(loo_errs)), 2) if loo_errs else None,
    }


def bench_home_1012() -> dict:
    print("\n================ REAL HOME: home_1012 (13 photos) ================", flush=True)
    photos = sorted((EXP / "data" / "home_1012" / "photos").glob("*.jpg"))
    imgs = [np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB")) for p in photos]
    hs, ws = imgs[0].shape[:2]
    n = len(imgs)

    case_out = OUT_ROOT / "home_1012"
    # EXIF prior on home_1012 (23mm 35mm-equiv -> 2721.52px on 3072x4096)
    ba = run_pycolmap_ba(imgs, case_out / "colmap", camera_model="OPENCV", max_image_size=1024,
                         focal_prior=(2721.52, 2721.52, ws / 2.0, hs / 2.0), max_kpts=2048)
    print("BA stats:", ba["stats"], flush=True)

    # Load existing MapAnything raw.npz for baseline & BA-reanchored comparison
    raw_ma = load_raw_npz(EXP / "out" / "home_1012" / "raw.npz")
    ma_grids_orig = view_grids_from_raw(raw_ma)
    ma_depths, ma_masks = extract_cam_depths_from_raw(raw_ma)
    # Build view_images at model size (392x518) from existing raw_ma or model_images.npy
    if "view_images" in raw_ma:
        vimgs = raw_ma["view_images"]
    elif (EXP / "out" / "home_1012" / "model_images.npy").exists():
        vimgs = np.load(EXP / "out" / "home_1012" / "model_images.npy")
    else:
        hm, wm = ma_depths[0].shape
        s_g = max(wm / ws, hm / hs)
        w_rs, h_rs = int(round(ws * s_g)), int(round(hs * s_g))
        x0, y0 = int(round((w_rs - wm) / 2.0)), int(round((h_rs - hm) / 2.0))
        vimgs = np.stack([cv2.resize(im, (w_rs, h_rs), interpolation=cv2.INTER_AREA)[y0:y0 + hm, x0:x0 + wm] for im in imgs])

    # Baseline MapAnything metrics (NO SHEAR!)
    up_ma = -np.mean(raw_ma["cam2world"][:, :3, 1], axis=0)
    base_shape = wall_shape_metrics(raw_ma["points"][raw_ma["conf"] >= np.percentile(raw_ma["conf"], 15)].astype(np.float64), up_ma)
    base_meas = measure_home_1012_grids(ma_grids_orig, vimgs, raw_ma["cam2world"])
    print("  [Baseline MapAnything (no shear)] shape:", base_shape, "meas:", base_meas, flush=True)

    # Match BA scale to MapAnything's room-surface scale (NOT compressed camera centers!)
    # First get rotation+translation via camera centers, then set s_ba so median(z_BA / z_MA) == 1.0
    ba_centers = np.stack([ba["c2w"][i][:3, 3] for i in range(n)])
    ma_centers = raw_ma["cam2world"][:, :3, 3]
    s_cam, R_ma, t_ma, _ = robust_sim3(ba_centers, ma_centers)
    ba_tmp = apply_sim3_to_ba(ba, s_cam, R_ma, t_ma)
    _, info_probe = align_per_view_depths(ma_depths, ma_masks, ba_tmp["obs_by_view"], (ws, hs), input_is_undistorted=False, mode="log_scale")
    # info_probe["global_scale"] = median(z_BA_tmp / z_MA). Divide BA by it so BA matches MA surface scale!
    s_surface = s_cam / max(info_probe["global_scale"], 1e-6)
    ba_scaled = apply_sim3_to_ba(ba, s_surface, R_ma, t_ma)
    print(f"  [home_1012 scale check] s_cam={s_cam:.4f}, z_BA_cam/z_MA={info_probe['global_scale']:.4f} (MA camera baseline compression!), s_surface={s_surface:.4f}", flush=True)

    # Align MapAnything depths per-view to BA sparse 3D points (median log-ratio!)
    al_ma, info_ma = align_per_view_depths(ma_depths, ma_masks, ba_scaled["obs_by_view"], (ws, hs), input_is_undistorted=False, mode="log_scale")
    grids_ba_ma = unproject_views_to_world(al_ma, ma_masks, ba_scaled["c2w"], (ws, hs), ba["K"], ba["dist"])
    pts_ba_ma = np.concatenate([xyz[m] for m, xyz in grids_ba_ma])
    ba_c2w_arr = np.stack([ba_scaled["c2w"][i] for i in range(n)])
    up_ba = -np.mean(ba_c2w_arr[:, :3, 1], axis=0)
    shape_ba_ma = wall_shape_metrics(pts_ba_ma, up_ba)
    meas_ba_ma = measure_home_1012_grids(grids_ba_ma, vimgs, ba_c2w_arr)
    print("  [Hybrid BA + MA depth + logscale] shape:", shape_ba_ma, "meas:", meas_ba_ma, flush=True)

    # Fresh DA3-BASE (Apache-2.0) on undistorted home_1012 + BA poses -> per-view BA log-ratio -> TSDF!
    K_undist, _ = cv2.getOptimalNewCameraMatrix(ba["K"], ba["dist"], (ws, hs), alpha=0.0)
    undist_imgs = [cv2.undistort(im, ba["K"], ba["dist"], None, K_undist) for im in imgs]
    print("  Running fresh DA3-BASE (Apache-2.0) on undistorted home_1012 + BA poses...", flush=True)
    da3_out = run_da3_base_posed(undist_imgs, ba_scaled["c2w"], K_undist)
    print(f"  DA3-BASE done: inf={da3_out['sec_inf']}s, peak_rss={peak_rss_mb()}MB", flush=True)

    al_d3, info_d3 = align_per_view_depths(
        da3_out["depths"], da3_out["masks"], ba_scaled["obs_by_view"], (ws, hs),
        K_undist=K_undist, K_dist=ba["K"], dist=ba["dist"], input_is_undistorted=True, mode="log_scale",
    )
    grids_d3 = unproject_views_to_world(al_d3, da3_out["masks"], ba_scaled["c2w"], (ws, hs), K_undist, None)
    pts_d3 = np.concatenate([xyz[m] for m, xyz in grids_d3])
    shape_d3 = wall_shape_metrics(pts_d3, up_ba)

    # TSDF fuse DA3-BASE (1.5cm voxel)
    tsdf_grids, tsdf_stats = tsdf_fuse_and_render(
        al_d3, da3_out["masks"], undist_imgs, ba_scaled["c2w"], (ws, hs), K_undist,
        ply_path=case_out / "mesh_home_da3base_ba_tsdf.ply", voxel_length=0.015,
    )
    pts_tsdf = np.concatenate([xyz[m] for m, xyz in tsdf_grids]) if any(m.any() for m, _ in tsdf_grids) else np.zeros((0, 3))
    shape_tsdf = wall_shape_metrics(pts_tsdf, up_ba) if len(pts_tsdf) > 2000 else {"error": "empty_tsdf"}
    print("  [Hybrid BA + DA3-BASE + logscale] shape:", shape_d3, flush=True)
    print("  [Hybrid BA + DA3-BASE + TSDF 15mm] stats:", tsdf_stats, "shape:", shape_tsdf, flush=True)

    res = {
        "case": "home_1012",
        "ba": ba["stats"],
        "baseline_MA_noshear": {"shape": base_shape, "meas": base_meas},
        "hybrid_BA_MA_logscale": {"align": info_ma, "shape": shape_ba_ma, "meas": meas_ba_ma},
        "hybrid_BA_DA3BASE_logscale": {"sec_inf": da3_out["sec_inf"], "align": info_d3, "shape": shape_d3},
        "hybrid_BA_DA3BASE_TSDF15mm": {"tsdf": tsdf_stats, "shape": shape_tsdf},
        "peak_rss_mb": peak_rss_mb(),
    }
    (case_out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


def bench_arcore_1021() -> dict:
    print("\n================ REAL VIVO ARCORE: captures_1021 ================", flush=True)
    GL_FROM_CV = np.diag([1.0, -1.0, -1.0])
    ROT_CW = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    out_all = {}

    for sess in ("20261021_100455", "20261021_100404"):
        cap_dir = EXP / "ext" / "captures_1021" / sess
        if not cap_dir.exists():
            continue
        jsons = sorted(cap_dir.glob("[0-9][0-9][0-9].json"))
        frames = [json.loads(p.read_text(encoding="utf-8")) for p in jsons if (cap_dir / f"{p.stem}.jpg").exists()]
        imgs, ar_c2w = [], []
        for f in frames:
            with Image.open(cap_dir / f"{f['id']}.jpg") as im:
                imgs.append(np.asarray(im.convert("RGB").rotate(-90, expand=True)))
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = quat_to_rot(f["q"]) @ GL_FROM_CV @ ROT_CW.T
            T[:3, 3] = f["t"]
            ar_c2w.append(T)
        ar_c2w = np.stack(ar_c2w)
        case_out = OUT_ROOT / f"arcore_{sess}"
        f0 = frames[0]
        ar_prior = (float(f0["fy"]), float(f0["fx"]), float(f0["h"] - 1 - f0["cy"]), float(f0["cx"]))
        ba = run_pycolmap_ba(imgs, case_out / "colmap", camera_model="OPENCV", max_image_size=1024,
                             focal_prior=ar_prior, max_kpts=2048)
        reg_idx = sorted(ba["c2w"].keys())
        ba_centers = np.stack([ba["c2w"][i][:3, 3] for i in reg_idx])
        ar_centers = ar_c2w[reg_idx, :3, 3]
        s_ar, R_ar, t_ar, res_ar = robust_sim3(ba_centers, ar_centers)
        ba_ar = apply_sim3_to_ba(ba, s_ar, R_ar, t_ar)
        rot_errs = [rot_err_deg(ba_ar["c2w"][i][:3, :3], ar_c2w[i][:3, :3]) for i in reg_idx]
        extent = float(np.linalg.norm(ar_centers[:, None] - ar_centers[None], axis=-1).max())

        # Compare BA+ARCore scale vs MapAnything existing reconstruction on 100455
        sess_res = {
            "n_frames": len(frames),
            "ba": ba["stats"],
            "ar_extent_m": round(extent, 3),
            "sim3_ate_cm_med": round(float(np.median(res_ar)) * 100, 2),
            "sim3_ate_cm_max": round(float(np.max(res_ar)) * 100, 2),
            "sim3_rot_deg_med": round(float(np.median(rot_errs)), 2),
        }

        if sess == "20261021_100455" and (EXP / "ext" / "home_1021_ar" / "100455" / "raw.npz").exists():
            raw_ar = load_raw_npz(EXP / "ext" / "home_1021_ar" / "100455" / "raw.npz")
            used_ids = raw_ar["meta"]["ar_frames"]["ids"]
            id_to_pos = {f["id"]: idx for idx, f in enumerate(frames)}
            sel_ba_idx = [id_to_pos[fid] for fid in used_ids if id_to_pos[fid] in ba_ar["c2w"]]
            if len(sel_ba_idx) == len(used_ids):
                ma_d, ma_m = extract_cam_depths_from_raw(raw_ar)
                # Map obs_by_view from full capture indices to selected 0..len(used_ids)-1
                sub_obs = {k: ba_ar["obs_by_view"][bi] for k, bi in enumerate(sel_ba_idx)}
                sub_c2w = {k: ba_ar["c2w"][bi] for k, bi in enumerate(sel_ba_idx)}
                hs, ws = imgs[0].shape[:2]
                al_d, al_info = align_per_view_depths(ma_d, ma_m, sub_obs, (ws, hs), input_is_undistorted=False, mode="log_scale")
                grids = unproject_views_to_world(al_d, ma_m, sub_c2w, (ws, hs), ba["K"], ba["dist"])
                pts = np.concatenate([xyz[m] for m, xyz in grids])
                c2w_arr = np.stack([sub_c2w[k] for k in range(len(used_ids))])
                up_ar = -np.mean(c2w_arr[:, :3, 1], axis=0)
                sess_res["ba_ar_depth_scale_vs_ma"] = al_info
                sess_res["ba_ar_shape"] = wall_shape_metrics(pts, up_ar)
                # Compare with baseline home_1021_ar shape (no shear)
                up_base = -np.mean(raw_ar["cam2world"][:, :3, 1], axis=0)
                sess_res["baseline_ar_shape"] = wall_shape_metrics(raw_ar["points"].astype(np.float64), up_base)

        print(f"  [{sess}]", json.dumps(sess_res, ensure_ascii=False), flush=True)
        out_all[sess] = sess_res

    (OUT_ROOT / "arcore_1021_results.json").write_text(json.dumps(out_all, indent=1, ensure_ascii=False), encoding="utf-8")
    return out_all


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    summary = {}
    if which in ("all", "home_1012"):
        summary["home_1012"] = bench_home_1012()
    if which in ("all", "arcore_1021"):
        summary["arcore_1021"] = bench_arcore_1021()
    if which in ("all", "tum_dense10"):
        summary["tum_dense10"] = bench_tum(
            "tum_dense10", 12, 0.0, 10.0,
            existing_ma_dir=EXP / "out" / "tum_room_dense10",
            existing_da3_dir=None,
            ba_extra_midframes=False,
        )
    if which in ("all", "tum_half16_31ba"):
        summary["tum_half16_31ba"] = bench_tum(
            "tum_half16_31ba", 16, 0.0, 20.0,
            existing_ma_dir=EXP / "out" / "tum_half16_pose",
            existing_da3_dir=EXP / "out" / "tum_half16_da3base_pose",
            ba_extra_midframes=True,
        )
    if which in ("tum_loop20_39ba",):
        summary["tum_loop20_39ba"] = bench_tum(
            "tum_loop20_39ba", 20, 0.0, None,
            existing_ma_dir=EXP / "out" / "tum_loop20_pose",
            existing_da3_dir=None,
            ba_extra_midframes=True,
        )

    (OUT_ROOT / "hybrid_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n=== HYBRID BENCHMARK COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
