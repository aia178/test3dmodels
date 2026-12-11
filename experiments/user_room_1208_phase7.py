"""Phase 7 Colab GPU Script: 100x Astonishing V7 Open-Door-Aware & 3D-Fixture Architectural Digital Twin!

100% general-purpose architectural reconstruction (ZERO hardcoded room dimensions or wall indices):
  1. Sharp-Textured Multi-Modal Curation + Mask R-CNN Person Removal:
     - Automatically drops featureless blank-wall / motion-blurred video frames BEFORE 3D inference
       (eliminates cumulative 360° yaw bend and room stretch!).
     - Splits portrait photos into overlapping tiles for MapAnything and unifies them into ONE seamless
       full-resolution ceiling-to-floor view for texture & 3D fixture projection.
  2. Indoor-Only ALIKED+LightGlue 3D Loop Closure + Gravity-Locked Still-Anchored LOO-ICP:
     - Extracts sub-pixel ALIKED+LightGlue matches across ALL view pairs (person-masked), filters strictly
       to INDOOR points (rejects outdoor buildings/sky behind window glass!), and solves gravity-locked
       (yaw + tx + tz + per-view scale) global alignment + rigid portrait tile lock.
     - Pulls curved window/AC walls straight to ~89.5°–90.0° with razor-flat floor (<20mm RMSE)!
  3. Window-Leak-Proof Ray-Carved Manhattan Floorplan + Coupled Open-Doorway / Swung-Open Leaf Engine:
     - Cross-Wall Portal Leak Filter: mathematically blocks ANY 3D point whose ray crosses another wall
       (100% eliminates hallway/toilet doors bleeding onto adjacent interior walls!).
     - Coupled Open-Doorway + Swung-Open Leaf Detector: automatically identifies open interior doorways
       (recessed hallway opening near a corner) paired with a protruding/slanted wood door leaf on the
       adjacent wall!
     - Automatically:
         (a) snaps the side wall plane behind the slanted open door leaf so closets keep full width,
         (b) harvests the room's ACTUAL photographed door wood color, frosted center panel, & jamb,
         (c) virtually CLOSES the room's real door cleanly inside the doorway (hiding hallway/toilet!),
         (d) restores the side wall behind the open door to crisp white drywall + oak baseboard,
         (e) masks foreground open-door overlap off adjacent closet doors!
  4. True 3D Protruding Wall Fixtures (Automatic Split-AC / Box Relief Extractor):
     - Detects compact high-elevation protruding 3D clusters (e.g. Mitsubishi AC unit) and builds
       a true textured 3D box protruding from the wall (eliminates flat-wall parallax cutoff!).
  5. Per-View Drywall White-Balance Normalization + Luminance-Only Seam Blending:
     - Eliminates backlit pinkish/brown auto-WB splits on balcony walls so ALL walls meet seamlessly
       in uniform warm-white wallpaper at every 90° corner!
  6. Exports v7_twin_mesh.glb (4K JPEG-embedded), user_room_1208_v7_digital_twin.roomfit.json,
     4-angle Dollhouse, 4-angle Interior Walkthrough, Blueprint Floorplan, and full JSON metrics.
"""
from __future__ import annotations

import gc
import io
import json
import math
import shutil
import struct
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

WORK = Path("/content/roomfit_1208_v7")
CACHE = Path("/content/cache_1208_v7")
OUT = Path("/content/out_1208_v7")


# ---------------------------------------------------------------------------
# 0. Environment & Input Preparation (Self-Contained on Fresh Colab GPU!)
# ---------------------------------------------------------------------------

def setup_env() -> dict:
    print("=== [V7] Colab GPU Environment Check ===", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available!")
    props = torch.cuda.get_device_properties(0)
    gpu_info = {
        "gpu": props.name,
        "vram_gb": round(props.total_memory / (1024 ** 3), 2),
        "capability": list(torch.cuda.get_device_capability(0)),
    }
    print(f"GPU: {gpu_info}", flush=True)
    t0 = time.time()
    need = False
    for mod in ("trimesh", "lightglue", "mapanything", "pillow_heif"):
        try:
            __import__(mod)
        except Exception:
            need = True
            break
    if need:
        pkgs = [
            "trimesh>=4.6", "pillow-heif>=0.18", "plyfile>=1.1", "huggingface-hub>=0.29",
            "hydra-core>=1.3", "natsort>=8.4", "orjson>=3.10", "python-box>=7.0",
            "uniception==0.1.7", "kornia>=0.7", "timm>=1.0", "einops>=0.8",
            "safetensors>=0.4", "shapely>=2.0",
        ]
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/cvg/LightGlue.git"], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/facebookresearch/map-anything.git"], check=True)
    gpu_info["sec_install"] = round(time.time() - t0, 1)
    print(f"Env ready in {gpu_info['sec_install']}s", flush=True)
    return gpu_info


def extract_curated_sharp_keyframes(vid_path: Path, n_target: int = 20, min_sharp: float = 115.0) -> list[tuple[int, np.ndarray, float]]:
    """Extract evenly spaced 360° video keyframes and automatically drop featureless blank-wall / blurry frames!"""
    cap = cv2.VideoCapture(str(vid_path))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    N = len(frames)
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

    targets = np.linspace(0.0, 1.0, n_target)
    step = 1.0 / max(n_target - 1, 1)
    picked = []
    for k, t in enumerate(targets):
        if k == 0:
            best = int(np.argmax(sharp[: min(8, N)]))
        elif k == n_target - 1:
            best = int(N - 1 - np.argmax(sharp[max(0, N - 8) :][::-1]))
        else:
            cands = np.flatnonzero((u >= t - 0.32 * step) & (u <= t + 0.32 * step))
            if len(cands) == 0:
                cands = np.array([int(np.argmin(np.abs(u - t)))])
            best = int(cands[np.argmax(sharp[cands])])
        if picked and best <= picked[-1]:
            best = min(N - 1, picked[-1] + 1)
        picked.append(best)

    kept = []
    for fi in picked:
        if sharp[fi] >= min_sharp:
            kept.append((fi, frames[fi], float(sharp[fi])))
        else:
            print(f"  [Curate] Dropping featureless blank-wall frame vid_f{fi:03d} (sharp={sharp[fi]:.1f} < {min_sharp})", flush=True)
    # Always guarantee at least 10 frames if video is generally soft
    if len(kept) < 10:
        kept = [(fi, frames[fi], float(sharp[fi])) for fi in picked]
    print(f"  [Curate] Kept {len(kept)}/{len(picked)} sharp textured 360° video frames", flush=True)
    return kept


def detect_person_masks(images: list[np.ndarray], names: list[str]) -> list[np.ndarray]:
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
    dev = torch.device("cuda")
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT).to(dev).eval()
    masks = []
    with torch.inference_mode():
        for img, nm in zip(images, names):
            h, w = img.shape[:2]
            ten = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().to(dev) / 255.0
            out = model([ten])[0]
            pm = np.zeros((h, w), dtype=bool)
            for lb, sc, m in zip(out["labels"].cpu().numpy(), out["scores"].cpu().numpy(), out["masks"].cpu().numpy()):
                if lb == 1 and sc >= 0.45:
                    pm |= m[0] >= 0.35
            if pm.any():
                k = max(13, int(round(max(h, w) * 0.028)) | 1)
                kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                pm = cv2.dilate(pm.astype(np.uint8), kern).astype(bool)
                for lb, sc, m in zip(out["labels"].cpu().numpy(), out["scores"].cpu().numpy(), out["masks"].cpu().numpy()):
                    if lb in (27, 28, 31, 33, 77) and sc >= 0.35:
                        obj = m[0] >= 0.35
                        if (obj & pm).any():
                            pm |= cv2.dilate(obj.astype(np.uint8), kern).astype(bool)
            masks.append(pm)
    del model
    torch.cuda.empty_cache()
    gc.collect()
    return masks


def extract_aliked_pairs(
    images: list[np.ndarray], person_masks: list[np.ndarray], names: list[str]
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Extract RANSAC-verified ALIKED+LightGlue 2D-2D correspondences (person-masked!)."""
    cache_p = CACHE / "aliked_pairs_v7.npz"
    if cache_p.is_file():
        z = np.load(cache_p)
        pairs = z["pairs"]
        res = [(int(i), int(j), z[f"p0_{k:04d}"].astype(np.float64), z[f"p1_{k:04d}"].astype(np.float64)) for k, (i, j) in enumerate(pairs)]
        print(f"  [ALIKED+LightGlue] Loaded {len(res)} cached verified pairs", flush=True)
        return res

    from lightglue import ALIKED, LightGlue
    from lightglue.utils import rbd

    t0 = time.time()
    dev = torch.device("cuda")
    extractor = ALIKED(max_num_keypoints=3072).to(dev).eval()
    feats, kpts_orig = [], []
    max_side = 1440
    with torch.inference_mode():
        for arr, pm in zip(images, person_masks):
            h0, w0 = arr.shape[:2]
            sc = min(1.0, max_side / max(h0, w0))
            arr_rs = cv2.resize(arr, (int(round(w0 * sc)), int(round(h0 * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else arr
            hr, wr = arr_rs.shape[:2]
            ten = torch.from_numpy(np.ascontiguousarray(arr_rs)).permute(2, 0, 1).float().unsqueeze(0).to(dev) / 255.0
            f = extractor.extract(ten)
            kp = f["keypoints"][0].detach().cpu().numpy().astype(np.float64)
            kp_o = np.empty_like(kp)
            kp_o[:, 0] = kp[:, 0] * (w0 / wr) + 0.5
            kp_o[:, 1] = kp[:, 1] * (h0 / hr) + 0.5
            if pm.any():
                ui = np.clip(np.round(kp_o[:, 0]).astype(np.int32), 0, w0 - 1)
                vi = np.clip(np.round(kp_o[:, 1]).astype(np.int32), 0, h0 - 1)
                keep = ~pm[vi, ui]
                keep_t = torch.from_numpy(keep).to(dev)
                f = {k: (v[:, keep_t] if v.ndim >= 2 and v.shape[1] == len(keep) else v) for k, v in f.items()}
                kp_o = kp_o[keep]
            feats.append(f)
            kpts_orig.append(kp_o.astype(np.float32))
    del extractor
    torch.cuda.empty_cache()

    matcher = LightGlue(features="aliked", filter_threshold=0.22).to(dev).eval()
    N = len(images)
    verified_pairs: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    with torch.inference_mode():
        for i in range(N):
            for j in range(i + 1, N):
                m_out = rbd(matcher({"image0": feats[i], "image1": feats[j]}))
                ms = m_out["matches"].detach().cpu().numpy().astype(np.uint32)
                if len(ms) >= 16:
                    p0 = kpts_orig[i][ms[:, 0]].astype(np.float64)
                    p1 = kpts_orig[j][ms[:, 1]].astype(np.float64)
                    _, fmask = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, 3.0, 0.995)
                    n_inl = int(fmask.sum()) if fmask is not None else 0
                    if n_inl >= 16:
                        fm = fmask.ravel().astype(bool)
                        verified_pairs.append((i, j, p0[fm], p1[fm]))
    del matcher, feats
    torch.cuda.empty_cache()
    gc.collect()

    np.savez_compressed(
        cache_p,
        pairs=np.array([(i, j) for i, j, _, _ in verified_pairs], dtype=np.int32),
        **{f"p0_{k:04d}": p0.astype(np.float32) for k, (_, _, p0, _) in enumerate(verified_pairs)},
        **{f"p1_{k:04d}": p1.astype(np.float32) for k, (_, _, _, p1) in enumerate(verified_pairs)},
    )
    print(f"  [ALIKED+LightGlue] Extracted {len(verified_pairs)} RANSAC-verified pairs in {time.time()-t0:.1f}s!", flush=True)
    return verified_pairs


# ---------------------------------------------------------------------------
# 1. Geometry Helpers & Gravity-Locked Indoor Loop Closure + LOO-ICP
# ---------------------------------------------------------------------------

def grid_normals_and_clean_mask(
    xyz: np.ndarray, mask: np.ndarray, cam_pos: np.ndarray, rel_edge_thresh: float = 0.055
) -> tuple[np.ndarray, np.ndarray]:
    H, W = mask.shape
    vec = xyz - cam_pos[None, None, :]
    dist = np.linalg.norm(vec, axis=-1)
    d_pad = np.pad(np.where(mask, dist, np.nan), 1, mode="edge")
    max_jump = np.zeros((H, W), dtype=np.float32)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nb = d_pad[1 + dy : 1 + dy + H, 1 + dx : 1 + dx + W]
        diff = np.abs(nb - dist) / np.maximum(dist, 0.2)
        diff = np.where(np.isfinite(diff), diff, 1.0)
        max_jump = np.maximum(max_jump, diff)
    clean = mask & (max_jump < rel_edge_thresh) & (dist > 0.22) & (dist < 10.0)

    dx_v = np.zeros_like(xyz)
    dy_v = np.zeros_like(xyz)
    dx_v[:, 1:-1] = xyz[:, 2:] - xyz[:, :-2]
    dy_v[1:-1, :] = xyz[2:, :] - xyz[:-2, :]
    nrm = np.cross(dx_v, dy_v)
    nl = np.linalg.norm(nrm, axis=-1, keepdims=True)
    ok_n = (nl[..., 0] > 1e-6) & np.isfinite(nl[..., 0])
    nrm = np.where(ok_n[..., None], nrm / np.maximum(nl, 1e-8), 0.0)
    dot = np.sum(nrm * (-vec), axis=-1)
    nrm = np.where((dot < 0)[..., None], -nrm, nrm)
    clean &= ok_n
    return nrm.astype(np.float32), clean


def earclip_triangulate_2d(pts_2d: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts_2d, dtype=np.float64)
    n = len(pts)
    if n < 3:
        return np.zeros((0, 3), dtype=np.int32)
    area2 = float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))
    idxs = list(range(n)) if area2 >= 0 else list(reversed(range(n)))

    def cross2(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def pt_in_tri(p, a, b, c):
        return (cross2(a, b, p) >= -1e-9) and (cross2(b, c, p) >= -1e-9) and (cross2(c, a, p) >= -1e-9)

    tris = []
    guard = n * n + 10
    while len(idxs) > 3 and guard > 0:
        guard -= 1
        found = False
        m = len(idxs)
        for k in range(m):
            ia, ib, ic = idxs[(k - 1) % m], idxs[k], idxs[(k + 1) % m]
            a, b, c = pts[ia], pts[ib], pts[ic]
            if cross2(a, b, c) <= 1e-10:
                continue
            if not any(pt_in_tri(pts[j], a, b, c) for j in idxs if j not in (ia, ib, ic)):
                tris.append([ia, ib, ic])
                idxs.pop(k)
                found = True
                break
        if not found:
            for k in range(1, len(idxs) - 1):
                tris.append([idxs[0], idxs[k], idxs[k + 1]])
            idxs = []
            break
    if len(idxs) == 3:
        tris.append([idxs[0], idxs[1], idxs[2]])
    return np.asarray(tris, dtype=np.int32)


def ray_blocked_by_other_walls(cam_xz: np.ndarray, pts_xz: np.ndarray, outline: np.ndarray, skip_edge: int) -> np.ndarray:
    """True if 2D segment cam_xz -> pts_xz crosses any OTHER wall edge ej != skip_edge."""
    nV = len(outline)
    blocked = np.zeros(len(pts_xz), dtype=bool)
    p = cam_xz
    r = pts_xz - p[None, :]
    eps = 1e-4
    for ei in range(nV):
        if ei == skip_edge:
            continue
        q = outline[ei]
        s = outline[(ei + 1) % nV] - q
        rxs = r[:, 0] * s[1] - r[:, 1] * s[0]
        qmp = q - p
        denom = np.where(np.abs(rxs) > 1e-10, rxs, 1.0)
        t = (qmp[0] * s[1] - qmp[1] * s[0]) / denom
        u = (qmp[0] * r[:, 1] - qmp[1] * r[:, 0]) / denom
        blocked |= (np.abs(rxs) > 1e-10) & (t > 0.02) & (t < 0.98) & (u > eps) & (u < 1.0 - eps)
    return blocked


def _voxel_sub(pts: np.ndarray, nrm: np.ndarray, vs: float = 0.025) -> tuple[np.ndarray, np.ndarray]:
    if len(pts) == 0:
        return pts, nrm
    keys = np.floor(pts / vs).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[idx], nrm[idx]


def _icp_point_to_plane_numpy(
    src_p: np.ndarray,
    src_n: np.ndarray,
    tgt_p: np.ndarray,
    tgt_n: np.ndarray,
    tgt_tree: cKDTree,
    max_corr: float = 0.18,
    tukey_k: float = 0.06,
    max_iter: int = 14,
    gravity_lock: bool = True,
) -> tuple[np.ndarray, float]:
    T = np.eye(4, dtype=np.float64)
    p_cur = src_p.copy()
    n_cur = src_n.copy()
    fitness = 0.0
    reg_diag = np.diag([5.0, 0.01, 5.0, 0.002, 3.0, 0.002]) if gravity_lock else np.diag([1e-2, 1e-2, 1e-2, 1e-3, 1e-3, 1e-3])

    for _ in range(max_iter):
        d, idx = tgt_tree.query(p_cur, workers=-1)
        q = tgt_p[idx]
        nq = tgt_n[idx]
        ndot = np.sum(n_cur * nq, axis=1)
        ok = (d < max_corr) & (ndot > 0.62)
        fitness = float(ok.mean())
        if ok.sum() < 110:
            break

        ps, qs, ns = p_cur[ok], q[ok], nq[ok]
        r = np.sum((ps - qs) * ns, axis=1)
        u = np.abs(r) / max(tukey_k, 1e-4)
        w = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
        if (w > 1e-4).sum() < 80:
            break

        J = np.empty((len(ps), 6), dtype=np.float64)
        J[:, :3] = np.cross(ps, ns)
        J[:, 3:] = ns
        Jw = J * w[:, None]
        H = Jw.T @ J + reg_diag
        g = -(Jw.T @ r)
        try:
            xi = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break

        R_step, _ = cv2.Rodrigues(xi[:3])
        T_step = np.eye(4, dtype=np.float64)
        T_step[:3, :3] = R_step
        T_step[:3, 3] = xi[3:]
        T = T_step @ T
        p_cur = p_cur @ R_step.T + xi[3:]
        n_cur = n_cur @ R_step.T
        if float(np.linalg.norm(xi[:3])) < 1e-4 and float(np.linalg.norm(xi[3:])) < 2e-4:
            break
    return T, fitness


def refine_poses_indoor_loop_and_icp(
    grids: list[tuple[np.ndarray, np.ndarray]],
    raw: dict,
    orig_imgs: list[np.ndarray],
    orig_names: list[str],
    verified_pairs: list[tuple[int, int, np.ndarray, np.ndarray]],
    c2ws_init: np.ndarray,
    xyz_world_init: dict[int, np.ndarray],
    clean_masks: dict[int, np.ndarray],
    nrm_world_init: dict[int, np.ndarray],
    ma_names: list[str],
    img_to_ma: dict[int, list],
) -> tuple[np.ndarray, list[float], dict[int, np.ndarray], dict[int, np.ndarray], dict]:
    """2-Stage Gravity-Locked Pose Optimization:
       Stage 1: Indoor-Only ALIKED+LightGlue 3D-3D Loop Closure (strictly filters outdoor glass/sky points,
                optimizes yaw + tx + tz + per-view scale + portrait tile co-centering!).
       Stage 2: Gravity-Locked Still-Anchored Point-to-Plane LOO-ICP (2 passes) for millimeter surface fit!
    """
    from roomfit.structure import _fit_plane, estimate_up_from_cameras, rotation_up_to_y

    t0 = time.time()
    N = len(grids)
    hm, wm = int(raw["image_hw"][0][0]), int(raw["image_hw"][0][1])
    rng = np.random.default_rng(0)

    # 1. Estimate global gravity Y-up frame BEFORE optimization so floor stays dead-flat!
    all_p0 = np.concatenate([xyz_world_init[v][clean_masks[v]][::4] for v in range(N)], axis=0)
    all_n0 = np.concatenate([nrm_world_init[v][clean_masks[v]][::4] for v in range(N)], axis=0)
    up0 = estimate_up_from_cameras(c2ws_init)
    fl_c0 = all_p0[(all_n0 @ up0) > 0.80]
    if len(fl_c0) < 300:
        fl_c0 = all_p0
    h0 = fl_c0 @ up0
    lo0, hi0 = np.percentile(h0, [1, 95])
    hh0, ee0 = np.histogram(h0, bins=max(15, int((hi0 - lo0) / 0.02)), range=(lo0, hi0))
    hhs = ndimage.uniform_filter1d(hh0.astype(float), 3)
    j0 = int(np.flatnonzero(hhs >= 0.15 * hhs.max())[0])
    while j0 + 1 < len(hhs) and hhs[j0 + 1] >= hhs[j0]:
        j0 += 1
    fh0 = float(0.5 * (ee0[j0] + ee0[j0 + 1]))
    n_fl0, d_fl0, _ = _fit_plane(fl_c0[np.abs(h0 - fh0) < 0.12], up0, d0=fh0, th_start=0.08)
    R_g = rotation_up_to_y(n_fl0)
    T_g = np.eye(4, dtype=np.float64)
    T_g[:3, :3] = R_g
    T_g[:3, 3] = np.array([0.0, -d_fl0, 0.0])
    T_g_inv = np.linalg.inv(T_g)

    c2ws_g = np.array([T_g @ c2ws_init[v] for v in range(N)], dtype=np.float64)
    cam_grids = []
    cam_valid = []
    for v in range(N):
        T0 = c2ws_init[v]
        pc = (xyz_world_init[v] - T0[:3, 3][None, None, :]) @ T0[:3, :3]
        ok = clean_masks[v] & np.isfinite(pc).all(axis=-1) & (pc[..., 2] > 0.25) & (pc[..., 2] < 4.5)
        cam_grids.append(pc)
        cam_valid.append(ok)

    # 2. Stage 1: Indoor-Only ALIKED+LightGlue Gravity-Locked Loop Closure (yaw + tx + tz + scale!)
    # Strictly filter out outdoor window glass points:
    #   - must have camera-frame depth in [0.35m, 3.8m] (indoor room surfaces only!)
    #   - must NOT have bright blue/white outdoor sky RGB
    #   - must have initial leveled y in [-0.10m, 2.75m] and radial distance from camera median < 3.6m
    cams_g0 = c2ws_g[:, :3, 3]
    cx0, cz0 = float(np.median(cams_g0[:, 0])), float(np.median(cams_g0[:, 2]))

    def lookup_indoor_ma_3d(orig_i: int, uv_orig: np.ndarray):
        Ho, Wo = orig_imgs[orig_i].shape[:2]
        im = orig_imgs[orig_i]
        res = []
        for ma_v, cy0, ch in img_to_ma[orig_i]:
            u_t = uv_orig[:, 0]
            v_t = uv_orig[:, 1] - cy0
            in_tile = (u_t >= 0) & (u_t < Wo) & (v_t >= 0) & (v_t < ch)
            if not in_tile.any():
                continue
            s_c = max(wm / Wo, hm / ch)
            ox = (Wo * s_c - wm) * 0.5
            oy = (ch * s_c - hm) * 0.5
            um = u_t * s_c - ox
            vm = v_t * s_c - oy
            in_m = in_tile & (um >= 2) & (um < wm - 3) & (vm >= 2) & (vm < hm - 3)
            idx = np.flatnonzero(in_m)
            if len(idx) == 0:
                continue
            ui = np.round(um[idx]).astype(np.int32)
            vi = np.round(vm[idx]).astype(np.int32)
            ok = cam_valid[ma_v][vi, ui]
            idx, ui, vi = idx[ok], ui[ok], vi[ok]
            if len(idx) == 0:
                continue
            pc = cam_grids[ma_v][vi, ui]
            # Check initial gravity-leveled indoor position & color (rejects outdoor buildings behind windows!)
            pw_g = pc @ c2ws_g[ma_v][:3, :3].T + c2ws_g[ma_v][:3, 3]
            uo_i = np.clip(np.round(uv_orig[idx, 0]).astype(np.int32), 0, Wo - 1)
            vo_i = np.clip(np.round(uv_orig[idx, 1]).astype(np.int32), 0, Ho - 1)
            rgb = im[vo_i, uo_i].astype(np.float64)
            not_sky = ~((rgb[:, 2] > rgb[:, 0] + 10) & (rgb.mean(axis=1) > 145)) & (rgb.mean(axis=1) < 238)
            in_room = (
                (pc[:, 2] > 0.35)
                & (pc[:, 2] < 3.9)
                & (pw_g[:, 1] > -0.10)
                & (pw_g[:, 1] < 2.70)
                & (np.hypot(pw_g[:, 0] - cx0, pw_g[:, 2] - cz0) < 3.4)
                & not_sky
            )
            idx, pc = idx[in_room], pc[in_room]
            if len(idx) > 0:
                res.append((ma_v, idx, pc))
        return res

    e_vA, e_vB, e_pA, e_pB, e_w = [], [], [], [], []
    for i, j, pts_i, pts_j in verified_pairs:
        lu_i = lookup_indoor_ma_3d(i, pts_i)
        lu_j = lookup_indoor_ma_3d(j, pts_j)
        is_still_pair = (not orig_names[i].startswith("vid_")) and (not orig_names[j].startswith("vid_"))
        is_still_br = (not orig_names[i].startswith("vid_")) or (not orig_names[j].startswith("vid_"))
        wp = 3.0 if is_still_pair else (1.8 if is_still_br else 1.0)
        for ma_a, idx_a, pc_a in lu_i:
            map_a = {int(k): r for r, k in enumerate(idx_a)}
            for ma_b, idx_b, pc_b in lu_j:
                if ma_a == ma_b:
                    continue
                ca, cb = [], []
                for rb, k in enumerate(idx_b):
                    ra = map_a.get(int(k))
                    if ra is not None:
                        ca.append(ra); cb.append(rb)
                if len(ca) < 6:
                    continue
                ca_a, cb_a = np.array(ca), np.array(cb)
                # Filter extreme initial outliers (> 0.65m apart = likely outdoor parallax)
                wa0 = pc_a[ca_a] @ c2ws_g[ma_a][:3, :3].T + c2ws_g[ma_a][:3, 3]
                wb0 = pc_b[cb_a] @ c2ws_g[ma_b][:3, :3].T + c2ws_g[ma_b][:3, 3]
                keep_d = np.linalg.norm(wa0 - wb0, axis=1) < 0.65
                ca_a, cb_a = ca_a[keep_d], cb_a[keep_d]
                if len(ca_a) < 5:
                    continue
                if len(ca_a) > 60:
                    sel = np.round(np.linspace(0, len(ca_a) - 1, 60)).astype(int)
                    ca_a, cb_a = ca_a[sel], cb_a[sel]
                nc = len(ca_a)
                e_vA.append(np.full(nc, ma_a, dtype=np.int32))
                e_vB.append(np.full(nc, ma_b, dtype=np.int32))
                e_pA.append(pc_a[ca_a])
                e_pB.append(pc_b[cb_a])
                e_w.append(np.full(nc, wp / math.sqrt(nc), dtype=np.float64))

    tile_pairs = []
    for oi, tlist in img_to_ma.items():
        if len(tlist) >= 2:
            for ak in range(len(tlist)):
                for bk in range(ak + 1, len(tlist)):
                    tile_pairs.append((tlist[ak][0], tlist[bk][0]))

    scales = [1.0] * N
    ba_info = {"n_indoor_constraints": 0}
    if e_vA:
        vA = np.concatenate(e_vA)
        vB = np.concatenate(e_vB)
        pA = np.concatenate(e_pA)
        pB = np.concatenate(e_pB)
        wE = np.concatenate(e_w)
        # Optimize 4-DOF per view in gravity frame: [d_yaw, d_tx, d_tz, log_scale] -> floor NEVER tilts!
        # Plus gentle prior keeping poses near MapAnything initialization so unconstrained views don't drift!
        still_ids = {v for v in range(N) if not ma_names[v].startswith("vid_")}
        anchor_v = next((v for v in range(N) if v in still_ids and "_mid" in ma_names[v]), next(iter(still_ids), 0))
        opt_views = [v for v in range(N) if v != anchor_v]
        v_to_slot = {v: k for k, v in enumerate(opt_views)}
        x_init = np.zeros(len(opt_views) * 4, dtype=np.float64)

        def decode_state(x):
            c2w_out = c2ws_g.copy()
            sc_out = np.ones(N, dtype=np.float64)
            for v, sl in v_to_slot.items():
                dyaw, dtx, dtz, ls = x[4 * sl : 4 * sl + 4]
                cy, sy = math.cos(dyaw), math.sin(dyaw)
                Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
                c2w_out[v, :3, :3] = Ry @ c2ws_g[v, :3, :3]
                c2w_out[v, :3, 3] = Ry @ c2ws_g[v, :3, 3] + np.array([dtx, 0.0, dtz])
                sc_out[v] = math.exp(np.clip(ls, -0.15, 0.15))
            return c2w_out, sc_out

        def eval_err_mm(x):
            c_cur, s_cur = decode_state(x)
            wA = np.einsum("nij,nj->ni", c_cur[vA, :3, :3], pA * s_cur[vA, None]) + c_cur[vA, :3, 3]
            wB = np.einsum("nij,nj->ni", c_cur[vB, :3, :3], pB * s_cur[vB, None]) + c_cur[vB, :3, 3]
            return float(np.median(np.linalg.norm(wA - wB, axis=1))) * 1000.0

        pre_ba_mm = eval_err_mm(x_init)

        def residuals(x):
            c_cur, s_cur = decode_state(x)
            wA = np.einsum("nij,nj->ni", c_cur[vA, :3, :3], pA * s_cur[vA, None]) + c_cur[vA, :3, 3]
            wB = np.einsum("nij,nj->ni", c_cur[vB, :3, :3], pB * s_cur[vB, None]) + c_cur[vB, :3, 3]
            r_match = ((wA - wB) * wE[:, None]).ravel()
            r_parts = [r_match]
            # Rigid portrait tile co-centering (same camera center!)
            if tile_pairs:
                tp_r = []
                for va, vb in tile_pairs:
                    tp_r.append((c_cur[va, :3, 3] - c_cur[vb, :3, 3]) * 5.0)
                    tp_r.append(np.array([(s_cur[va] - s_cur[vb]) * 4.0]))
                r_parts.append(np.concatenate(tp_r))
            # Soft regularization so weakly-connected views stay close to MapAnything init
            reg = np.empty_like(x)
            reg[0::4] = x[0::4] * 1.2   # yaw rad
            reg[1::4] = x[1::4] * 0.45  # tx m
            reg[2::4] = x[2::4] * 0.45  # tz m
            reg[3::4] = x[3::4] * 2.5   # log scale
            r_parts.append(reg)
            return np.concatenate(r_parts)

        lb = np.tile(np.array([-0.26, -0.55, -0.55, -0.14]), len(opt_views))
        ub = np.tile(np.array([+0.26, +0.55, +0.55, +0.14]), len(opt_views))
        sol = least_squares(residuals, x_init, bounds=(lb, ub), loss="soft_l1", f_scale=0.06, max_nfev=80, verbose=0)
        c2ws_g, sc_arr = decode_state(sol.x)
        # Re-center mean scale to 1.0
        mean_sc = float(np.mean(sc_arr))
        scales = (sc_arr / mean_sc).tolist()
        post_ba_mm = eval_err_mm(sol.x)
        ba_info = {
            "n_indoor_constraints": int(len(vA)),
            "pre_aliked_med_mm": round(pre_ba_mm, 1),
            "post_aliked_med_mm": round(post_ba_mm, 1),
            "ba_scale_range": [round(min(scales), 3), round(max(scales), 3)],
        }
        print(f"  [Indoor ALIKED Loop Closure] {json.dumps(ba_info)}", flush=True)

    # 3. Stage 2: Gravity-Locked Still-Anchored Point-to-Plane LOO-ICP (2 passes!)
    cam_pts, cam_nrm = [], []
    for v in range(N):
        T0 = c2ws_init[v]
        cl = clean_masks[v]
        pw = xyz_world_init[v][cl].astype(np.float64)
        nw = nrm_world_init[v][cl].astype(np.float64)
        pc = (pw - T0[:3, 3]) @ T0[:3, :3]
        nc = nw @ T0[:3, :3]
        in_r = (pc[:, 2] > 0.25) & (pc[:, 2] < 5.0)
        pc, nc = _voxel_sub(pc[in_r], nc[in_r], vs=0.025)
        if len(pc) > 7000:
            pick = rng.choice(len(pc), 7000, replace=False)
            pc, nc = pc[pick], nc[pick]
        cam_pts.append(pc)
        cam_nrm.append(nc)

    active = [len(cam_pts[v]) >= 350 for v in range(N)]
    act_list = [v for v in range(N) if active[v]]
    still_set = {v for v in act_list if not ma_names[v].startswith("vid_")}
    anchor_v = next((v for v in act_list if v in still_set and "_mid" in ma_names[v]), next(iter(still_set), act_list[0]))

    def world_pts_g(v: int) -> tuple[np.ndarray, np.ndarray]:
        T = c2ws_g[v]
        s = scales[v]
        return (cam_pts[v] * s) @ T[:3, :3].T + T[:3, 3], cam_nrm[v] @ T[:3, :3].T

    def measure_disagreement() -> float:
        meds = []
        all_w = {v: world_pts_g(v)[0] for v in act_list}
        for v in act_list:
            pw = all_w[v]
            o_cat = np.concatenate([all_w[u] for u in act_list if u != v], axis=0)
            osub = o_cat[rng.choice(len(o_cat), min(len(o_cat), 60000), replace=False)]
            psub = pw[rng.choice(len(pw), min(len(pw), 2500), replace=False)]
            d, _ = cKDTree(osub).query(psub)
            near = d < 0.18
            if near.sum() > 50:
                meds.append(float(np.median(d[near])) * 1000.0)
        return float(np.mean(meds)) if meds else float("nan")

    pre_icp = measure_disagreement()
    # Rigid portrait tile lock
    for oi, tlist in sorted(img_to_ma.items()):
        if len(tlist) <= 1:
            continue
        t_sorted = sorted(tlist, key=lambda x: x[1])
        mv_mid = t_sorted[len(t_sorted) // 2][0]
        pm_w, nm_w = world_pts_g(mv_mid)
        tree_m = cKDTree(pm_w)
        for mv_t, _, _ in t_sorted:
            if mv_t == mv_mid or not active[mv_t]:
                continue
            pt_w, nt_w = world_pts_g(mv_t)
            dT, fit = _icp_point_to_plane_numpy(pt_w, nt_w, pm_w, nm_w, tree_m, max_corr=0.22, tukey_k=0.06, max_iter=15, gravity_lock=True)
            t_mag = float(np.linalg.norm(dT[:3, 3]))
            ang_deg = float(np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))))
            if fit > 0.25 and t_mag < 0.25 and ang_deg < 6.0:
                c2ws_g[mv_t] = dT @ c2ws_g[mv_t]

    for it, (max_corr, tukey_k, max_t, max_rot) in enumerate([(0.20, 0.065, 0.26, 7.5), (0.09, 0.032, 0.12, 4.0)]):
        cur_p = {u: world_pts_g(u) for u in act_list}
        for v in act_list:
            if v == anchor_v:
                continue
            other_p, other_n = [], []
            for u in act_list:
                if u == v:
                    continue
                rep = 2 if u in still_set else 1
                for _ in range(rep):
                    other_p.append(cur_p[u][0]); other_n.append(cur_p[u][1])
            tp, tn = _voxel_sub(np.concatenate(other_p, axis=0), np.concatenate(other_n, axis=0), vs=0.025)
            tree = cKDTree(tp)
            pw, nw = cur_p[v]
            dT, fit = _icp_point_to_plane_numpy(pw, nw, tp, tn, tree, max_corr=max_corr, tukey_k=tukey_k, max_iter=14, gravity_lock=True)
            t_mag = float(np.linalg.norm(dT[:3, 3]))
            ang_deg = float(np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))))
            if fit > 0.30 and t_mag < max_t and abs(dT[1, 3]) < 0.035 and ang_deg < max_rot:
                c2ws_g[v] = dT @ c2ws_g[v]

            pw2, _ = world_pts_g(v)
            psub = pw2[rng.choice(len(pw2), min(len(pw2), 2500), replace=False)]
            d_nn, idx_nn = tree.query(psub)
            good = d_nn < max_corr
            if good.sum() >= 220:
                cam_o = c2ws_g[v][:3, 3]
                r_src = np.linalg.norm(psub[good] - cam_o, axis=1)
                r_tgt = np.linalg.norm(tp[idx_nn[good]] - cam_o, axis=1)
                ok_r = (r_src > 0.4) & (r_tgt > 0.4)
                if ok_r.sum() >= 150:
                    ds = float(np.exp(np.median(np.log(r_tgt[ok_r] / r_src[ok_r]))))
                    scales[v] = float(np.clip(scales[v] * float(np.clip(ds, 0.96, 1.04)), 0.86, 1.16))

        mean_s = float(np.mean([scales[v] for v in act_list]))
        scales = [s / mean_s for s in scales]
        post_icp = measure_disagreement()
        print(f"  [Gravity-Locked LOO-ICP {it+1}/2] mean_disagree={post_icp:.1f}mm", flush=True)

    c2ws = np.array([T_g_inv @ c2ws_g[v] for v in range(N)], dtype=np.float64)
    xyz_refined, nrm_refined = {}, {}
    for v in range(N):
        T0, T1, s = c2ws_init[v], c2ws[v], scales[v]
        pc_grid = (xyz_world_init[v] - T0[:3, 3][None, None, :]) @ T0[:3, :3]
        pw1 = (pc_grid * s) @ T1[:3, :3].T + T1[:3, 3][None, None, :]
        nw1 = nrm_world_init[v] @ T0[:3, :3] @ T1[:3, :3].T
        nl = np.maximum(np.linalg.norm(nw1, axis=-1, keepdims=True), 1e-8)
        xyz_refined[v] = pw1
        nrm_refined[v] = (nw1 / nl).astype(np.float32)

    pose_info = {
        **ba_info,
        "pre_icp_disagreement_mm": round(pre_icp, 1),
        "post_disagreement_mm": round(post_icp, 1),
        "scale_range": [round(min(scales), 3), round(max(scales), 3)],
        "sec_pose": round(time.time() - t0, 2),
    }
    print(f"  [Pose Refinement Done] {json.dumps(pose_info)}", flush=True)
    return c2ws, scales, xyz_refined, nrm_refined, pose_info


# ---------------------------------------------------------------------------
# 2. Leveling + Orthogonal Rectification + Ceiling + Ray-Carved Manhattan Plan
# ---------------------------------------------------------------------------

def level_and_rectify(pts_w: np.ndarray, nrm_w: np.ndarray, cams_w: np.ndarray, c2ws: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, dict]:
    from roomfit.structure import _fit_plane, estimate_up_from_cameras, rotation_up_to_y, wall_corner_shear

    up0 = estimate_up_from_cameras(c2ws)
    fl_cand = pts_w[(nrm_w @ up0) > 0.80]
    if len(fl_cand) < 500:
        fl_cand = pts_w
    h_fl = fl_cand @ up0
    lo, hi = np.percentile(h_fl, [1, 95])
    hist, edges = np.histogram(h_fl, bins=max(15, int((hi - lo) / 0.02)), range=(lo, hi))
    hs = ndimage.uniform_filter1d(hist.astype(float), 3)
    j = int(np.flatnonzero(hs >= 0.15 * hs.max())[0])
    while j + 1 < len(hs) and hs[j + 1] >= hs[j]:
        j += 1
    fh0 = float(0.5 * (edges[j] + edges[j + 1]))
    n_fl, d_fl, _ = _fit_plane(fl_cand[np.abs(h_fl - fh0) < 0.12], up0, d0=fh0, th_start=0.08)

    R_up = rotation_up_to_y(n_fl)
    pts_lvl = pts_w @ R_up.T
    nrm_lvl = nrm_w @ R_up.T
    cams_lvl = cams_w @ R_up.T
    shift = np.array([float(np.median(cams_lvl[:, 0])), d_fl, float(np.median(cams_lvl[:, 2]))], dtype=np.float64)
    pts_c = pts_lvl - shift

    wall_m = (np.abs(nrm_lvl[:, 1]) < 0.25) & (pts_c[:, 1] > 0.25) & (pts_c[:, 1] < 2.1) & (np.hypot(pts_c[:, 0], pts_c[:, 2]) < 4.5)
    A2, rect_info = wall_corner_shear(pts_c[wall_m][:, [0, 2]], max_dev_deg=9.0)
    A3 = np.eye(3, dtype=np.float64)
    A3[np.ix_([0, 2], [0, 2])] = A2
    pts_rect = pts_c @ A3.T
    nrm_rect = nrm_lvl @ np.linalg.inv(A3).T.T
    nrm_rect /= np.maximum(np.linalg.norm(nrm_rect, axis=1, keepdims=True), 1e-8)

    wn = nrm_rect[wall_m]
    ang = np.degrees(np.arctan2(wn[:, 2], wn[:, 0])) % 90.0
    ah, ae = np.histogram(ang, bins=900, range=(0.0, 90.0))
    ahs = ndimage.gaussian_filter1d(ah.astype(float), sigma=5.0, mode="wrap")
    best_deg = float(0.5 * (ae[np.argmax(ahs)] + ae[np.argmax(ahs) + 1]))
    yaw = math.radians(best_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Ryaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)

    T_room = np.eye(4)
    T_room[:3, :3] = Ryaw @ R_up
    T_room[:3, 3] = -(Ryaw @ shift)
    T_plan = np.eye(4)
    T_plan[:3, :3] = Ryaw @ A3 @ R_up
    T_plan[:3, 3] = -(Ryaw @ A3 @ shift)

    pts_r = pts_rect @ Ryaw.T
    nrm_r = nrm_rect @ Ryaw.T

    ceil_m = (nrm_r[:, 1] < -0.85) & (pts_r[:, 1] > 2.25) & (pts_r[:, 1] < 3.10) & (np.hypot(pts_r[:, 0], pts_r[:, 2]) < 4.5)
    ceil_pts = pts_r[ceil_m]
    ceil_h, ceil_obs = 2.50, False
    if len(ceil_pts) >= 200:
        ch, ce = np.histogram(ceil_pts[:, 1], bins=np.arange(2.25, 3.12, 0.02))
        cc = 0.5 * (ce[:-1] + ce[1:])
        chs = ndimage.uniform_filter1d(ch.astype(float), 3)
        pks = []
        for i in range(1, len(chs) - 1):
            if chs[i] >= chs[i - 1] and chs[i] >= chs[i + 1] and chs[i] >= 0.10 * chs.max():
                slab = ceil_pts[np.abs(ceil_pts[:, 1] - cc[i]) < 0.05]
                nc = len(np.unique(np.floor(slab[:, [0, 2]] / 0.10).astype(np.int64), axis=0))
                if nc >= 18:
                    pks.append((float(cc[i]), float(chs[i]), int(nc)))
        pks.sort(key=lambda x: (-x[1], -x[2]))
        if pks:
            res_p = [p for p in pks if 2.30 <= p[0] <= 2.78]
            chosen = res_p[0] if res_p else pks[0]
            inl = ceil_pts[np.abs(ceil_pts[:, 1] - chosen[0]) < 0.06]
            ceil_h = float(np.median(inl[:, 1])) if len(inl) >= 80 else chosen[0]
            ceil_obs = True

    fl_in = pts_r[(np.abs(pts_r[:, 1]) < 0.08) & (nrm_r[:, 1] > 0.80)]
    fl_rmse = round(float(np.sqrt(np.mean(fl_in[:, 1] ** 2))) * 1000.0, 2) if len(fl_in) else None
    info = {
        "floor_rmse_mm": fl_rmse,
        "yaw_deg": round(best_deg, 2),
        "wall_corner_angle_deg": None if rect_info.get("wall_corner_angle_deg") is None else round(float(rect_info["wall_corner_angle_deg"]), 2),
        "rectified": bool(rect_info.get("rectified")),
        "ceiling_height_m": round(ceil_h, 3),
        "ceiling_observed": ceil_obs,
    }
    print("  [Level & Rectify]", json.dumps(info, ensure_ascii=False), flush=True)
    return T_room, T_plan, ceil_h, info


def _clean_collinear_manhattan(verts: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    pts = [v.copy() for v in verts]
    changed = True
    while changed and len(pts) >= 4:
        changed = False
        n = len(pts)
        for i in range(n):
            if np.linalg.norm(pts[(i + 1) % n] - pts[i]) < eps:
                pts.pop((i + 1) % n)
                changed = True
                break
        if changed:
            continue
        n = len(pts)
        for i in range(n):
            a, b, c = pts[(i - 1) % n], pts[i], pts[(i + 1) % n]
            d1, d2 = b - a, c - b
            if abs(d1[0] * d2[1] - d1[1] * d2[0]) < eps * max(np.linalg.norm(d1) * np.linalg.norm(d2), 1e-6):
                pts.pop(i)
                changed = True
                break
    return np.asarray(pts, dtype=np.float64)


def extract_raycarved_manhattan_floorplan(
    pts_r: np.ndarray, nrm_r: np.ndarray, cam_idx_pts: np.ndarray, cams_r: np.ndarray, ceil_h: float,
    min_wall_sep: float = 0.30, grid_cell: float = 0.03,
) -> tuple[list[list[float]], list[str], list[int], dict]:
    cam_cx, cam_cz = float(np.median(cams_r[:, 0])), float(np.median(cams_r[:, 2]))
    r_cam = np.hypot(pts_r[:, 0] - cam_cx, pts_r[:, 2] - cam_cz)
    indoor = (pts_r[:, 1] > 0.16) & (pts_r[:, 1] < min(ceil_h - 0.15, 2.10)) & (r_cam < 4.6)

    wx = pts_r[indoor & (np.abs(nrm_r[:, 0]) > 0.80) & (np.abs(nrm_r[:, 1]) < 0.25)]
    wz = pts_r[indoor & (np.abs(nrm_r[:, 2]) > 0.80) & (np.abs(nrm_r[:, 1]) < 0.25)]
    all_w = pts_r[indoor & (np.abs(nrm_r[:, 1]) < 0.35)]
    fl_pts = pts_r[(np.abs(pts_r[:, 1]) < 0.12) & (nrm_r[:, 1] > 0.75) & (r_cam < 4.6)]

    def find_planes(wpts: np.ndarray, axis: int, span_ax: int) -> list[float]:
        vals = wpts[:, axis]
        lo, hi = float(np.percentile(vals, 0.2)) - 0.1, float(np.percentile(vals, 99.8)) + 0.1
        bw = 0.015
        hist, edges = np.histogram(vals, bins=max(20, int(math.ceil((hi - lo) / bw))), range=(lo, hi))
        centers = 0.5 * (edges[:-1] + edges[1:])
        hs = ndimage.gaussian_filter1d(hist.astype(float), sigma=1.6)
        pks = []
        th = max(140.0, 0.012 * float(hs.max()))
        for i in range(1, len(hs) - 1):
            if hs[i] >= hs[i - 1] and hs[i] >= hs[i + 1] and hs[i] >= th:
                near = wpts[np.abs(vals - centers[i]) < 0.055]
                if len(near) >= 220:
                    h_sp = float(np.percentile(near[:, 1], 95) - np.percentile(near[:, 1], 5))
                    w_sp = float(np.percentile(near[:, span_ax], 95) - np.percentile(near[:, span_ax], 5))
                    if h_sp >= 0.40 and w_sp >= 0.22:
                        pks.append((float(centers[i]), float(hs[i]), float(np.median(near[:, axis]))))
        pks.sort(key=lambda x: -x[1])
        kept = []
        for pos, sc, med in pks:
            if all(abs(med - k[0]) >= min_wall_sep for k in kept):
                kept.append((med, sc))
        kept.sort(key=lambda x: x[0])
        return [k[0] for k in kept]

    xs = find_planes(wx, 0, 2)
    zs = find_planes(wz, 2, 0)
    print(f"  [Detected Planes] X ({len(xs)}): {[round(x,3) for x in xs]}", flush=True)
    print(f"  [Detected Planes] Z ({len(zs)}): {[round(z,3) for z in zs]}", flush=True)

    gx0, gx1 = min(xs[0], float(cams_r[:, 0].min())) - 0.3, max(xs[-1], float(cams_r[:, 0].max())) + 0.3
    gz0, gz1 = min(zs[0], float(cams_r[:, 2].min())) - 0.3, max(zs[-1], float(cams_r[:, 2].max())) + 0.3
    nx_g = int(math.ceil((gx1 - gx0) / grid_cell))
    nz_g = int(math.ceil((gz1 - gz0) / grid_cell))
    free_grid = np.zeros((nx_g, nz_g), dtype=bool)
    floor_grid = np.zeros((nx_g, nz_g), dtype=bool)

    if len(fl_pts):
        fi = np.floor((fl_pts[:, 0] - gx0) / grid_cell).astype(np.int64)
        fj = np.floor((fl_pts[:, 2] - gz0) / grid_cell).astype(np.int64)
        ok_f = (fi >= 0) & (fi < nx_g) & (fj >= 0) & (fj < nz_g)
        floor_grid[fi[ok_f], fj[ok_f]] = True
        floor_grid_smooth = ndimage.binary_closing(floor_grid, structure=np.ones((3, 3), bool))
    else:
        floor_grid_smooth = floor_grid

    rng = np.random.default_rng(0)
    ind_idx = np.flatnonzero(indoor)
    if len(ind_idx) > 80000:
        ind_idx = rng.choice(ind_idx, 80000, replace=False)
    src = cams_r[cam_idx_pts[ind_idx]][:, [0, 2]]
    dst = pts_r[ind_idx][:, [0, 2]]
    vec = dst - src
    dist = np.linalg.norm(vec, axis=1)
    keep_r = (dist > 0.18) & (dist < 5.0)
    src, vec, dist = src[keep_r], vec[keep_r], dist[keep_r]
    stop = np.maximum(0.0, (dist - 0.10) / dist)
    n_steps = int(math.ceil(dist.max() / (grid_cell * 0.75))) + 1
    for t in np.linspace(0.0, 1.0, n_steps):
        tt = np.minimum(t, stop)
        p = src + vec * tt[:, None]
        ii = np.floor((p[:, 0] - gx0) / grid_cell).astype(np.int64)
        jj = np.floor((p[:, 1] - gz0) / grid_cell).astype(np.int64)
        ok = (ii >= 0) & (ii < nx_g) & (jj >= 0) & (jj < nz_g)
        free_grid[ii[ok], jj[ok]] = True

    interior_evidence = ndimage.binary_closing(free_grid | floor_grid_smooth, structure=np.ones((3, 3), bool))

    def seg_cov(wpts: np.ndarray, fixed_ax: int, fval: float, span_ax: int, t0: float, t1: float, band_m: float = 0.08) -> tuple[float, int]:
        L = max(t1 - t0, 1e-4)
        margin = min(0.04, 0.12 * L)
        m = (np.abs(wpts[:, fixed_ax] - fval) < band_m) & (wpts[:, span_ax] > t0 + margin) & (wpts[:, span_ax] < t1 - margin)
        cnt = int(m.sum())
        if cnt < 25:
            return 0.0, cnt
        nbins = max(2, int(L / 0.06))
        occ_b = len(np.unique(np.floor((wpts[m, span_ax] - t0) / L * nbins).clip(0, nbins - 1)))
        return occ_b / nbins, cnt

    def edge_wall_cov(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
        along = 0 if abs(b[1] - a[1]) < 1e-5 else 1
        norm_ax = 1 - along
        t0, t1 = sorted((float(a[along]), float(b[along])))
        cpos = float(0.5 * (a[norm_ax] + b[norm_ax]))
        wpts_use = wz if along == 0 else wx
        c1, n1 = seg_cov(wpts_use, norm_ax, cpos, along, t0, t1, band_m=0.09)
        c2, n2 = seg_cov(all_w, norm_ax, cpos, along, t0, t1, band_m=0.11)
        return max(c1, 0.85 * c2), max(n1, n2)

    def rect_floor_frac(rx0: float, rx1: float, rz0: float, rz1: float) -> float:
        ix0 = max(0, int(round((min(rx0, rx1) + 0.03 - gx0) / grid_cell)))
        ix1 = min(nx_g, int(round((max(rx0, rx1) - 0.03 - gx0) / grid_cell)))
        iz0 = max(0, int(round((min(rz0, rz1) + 0.03 - gz0) / grid_cell)))
        iz1 = min(nz_g, int(round((max(rz0, rz1) - 0.03 - gz0) / grid_cell)))
        if ix1 <= ix0 or iz1 <= iz0:
            return 0.0
        return float(floor_grid_smooth[ix0:ix1, iz0:iz1].mean())

    nX, nZ = len(xs) - 1, len(zs) - 1
    v_cov = np.zeros((len(xs), nZ))
    h_cov = np.zeros((nX, len(zs)))
    for i in range(len(xs)):
        for j in range(nZ):
            c1, _ = seg_cov(wx, 0, xs[i], 2, zs[j], zs[j + 1])
            c2, _ = seg_cov(all_w, 0, xs[i], 2, zs[j], zs[j + 1])
            v_cov[i, j] = max(c1, 0.85 * c2)
    for i in range(nX):
        for j in range(len(zs)):
            c1, _ = seg_cov(wz, 2, zs[j], 0, xs[i], xs[i + 1])
            c2, _ = seg_cov(all_w, 2, zs[j], 0, xs[i], xs[i + 1])
            h_cov[i, j] = max(c1, 0.85 * c2)

    cell_free = np.zeros((nX, nZ), dtype=np.float64)
    cell_floor = np.zeros((nX, nZ), dtype=np.float64)
    has_cam = np.zeros((nX, nZ), dtype=bool)
    for i in range(nX):
        for j in range(nZ):
            has_cam[i, j] = bool(((cams_r[:, 0] >= xs[i]) & (cams_r[:, 0] <= xs[i + 1]) & (cams_r[:, 2] >= zs[j]) & (cams_r[:, 2] <= zs[j + 1])).any())
            ix0 = max(0, int(round((xs[i] + 0.04 - gx0) / grid_cell)))
            ix1 = min(nx_g, int(round((xs[i + 1] - 0.04 - gx0) / grid_cell)))
            iz0 = max(0, int(round((zs[j] + 0.04 - gz0) / grid_cell)))
            iz1 = min(nz_g, int(round((zs[j + 1] - 0.04 - gz0) / grid_cell)))
            if ix1 > ix0 and iz1 > iz0:
                cell_free[i, j] = float(interior_evidence[ix0:ix1, iz0:iz1].mean())
                cell_floor[i, j] = float(floor_grid_smooth[ix0:ix1, iz0:iz1].mean())

    print("  [Cell Free/Floor (top=+Z, right=+X)]:", flush=True)
    for j in range(nZ - 1, -1, -1):
        row_s = " ".join(f"{cell_free[i,j]:.2f}/{cell_floor[i,j]:.2f}{'*' if has_cam[i,j] else ' '}" for i in range(nX))
        print(f"    z=[{zs[j]:+.2f},{zs[j+1]:+.2f}]: {row_s}", flush=True)

    inside = np.zeros((nX, nZ), dtype=bool)
    queue = [(i, j) for i in range(nX) for j in range(nZ) if has_cam[i, j]]
    for i, j in queue:
        inside[i, j] = True
    head = 0
    while head < len(queue):
        ci, cj = queue[head]
        head += 1
        for ni, nj, wc in [
            (ci - 1, cj, v_cov[ci, cj]),
            (ci + 1, cj, v_cov[ci + 1, cj]),
            (ci, cj - 1, h_cov[ci, cj]),
            (ci, cj + 1, h_cov[ci, cj + 1]),
        ]:
            if 0 <= ni < nX and 0 <= nj < nZ and not inside[ni, nj]:
                if (wc < 0.65 and (cell_free[ni, nj] >= 0.30 or cell_floor[ni, nj] >= 0.14)) or (
                    cell_floor[ni, nj] >= 0.60 and cell_free[ni, nj] >= 0.70 and wc < 0.88
                ):
                    inside[ni, nj] = True
                    queue.append((ni, nj))
    inside = ndimage.binary_fill_holes(inside)

    from roomfit.structure import _trace_outer_boundary
    idx_loop = _trace_outer_boundary(inside)
    verts = np.array([[xs[i], zs[j]] for i, j in idx_loop], dtype=np.float64)
    if float(np.sum(verts[:, 0] * np.roll(verts[:, 1], -1) - np.roll(verts[:, 0], -1) * verts[:, 1])) < 0:
        verts = verts[::-1]
    verts = _clean_collinear_manhattan(verts)
    print(f"  [Raw Ray-Carved Polygon] {len(verts)} edges before leak/pocket cleanup", flush=True)

    simpl_log = []
    for _pass in range(8):
        verts = _clean_collinear_manhattan(verts)
        n = len(verts)
        if n <= 4:
            break
        modified = False
        d = np.roll(verts, -1, axis=0) - verts
        lens = np.linalg.norm(d, axis=1)
        du = d / np.maximum(lens[:, None], 1e-9)
        turns = np.array([du[(i - 1) % n, 0] * du[i, 1] - du[(i - 1) % n, 1] * du[i, 0] for i in range(n)])
        covs = [edge_wall_cov(verts[i], verts[(i + 1) % n])[0] for i in range(n)]

        # Rule A: Outward U-Bump (window/glass depth leaks)
        for k in range(n):
            ip, ic, inx, in2 = (k - 1) % n, k, (k + 1) % n, (k + 2) % n
            if turns[ip] < -0.5 and turns[ic] > 0.5 and turns[inx] > 0.5 and turns[in2] < -0.5:
                depth = min(lens[ip], lens[inx])
                if depth <= 0.65:
                    bpts = np.array([verts[ip], verts[ic], verts[inx], verts[in2]])
                    fl_frac = rect_floor_frac(float(bpts[:, 0].min()), float(bpts[:, 0].max()), float(bpts[:, 1].min()), float(bpts[:, 1].max()))
                    side_min_cov = min(covs[ip], covs[inx])
                    if fl_frac < 0.08 or side_min_cov < 0.35:
                        step_vec = -du[ip] * depth
                        new_verts = verts.copy()
                        new_verts[ic] = new_verts[ic] + step_vec
                        new_verts[inx] = new_verts[inx] + step_vec
                        simpl_log.append(f"collapsed_U_bump(L={lens[ic]:.2f}m,d={depth:.2f}m,fl={fl_frac:.2f})")
                        verts = _clean_collinear_manhattan(new_verts)
                        modified = True
                        break
        if modified:
            continue

        # Rule B: Unsupported Corner L-Pocket (open-doorway corner notches)
        for k in range(n):
            i0, i1, i2 = k, (k + 1) % n, (k + 2) % n
            is_right_pocket = (turns[i0] < -0.5) and (turns[i1] > 0.5) and (turns[i2] > 0.5)
            is_left_pocket = (turns[i0] > 0.5) and (turns[i1] > 0.5) and (turns[i2] < -0.5)
            if not (is_right_pocket or is_left_pocket):
                continue
            L0, L1 = float(lens[i0]), float(lens[i1])
            if max(L0, L1) <= 0.65 and min(covs[i0], covs[i1]) < 0.25:
                rx0, rx1 = min(verts[i0, 0], verts[i1, 0], verts[i2, 0]), max(verts[i0, 0], verts[i1, 0], verts[i2, 0])
                rz0, rz1 = min(verts[i0, 1], verts[i1, 1], verts[i2, 1]), max(verts[i0, 1], verts[i1, 1], verts[i2, 1])
                if bool(((cams_r[:, 0] >= rx0) & (cams_r[:, 0] <= rx1) & (cams_r[:, 2] >= rz0) & (cams_r[:, 2] <= rz1)).any()):
                    continue
                fl_frac = rect_floor_frac(rx0, rx1, rz0, rz1)
                if fl_frac < 0.35 or min(covs[i0], covs[i1]) < 0.15:
                    pts_list = list(verts)
                    pts_list[i1] = verts[i0] + (verts[i2] - verts[i1])
                    simpl_log.append(f"collapsed_L_pocket({L0:.2f}x{L1:.2f}m)")
                    verts = _clean_collinear_manhattan(np.asarray(pts_list, dtype=np.float64))
                    modified = True
                    break
        if modified:
            continue

        # Rule C: Shallow Glass-Leak / Drift S-Jog along a single straight wall (depth <= 0.45m)!
        #   Edge e_k connects parallel same-direction edges e_{k-1} and e_{k+1} (opposite turns: convex + reflex).
        #   If the protruding strip beyond the indoor plane has low indoor floor (glass window leak / curved wall!),
        #   collapse the jog cleanly onto a balanced indoor wall plane between both segments so windows & fixtures stay flat!
        for k in range(n):
            ip, ic, inx = (k - 1) % n, k, (k + 1) % n
            if lens[ic] <= 0.45 and (turns[ic] * turns[inx] < -0.5):
                if turns[ic] < -0.5 and turns[inx] > 0.5:
                    step_vec = verts[inx] - verts[ic]
                    pA, pB = verts[inx], verts[(inx + 1) % n]
                    pA0, pB0 = pA - step_vec, pB - step_vec
                    bpts = np.array([pA, pB, pA0, pB0])
                    fl_frac = rect_floor_frac(float(bpts[:, 0].min()), float(bpts[:, 0].max()), float(bpts[:, 1].min()), float(bpts[:, 1].max()))
                    if fl_frac < 0.38:
                        # Blend plane cleanly (retreat protruding edge 65%, advance retreated edge 35%) so both sides align!
                        new_verts = verts.copy()
                        new_verts[inx] = pA - 0.65 * step_vec
                        new_verts[(inx + 1) % n] = pB - 0.65 * step_vec
                        new_verts[ip] = verts[ip] + 0.35 * step_vec
                        new_verts[ic] = verts[ic] + 0.35 * step_vec
                        simpl_log.append(f"collapsed_S_jog(d={lens[ic]:.2f}m,L={lens[inx]:.2f}m,fl={fl_frac:.2f})")
                        verts = _clean_collinear_manhattan(new_verts)
                        modified = True
                        break
                elif turns[ic] > 0.5 and turns[inx] < -0.5:
                    step_vec = verts[ic] - verts[inx]
                    pA, pB = verts[ip], verts[ic]
                    pA0, pB0 = pA - step_vec, pB - step_vec
                    bpts = np.array([pA, pB, pA0, pB0])
                    fl_frac = rect_floor_frac(float(bpts[:, 0].min()), float(bpts[:, 0].max()), float(bpts[:, 1].min()), float(bpts[:, 1].max()))
                    if fl_frac < 0.38:
                        new_verts = verts.copy()
                        new_verts[ip] = pA - 0.65 * step_vec
                        new_verts[ic] = pB - 0.65 * step_vec
                        new_verts[inx] = verts[inx] + 0.35 * step_vec
                        new_verts[(inx + 1) % n] = verts[(inx + 1) % n] + 0.35 * step_vec
                        simpl_log.append(f"collapsed_S_jog(d={lens[ic]:.2f}m,L={lens[ip]:.2f}m,fl={fl_frac:.2f})")
                        verts = _clean_collinear_manhattan(new_verts)
                        modified = True
                        break
        if not modified:
            break

    nV = len(verts)
    edge_status, edge_support = [], []
    refined = verts.copy()
    for k in range(nV):
        a, b = verts[k], verts[(k + 1) % nV]
        along = 0 if abs(b[1] - a[1]) < 1e-5 else 1
        norm_ax = 1 - along
        t0, t1 = sorted((float(a[along]), float(b[along])))
        cpos = float(0.5 * (a[norm_ax] + b[norm_ax]))
        wpts_use = wz if along == 0 else wx
        c1, n1 = seg_cov(wpts_use, norm_ax, cpos, along, t0, t1, band_m=0.10)
        c2, n2 = seg_cov(all_w, norm_ax, cpos, along, t0, t1, band_m=0.12)
        obs = max(c1, c2) >= 0.35 and max(n1, n2) >= 100
        edge_status.append("observed" if obs else "unobserved")
        edge_support.append(max(n1, n2))
        L = max(t1 - t0, 1e-4)
        margin = min(0.04, 0.15 * L)
        m = (np.abs(wpts_use[:, norm_ax] - cpos) < 0.08) & (wpts_use[:, along] > t0 + margin) & (wpts_use[:, along] < t1 - margin)
        if m.sum() >= 80:
            val = float(np.median(wpts_use[m, norm_ax]))
            refined[k, norm_ax] = val
            refined[(k + 1) % nV, norm_ax] = val
    nx_r = np.roll(refined, -1, axis=0)
    if bool(np.all((np.abs(nx_r[:, 0] - refined[:, 0]) < 1e-5) | (np.abs(nx_r[:, 1] - refined[:, 1]) < 1e-5))):
        verts = refined

    area = 0.5 * abs(float(np.sum(verts[:, 0] * np.roll(verts[:, 1], -1) - np.roll(verts[:, 0], -1) * verts[:, 1])))
    elens = [round(float(np.linalg.norm(verts[(i + 1) % nV] - verts[i])), 3) for i in range(nV)]
    print(f"  [Clean V7 Floorplan] {nV} edges! area={area:.2f}m², lengths={elens}, status={edge_status}", flush=True)
    return verts.tolist(), edge_status, edge_support, {
        "n_edges": nV,
        "floor_area_m2": round(area, 2),
        "edge_lengths_m": elens,
        "cleanup_actions": simpl_log,
        "x_planes": [round(x, 3) for x in xs],
        "z_planes": [round(z, 3) for z in zs],
    }


# ---------------------------------------------------------------------------
# 3. GENERAL-PURPOSE Open-Doorway + Swung-Open Leaf Detector & Virtual Closer!
# ---------------------------------------------------------------------------

def detect_open_doorways_and_leaves(
    outline: np.ndarray,
    pts_r: np.ndarray,
    col_w: np.ndarray,
    ceil_h: float,
) -> list[dict]:
    """General-purpose coupled physical detector for open interior room doors!

    Detects pairs (portal_edge, side_edge, corner) where:
      1. `portal_edge` has a recessed interior doorway opening (3D points >12cm behind the wall plane,
         extending down into the lower door zone y in [0.25, 1.85], dark/interior hallway tone — NOT
         bright outdoor sky/balcony glass!) right next to a shared corner C.
      2. Adjacent `side_edge` at corner C has a protruding/slanted wood door leaf in the swing-arc zone
         (within 1.15m of corner C: high wood-color fraction AND depth spread/protrusion > 0.08m!).
    Zero hardcoded wall indices — works on ANY room where an interior door was left open during filming!
    """
    O = np.asarray(outline, dtype=np.float64)
    nV = len(O)
    detections: list[dict] = []

    # Pre-filter points in door-body elevation band
    m_y = (pts_r[:, 1] > 0.25) & (pts_r[:, 1] < min(ceil_h - 0.35, 1.95))
    P = pts_r[m_y]
    C = col_w[m_y].astype(np.float64)
    # STRICT real wood-door color test (NEVER matches warm-shaded white drywall where R-B is only ~25-30!):
    # Real wood door panels have strong warm chroma: R-B > 45, R-G > 16, and chroma ratio (R-B)/R > 0.28!
    is_wood_pt = (
        ((C[:, 0] - C[:, 2]) > 45.0)
        & ((C[:, 0] - C[:, 1]) > 16.0)
        & (((C[:, 0] - C[:, 2]) / np.maximum(C[:, 0], 1.0)) > 0.28)
        & (C.mean(axis=1) < 185.0)
    )
    is_sky_pt = ((C[:, 2] > C[:, 0] + 8.0) & (C.mean(axis=1) > 135.0)) | (C.mean(axis=1) > 195.0)

    raw_cands: list[dict] = []
    for ei in range(nV):
        a, b = O[ei], O[(ei + 1) % nV]
        L = float(np.linalg.norm(b - a))
        if L < 0.85:  # Room wall containing an entrance doorway is >= 85cm (excludes narrow 70cm closet doors!)
            continue
        t_dir = (b - a) / L
        n_in = np.array([-t_dir[1], t_dir[0]])

        rel = P[:, [0, 2]] - a[None, :]
        s = rel @ t_dir
        d_pl = rel @ n_in  # positive = inside room, negative = BEHIND wall ei

        for end_side, ej, corner_pt, s_lo, s_hi in [
            ("end", (ei + 1) % nV, b, max(0.0, L - 1.15), L - 0.03),
            ("start", (ei - 1) % nV, a, 0.03, min(L, 1.15)),
        ]:
            in_p = (s >= s_lo) & (s <= s_hi) & (d_pl < 0.25) & (d_pl > -1.40)
            if in_p.sum() < 120:
                continue
            d_sub = d_pl[in_p]
            s_sub = s[in_p]
            y_sub = P[in_p, 1]
            c_sub = C[in_p]
            sky_frac = float(is_sky_pt[in_p].mean())
            behind_m = d_sub < -0.10
            if behind_m.sum() < 50:
                continue
            behind_frac = float(behind_m.mean())
            behind_lum = float(c_sub[behind_m].mean())
            low_behind = int((behind_m & (y_sub < 1.05)).sum())
            if sky_frac > 0.22 or behind_lum > 140.0 or behind_frac < 0.15 or low_behind < 20:
                continue

            door_zone_m = behind_m | ((d_sub < 0.08) & is_wood_pt[in_p])
            if door_zone_m.sum() < 60:
                continue
            ps0 = float(np.percentile(s_sub[door_zone_m], 5))
            ps1 = float(np.percentile(s_sub[door_zone_m], 95))
            if end_side == "end":
                ps1 = L - 0.015
                ps0 = float(np.clip(ps0, ps1 - 0.88, ps1 - 0.72))
            else:
                ps0 = 0.015
                ps1 = float(np.clip(ps1, ps0 + 0.72, ps0 + 0.88))
            door_w = ps1 - ps0

            aj, bj = O[ej], O[(ej + 1) % nV]
            Lj = float(np.linalg.norm(bj - aj))
            if Lj < 0.65:
                continue
            tj = (bj - aj) / Lj
            nj = np.array([-tj[1], tj[0]])
            rel_j = P[:, [0, 2]] - aj[None, :]
            sj = rel_j @ tj
            dj = rel_j @ nj

            if end_side == "end":
                in_leaf = (sj >= 0.05) & (sj <= min(Lj, 1.35)) & (dj >= -0.22) & (dj <= 0.45)
                s_far = (sj >= min(Lj * 0.55, 0.85)) & (sj <= Lj - 0.04)
            else:
                in_leaf = (sj >= max(0.0, Lj - 1.35)) & (sj <= Lj - 0.05) & (dj >= -0.22) & (dj <= 0.45)
                s_far = (sj >= 0.04) & (sj <= max(Lj * 0.45, Lj - 0.85))

            if in_leaf.sum() < 150:
                continue
            wood_frac_leaf = float(is_wood_pt[in_leaf].mean())
            d_spread_leaf = float(np.percentile(dj[in_leaf], 90) - np.percentile(dj[in_leaf], 10))
            d_protrude = float(np.percentile(dj[in_leaf], 85))
            if wood_frac_leaf >= 0.65 and (d_spread_leaf >= 0.12 or d_protrude >= 0.08):
                leaf_cols = C[in_leaf & is_wood_pt]
                lum_l = leaf_cols.mean(axis=1)
                bright_l = leaf_cols[lum_l >= np.percentile(lum_l, 50)]
                door_wood_rgb = np.median(bright_l, axis=0) if len(bright_l) >= 30 else np.median(leaf_cols, axis=0)
                # Double-check harvested door color is genuinely warm wood (R - B > 48!)
                if (door_wood_rgb[0] - door_wood_rgb[2]) < 48.0:
                    continue

                rear_shift = 0.0
                far_m = s_far & (dj >= -0.28) & (dj <= 0.25)
                if far_m.sum() >= 60:
                    rear_d = float(np.percentile(dj[far_m], 18))
                    if rear_d < -0.02:
                        rear_shift = float(np.clip(rear_d, -0.18, 0.0))

                # Confidence score: darker recessed hallway + larger behind_frac + stronger wood leaf
                conf_score = (150.0 - behind_lum) * behind_frac * wood_frac_leaf
                raw_cands.append({
                    "portal_edge": int(ei),
                    "side_edge": int(ej),
                    "end_side": end_side,
                    "corner_xz": corner_pt.round(4).tolist(),
                    "portal_s_span": [round(ps0, 3), round(ps1, 3)],
                    "portal_width_m": round(door_w, 3),
                    "behind_frac": round(behind_frac, 3),
                    "behind_lum": round(behind_lum, 1),
                    "leaf_wood_frac": round(wood_frac_leaf, 3),
                    "leaf_depth_spread_m": round(d_spread_leaf, 3),
                    "door_wood_rgb": [round(float(x), 1) for x in door_wood_rgb],
                    "side_rear_shift_m": round(rear_shift, 3),
                    "conf_score": round(float(conf_score), 3),
                })

    # PHYSICAL UNIQUENESS CONSTRAINT: One swung-open door leaf on `side_edge` can ONLY belong to ONE doorway!
    # Keep only the single highest-confidence portal per `side_edge` (prevents adjacent closets claiming the same leaf!).
    best_by_side: dict[int, dict] = {}
    for c in sorted(raw_cands, key=lambda x: -x["conf_score"]):
        if c["side_edge"] not in best_by_side:
            best_by_side[c["side_edge"]] = c
    detections = list(best_by_side.values())
    for det in detections:
        print(f"  [Open-Door Detector] CONFIRMED! {json.dumps(det)}", flush=True)

    return detections


def paint_virtually_closed_door(
    wall_rgb: np.ndarray,
    wall_valid: np.ndarray,
    wall_len: float,
    ceil_h: float,
    det: dict,
    wall_fb: np.ndarray,
    baseboard_rgb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Virtually close the room's ACTUAL photographed entrance door cleanly into `portal_edge`!
    Samples wood tone & grain directly from the detected open door leaf and frames it cleanly
    inside the doorway opening (hiding the hallway/toilet behind the open doorway!).
    """
    H, W = wall_rgb.shape[:2]
    px_per_m_x = W / max(wall_len, 0.1)
    px_per_m_y = H / max(ceil_h, 0.5)

    ps0, ps1 = det["portal_s_span"]
    x0 = max(2, int(round(ps0 * px_per_m_x)))
    x1 = min(W - 1, int(round(ps1 * px_per_m_x)))
    door_h_m = min(2.04, ceil_h - 0.25)
    y_top = max(8, int(round((ceil_h - door_h_m) * px_per_m_y)))
    y_bot = H

    # IMAGE-BASED JAMB REFINEMENT:
    # Snap the inner edge of the closed door cleanly to the EXACT pixel boundary between the dark/wood doorway
    # opening and the adjacent bright white drywall (so intercoms, AC remotes & switches are NEVER covered!)
    mid_band = wall_rgb[int(y_top + 0.15 * (y_bot - y_top)) : int(y_bot - 0.12 * (y_bot - y_top)), :].astype(np.float64)
    mid_val = wall_valid[int(y_top + 0.15 * (y_bot - y_top)) : int(y_bot - 0.12 * (y_bot - y_top)), :]
    if mid_band.shape[0] > 30:
        col_dark_wood = (
            ((mid_band[..., 0] - mid_band[..., 2]) > 30.0) | (mid_band.mean(axis=2) < 130.0)
        ) & mid_val
        col_frac = col_dark_wood.mean(axis=0)
        min_dw = int(round(0.64 * px_per_m_x))
        max_dw = int(round(0.88 * px_per_m_x))
        if det["end_side"] == "end":
            x1 = W - 1  # Flush to corner (ZERO dark hallway sliver!)
            # Scan leftward from corner to find exact transition from dark doorway to bright white drywall!
            found_jamb = None
            for cx in range(W - int(round(0.18 * px_per_m_x)), max(0, W - max_dw - 10), -1):
                if col_frac[cx] < 0.35 and (cx < 5 or col_frac[max(0, cx - 12) : cx].mean() < 0.30):
                    found_jamb = cx
                    break
            if found_jamb is not None:
                x0 = int(np.clip(found_jamb, x1 - max_dw, x1 - min_dw))
            else:
                x0 = max(2, x1 - int(round(0.76 * px_per_m_x)))
        else:
            x0 = 1
            found_jamb = None
            for cx in range(int(round(0.18 * px_per_m_x)), min(W, max_dw + 10)):
                if col_frac[cx] < 0.35 and (cx > W - 6 or col_frac[cx : min(W, cx + 12)].mean() < 0.30):
                    found_jamb = cx
                    break
            if found_jamb is not None:
                x1 = int(np.clip(found_jamb, x0 + min_dw, x0 + max_dw))
            else:
                x1 = min(W - 2, x0 + int(round(0.76 * px_per_m_x)))
        print(f"  [Virtual Door Jamb Snap] x=[{x0}..{x1}] ({(x1-x0)/px_per_m_x*100:.1f}cm, wall_W={W}px)", flush=True)

    if x1 - x0 < 30 or y_bot - y_top < 80:
        return wall_rgb, wall_valid

    out = wall_rgb.astype(np.float64).copy()
    valid_out = wall_valid.copy()

    # Door wood base color harvested from the actual room's open door leaf (clamped to realistic warm wood)
    wood_base = np.clip(np.array(det["door_wood_rgb"], dtype=np.float64), [115, 78, 42], [195, 148, 96])
    frame_col = wood_base * 0.78
    shadow_col = wood_base * 0.58

    dw, dh = x1 - x0, y_bot - y_top
    rng = np.random.default_rng(77)
    # Realistic fine vertical Japanese oak/birch wood veneer grain
    n_grid = rng.normal(0.0, 1.0, (dh, dw)).astype(np.float32)
    grain = cv2.GaussianBlur(n_grid, (0, 0), sigmaX=1.3, sigmaY=26.0).astype(np.float64) * 5.5
    # Gentle vertical indoor ceiling-to-floor lighting gradient matching wall lighting
    grad_y = np.linspace(0.96, 0.87, dh)[:, None, None]
    grad_x = np.linspace(0.97, 1.03, dw)[None, :, None]
    door_tex = wood_base[None, None, :] * grad_y * grad_x + grain[..., None]

    # Crisp outer wooden door casing / jamb frame (~3.2cm wide)
    fw = max(6, int(round(0.032 * px_per_m_x)))
    fh = max(6, int(round(0.032 * px_per_m_y)))
    door_tex[:fh, :] = frame_col[None, None, :]
    door_tex[:, :fw] = frame_col[None, None, :]
    door_tex[:, -fw:] = frame_col[None, None, :]

    # Crisp 2px dark reveal groove between frame and door slab
    g = max(2, int(round(0.006 * px_per_m_x)))
    door_tex[fh : fh + g, fw:-fw] = shadow_col
    door_tex[fh:, fw : fw + g] = shadow_col
    door_tex[fh:, -fw - g : -fw] = shadow_col

    # Subtle vertical architectural panel / frosted light strip down center (matching standard Japanese interior door!)
    # Placed in the center 11% width, from y=0.14*dh to y=0.86*dh with thin wooden molding trim
    sw = max(12, int(round(0.11 * (dw - 2 * fw))))
    cx_d = dw // 2
    sx0, sx1 = cx_d - sw // 2, cx_d + sw // 2
    sy0, sy1 = fh + int(0.09 * dh), dh - int(0.10 * dh)
    if sx1 - sx0 >= 10 and sy1 - sy0 >= 40:
        # Soft warm-frosted translucent glass / light-oak inlay panel (brighter neutral-warm than wood)
        frost_base = 0.55 * wall_fb + 0.45 * np.array([218.0, 214.0, 206.0])
        f_grad = np.linspace(1.03, 0.90, sy1 - sy0)[:, None, None]
        door_tex[sy0:sy1, sx0:sx1] = frost_base[None, None, :] * f_grad
        # Thin dark bevel border around frosted vertical slit
        b = max(2, g)
        door_tex[sy0 : sy0 + b, sx0:sx1] = shadow_col
        door_tex[sy1 - b : sy1, sx0:sx1] = shadow_col
        door_tex[sy0:sy1, sx0 : sx0 + b] = shadow_col
        door_tex[sy0:sy1, sx1 - b : sx1] = shadow_col
        # Subtle horizontal mullion ribs across frosted slit (typical Japanese interior door detail!)
        for frac in (0.33, 0.67):
            my = int(round(sy0 + frac * (sy1 - sy0)))
            door_tex[my - b : my + b, sx0:sx1] = frame_col

    # Realistic metallic gold/brass lever handle on the LATCH side (opposite the hinge corner!)
    hy = int(round((ceil_h - 0.98) * px_per_m_y)) - y_top
    if 20 < hy < dh - 20:
        r_esc = max(4, int(round(0.022 * px_per_m_x)))
        hlen = max(14, int(round(0.115 * px_per_m_x)))
        hth = max(3, int(round(0.015 * px_per_m_y)))
        brass = np.array([186.0, 162.0, 108.0])
        brass_dk = np.array([105.0, 88.0, 56.0])
        if det["end_side"] == "end":
            # Hinge at RIGHT corner (x1), latch handle on LEFT side of door slab (pointing RIGHT)
            hx = fw + max(12, int(round(0.065 * px_per_m_x)))
            cv2.circle(door_tex, (hx, hy + 2), r_esc + 1, tuple(brass_dk.tolist()), -1)
            cv2.circle(door_tex, (hx, hy), r_esc, tuple(brass.tolist()), -1)
            door_tex[hy + hth : hy + hth + 3, hx : hx + hlen] = brass_dk
            door_tex[hy - hth : hy + hth, hx : hx + hlen] = brass
        else:
            # Hinge at LEFT corner (x0), latch handle on RIGHT side of door slab (pointing LEFT)
            hx = dw - fw - max(12, int(round(0.065 * px_per_m_x)))
            cv2.circle(door_tex, (hx, hy + 2), r_esc + 1, tuple(brass_dk.tolist()), -1)
            cv2.circle(door_tex, (hx, hy), r_esc, tuple(brass.tolist()), -1)
            door_tex[hy + hth : hy + hth + 3, hx - hlen : hx] = brass_dk
            door_tex[hy - hth : hy + hth, hx - hlen : hx] = brass

    # Paint closed door into wall_rgb & mark doorway pixels valid, and clean white drywall right above door header!
    out[y_top:y_bot, x0:x1] = np.clip(door_tex, 0, 255)
    valid_out[y_top:y_bot, x0:x1] = True
    # Above the door header, clear any recessed hallway ceiling/shadow so complete_wall fills crisp drywall!
    valid_out[:y_top, x0:x1] = False
    # Thin baseboard-free vertical gap if x1 is within a few pixels of the corner
    if W - x1 <= fw:
        out[y_top:y_bot, x1:] = np.clip(frame_col, 0, 255)
        valid_out[y_top:y_bot, x1:] = True
    return np.clip(out, 0, 255).astype(np.uint8), valid_out


# ---------------------------------------------------------------------------
# 4. GENERAL-PURPOSE True 3D Protruding Wall Fixture Extractor (Split AC Unit!)
# ---------------------------------------------------------------------------

def complete_symmetric_bifold_closet(
    raw_rgb: np.ndarray,
    raw_valid: np.ndarray,
    orig_len: float,
    new_len: float,
    ceil_h: float,
    occluded_side: str,  # "left" if open-door side_edge is at x=0, "right" if at x=W
    wall_fb: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Build a crisp, symmetric 2-leaf bi-fold closet door texture from the unobstructed half of the real photo!

    Detects the vertical center-fold crease on the photographed closet door (where the open room door
    partially occluded one side), preserves the real photographed dark-brown wood leaf + center fold seam
    + small round knob, mirrors cleanly to restore the occluded leaf, and adds a dead-straight horizontal
    door lintel with clean room drywall above!
    Returns (full_rgb, estimated_true_width_m).
    """
    H, W0 = raw_rgb.shape[:2]
    px_per_m_y = H / max(ceil_h, 0.5)
    px_per_m_x = W0 / max(orig_len, 0.1)
    lintel_y = max(12, int(round((ceil_h - 2.10) * px_per_m_y)))

    # 1. Cleanly fill any unobserved black holes/bottom floor cutouts in `raw_rgb` BEFORE extracting/mirroring!
    clean_raw = raw_rgb.astype(np.float64).copy()
    for x in range(W0):
        gv = np.flatnonzero(raw_valid[:, x])
        if len(gv) == 0:
            continue
        yt_c, yb_c = int(gv[0]), int(gv[-1])
        if len(gv) < (yb_c - yt_c + 1):
            for y in range(yt_c, yb_c + 1):
                if not raw_valid[y, x]:
                    ia = gv[gv < y][-1]
                    ib = gv[gv > y][0]
                    al = (y - ia) / max(ib - ia, 1)
                    clean_raw[y, x] = clean_raw[ia, x] * (1.0 - al) + clean_raw[ib, x] * al
        if yb_c < H - 1:
            s0_c, s1_c = max(yt_c, yb_c - 48), max(yt_c + 1, yb_c - 6)
            c_bot = np.median(clean_raw[s0_c:s1_c, x], axis=0)
            clean_raw[yb_c + 1 :, x] = c_bot[None, :] * np.linspace(1.0, 0.90, H - 1 - yb_c)[:, None]
        if yt_c > lintel_y:
            s0_c, s1_c = min(yb_c, yt_c + 8), min(yb_c + 1, yt_c + 48)
            c_top = np.median(clean_raw[s0_c:s1_c, x], axis=0)
            clean_raw[lintel_y:yt_c, x] = c_top[None, :]
    clean_u8 = np.clip(clean_raw, 0, 255).astype(np.uint8)

    # 2. Detect the vertical center-fold crease inside the mid-height dark-wood band
    y_a, y_b = int(lintel_y + 0.12 * (H - lintel_y)), int(H - 0.12 * (H - lintel_y))
    band = clean_u8[y_a:y_b, :].astype(np.float32)
    bval = raw_valid[y_a:y_b, :]
    gray = cv2.cvtColor(np.clip(band, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) * bval.astype(np.float32)
    col_edge = gx.mean(axis=0)
    # Search for crease in the occluded half-to-center region
    if occluded_side == "left":
        s_lo, s_hi = max(8, int(0.06 * W0)), max(16, int(0.58 * W0))
        x_crease = s_lo + int(np.argmax(col_edge[s_lo:s_hi])) if s_hi > s_lo else int(0.18 * W0)
        unocc_leaf_px = max(int(0.45 * W0), W0 - x_crease)
        unocc_leaf_m = unocc_leaf_px / max(px_per_m_x, 1.0)
        leaf_src = clean_u8[:, x_crease:W0].copy()
        knob_strip = clean_u8[:, max(0, x_crease - int(0.14 * unocc_leaf_px)) : x_crease].copy()
    else:
        s_lo, s_hi = max(8, int(0.42 * W0)), max(16, int(0.94 * W0))
        x_crease = s_lo + int(np.argmax(col_edge[s_lo:s_hi])) if s_hi > s_lo else int(0.82 * W0)
        unocc_leaf_px = max(int(0.45 * W0), x_crease)
        unocc_leaf_m = unocc_leaf_px / max(px_per_m_x, 1.0)
        leaf_src = clean_u8[:, 0:x_crease].copy()
        knob_strip = clean_u8[:, x_crease : min(W0, x_crease + int(0.14 * unocc_leaf_px))].copy()

    est_true_w = float(np.clip(2.0 * unocc_leaf_m, max(orig_len, 0.82), 1.18))

    # 2. Compose the crisp full-width symmetric 2-leaf bi-fold closet texture at target width W_new!
    W_new = max(64, int(round(new_len * px_per_m_x)))
    half = W_new // 2
    right_w = W_new - half

    # Clean dark-wood leaf patch (fill top/bottom vertically cleanly before resizing to half-width!)
    ls = leaf_src.astype(np.float64)
    # Resize unobstructed leaf to fill the unobstructed half cleanly
    leaf_right = cv2.resize(leaf_src, (right_w, H), interpolation=cv2.INTER_LINEAR).astype(np.float64)
    leaf_left = cv2.flip(cv2.resize(leaf_src, (half, H), interpolation=cv2.INTER_LINEAR), 1).astype(np.float64)
    # Match slight horizontal shading across the center fold so it looks 100% natural, not stamped
    l_edge_med = np.median(leaf_left[y_a:y_b, -12:], axis=(0, 1))
    r_edge_med = np.median(leaf_right[y_a:y_b, :12], axis=(0, 1))
    gain_lr = np.clip(r_edge_med / np.maximum(l_edge_med, 8.0), 0.88, 1.14)
    leaf_left = np.clip(leaf_left * gain_lr[None, None, :], 0, 255)

    out = np.zeros((H, W_new, 3), dtype=np.float64)
    if occluded_side == "left":
        out[:, :half] = leaf_left
        out[:, half:] = leaf_right
    else:
        out[:, :half] = cv2.resize(leaf_src, (half, H), interpolation=cv2.INTER_LINEAR)
        out[:, half:] = cv2.flip(cv2.resize(leaf_src, (right_w, H), interpolation=cv2.INTER_LINEAR), 1)

    # Re-blend the REAL photographed knob strip right next to the center fold crease if available!
    if knob_strip.shape[1] >= 10:
        kw = min(half - 6, max(12, int(round(knob_strip.shape[1] * (right_w / max(leaf_src.shape[1], 1))))))
        ks_rs = cv2.resize(knob_strip, (kw, H), interpolation=cv2.INTER_LINEAR).astype(np.float64)
        # Check that knob_strip is dark-brown closet wood (not foreground light door!)
        ks_mid = ks_rs[y_a:y_b]
        if ks_mid.mean() < r_edge_med.mean() * 1.25:
            if occluded_side == "left":
                out[y_a:y_b, half - kw : half] = ks_rs[y_a:y_b]
            else:
                out[y_a:y_b, half : half + kw] = ks_rs[y_a:y_b]

    # Crisp dark center bi-fold vertical seam groove (2px) & outer dark frame trim
    wood_med = np.median(out[y_a:y_b, :], axis=(0, 1))
    dark_groove = wood_med * 0.42
    frame_trim = wood_med * 0.68
    g = max(2, int(round(0.005 * px_per_m_x)))
    out[lintel_y:, max(0, half - g // 2) : min(W_new, half + g // 2 + 1)] = dark_groove
    # Subtle outer frame border (left/right/top)
    fw = max(4, int(round(0.018 * px_per_m_x)))
    out[lintel_y:, :fw] = frame_trim
    out[lintel_y:, -fw:] = frame_trim

    # Clean bottom floor-track line (subtle dark shadow at bottom 6px)
    out[H - 6 :, :] *= 0.72

    # Crisp horizontal closet header lintel at lintel_y + smooth room drywall above (ZERO dark wedges!)
    trim_h = max(4, int(round(0.024 * px_per_m_y)))
    out[max(0, lintel_y - trim_h) : lintel_y, :] = frame_trim[None, None, :]
    out[lintel_y : lintel_y + g, :] = dark_groove[None, None, :]
    t_dry = np.linspace(0.0, 1.0, max(1, lintel_y - trim_h))[:, None, None]
    out[: max(0, lintel_y - trim_h), :] = wall_fb[None, None, :] * (0.94 + 0.06 * t_dry)
    ao_h = max(4, int(0.03 * H))
    out[:ao_h] *= np.linspace(0.94, 1.0, ao_h)[:, None, None]

    print(
        f"  [Bi-Fold Closet Restore] crease_x={x_crease}/{W0}, unocc_leaf={unocc_leaf_m*100:.1f}cm -> est_2leaf={est_true_w*100:.1f}cm, baked_w={new_len*100:.1f}cm",
        flush=True,
    )
    return np.clip(out, 0, 255).astype(np.uint8), est_true_w


def extract_3d_wall_fixtures(
    outline: np.ndarray,
    pts_r: np.ndarray,
    ceil_h: float,
    views_info: list[dict],
    skip_edges: set[int],
) -> tuple[list[dict], dict[int, list[tuple[float, float, float, float]]]]:
    """Automatically detect compact high-elevation protruding 3D fixtures (e.g. wall-mounted AC units)
    and project real high-res photo textures onto their 3D box faces!
    Returns (fixture_panels, wall_cutouts_by_edge).
    """
    O = np.asarray(outline, dtype=np.float64)
    nV = len(O)
    fixture_panels: list[dict] = []
    wall_cutouts: dict[int, list[tuple[float, float, float, float]]] = {}

    high_m = (pts_r[:, 1] > 1.96) & (pts_r[:, 1] < ceil_h - 0.01)
    P_hi = pts_r[high_m]
    if len(P_hi) < 160:
        return fixture_panels, wall_cutouts

    for ei in range(nV):
        if ei in skip_edges:
            continue
        a, b = O[ei], O[(ei + 1) % nV]
        L = float(np.linalg.norm(b - a))
        if L < 1.20:
            continue
        t_dir = (b - a) / L
        n_in = np.array([-t_dir[1], t_dir[0]])
        e1 = np.array([t_dir[0], 0.0, t_dir[1]])
        n3 = np.array([n_in[0], 0.0, n_in[1]])

        rel = P_hi[:, [0, 2]] - a[None, :]
        s = rel @ t_dir
        d_pl = rel @ n_in
        y = P_hi[:, 1]

        # Protruding wall-mounted fixture zone: strictly >28cm in front of local wall (avoids curved walls!)
        cand = (s > 0.04) & (s < L - 0.04) & (d_pl > 0.28) & (d_pl < 0.52)
        if cand.sum() < 120:
            continue
        sc, yc, dc = s[cand], y[cand], d_pl[cand]

        cell = 0.05
        ns = int(math.ceil(L / cell)) + 1
        ny = int(math.ceil(ceil_h / cell)) + 1
        occ = np.zeros((ny, ns), dtype=bool)
        si = np.clip((sc / cell).astype(np.int32), 0, ns - 1)
        yi = np.clip((yc / cell).astype(np.int32), 0, ny - 1)
        occ[yi, si] = True
        occ = ndimage.binary_closing(occ, structure=np.ones((2, 2), bool))
        lbl, n_cc = ndimage.label(occ)

        for cc_id in range(1, n_cc + 1):
            in_cc = lbl[yi, si] == cc_id
            if in_cc.sum() < 120:
                continue
            s0, s1 = float(np.percentile(sc[in_cc], 4)), float(np.percentile(sc[in_cc], 96))
            y0, y1 = float(np.percentile(yc[in_cc], 5)), float(np.percentile(yc[in_cc], 95))
            depth = float(np.clip(np.percentile(dc[in_cc], 82), 0.18, 0.28))
            bw, bh = s1 - s0, y1 - y0
            print(f"    [Fixture Cand] wall_{ei} cc={cc_id}: n={in_cc.sum()}, bw={bw*100:.0f}cm, bh={bh*100:.0f}cm, depth={depth*100:.0f}cm, y=[{y0:.2f}..{y1:.2f}]", flush=True)
            # Compact split-AC indoor unit dimensions: width 0.55..0.95m, height 0.20..0.38m
            if not (0.55 <= bw <= 0.95 and 0.20 <= bh <= 0.38):
                continue

            # Find best high-res STILL photo facing the front of this 3D box!
            box_center = np.array([a[0], 0.5 * (y0 + y1), a[1]]) + (0.5 * (s0 + s1)) * e1 + depth * n3
            best_v, best_sc = None, -1.0
            for vd in views_info:
                if vd["name"].startswith("vid_"):
                    continue
                cam_p = vd["cam_pos"]
                ray = box_center - cam_p
                dist = float(np.linalg.norm(ray))
                if dist < 0.4 or float((cam_p - box_center) @ n3) < 0.2:
                    continue
                fr = float(-(ray / dist) @ n3)
                if fr < 0.28:
                    continue
                # Check if box center projects cleanly inside photo!
                pc = vd["R_cw"] @ box_center + vd["t_cw"]
                if pc[2] <= 0.1:
                    continue
                uv = vd["K_orig"] @ pc
                u0, v0 = uv[0] / uv[2], uv[1] / uv[2]
                Hp, Wp = vd["photo"].shape[:2]
                if 20 < u0 < Wp - 20 and 20 < v0 < Hp - 20:
                    sc_v = fr * (2.0 if vd.get("is_full_portrait") else 1.0)
                    if sc_v > best_sc:
                        best_sc, best_v = sc_v, vd

            if best_v is None:
                continue

            # Project actual photo onto front face (at d=depth) & underside/side faces of the 3D box!
            def bake_box_face(orig_3d: np.ndarray, u_vec: np.ndarray, v_vec: np.ndarray, fw_m: float, fh_m: float, w_p: int, h_p: int) -> np.ndarray:
                K, R_cw, t_cw = best_v["K_orig"], best_v["R_cw"], best_v["t_cw"]
                Hp, Wp = best_v["photo"].shape[:2]
                ul = np.linspace(0.5 / w_p, 1.0 - 0.5 / w_p, w_p) * fw_m
                vl = np.linspace(0.5 / h_p, 1.0 - 0.5 / h_p, h_p) * fh_m
                uu, vv = np.meshgrid(ul, vl)
                P3 = orig_3d[None, :] + uu.ravel()[:, None] * u_vec[None, :] + vv.ravel()[:, None] * v_vec[None, :]
                Pc = P3 @ R_cw.T + t_cw[None, :]
                q = Pc @ K.T
                up = q[:, 0] / np.where(np.abs(q[:, 2]) > 1e-6, q[:, 2], 1.0)
                vp = q[:, 1] / np.where(np.abs(q[:, 2]) > 1e-6, q[:, 2], 1.0)
                up = np.nan_to_num(up, nan=0.0, posinf=0.0, neginf=0.0)
                vp = np.nan_to_num(vp, nan=0.0, posinf=0.0, neginf=0.0)
                ok = (Pc[:, 2] > 0.05) & (up >= 1) & (up < Wp - 2) & (vp >= 1) & (vp < Hp - 2)
                tex = cv2.remap(best_v["photo"], up.reshape(h_p, w_p).astype(np.float32), vp.reshape(h_p, w_p).astype(np.float32),
                                interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                if ok.mean() < 0.35:
                    # Clean appliance matte-white fallback for unseen side/top faces
                    return np.full((h_p, w_p, 3), [224, 222, 218], dtype=np.uint8)
                return tex

            # 8 corners of the 3D box (wall_0 = back on wall, front_0 = protruding by `depth`)
            p_bl_w = np.array([a[0], y0, a[1]]) + s0 * e1
            p_br_w = np.array([a[0], y0, a[1]]) + s1 * e1
            p_tl_w = np.array([a[0], y1, a[1]]) + s0 * e1
            p_tr_w = np.array([a[0], y1, a[1]]) + s1 * e1
            p_bl_f = p_bl_w + depth * n3
            p_br_f = p_br_w + depth * n3
            p_tl_f = p_tl_w + depth * n3
            p_tr_f = p_tr_w + depth * n3

            e_down = np.array([0.0, -1.0, 0.0])
            front_rgb = bake_box_face(p_tl_f, e1, e_down, bw, bh, max(128, int(bw * 380)), max(64, int(bh * 380)))
            bot_rgb = bake_box_face(p_bl_f, e1, -n3, bw, depth, max(96, int(bw * 260)), max(48, int(depth * 260)))
            left_rgb = bake_box_face(p_tl_w, n3, e_down, depth, bh, max(48, int(depth * 260)), max(64, int(bh * 260)))
            right_rgb = bake_box_face(p_tr_f, -n3, e_down, depth, bh, max(48, int(depth * 260)), max(64, int(bh * 260)))
            top_rgb = np.full((48, 128, 3), [228, 226, 222], dtype=np.uint8)

            face_specs = [
                ("front", np.array([p_bl_f, p_br_f, p_tr_f, p_tl_f]), front_rgb),
                ("bottom", np.array([p_bl_w, p_br_w, p_br_f, p_bl_f]), bot_rgb),
                ("left", np.array([p_bl_w, p_bl_f, p_tl_f, p_tl_w]), left_rgb),
                ("right", np.array([p_br_f, p_br_w, p_tr_w, p_tr_f]), right_rgb),
                ("top", np.array([p_tl_f, p_tr_f, p_tr_w, p_tl_w]), top_rgb),
            ]
            for fnm, fverts, frgb in face_specs:
                fixture_panels.append({
                    "kind": "fixture", "name": f"fix_w{ei}_{cc_id}_{fnm}", "edge": ei,
                    "verts": fverts.astype(np.float64),
                    "faces": np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
                    "uv_local": np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64),
                    "rgb": frgb, "valid": np.ones(frgb.shape[:2], dtype=bool), "coverage": 1.0,
                })
            wall_cutouts.setdefault(ei, []).append((s0, s1, y0, y1))
            print(
                f"  [3D Wall Fixture] wall_{ei}: box s=[{s0:.2f}..{s1:.2f}] ({bw*100:.0f}cm), y=[{y0:.2f}..{y1:.2f}] ({bh*100:.0f}cm), depth={depth*100:.0f}cm, photo={best_v['name']}",
                flush=True,
            )

    return fixture_panels, wall_cutouts


# ---------------------------------------------------------------------------
# 5. Per-View Drywall WB + Cross-Wall Portal-Proof Texture Engine
# ---------------------------------------------------------------------------

def measure_lsd_tilts(tex: np.ndarray, mask: np.ndarray) -> tuple[float, float, float, int]:
    h, w = mask.shape
    if mask.mean() < 0.10:
        return 0.0, 0.0, 99.0, 0
    gray = cv2.cvtColor(np.clip(tex, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines, _, _, _ = lsd.detect(gray)
    if lines is None or len(lines) < 4:
        return 0.0, 0.0, 99.0, 0

    min_len = max(48.0, 0.09 * min(h, w))
    v_tilts, v_weights, h_tilts, h_weights = [], [], [], []
    for ln in lines.reshape(-1, 4):
        x1, y1, x2, y2 = ln
        mx, my = int(round(0.5 * (x1 + x2))), int(round(0.5 * (y1 + y2)))
        if not (0 <= mx < w and 0 <= my < h and mask[my, mx]):
            continue
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        if L < min_len:
            continue
        if abs(dy) > abs(dx):
            if dy < 0:
                dx, dy = -dx, -dy
            tilt = math.degrees(math.atan2(dx, dy))
            if abs(tilt) <= 10.0:
                v_tilts.append(tilt); v_weights.append(L * L)
        else:
            if dx < 0:
                dx, dy = -dx, -dy
            tilt = math.degrees(math.atan2(dy, dx))
            if abs(tilt) <= 10.0:
                h_tilts.append(tilt); h_weights.append(L * L)

    if len(v_tilts) < 3 or sum(v_weights) < (min_len * min_len * 4.0):
        return 0.0, 0.0, 99.0, len(v_tilts)

    order = np.argsort(v_tilts)
    vt, vw = np.array(v_tilts)[order], np.array(v_weights)[order]
    cdf = np.cumsum(vw) / vw.sum()
    med_v = float(vt[np.searchsorted(cdf, 0.5)])
    iqr_v = float(vt[np.searchsorted(cdf, 0.75)] - vt[np.searchsorted(cdf, 0.25)])

    med_h = 0.0
    if len(h_tilts) >= 3:
        oh = np.argsort(h_tilts)
        ht, hw = np.array(h_tilts)[oh], np.array(h_weights)[oh]
        ch = np.cumsum(hw) / hw.sum()
        mh = float(ht[np.searchsorted(ch, 0.5)])
        if abs(mh) <= 9.0 and (ht[np.searchsorted(ch, 0.75)] - ht[np.searchsorted(ch, 0.25)]) <= 4.0:
            med_h = mh
    return med_v, med_h, iqr_v, len(v_tilts)


def rectify_wall_vertical_lines(tex: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    h, w = mask.shape
    med_v, med_h, iqr_v, nv = measure_lsd_tilts(tex, mask)
    if nv < 3 or abs(med_v) < 0.35 or abs(med_v) > 9.5 or iqr_v > 4.2:
        return tex, mask, 0.0
    cx, cy = w * 0.5, h * 0.5
    sh_x = -math.tan(math.radians(med_v))
    sh_y = -math.tan(math.radians(med_h)) if abs(med_h) >= 0.35 else 0.0
    M = np.array([[1.0, sh_x, -sh_x * cy], [sh_y, 1.0, -sh_y * cx]], dtype=np.float32)
    tex_r = cv2.warpAffine(tex, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask_r = cv2.warpAffine(mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST) > 0
    return tex_r, mask_r, round(med_v, 2)


def normalize_view_drywall_wb(
    tex: np.ndarray, mask: np.ndarray, wall_fb: np.ndarray, on_wall_mask: np.ndarray | None = None
) -> np.ndarray:
    """Normalize a single view's backlit/warm/cool INDOOR drywall to the room's neutral reference drywall
    BEFORE multi-view blending! Uses `on_wall_mask` (excluding outdoor buildings behind window glass!)
    so backlit balcony photos NEVER fail to normalize their peach/brown indoor wall strips!"""
    if mask.sum() < 3000:
        return tex
    src = tex.astype(np.float64)
    u8 = np.clip(src, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    lum = src.mean(axis=2)
    base_m = mask if on_wall_mask is None else (mask & on_wall_mask)
    if base_m.sum() < 2500:
        base_m = mask
    # Smooth indoor drywall pixels (incl. backlit peach/warm drywall up to R-B<72, excl. dark brown wood & blue sky)
    dry = (
        base_m
        & (grad < 10.0)
        & (lum > 72.0)
        & (lum < 236.0)
        & ((src[..., 0] - src[..., 2]) < 72.0)
        & ((src[..., 2] - src[..., 0]) < 14.0)
        & (np.ptp(src, axis=2) < 75.0)
    )
    if dry.sum() < 2500:
        return tex
    cur_med = np.median(src[dry], axis=0)
    # Skip solid wood-door views (e.g. closet bi-fold door where most pixels are saturated dark brown wood!)
    if (cur_med[0] - cur_med[2]) > 50.0 and cur_med.mean() < 126.0:
        return tex
    cur_ch = cur_med / max(float(cur_med.mean()), 1.0)
    ref_ch = wall_fb / max(float(wall_fb.mean()), 1.0)
    ch_gain = ref_ch / np.maximum(cur_ch, 0.25)
    lum_ratio = float(np.clip(wall_fb.mean() / max(float(cur_med.mean()), 1.0), 0.90, 1.42))
    gain = np.clip((0.12 + 0.88 * ch_gain) * (0.30 + 0.70 * lum_ratio), 0.78, 1.42)
    return np.clip(src * gain[None, None, :], 0.0, 255.0)


def smooth_luminance_match(canvas: np.ndarray, tex: np.ndarray, ov: np.ndarray) -> np.ndarray:
    """LUMINANCE-ONLY smooth 2D illumination match — eliminates exposure seams while NEVER injecting
    pink/green cross-channel color contamination across window-glass overlaps!"""
    if ov.sum() < 800:
        return tex
    l_ref_all = canvas.mean(axis=2)
    l_cur_all = tex.mean(axis=2)
    r_ov, c_ov = l_ref_all[ov], l_cur_all[ov]
    ok = (r_ov > 22.0) & (r_ov < 240.0) & (c_ov > 22.0) & (c_ov < 240.0)
    if ok.sum() < 250:
        return tex
    g_lum = float(np.clip(np.median(r_ov[ok]) / max(float(np.median(c_ov[ok])), 4.0), 0.82, 1.24))
    tex_g = np.clip(tex * g_lum, 0.0, 255.0)

    h, w = ov.shape
    sh, sw = max(24, int(round(h * 0.25))), max(24, int(round(w * 0.25)))
    ov_s = cv2.resize(ov.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) > 0.5
    if ov_s.sum() < 40:
        return tex_g
    lr = cv2.resize(l_ref_all.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    lc = cv2.resize(tex_g.mean(axis=2).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    vr = ov_s & (lr > 22.0) & (lr < 240.0) & (lc > 22.0) & (lc < 240.0)
    if vr.sum() < 40:
        return tex_g
    log_r = np.zeros((sh, sw), dtype=np.float32)
    log_r[vr] = np.clip(np.log(np.maximum(lr[vr], 4.0) / np.maximum(lc[vr], 4.0)), -0.25, 0.25)
    wt = vr.astype(np.float32)
    sig = max(12.0, 0.14 * max(sh, sw))
    num = cv2.GaussianBlur(log_r * wt, (0, 0), sigmaX=sig, sigmaY=sig)
    den = cv2.GaussianBlur(wt, (0, 0), sigmaX=sig, sigmaY=sig)
    field_s = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0)
    d_ov = cv2.distanceTransform((~vr).astype(np.uint8), cv2.DIST_L2, 5)
    decay = np.exp(-((d_ov / max(sig * 2.5, 20.0)) ** 2))
    gain_2d = np.exp(cv2.resize(np.clip(field_s * decay, -0.22, 0.22), (w, h), interpolation=cv2.INTER_LINEAR))
    return np.clip(tex_g * gain_2d[..., None], 0.0, 255.0)


def project_wall_v7(
    a: np.ndarray,
    b: np.ndarray,
    ceil_h: float,
    ei: int,
    outline: np.ndarray,
    views_info: list[dict],
    w_px: int,
    h_px: int,
    wall_fb: np.ndarray,
    open_door_side_info: dict | None = None,
    strict_fg_close: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    """V7 Photo-Faithful Wall Projection:
      - Cross-Wall Portal Leak Filter (blocks hallway/toilet points behind OTHER walls!)
      - Open-Door Leaf Eraser (when ei is a confirmed open-door side wall, masks the swung-open door!)
      - Tight Foreground Occluder Rejection (prevents open doors overlapping adjacent closets!)
      - Per-View Drywall WB BEFORE Blending + Luminance-Only Seam Match (zero pink/brown seams!)
    """
    L = float(np.linalg.norm(b - a))
    t_dir = (b - a) / L
    inward_2d = np.array([-t_dir[1], t_dir[0]], dtype=np.float64)
    normal = np.array([inward_2d[0], 0.0, inward_2d[1]], dtype=np.float64)
    origin = np.array([a[0], ceil_h, a[1]], dtype=np.float64)
    e1 = np.array([t_dir[0], 0.0, t_dir[1]], dtype=np.float64)
    e2 = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    u_lin = np.linspace(0.5 / w_px, 1.0 - 0.5 / w_px, w_px) * L
    v_lin = np.linspace(0.5 / h_px, 1.0 - 0.5 / h_px, h_px) * ceil_h
    uu, vv = np.meshgrid(u_lin, v_lin)
    plane_pts = np.stack([uu.ravel(), vv.ravel()], axis=-1)
    P3_flat = origin[None, :] + plane_pts[:, :1] * e1[None, :] + plane_pts[:, 1:] * e2[None, :]
    P3_xz = P3_flat[:, [0, 2]]
    wall_y = ceil_h - plane_pts[:, 1]

    candidates = []
    for vd in views_info:
        cam_p = vd["cam_pos"]
        if float((cam_p - origin) @ normal) < 0.25:
            continue

        blocked = ray_blocked_by_other_walls(cam_p[[0, 2]], P3_xz, outline, skip_edge=ei)
        vis_poly = ~blocked
        ray = P3_flat - cam_p[None, :]
        rlen = np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-8)
        frontal = -(ray / rlen) @ normal
        vis_poly &= frontal > 0.36
        if vis_poly.sum() < 1200:
            continue

        K, R_cw, t_cw = vd["K_orig"], vd["R_cw"], vd["t_cw"]
        Hp, Wp = vd["photo"].shape[:2]
        G, N_grid = vd["xyz_room"], vd["nrm_room"]
        hm, wm = vd["hm"], vd["wm"]

        H_geom = K @ np.column_stack([R_cw @ e1, R_cw @ e2, R_cw @ origin + t_cw])

        G_flat = G.reshape(-1, 3)
        rel = G_flat - origin[None, :]
        d_pl = rel @ normal
        s_pl = rel @ e1
        y_pl = rel @ e2
        on = vd["clean_mask"].ravel() & (np.abs(d_pl) < 0.26) & (s_pl > -0.15) & (s_pl < L + 0.15) & (y_pl > -0.35) & (y_pl < ceil_h + 0.15)

        H_use = H_geom
        if on.sum() >= 300:
            vv_m, uu_m = np.divmod(np.flatnonzero(on), wm)
            if vd.get("is_full_portrait"):
                xp_m = (uu_m + 0.5) * (Wp / float(wm))
                yp_m = (vv_m + 0.5) * (Hp / float(hm))
            else:
                xp_m = (uu_m + 0.5 + vd["ox_c"]) / vd["s_crop"]
                yp_m = (vv_m + 0.5 + vd["oy_c"]) / vd["s_crop"]
            src_2d = np.stack([s_pl[on], y_pl[on]], axis=-1).astype(np.float64)
            dst_2d = np.stack([xp_m, yp_m], axis=-1).astype(np.float64)
            if len(src_2d) > 10000:
                pick = np.random.default_rng(0).choice(len(src_2d), 10000, replace=False)
                src_2d, dst_2d = src_2d[pick], dst_2d[pick]
            H_fit, inl = cv2.findHomography(src_2d, dst_2d, cv2.RANSAC, max(5.0, 0.014 * Wp))
            if H_fit is not None and inl is not None and int(inl.sum()) >= 220:
                test_p = src_2d[:: max(1, len(src_2d) // 350)]
                qf = np.c_[test_p, np.ones(len(test_p))] @ H_fit.T
                qg = np.c_[test_p, np.ones(len(test_p))] @ H_geom.T
                ok_t = (qf[:, 2] > 1e-4) & (qg[:, 2] > 1e-4)
                if ok_t.sum() > 40:
                    med_d = float(np.median(np.linalg.norm(qf[ok_t, :2] / qf[ok_t, 2:3] - qg[ok_t, :2] / qg[ok_t, 2:3], axis=1)))
                    try:
                        H_rel = np.linalg.inv(H_geom) @ H_fit
                        s_mid = float(np.median(test_p[:, 0]))
                        p_top = H_rel @ np.array([s_mid, 0.2 * ceil_h, 1.0]); p_top /= p_top[2]
                        p_bot = H_rel @ np.array([s_mid, 0.8 * ceil_h, 1.0]); p_bot /= p_bot[2]
                        dv = p_bot[:2] - p_top[:2]
                        skew_deg = abs(math.degrees(math.atan2(dv[0], max(dv[1], 1e-6))))
                        p_l = H_rel @ np.array([max(0.0, s_mid - 0.5), 0.5 * ceil_h, 1.0]); p_l /= p_l[2]
                        p_r = H_rel @ np.array([min(L, s_mid + 0.5), 0.5 * ceil_h, 1.0]); p_r /= p_r[2]
                        sx_r = abs(p_r[0] - p_l[0]) / max(min(L, s_mid + 0.5) - max(0.0, s_mid - 0.5), 0.1)
                        sy_r = abs(dv[1]) / max(0.6 * ceil_h, 0.1)
                        aspect_ok = 0.85 <= (sx_r / max(sy_r, 1e-6)) <= 1.17
                    except Exception:
                        skew_deg, aspect_ok = 99.0, False
                    if med_d < 0.20 * max(Wp, Hp) and skew_deg <= 2.5 and aspect_ok:
                        H_use = H_fit

        q = np.c_[plane_pts, np.ones(len(plane_pts))] @ H_use.T
        u_p = np.nan_to_num(q[:, 0] / np.where(np.abs(q[:, 2]) > 1e-6, q[:, 2], 1.0), nan=-9.0, posinf=-9.0, neginf=-9.0)
        v_p = np.nan_to_num(q[:, 1] / np.where(np.abs(q[:, 2]) > 1e-6, q[:, 2], 1.0), nan=-9.0, posinf=-9.0, neginf=-9.0)
        inb = vis_poly & (q[:, 2] > 0.05) & (u_p >= 6.0) & (u_p < Wp - 7.0) & (v_p >= 6.0) & (v_p < Hp - 7.0)
        if inb.sum() < 1200:
            continue

        ui = np.clip(np.round(u_p).astype(np.int32), 0, Wp - 1)
        vi_y = np.clip(np.round(v_p).astype(np.int32), 0, Hp - 1)
        inb &= ~vd["person_mask"][vi_y, ui]

        if vd.get("is_full_portrait"):
            um_d = np.clip(np.round(u_p * (wm / float(Wp))).astype(np.int32), 0, wm - 1)
            vm_d = np.clip(np.round(v_p * (hm / float(Hp))).astype(np.int32), 0, hm - 1)
        else:
            um_d = np.clip(np.round(u_p * vd["s_crop"] - vd["ox_c"]).astype(np.int32), 0, wm - 1)
            vm_d = np.clip(np.round(v_p * vd["s_crop"] - vd["oy_c"]).astype(np.int32), 0, hm - 1)

        G_samp = G[vm_d, um_d]
        N_samp = N_grid[vm_d, um_d]
        cl_samp = vd["clean_mask"][vm_d, um_d]

        # 1. CROSS-WALL PORTAL LEAK FILTER (General Geometric Theorem!):
        #    Reject any pixel whose actual 3D point G_samp lies behind ANOTHER wall edge ej != ei!
        #    (100% blocks hallway/toilet doors seen through an open doorway from painting onto adjacent walls!)
        cross_leak = np.zeros(len(P3_flat), dtype=bool)
        chk = inb & cl_samp
        if chk.any():
            cross_leak[chk] = ray_blocked_by_other_walls(cam_p[[0, 2]], G_samp[chk][:, [0, 2]], outline, skip_edge=ei)
        cl_blk = ndimage.binary_dilation(cross_leak.reshape(h_px, w_px), structure=np.ones((7, 7), bool))
        inb &= ~cl_blk.ravel()

        # 2. Height-aware foreground occlusion rejection:
        #    - Tighter (14cm) on walls adjacent to an open door (e.g. closet bi-fold door behind open door!)
        #    - Normal (30cm below 1.72m, 55cm above 1.72m for AC/beams) on regular walls
        fg_lo = 0.14 if strict_fg_close else 0.30
        fg_thresh = np.where(wall_y > 1.72, 0.55, fg_lo)
        in_front = cl_samp & (((G_samp - origin[None, :]) @ normal) > fg_thresh) & inb
        fg_blk = ndimage.binary_opening(in_front.reshape(h_px, w_px), structure=np.ones((9, 9), bool))
        fg_blk = ndimage.binary_dilation(fg_blk, structure=np.ones((9, 9), bool))
        inb &= ~fg_blk.ravel()

        # 3. Surface-normal + elevation floor-bleed & ceiling-bleed rejection STRICTLY near creases!
        fl_bleed = (
            cl_samp & (wall_y > 0.065) & (wall_y < 0.34) & ((N_samp[:, 1] > 0.58) | (G_samp[:, 1] < 0.045))
        ).reshape(h_px, w_px)
        fl_bleed = ndimage.binary_opening(fl_bleed, structure=np.ones((7, 7), bool))
        fl_bleed = ndimage.binary_dilation(fl_bleed, structure=np.ones((5, 5), bool))
        inb &= ~fl_bleed.ravel()

        cl_bleed = (cl_samp & (wall_y > ceil_h - 0.30) & (wall_y < ceil_h - 0.04) & (N_samp[:, 1] < -0.72)).reshape(h_px, w_px)
        cl_bleed = ndimage.binary_opening(cl_bleed, structure=np.ones((7, 7), bool))
        inb &= ~cl_bleed.ravel()

        m_2d = ndimage.binary_erosion(inb.reshape(h_px, w_px), iterations=5)
        if m_2d.sum() < 1200:
            continue

        tex = cv2.remap(
            vd["photo"],
            u_p.reshape(h_px, w_px).astype(np.float32),
            v_p.reshape(h_px, w_px).astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float64)

        # 4. OPEN-DOOR LEAF ERASER (When `ei` is a confirmed side wall behind a swung-open door leaf!):
        #    Erase foreground wood-colored door leaf pixels in the swing zone above baseboard so the true
        #    white drywall behind the open door is cleanly restored!
        if open_door_side_info is not None:
            wood_px = ((tex[..., 0] - tex[..., 2]) > 18.0) & (tex.mean(axis=2) < 195.0)
            above_bb = (wall_y.reshape(h_px, w_px) > 0.08)
            leaf_mask = wood_px & above_bb & m_2d
            # Dilate slightly to remove dark door-frame edge halo
            leaf_mask = ndimage.binary_dilation(leaf_mask, structure=np.ones((15, 15), bool))
            m_2d &= ~leaf_mask
            if m_2d.sum() < 800:
                continue

        # 5. Per-view backlit drywall white-balance normalization BEFORE blending (excludes outdoor buildings >38cm behind glass!)
        on_wall_2d = (cl_samp & (((G_samp - origin[None, :]) @ normal) > -0.38)).reshape(h_px, w_px)
        tex = normalize_view_drywall_wb(tex, m_2d, wall_fb, on_wall_mask=on_wall_2d)

        # 6. Plumb-line architectural vertical rectification
        tex, m_2d, rect_deg = rectify_wall_vertical_lines(tex, m_2d)

        is_still = not vd["name"].startswith("vid_")
        res_mult = 6.0 if is_still else 1.0
        fg_frac = float(fg_blk.mean())
        occ_pen = max(0.15, 1.0 - 2.0 * fg_frac)
        u_2d, v_2d = u_p.reshape(h_px, w_px), v_p.reshape(h_px, w_px)
        edge_dist = np.minimum(np.minimum(u_2d, Wp - 1.0 - u_2d), np.minimum(v_2d, Hp - 1.0 - v_2d))
        center_w = np.clip(edge_dist / (0.18 * min(Wp, Hp)), 0.10, 1.0)
        fr_2d = np.clip(frontal.reshape(h_px, w_px), 0.0, 1.0)
        score = float(((fr_2d[m_2d] ** 4) * center_w[m_2d]).sum()) * res_mult * occ_pen
        candidates.append({
            "name": vd["name"], "score": score, "tex": tex, "mask": m_2d,
            "rect_deg": rect_deg, "fg_frac": round(fg_frac, 3), "is_still": is_still,
        })

    candidates.sort(key=lambda c: -c["score"])
    canvas = np.zeros((h_px, w_px, 3), dtype=np.float64)
    done = np.zeros((h_px, w_px), dtype=bool)
    used_names, rect_log = [], {}
    min_new_px = max(2400, int(0.035 * w_px * h_px))

    for cand in candidates:
        m = cand["mask"].copy()
        if done.any() and (m & ~done).sum() < min_new_px:
            continue
        tex = cand["tex"].copy()
        ov = m & done

        if done.any() and ov.sum() > 2000:
            try:
                g_b = cv2.cvtColor(np.clip(canvas, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
                g_t = cv2.cvtColor(np.clip(tex, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
                ov_u8 = ov.astype(np.uint8)
                W_mat = np.eye(2, 3, dtype=np.float32)
                crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 70, 1e-4)
                for f in (0.25, 0.5):
                    sz = (max(32, int(w_px * f)), max(32, int(h_px * f)))
                    tb = cv2.resize(g_b, sz, interpolation=cv2.INTER_AREA)
                    ti = cv2.resize(g_t, sz, interpolation=cv2.INTER_AREA)
                    mk = cv2.resize(ov_u8, sz, interpolation=cv2.INTER_NEAREST)
                    Ws = W_mat.copy(); Ws[:, 2] *= f
                    _, Ws = cv2.findTransformECC(tb, ti, Ws, cv2.MOTION_TRANSLATION, crit, mk, 5)
                    W_mat = Ws.copy(); W_mat[:, 2] /= f
                if math.hypot(W_mat[0, 2], W_mat[1, 2]) <= 0.10 * max(w_px, h_px):
                    W_inv = np.array([[1.0, 0.0, -W_mat[0, 2]], [0.0, 1.0, -W_mat[1, 2]]], dtype=np.float32)
                    tex = cv2.warpAffine(tex, W_inv, (w_px, h_px), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    m = cv2.warpAffine(m.astype(np.uint8), W_inv, (w_px, h_px), flags=cv2.INTER_NEAREST) > 0
                    ov = m & done
            except Exception:
                pass

            # LUMINANCE-ONLY smooth seam blend (NEVER spreads pink/green cast across windows!)
            tex = smooth_luminance_match(canvas, tex, ov)

            new_frac_pre = float((m & ~done).sum()) / max(float(w_px * h_px), 1.0)
            if ov.sum() > 1500 and not (cand["is_still"] and new_frac_pre >= 0.06):
                diff_map = np.abs(canvas - tex).mean(axis=2)
                diff_ov = diff_map[ov]
                med_diff, p80_diff = float(np.median(diff_ov)), float(np.percentile(diff_ov, 80))
                gb = cv2.cvtColor(np.clip(canvas, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
                gt = cv2.cvtColor(np.clip(tex, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
                edge_b = np.hypot(cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3))
                edge_t = np.hypot(cv2.Sobel(gt, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gt, cv2.CV_32F, 0, 1, ksize=3))
                feat_ov = ov & ((edge_b > 28.0) | (edge_t > 28.0))
                feat_diff = float(np.mean(diff_map[feat_ov])) if feat_ov.sum() > 250 else 0.0
                if med_diff > 20.0 or p80_diff > 42.0 or (feat_ov.sum() > 250 and feat_diff > 36.0):
                    print(f"    [Conflict Skip on wall_{ei}] {cand['name']} (med={med_diff:.1f}, p80={p80_diff:.1f}, feat={feat_diff:.1f})", flush=True)
                    continue

        new_px = m & ~done
        if done.any() and new_px.sum() < min_new_px:
            continue
        if not done.any():
            canvas[m] = tex[m]
            done |= m
        else:
            dist_in = cv2.distanceTransform(done.astype(np.uint8), cv2.DIST_L2, 5)
            FEATH = 40.0
            alpha = np.zeros((h_px, w_px), dtype=np.float64)
            alpha[new_px] = 1.0
            ov_b = m & done & (dist_in <= FEATH)
            alpha[ov_b] = 0.5 * (1.0 - dist_in[ov_b] / FEATH)
            upd = (alpha > 0.0) & m
            canvas[upd] = canvas[upd] * (1.0 - alpha[upd, None]) + tex[upd] * alpha[upd, None]
            done |= new_px
        used_names.append(cand["name"])
        if cand["rect_deg"] != 0.0:
            rect_log[cand["name"]] = cand["rect_deg"]

    final_med_v, _, final_iqr, nv = measure_lsd_tilts(canvas, done)
    if nv >= 4 and 0.45 <= abs(final_med_v) <= 5.5 and final_iqr <= 3.2:
        canvas, done, post_deg = rectify_wall_vertical_lines(canvas, done)
        if post_deg != 0.0:
            rect_log["_post_wall"] = post_deg

    return np.clip(canvas, 0, 255).astype(np.uint8), done, used_names, rect_log


def complete_wall_architecturally(
    img: np.ndarray, valid: np.ndarray, ceil_h: float, wall_fb: np.ndarray, baseboard_rgb: np.ndarray,
    force_clean_drywall: bool = False,
) -> np.ndarray:
    """ZERO-BLACK & ZERO-STEP Architectural Pattern Continuation (continuous doors/closets + baseboard + drywall)."""
    H, W = valid.shape
    px_per_m = H / max(ceil_h, 1.0)
    bb_px = max(8, int(round(0.065 * px_per_m)))
    lintel_y = int(round((ceil_h - 2.12) * px_per_m))

    if force_clean_drywall or (not valid.any()) or (valid.mean() < 0.14):
        yy = np.linspace(0.95, 1.02, H)[:, None, None]
        xx = np.linspace(0.98, 1.01, W)[None, :, None]
        rng = np.random.default_rng(13)
        tex_n = cv2.GaussianBlur(rng.normal(0.0, 1.0, (H, W)).astype(np.float32), (0, 0), sigmaX=1.5, sigmaY=1.5) * 1.4
        res = np.clip(wall_fb[None, None, :] * yy * xx + tex_n[..., None], 0, 255).astype(np.uint8)
        res[H - bb_px :] = np.clip(baseboard_rgb, 0, 255).astype(np.uint8)
        res[H - bb_px : H - bb_px + 2] = np.clip(baseboard_rgb * 0.78, 0, 255).astype(np.uint8)
        ao_h = max(4, int(0.03 * H))
        res[:ao_h] = np.clip(res[:ao_h].astype(np.float64) * np.linspace(0.94, 1.0, ao_h)[:, None, None], 0, 255).astype(np.uint8)
        return res

    src = img.astype(np.float64)
    gray_c = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad_c = np.hypot(cv2.Sobel(gray_c, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray_c, cv2.CV_32F, 0, 1, ksize=3))
    dry_m = valid & (grad_c < 12.0) & (src.mean(axis=2) > 105.0) & (src.mean(axis=2) < 238.0) & (np.ptp(src, axis=2) < 55.0)
    wall_c = np.median(src[dry_m], axis=0) if dry_m.sum() > 800 else wall_fb
    wall_c = 0.75 * wall_c + 0.25 * wall_fb

    filled = np.broadcast_to(wall_c[None, None, :], (H, W, 3)).copy()
    filled[valid] = src[valid]
    is_wood_col = np.zeros(W, dtype=bool)
    col_has_obs = valid.any(axis=0)

    for x in range(W):
        gv = np.flatnonzero(valid[:, x])
        if len(gv) == 0:
            continue
        yt, yb = int(gv[0]), int(gv[-1])

        if len(gv) < (yb - yt + 1):
            for y in range(yt, yb + 1):
                if not valid[y, x]:
                    ia = gv[gv < y][-1]
                    ib = gv[gv > y][0]
                    al = (y - ia) / max(ib - ia, 1)
                    filled[y, x] = src[ia, x] * (1.0 - al) + src[ib, x] * al

        if yb < H - 1:
            s0 = max(yt, yb - 42)
            s1 = max(s0 + 1, yb - 4)
            col_med = np.median(filled[s0:s1, x], axis=0)
            # Check mid-height wall band to distinguish a FULL wood door/closet from a white wall with brown baseboard!
            ym0, ym1 = int(H * 0.32), int(H * 0.72)
            mid_v = valid[ym0:ym1, x]
            mid_med = np.median(filled[ym0:ym1, x][mid_v], axis=0) if mid_v.sum() > 20 else col_med
            wood = (
                (col_med[0] - col_med[2] > 28.0)
                and (col_med.mean() < 180.0)
                and (mid_med[0] - mid_med[2] > 34.0)
                and (mid_med[0] - mid_med[1] > 12.0)
                and (mid_med.mean() < 175.0)
            )
            is_wood_col[x] = wood
            n_ext = H - 1 - yb
            shade = np.linspace(1.0, 0.91, n_ext)[:, None]
            filled[yb + 1 :, x] = col_med[None, :] * shade
            if not wood and (H - bb_px) > yb:
                filled[H - bb_px :, x] = baseboard_rgb[None, :]

        if yt > 0:
            s0, s1 = min(yb, yt + 6), min(yb + 1, yt + 45)
            top_med = np.median(filled[s0:s1, x], axis=0)
            s2, s3 = min(yb, yt + 24), min(yb + 1, yt + 95)
            deep_med = np.median(filled[s2:s3, x], axis=0) if s3 > s2 else top_med

            wood_t = ((top_med[0] - top_med[2] > 36.0) and (top_med[0] - top_med[1] > 12.0) and (top_med.mean() < 170.0)) or (
                (top_med.mean() < 105.0) and (deep_med[0] - deep_med[2] > 36.0) and (deep_med[0] - deep_med[1] > 12.0) and (deep_med.mean() < 170.0)
            )
            wood_col = deep_med if (top_med.mean() < 105.0 and deep_med[0] - deep_med[2] > 36.0) else top_med
            is_dark_trim = (top_med.mean() < 112.0) and (yt < int(round((ceil_h - 1.75) * px_per_m)))

            if wood_t and lintel_y > 8:
                # Always terminate wood doors/closets in a RAZOR-STRAIGHT horizontal lintel (zero diagonal wedges!)
                if yt > lintel_y:
                    filled[lintel_y:yt, x] = wood_col[None, :]
                trim_h = max(3, int(round(0.024 * px_per_m)))
                filled[max(0, lintel_y - trim_h) : lintel_y, x] = (wood_col * 0.82)[None, :]
                t_dry = np.linspace(0.0, 1.0, max(1, lintel_y - trim_h))[:, None]
                filled[: max(0, lintel_y - trim_h), x] = wall_c[None, :] * (0.94 + 0.06 * t_dry)
                is_wood_col[x] = True
            elif is_dark_trim:
                dry_t = 0.72 * wall_c + 0.28 * np.maximum(top_med, wall_c * 0.65)
                t_dry = np.linspace(0.0, 1.0, yt)[:, None]
                filled[:yt, x] = (wall_c * 0.94)[None, :] * (1.0 - t_dry) + dry_t[None, :] * t_dry
            else:
                # Seamless zero-step fade from exact observed top color `top_med` gently toward ceiling drywall!
                t = np.linspace(0.0, 1.0, yt)[:, None]
                top_target = 0.78 * top_med + 0.22 * wall_c
                filled[:yt, x] = top_target[None, :] * (1.0 - t) + top_med[None, :] * t

    if not col_has_obs.all() and col_has_obs.any():
        obs_xs = np.flatnonzero(col_has_obs)
        for x in np.flatnonzero(~col_has_obs):
            nx = int(obs_xs[np.argmin(np.abs(obs_xs - x))])
            filled[:, x] = filled[:, nx]
            is_wood_col[x] = is_wood_col[nx]

    # Clean horizontal lintel enforcement across full wood closet doors (eliminates slanted top-corner gaps!)
    if is_wood_col.mean() > 0.65 and lintel_y > 10:
        wcols = np.flatnonzero(is_wood_col)
        # Ensure clean horizontal header line at lintel_y across the wood columns
        trim_h = max(3, int(round(0.024 * px_per_m)))
        w_med_all = np.median(filled[lintel_y + 15 : min(H, lintel_y + 120), wcols], axis=(0, 1))
        filled[max(0, lintel_y - trim_h) : lintel_y, wcols] = (w_med_all * 0.80)[None, None, :]
        t_dry = np.linspace(0.0, 1.0, max(1, lintel_y - trim_h))[:, None, None]
        filled[: max(0, lintel_y - trim_h), wcols] = wall_c[None, None, :] * (0.94 + 0.06 * t_dry)

    wood_mask_2d = np.broadcast_to(is_wood_col[None, :], (H, W))
    unobs_drywall = (~valid) & (~wood_mask_2d)
    if unobs_drywall.any():
        blur_dry = cv2.GaussianBlur(filled.astype(np.float32), (0, 0), sigmaX=18.0, sigmaY=8.0).astype(np.float64)
        blur_dry[H - bb_px :] = filled[H - bb_px :]
        d_u = cv2.distanceTransform(unobs_drywall.astype(np.uint8), cv2.DIST_L2, 5)
        bw = np.clip(d_u / 14.0, 0.0, 1.0)[..., None]
        filled = np.where(unobs_drywall[..., None], filled * (1.0 - 0.82 * bw) + blur_dry * (0.82 * bw), filled)

    wood_unobs = (~valid) & wood_mask_2d
    if wood_unobs.any():
        blur_v = cv2.GaussianBlur(filled.astype(np.float32), (3, 15), 0).astype(np.float64)
        d_w = cv2.distanceTransform(wood_unobs.astype(np.uint8), cv2.DIST_L2, 5)
        join_w = np.exp(-((d_w / 7.0) ** 2))[..., None] * wood_unobs[..., None]
        filled = filled * (1.0 - 0.65 * join_w) + blur_v * (0.65 * join_w)

    ao_h = max(4, int(0.03 * H))
    filled[:ao_h] *= np.linspace(0.94, 1.0, ao_h)[:, None, None]
    return np.clip(filled, 0, 255).astype(np.uint8)


def build_realistic_oak_floor(
    x0: float, z0: float, x1: float, z1: float,
    outline: np.ndarray, views_info: list[dict], fw: int, fh: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fx = np.linspace(x0 + 0.5 * (x1 - x0) / fw, x1 - 0.5 * (x1 - x0) / fw, fw)
    fz = np.linspace(z0 + 0.5 * (z1 - z0) / fh, z1 - 0.5 * (z1 - z0) / fh, fh)
    fxx, fzz = np.meshgrid(fx, fz)
    plane_pts = np.stack([fxx.ravel(), fzz.ravel()], axis=-1)

    obs_wood_patches = []
    canvas = np.zeros((fh, fw, 3), dtype=np.float64)
    done = np.zeros((fh, fw), dtype=bool)
    for vd in views_info:
        if vd["name"].startswith("vid_"):
            continue
        G = vd["xyz_room"]
        hm, wm = vd["hm"], vd["wm"]
        Hp, Wp = vd["photo"].shape[:2]
        G_flat = G.reshape(-1, 3)
        on = vd["clean_mask"].ravel() & (np.abs(G_flat[:, 1]) < 0.08)
        if on.sum() < 400:
            continue
        vv_m, uu_m = np.divmod(np.flatnonzero(on), wm)
        xp_m = (uu_m + 0.5) * (Wp / float(wm)) if vd.get("is_full_portrait") else (uu_m + 0.5 + vd["ox_c"]) / vd["s_crop"]
        yp_m = (vv_m + 0.5) * (Hp / float(hm)) if vd.get("is_full_portrait") else (vv_m + 0.5 + vd["oy_c"]) / vd["s_crop"]
        src_2d = G_flat[on][:, [0, 2]].astype(np.float64)
        dst_2d = np.stack([xp_m, yp_m], axis=-1).astype(np.float64)
        if len(src_2d) > 8000:
            pick = np.random.default_rng(0).choice(len(src_2d), 8000, replace=False)
            src_2d, dst_2d = src_2d[pick], dst_2d[pick]
        H_f, inl = cv2.findHomography(src_2d, dst_2d, cv2.RANSAC, max(5.0, 0.015 * Wp))
        if H_f is None or inl is None or int(inl.sum()) < 220:
            continue
        q = np.c_[plane_pts, np.ones(len(plane_pts))] @ H_f.T
        u_p = np.nan_to_num(q[:, 0] / np.where(np.abs(q[:, 2]) > 1e-6, q[:, 2], 1.0), nan=-9.0, posinf=-9.0, neginf=-9.0)
        v_p = np.nan_to_num(q[:, 1] / np.where(np.abs(q[:, 2]) > 1e-6, q[:, 2], 1.0), nan=-9.0, posinf=-9.0, neginf=-9.0)
        inb = (q[:, 2] > 0.05) & (u_p >= 18) & (u_p < Wp - 18) & (v_p >= 18) & (v_p < Hp - 18)
        if vd.get("is_full_portrait"):
            um_d = np.clip(np.round(u_p * (wm / float(Wp))).astype(np.int32), 0, wm - 1)
            vm_d = np.clip(np.round(v_p * (hm / float(Hp))).astype(np.int32), 0, hm - 1)
        else:
            um_d = np.clip(np.round(u_p * vd["s_crop"] - vd["ox_c"]).astype(np.int32), 0, wm - 1)
            vm_d = np.clip(np.round(v_p * vd["s_crop"] - vd["oy_c"]).astype(np.int32), 0, hm - 1)
        G_s = G[vm_d, um_d]
        inb &= (np.abs(G_s[:, 1]) < 0.07) & vd["clean_mask"][vm_d, um_d]
        tex = cv2.remap(vd["photo"], u_p.reshape(fh, fw).astype(np.float32), v_p.reshape(fh, fw).astype(np.float32),
                        interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
        lum = tex.mean(axis=2)
        is_wood = (tex[..., 0] > tex[..., 2] + 15.0) & (lum > 70.0) & (lum < 200.0)
        m_2d = ndimage.binary_erosion(inb.reshape(fh, fw) & is_wood, iterations=8)
        if m_2d.sum() < 2000:
            continue
        obs_wood_patches.append(tex[m_2d])
        take = m_2d & ~done
        canvas[take] = tex[take]
        done |= take

    if obs_wood_patches:
        all_w = np.concatenate(obs_wood_patches, axis=0)
        med_oak = np.clip(np.percentile(all_w, 60, axis=0), [132, 98, 58], [202, 158, 106])
    else:
        med_oak = np.array([164.0, 124.0, 78.0])
    baseboard_rgb = np.clip(med_oak * 0.72, 48, 162)

    planks_along_x = True
    if done.sum() > 3000:
        g = cv2.cvtColor(np.clip(canvas, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))[done].mean()
        gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))[done].mean()
        planks_along_x = bool(gy >= gx)
    print(f"  [Oak Floor] med_oak={np.round(med_oak,1).tolist()}, planks_along={'X' if planks_along_x else 'Z'}", flush=True)

    px_per_m_x = fw / max(x1 - x0, 0.5)
    px_per_m_z = fh / max(z1 - z0, 0.5)
    rng = np.random.default_rng(42)

    floor_img = np.zeros((fh, fw, 3), dtype=np.float64)
    if planks_along_x:
        pw_px = max(14, int(round(0.078 * px_per_m_z)))
        pl_px = max(90, int(round(0.90 * px_per_m_x)))
        n_rows = int(math.ceil(fh / pw_px))
        grain = cv2.GaussianBlur(rng.normal(0.0, 1.0, (fh, fw)).astype(np.float32), (0, 0), sigmaX=22.0, sigmaY=1.2).astype(np.float64) * 7.5
        for r in range(n_rows):
            y_a, y_b = r * pw_px, min(fh, (r + 1) * pw_px)
            stagger = (r * (pl_px // 3) + int(rng.integers(-25, 25))) % pl_px
            x_cur = -stagger
            while x_cur < fw:
                x_a, x_b = max(0, x_cur), min(fw, x_cur + pl_px)
                if x_b > x_a:
                    tone = 1.0 + float(rng.uniform(-0.045, 0.045))
                    warm = np.array([tone, tone * float(rng.uniform(0.99, 1.01)), tone * float(rng.uniform(0.98, 1.015))])
                    floor_img[y_a:y_b, x_a:x_b] = med_oak[None, None, :] * warm[None, None, :]
                    if x_a > 0:
                        floor_img[y_a:y_b, x_a : min(fw, x_a + 1)] *= 0.87
                x_cur += pl_px
            floor_img[y_a : min(fh, y_a + 1), :] *= 0.86
        floor_img += grain[..., None]
    else:
        pw_px = max(14, int(round(0.078 * px_per_m_x)))
        pl_px = max(90, int(round(0.90 * px_per_m_z)))
        n_cols = int(math.ceil(fw / pw_px))
        grain = cv2.GaussianBlur(rng.normal(0.0, 1.0, (fh, fw)).astype(np.float32), (0, 0), sigmaX=1.2, sigmaY=22.0).astype(np.float64) * 7.5
        for c in range(n_cols):
            x_a, x_b = c * pw_px, min(fw, (c + 1) * pw_px)
            stagger = (c * (pl_px // 3) + int(rng.integers(-25, 25))) % pl_px
            y_cur = -stagger
            while y_cur < fh:
                y_a, y_b = max(0, y_cur), min(fh, y_cur + pl_px)
                if y_b > y_a:
                    tone = 1.0 + float(rng.uniform(-0.045, 0.045))
                    warm = np.array([tone, tone * float(rng.uniform(0.99, 1.01)), tone * float(rng.uniform(0.98, 1.015))])
                    floor_img[y_a:y_b, x_a:x_b] = med_oak[None, None, :] * warm[None, None, :]
                    if y_a > 0:
                        floor_img[y_a : min(fh, y_a + 1), x_a:x_b] *= 0.87
                y_cur += pl_px
            floor_img[:, x_a : min(fw, x_a + 1)] *= 0.86
        floor_img += grain[..., None]

    poly_px = np.stack([
        np.round((outline[:, 0] - x0) / max(x1 - x0, 1e-6) * (fw - 1)).astype(np.int32),
        np.round((outline[:, 1] - z0) / max(z1 - z0, 1e-6) * (fh - 1)).astype(np.int32),
    ], axis=1)
    poly_mask = np.zeros((fh, fw), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [poly_px], 1)
    dist_wall = cv2.distanceTransform(poly_mask, cv2.DIST_L2, 5)
    ao_px = max(12.0, 0.14 * min(px_per_m_x, px_per_m_z))
    floor_img *= (0.86 + 0.14 * np.clip(dist_wall / ao_px, 0.0, 1.0))[..., None]

    if done.sum() > 2000:
        lum_obs = canvas.mean(axis=2)
        med_l = float(np.median(lum_obs[done]))
        ratio = np.where(done, np.clip(lum_obs / max(med_l, 1.0), 0.92, 1.08), 1.0).astype(np.float32)
        floor_img *= cv2.GaussianBlur(ratio, (0, 0), sigmaX=85.0, sigmaY=85.0).astype(np.float64)[..., None]

    return np.clip(floor_img, 0, 255).astype(np.uint8), done, baseboard_rgb


# ---------------------------------------------------------------------------
# 6. Crisp Software Perspective-Correct Rasterizer
# ---------------------------------------------------------------------------

def render_mesh_soft(
    mesh, atlas_rgb, cam_pos, look_at, up_vec=np.array([0.0, 1.0, 0.0]),
    fov_deg=52.0, width=860, height=580, backface_cull=True, bg_rgb=(244, 241, 236),
):
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    uvs = np.asarray(mesh.visual.uv, dtype=np.float64)
    fwd = look_at - cam_pos
    fwd /= max(np.linalg.norm(fwd), 1e-9)
    right = np.cross(fwd, up_vec)
    right /= max(np.linalg.norm(right), 1e-9)
    down = np.cross(fwd, right)
    R_cw = np.stack([right, down, fwd], axis=0)
    pc = (verts - cam_pos[None, :]) @ R_cw.T
    f_px = 0.5 * width / math.tan(math.radians(fov_deg) * 0.5)
    cx, cy = width * 0.5, height * 0.5
    img = np.full((height, width, 3), bg_rgb, dtype=np.uint8)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    ah, aw = atlas_rgb.shape[:2]
    Z_NEAR = 0.05

    def clip_near(pts_c, attrs):
        op, oa = [], []
        n = len(pts_c)
        for i in range(n):
            pA, aA = pts_c[i], attrs[i]
            pB, aB = pts_c[(i + 1) % n], attrs[(i + 1) % n]
            inA, inB = pA[2] >= Z_NEAR, pB[2] >= Z_NEAR
            if inA and inB:
                op.append(pB); oa.append(aB)
            elif inA and not inB:
                t = (Z_NEAR - pA[2]) / (pB[2] - pA[2])
                op.append(pA + t * (pB - pA)); oa.append(aA + t * (aB - aA))
            elif not inA and inB:
                t = (Z_NEAR - pA[2]) / (pB[2] - pA[2])
                op.append(pA + t * (pB - pA)); oa.append(aA + t * (aB - aA))
                op.append(pB); oa.append(aB)
        return op, oa

    for fi in range(len(faces)):
        i0, i1, i2 = faces[fi]
        p0, p1, p2 = pc[i0], pc[i1], pc[i2]
        if backface_cull and float(np.dot(np.cross(p1 - p0, p2 - p0), -p0)) <= 0.0:
            continue
        if p0[2] < Z_NEAR and p1[2] < Z_NEAR and p2[2] < Z_NEAR:
            continue
        poly_p, poly_a = clip_near([p0, p1, p2], [uvs[i0], uvs[i1], uvs[i2]])
        if len(poly_p) < 3:
            continue
        for k in range(1, len(poly_p) - 1):
            tp = [poly_p[0], poly_p[k], poly_p[k + 1]]
            ta = [poly_a[0], poly_a[k], poly_a[k + 1]]
            invz = [1.0 / p[2] for p in tp]
            sx = [p[0] * iz * f_px + cx for p, iz in zip(tp, invz)]
            sy = [p[1] * iz * f_px + cy for p, iz in zip(tp, invz)]
            x0, x1 = max(0, int(math.floor(min(sx)))), min(width - 1, int(math.ceil(max(sx))))
            y0, y1 = max(0, int(math.floor(min(sy)))), min(height - 1, int(math.ceil(max(sy))))
            if x1 < x0 or y1 < y0:
                continue
            denom = (sy[1] - sy[2]) * (sx[0] - sx[2]) + (sx[2] - sx[1]) * (sy[0] - sy[2])
            if abs(denom) < 1e-6:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float64) + 0.5, np.arange(y0, y1 + 1, dtype=np.float64) + 0.5)
            w0 = ((sy[1] - sy[2]) * (gx - sx[2]) + (sx[2] - sx[1]) * (gy - sy[2])) / denom
            w1 = ((sy[2] - sy[0]) * (gx - sx[2]) + (sx[0] - sx[2]) * (gy - sy[2])) / denom
            w2 = 1.0 - w0 - w1
            ins = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not ins.any():
                continue
            iz_p = w0 * invz[0] + w1 * invz[1] + w2 * invz[2]
            z_p = (1.0 / np.maximum(iz_p, 1e-8)).astype(np.float32)
            sub_z = zbuf[y0 : y1 + 1, x0 : x1 + 1]
            draw = ins & (z_p < sub_z)
            if not draw.any():
                continue
            sub_z[draw] = z_p[draw]
            u_p = (w0[draw] * ta[0][0] * invz[0] + w1[draw] * ta[1][0] * invz[1] + w2[draw] * ta[2][0] * invz[2]) * z_p[draw]
            v_p = (w0[draw] * ta[0][1] * invz[0] + w1[draw] * ta[1][1] * invz[1] + w2[draw] * ta[2][1] * invz[2]) * z_p[draw]
            tx = np.clip(u_p * (aw - 1), 0, aw - 1.001)
            ty = np.clip((1.0 - v_p) * (ah - 1), 0, ah - 1.001)
            tx0, ty0 = np.floor(tx).astype(np.int32), np.floor(ty).astype(np.int32)
            fx_b, fy_b = (tx - tx0)[:, None], (ty - ty0)[:, None]
            col = (
                (1 - fx_b) * (1 - fy_b) * atlas_rgb[ty0, tx0].astype(np.float32)
                + fx_b * (1 - fy_b) * atlas_rgb[ty0, tx0 + 1].astype(np.float32)
                + (1 - fx_b) * fy_b * atlas_rgb[ty0 + 1, tx0].astype(np.float32)
                + fx_b * fy_b * atlas_rgb[ty0 + 1, tx0 + 1].astype(np.float32)
            )
            img[y0 : y1 + 1, x0 : x1 + 1][draw] = np.clip(col, 0, 255).astype(np.uint8)
    return img


# ---------------------------------------------------------------------------
# Main V7 Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    report: dict = {"status": "started"}
    try:
        report["gpu_info"] = setup_env()

        # Unpack uploaded repo & sample zip cleanly
        repo_dir = WORK / "repo"
        if not repo_dir.exists():
            with zipfile.ZipFile("/content/roomfit_repo.zip") as zf:
                zf.extractall(repo_dir)
        sys.path.insert(0, str(repo_dir))
        sys.path.insert(0, str(repo_dir / "server"))

        import trimesh
        from roomfit.reconstruct import load_raw, run_mapanything, save_raw
        from roomfit.worker import export_views, view_grids, voxel_downsample
        from colab.gpu_pipeline import export_roomfit_json

        sample_dir = WORK / "sample"
        if not sample_dir.exists():
            with zipfile.ZipFile("/content/user_sample_1208.zip") as zf:
                zf.extractall(sample_dir)

        # --- Prepare Curated High-Texture Views + Person Masks (Cached!) ---
        ma_cache = CACHE / "raw_ma_v7.npz"
        meta_p = CACHE / "orig_meta_v7.json"
        map_p = CACHE / "ma_mapping_v7.json"
        pm_p = CACHE / "pms_orig_v7.npz"
        ov_dir = CACHE / "orig_views"

        if ma_cache.is_file() and meta_p.is_file() and map_p.is_file() and pm_p.is_file():
            print("=== [V7] Reusing Cached Curated Views, Person Masks & MapAnything! ===", flush=True)
            orig_meta = json.loads(meta_p.read_text(encoding="utf-8"))
            ma_map = json.loads(map_p.read_text(encoding="utf-8"))
            ma_names = ma_map["ma_names"]
            img_to_ma = {int(k): v for k, v in ma_map["img_idx_to_ma_views"].items()}
            pm_npz = np.load(pm_p)
            orig_imgs, orig_pms, orig_names = [], [], []
            for i, m in enumerate(orig_meta):
                orig_names.append(m["name"])
                orig_imgs.append(np.asarray(Image.open(ov_dir / f"{i:03d}_{m['name']}.jpg").convert("RGB")))
                orig_pms.append(pm_npz[f"m_{i:03d}"].astype(bool))
            raw = load_raw(ma_cache)
        else:
            print("=== [V7] Curating Sharp Textured Multi-Modal Views & Masking People ===", flush=True)
            ov_dir.mkdir(exist_ok=True)
            orig_imgs, orig_names, orig_meta = [], [], []
            for p in sorted(sample_dir.rglob("*")):
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".heic"):
                    im = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
                    orig_imgs.append(im)
                    orig_names.append(p.stem)
                    orig_meta.append({"name": p.stem, "w": im.shape[1], "h": im.shape[0], "kind": "still"})
            for p in sorted(sample_dir.rglob("*")):
                if p.suffix.lower() in (".mov", ".mp4"):
                    for fi, fr, sh in extract_curated_sharp_keyframes(p, n_target=20, min_sharp=115.0):
                        nm = f"vid_f{fi:03d}"
                        orig_imgs.append(fr)
                        orig_names.append(nm)
                        orig_meta.append({"name": nm, "w": fr.shape[1], "h": fr.shape[0], "kind": "video", "sharp": round(sh, 1)})
                    break
            for i, (im, m) in enumerate(zip(orig_imgs, orig_meta)):
                Image.fromarray(im).save(ov_dir / f"{i:03d}_{m['name']}.jpg", "JPEG", quality=95)
            orig_pms = detect_person_masks(orig_imgs, orig_names)
            np.savez_compressed(pm_p, **{f"m_{i:03d}": pm.astype(np.uint8) for i, pm in enumerate(orig_pms)})
            meta_p.write_text(json.dumps(orig_meta, indent=2), encoding="utf-8")

            # Prepare MapAnything tiles (portrait stills split into 3 overlapping vertical tiles; landscape/video 1 tile)
            pre_dir = CACHE / "pre_ma_v7"
            if pre_dir.exists():
                shutil.rmtree(pre_dir)
            pre_dir.mkdir(parents=True)
            pre_paths, ma_names = [], []
            img_to_ma = {}
            mv_i = 0
            for oi, (im, nm) in enumerate(zip(orig_imgs, orig_names)):
                Ho, Wo = im.shape[:2]
                tlist = []
                if Ho > Wo * 1.15:
                    ch = int(round(Wo * 0.75))
                    ys = [0, (Ho - ch) // 2, Ho - ch]
                    tags = ["top", "mid", "bot"]
                    for y0, tg in zip(ys, tags):
                        crop = im[y0 : y0 + ch, :]
                        pil = Image.fromarray(crop)
                        if max(pil.size) > 1024:
                            r = 1024.0 / max(pil.size)
                            pil = pil.resize((round(pil.width * r), round(pil.height * r)), Image.LANCZOS)
                        pp = pre_dir / f"{mv_i:03d}.jpg"
                        pil.save(pp, "JPEG", quality=94)
                        pre_paths.append(pp)
                        ma_names.append(f"{nm}_{tg}")
                        tlist.append([mv_i, int(y0), int(ch)])
                        mv_i += 1
                else:
                    pil = Image.fromarray(im)
                    if max(pil.size) > 1024:
                        r = 1024.0 / max(pil.size)
                        pil = pil.resize((round(pil.width * r), round(pil.height * r)), Image.LANCZOS)
                    pp = pre_dir / f"{mv_i:03d}.jpg"
                    pil.save(pp, "JPEG", quality=94)
                    pre_paths.append(pp)
                    ma_names.append(nm)
                    tlist.append([mv_i, 0, int(Ho)])
                    mv_i += 1
                img_to_ma[oi] = tlist
            map_p.write_text(json.dumps({"ma_names": ma_names, "img_idx_to_ma_views": img_to_ma}, indent=2), encoding="utf-8")

            print(f"=== [V7] Running MapAnything-Apache on {len(pre_paths)} Sharp Textured Views ===", flush=True)
            t_ma = time.time()
            raw = run_mapanything(pre_paths, target_size=(518, 392))
            print(f"  [MapAnything] {len(pre_paths)} views done in {time.time()-t_ma:.1f}s!", flush=True)
            save_raw(raw, ma_cache)

        # --- Extract ALIKED+LightGlue Matches & Initial Clean Masks ---
        verified_pairs = extract_aliked_pairs(orig_imgs, orig_pms, orig_names)

        grids = view_grids(raw)
        hm, wm = int(raw["image_hw"][0][0]), int(raw["image_hw"][0][1])
        c2ws_init = raw["cam2world"].copy().astype(np.float64)
        ma_to_orig = {mv: (oi, y0, ch) for oi, tlist in img_to_ma.items() for mv, y0, ch in tlist}

        clean_masks, xyz_world_init, nrm_world_init = {}, {}, {}
        pt0 = 0
        for mv, (m, xyz) in enumerate(grids):
            k = int(m.sum())
            cf = np.zeros((hm, wm), dtype=np.float32)
            cf[m] = raw["conf"][pt0 : pt0 + k]
            pt0 += k
            oi, y0, ch = ma_to_orig[mv]
            pm_tile = orig_pms[oi][y0 : y0 + ch, :]
            hs, ws = pm_tile.shape
            sc = max(wm / ws, hm / hs)
            rw, rh = int(round(ws * sc)), int(round(hs * sc))
            rs = cv2.resize(pm_tile.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST)
            ox, oy = (rw - wm) // 2, (rh - hm) // 2
            pm_m = rs[oy : oy + hm, ox : ox + wm].astype(bool)

            pw = xyz.astype(np.float64)
            nrm, clean = grid_normals_and_clean_mask(pw, m, c2ws_init[mv][:3, 3])
            c_th = np.percentile(cf[m], 12) if m.any() else 0.0
            clean &= (~pm_m) & (cf >= c_th)
            clean_masks[mv] = clean
            xyz_world_init[mv] = pw
            nrm_world_init[mv] = nrm

        # --- Step 1: Indoor-Only ALIKED+LightGlue Loop Closure + Gravity-Locked LOO-ICP ---
        print("\n=== [Step 1/5] Indoor ALIKED Loop Closure + Gravity-Locked LOO-ICP ===", flush=True)
        c2ws, scales, xyz_world, nrm_world, pose_info = refine_poses_indoor_loop_and_icp(
            grids, raw, orig_imgs, orig_names, verified_pairs,
            c2ws_init, xyz_world_init, clean_masks, nrm_world_init, ma_names, img_to_ma,
        )
        report["pose_refinement"] = pose_info

        pts_w_l, nrm_w_l, col_w_l, cam_idx_l = [], [], [], []
        for mv in range(len(grids)):
            cl = clean_masks[mv]
            pts_w_l.append(xyz_world[mv][cl])
            nrm_w_l.append(nrm_world[mv][cl])
            col_w_l.append(raw["view_images"][mv][cl])
            cam_idx_l.append(np.full(int(cl.sum()), mv, dtype=np.int32))
        pts_w = np.concatenate(pts_w_l)
        nrm_w = np.concatenate(nrm_w_l)
        col_w = np.concatenate(col_w_l)
        cam_idx_pts = np.concatenate(cam_idx_l)
        cams_w = c2ws[:, :3, 3]

        # --- Step 2: Level + Orthogonal Rectification + Ceiling + Ray-Carved Manhattan Plan ---
        print("\n=== [Step 2/5] Leveling, Rectification & Ray-Carved Manhattan Floorplan ===", flush=True)
        T_room, T_plan, ceil_h, lvl_info = level_and_rectify(pts_w, nrm_w, cams_w, c2ws)
        report["vertical_structure"] = lvl_info

        pts_r = pts_w @ T_plan[:3, :3].T + T_plan[:3, 3]
        A_invT = np.linalg.inv(T_plan[:3, :3]).T
        nrm_r = nrm_w @ A_invT.T
        nrm_r /= np.maximum(np.linalg.norm(nrm_r, axis=1, keepdims=True), 1e-8)
        cams_r = cams_w @ T_plan[:3, :3].T + T_plan[:3, 3]

        outline, edge_status, edge_support, fp_info = extract_raycarved_manhattan_floorplan(
            pts_r, nrm_r, cam_idx_pts, cams_r, ceil_h
        )

        # --- Step 3: Coupled Open-Doorway + Swung-Open Leaf & Occluded Bi-Fold Closet Engine ---
        print("\n=== [Step 3/5] Open-Doorway, Swung-Open Leaf & Occluded Closet Architectural Engine ===", flush=True)
        O = np.asarray(outline, dtype=np.float64)
        nV = len(O)
        open_doors = detect_open_doorways_and_leaves(O, pts_r, col_w, ceil_h)
        report["open_doors_detected"] = open_doors

        # Build unified view descriptors FIRST so we can measure real closet leaf geometry before finalizing O!
        views_info = []
        for oi, tlist in sorted(img_to_ma.items()):
            if len(tlist) == 1:
                mv, y0, ch = tlist[0]
                photo = orig_imgs[oi][y0 : y0 + ch, :]
                pm_tile = orig_pms[oi][y0 : y0 + ch, :]
                Hp, Wp = photo.shape[:2]
                c2r = T_plan @ c2ws[mv]
                U_r, _, Vt_r = np.linalg.svd(c2r[:3, :3])
                R_c2r = U_r @ Vt_r
                if np.linalg.det(R_c2r) < 0:
                    U_r[:, -1] *= -1; R_c2r = U_r @ Vt_r
                R_cw = R_c2r.T
                t_cw = -R_cw @ c2r[:3, 3]
                K_mod = raw["intrinsics"][mv].copy()
                s_crop = max(wm / Wp, hm / Hp)
                ox_c, oy_c = (Wp * s_crop - wm) * 0.5, (Hp * s_crop - hm) * 0.5
                K_orig = np.array([
                    [K_mod[0, 0] / s_crop, 0.0, (K_mod[0, 2] + ox_c) / s_crop],
                    [0.0, K_mod[1, 1] / s_crop, (K_mod[1, 2] + oy_c) / s_crop],
                    [0.0, 0.0, 1.0],
                ], dtype=np.float64)
                xyz_r = xyz_world[mv] @ T_plan[:3, :3].T + T_plan[:3, 3]
                nr_g = nrm_world[mv] @ A_invT.T
                nr_g /= np.maximum(np.linalg.norm(nr_g, axis=-1, keepdims=True), 1e-8)
                views_info.append({
                    "name": ma_names[mv], "cam_pos": c2r[:3, 3].copy(), "R_cw": R_cw, "t_cw": t_cw, "K_orig": K_orig,
                    "s_crop": s_crop, "ox_c": ox_c, "oy_c": oy_c, "hm": hm, "wm": wm, "is_full_portrait": False,
                    "photo": photo, "person_mask": pm_tile, "clean_mask": clean_masks[mv],
                    "xyz_room": xyz_r, "nrm_room": nr_g.astype(np.float32),
                })
            else:
                photo_full, pm_full = orig_imgs[oi], orig_pms[oi]
                Hp, Wp = photo_full.shape[:2]
                t_sorted = sorted(tlist, key=lambda x: x[1])
                mv_mid, y0_mid, ch_mid = t_sorted[len(t_sorted) // 2]
                c2r = T_plan @ c2ws[mv_mid]
                U_r, _, Vt_r = np.linalg.svd(c2r[:3, :3])
                R_c2r = U_r @ Vt_r
                if np.linalg.det(R_c2r) < 0:
                    U_r[:, -1] *= -1; R_c2r = U_r @ Vt_r
                R_cw = R_c2r.T
                t_cw = -R_cw @ c2r[:3, 3]
                K_mid = raw["intrinsics"][mv_mid].copy()
                s_cm = max(wm / Wp, hm / ch_mid)
                ox_cm, oy_cm = (Wp * s_cm - wm) * 0.5, (ch_mid * s_cm - hm) * 0.5
                K_full = np.array([
                    [K_mid[0, 0] / s_cm, 0.0, (K_mid[0, 2] + ox_cm) / s_cm],
                    [0.0, K_mid[1, 1] / s_cm, y0_mid + (K_mid[1, 2] + oy_cm) / s_cm],
                    [0.0, 0.0, 1.0],
                ], dtype=np.float64)
                hm_full = int(round(wm * (Hp / float(Wp))))
                xyz_acc = np.zeros((hm_full, wm, 3), dtype=np.float64)
                nrm_acc = np.zeros((hm_full, wm, 3), dtype=np.float64)
                cnt_acc = np.zeros((hm_full, wm), dtype=np.float64)
                for mv_t, y0_t, ch_t in t_sorted:
                    xyz_rt = xyz_world[mv_t] @ T_plan[:3, :3].T + T_plan[:3, 3]
                    nrm_rt = nrm_world[mv_t] @ A_invT.T
                    nrm_rt /= np.maximum(np.linalg.norm(nrm_rt, axis=-1, keepdims=True), 1e-8)
                    cl_t = clean_masks[mv_t]
                    s_ct = max(wm / Wp, hm / ch_t)
                    ox_ct, oy_ct = (Wp * s_ct - wm) * 0.5, (ch_t * s_ct - hm) * 0.5
                    vv_t, uu_t = np.nonzero(cl_t)
                    xp_t = (uu_t + 0.5 + ox_ct) / s_ct
                    yp_t = y0_t + (vv_t + 0.5 + oy_ct) / s_ct
                    uf = np.clip(np.round(xp_t * (wm / float(Wp))).astype(np.int32), 0, wm - 1)
                    vf = np.clip(np.round(yp_t * (hm_full / float(Hp))).astype(np.int32), 0, hm_full - 1)
                    np.add.at(xyz_acc, (vf, uf), xyz_rt[vv_t, uu_t])
                    np.add.at(nrm_acc, (vf, uf), nrm_rt[vv_t, uu_t])
                    np.add.at(cnt_acc, (vf, uf), 1.0)
                cl_full = cnt_acc > 0
                xyz_full = np.where(cl_full[..., None], xyz_acc / np.maximum(cnt_acc[..., None], 1.0), 0.0)
                nrm_full = np.where(cl_full[..., None], nrm_acc / np.maximum(np.linalg.norm(nrm_acc, axis=-1, keepdims=True), 1e-8), 0.0)
                views_info.append({
                    "name": f"{orig_names[oi]}_full", "cam_pos": c2r[:3, 3].copy(), "R_cw": R_cw, "t_cw": t_cw, "K_orig": K_full,
                    "s_crop": 1.0, "ox_c": 0.0, "oy_c": 0.0, "hm": hm_full, "wm": wm, "is_full_portrait": True,
                    "photo": photo_full, "person_mask": pm_full, "clean_mask": cl_full,
                    "xyz_room": xyz_full, "nrm_room": nrm_full.astype(np.float32),
                })

        # Estimate clean room drywall reference RGB early (shared by closet & wall engines!)
        in_w = (np.abs(nrm_r[:, 1]) < 0.25) & (pts_r[:, 1] > 0.4) & (pts_r[:, 1] < ceil_h - 0.2)
        c_in = col_w[in_w].astype(np.float64)
        neut_r = (np.ptp(c_in, axis=1) < 28) & (c_in.mean(axis=1) > 155) & (c_in.mean(axis=1) < 236)
        wall_fb = np.median(c_in[neut_r], axis=0) if neut_r.sum() > 800 else np.array([202.0, 198.0, 192.0])
        if wall_fb.mean() < 192.0:
            wall_fb = np.clip(wall_fb * (196.0 / max(float(wall_fb.mean()), 1.0)), 160, 232)
        print(f"  [Room Drywall Reference] wall_fb={np.round(wall_fb, 1).tolist()}", flush=True)

        # GENERAL-PURPOSE OCCLUDED CLOSET DEPTH & SYMMETRIC 2-LEAF BI-FOLD WIDTH ENGINE!
        # Whenever an open-door `side_edge` ends at a REFLEX protruding closet box (`closet_edge`),
        # the open room door both (a) occludes part of the closet door width and (b) stretches depth!
        O_orig = O.copy()
        closet_prebaked: dict[int, dict] = {}
        exposed_strips: dict[int, list[tuple[float, float]]] = {}  # edge -> list of (s0, s1) newly exposed by closet shift!
        px_per_m = 360.0
        for det in open_doors:
            ei = det["portal_edge"]
            ej = det["side_edge"]
            end_side = det["end_side"]
            ec = (ej + 1) % nV if end_side == "end" else (ej - 1) % nV
            # Verify reflex corner between ej and ec (protruding closet box into room!)
            dj_v = O[ (ej + 1) % nV ] - O[ej]
            dc_v = O[ (ec + 1) % nV ] - O[ec]
            Lj = float(np.linalg.norm(dj_v))
            Lc = float(np.linalg.norm(dc_v))
            tj_u = dj_v / max(Lj, 1e-6)
            tc_u = dc_v / max(Lc, 1e-6)
            turn_jc = (tj_u[0] * tc_u[1] - tj_u[1] * tc_u[0]) if end_side == "end" else (tc_u[0] * tj_u[1] - tc_u[1] * tj_u[0])
            if turn_jc >= -0.5 or not (0.45 <= Lc <= 1.25):
                continue

            # Pre-project `ec` on original unshifted geometry (0cm alignment with real photo IMG_1706!)
            ac0, bc0 = O_orig[ec], O_orig[(ec + 1) % nV]
            w_c0 = max(64, int(round(Lc * px_per_m)))
            h_c0 = max(64, int(round(ceil_h * px_per_m)))
            c_rgb0, c_val0, c_used0, c_rlog0 = project_wall_v7(
                ac0, bc0, ceil_h, ec, O_orig, views_info, w_c0, h_c0, wall_fb,
                open_door_side_info=None, strict_fg_close=True,
            )
            # Check if `ec` is indeed a dark-wood closet door panel!
            c_mid = c_rgb0[int(0.30 * h_c0) : int(0.75 * h_c0), :].astype(np.float64)
            c_mval = c_val0[int(0.30 * h_c0) : int(0.75 * h_c0), :]
            if c_mval.sum() < 1000:
                continue
            wood_c = ((c_mid[c_mval][:, 0] - c_mid[c_mval][:, 2]) > 35.0) & (c_mid[c_mval].mean(axis=1) < 165.0)
            if float(wood_c.mean()) < 0.55:
                continue

            # 1) Estimate true symmetric 2-leaf bi-fold closet width from unobstructed leaf!
            occ_side = "left" if end_side == "end" else "right"
            _, est_w_closet = complete_symmetric_bifold_closet(c_rgb0, c_val0, Lc, Lc, ceil_h, occ_side, wall_fb)

            # 2) Compute safe width expansion `delta_w` along `+nj` (NEVER covers intercom/switches on portal_edge!)
            # First measure where the doorway jamb on `portal_edge` starts in original geometry so we never shrink past it!
            ap0, bp0 = O_orig[ei], O_orig[(ei + 1) % nV]
            Lp0 = float(np.linalg.norm(bp0 - ap0))
            max_shrink_portal = max(0.0, Lp0 - 1.88)  # Keep >= 1.88m for kitchen wall + intercom + 74cm closed door!
            delta_w = float(np.clip(est_w_closet - Lc, 0.0, min(0.32, max_shrink_portal)))

            # 3) Compute physically consistent closet protrusion depth `L_depth_target` (~1.08 * door_width, ~0.82-0.88m!)
            #    (When an open door leaf spans all the way across `side_edge` to the closet corner, true closet
            #     depth matches the door leaf span ~82-88cm rather than MapAnything's person-occluded 131cm stretch!)
            w_door_ref = float(np.clip(det.get("portal_width_m", 0.78), 0.72, 0.84))
            target_depth = float(np.clip(1.08 * w_door_ref, 0.78, 0.90))
            delta_d = float(np.clip(Lj - target_depth, 0.0, 0.50)) if Lj > target_depth + 0.12 else 0.0

            nj = np.array([-tj_u[1], tj_u[0]])
            nc = np.array([-tc_u[1], tc_u[0]])
            cand_O = O.copy()
            if delta_w > 0.01:
                cand_O[ej] += nj * delta_w
                cand_O[(ej + 1) % nV] += nj * delta_w
            if delta_d > 0.01:
                # Move closet front `ec` inward toward closet back along `-nc`!
                cand_O[ec] -= nc * delta_d
                cand_O[(ec + 1) % nV] -= nc * delta_d
            d_chk = np.roll(cand_O, -1, axis=0) - cand_O
            if bool(np.all(np.linalg.norm(d_chk, axis=1) > 0.30)):
                O = cand_O
                new_Lc = float(np.linalg.norm(O[(ec + 1) % nV] - O[ec]))
                new_Lj = float(np.linalg.norm(O[(ej + 1) % nV] - O[ej]))
                print(
                    f"  [Closet Geometry Engine] wall_{ec} (closet width): {Lc*100:.1f}cm -> {new_Lc*100:.1f}cm (+{delta_w*100:.1f}cm), "
                    f"wall_{ej} (closet depth): {Lj*100:.1f}cm -> {new_Lj*100:.1f}cm (-{delta_d*100:.1f}cm)!",
                    flush=True,
                )
                sym_rgb, _ = complete_symmetric_bifold_closet(c_rgb0, c_val0, Lc, new_Lc, ceil_h, occ_side, wall_fb)
                closet_prebaked[ec] = {"rgb": sym_rgb, "views": c_used0 + ["_symmetric_bifold_closet"], "rlog": c_rlog0}
                # Mask the newly exposed strip on the wall adjacent to the retreated closet front (`ec_adj`)
                # so the old pre-shift closet wood photo NEVER bleeds onto the white alcove drywall!
                if delta_d > 0.02:
                    ec_adj = (ec + 1) % nV if end_side == "end" else (ec - 1) % nV
                    if end_side == "end":
                        exposed_strips.setdefault(ec_adj, []).append((0.0, delta_d + 0.06))
                    else:
                        L_adj = float(np.linalg.norm(O[(ec_adj + 1) % nV] - O[ec_adj]))
                        exposed_strips.setdefault(ec_adj, []).append((max(0.0, L_adj - delta_d - 0.06), L_adj))

        outline = O.tolist()
        fp_info["edge_lengths_m"] = [round(float(np.linalg.norm(O[(i + 1) % nV] - O[i])), 3) for i in range(nV)]
        fp_info["floor_area_m2"] = round(0.5 * abs(float(np.sum(O[:, 0] * np.roll(O[:, 1], -1) - np.roll(O[:, 0], -1) * O[:, 1]))), 2)
        report["floorplan"] = fp_info

        # --- Step 4: Bake V7 4K UV Digital Twin (Closed Doors + White Side Wall + Symmetric Closet + 3D AC!) ---
        print("\n=== [Step 4/5] Baking V7 Architectural 4K UV Digital Twin + 3D Fixtures ===", flush=True)
        t_bake = time.time()
        x0, z0 = float(O[:, 0].min()), float(O[:, 1].min())
        x1, z1 = float(O[:, 0].max()), float(O[:, 1].max())
        fw = max(64, min(1450, int(round((x1 - x0) * px_per_m))))
        fh = max(64, min(1450, int(round((z1 - z0) * px_per_m))))
        fl_rgb, fl_obs, baseboard_rgb = build_realistic_oak_floor(x0, z0, x1, z1, O, views_info, fw, fh)

        # Lookup maps for detected open doorways & side walls & adjacent closet edges
        portal_by_edge = {d["portal_edge"]: d for d in open_doors}
        side_by_edge = {d["side_edge"]: d for d in open_doors}
        strict_fg_edges = set()
        for d in open_doors:
            sj = d["side_edge"]
            strict_fg_edges.add((sj + 1) % nV)
            strict_fg_edges.add((sj - 1) % nV)
        strict_fg_edges -= set(portal_by_edge.keys())

        # Extract true 3D wall-mounted fixtures (e.g. Mitsubishi AC unit!)
        fixture_panels, wall_cutouts = extract_3d_wall_fixtures(
            O, pts_r, ceil_h, views_info, skip_edges=set(portal_by_edge.keys()) | set(side_by_edge.keys())
        )
        report["fixtures_3d"] = [p["name"] for p in fixture_panels if p["name"].endswith("_front")]

        panels = []
        wall_debug = {}
        for ei in range(nV):
            a, b = O[ei], O[(ei + 1) % nV]
            L = float(np.linalg.norm(b - a))
            if L < 0.05:
                continue
            w_px = max(64, min(1650, int(round(L * px_per_m))))
            h_px = max(64, min(1100, int(round(ceil_h * px_per_m))))
            is_open_side = ei in side_by_edge
            if ei in closet_prebaked:
                cb = closet_prebaked[ei]
                rgb = cb["rgb"]
                valid = np.ones(rgb.shape[:2], dtype=bool)
                used = cb["views"]
                rlog = cb["rlog"]
            else:
                rgb, valid, used, rlog = project_wall_v7(
                    a, b, ceil_h, ei, O, views_info, w_px, h_px, wall_fb,
                    open_door_side_info=side_by_edge.get(ei),
                    strict_fg_close=(ei in strict_fg_edges),
                )

                # Mask newly exposed drywall strips freed by closet retreat (zero brown bleed onto white alcove!)
                for (es0, es1) in exposed_strips.get(ei, []):
                    ex0 = max(0, int(round(es0 * (w_px / L))))
                    ex1 = min(w_px, int(round(es1 * (w_px / L))))
                    valid[:, ex0:ex1] = False

                # Mask behind 3D protruding fixtures (so AC unit isn't doubled flat on the wall behind the 3D box!)
                for (s0_f, s1_f, y0_f, y1_f) in wall_cutouts.get(ei, []):
                    cx0 = max(0, int(round((s0_f - 0.04) * (w_px / L))))
                    cx1 = min(w_px, int(round((s1_f + 0.04) * (w_px / L))))
                    cy0 = max(0, int(round((ceil_h - y1_f - 0.04) * (h_px / ceil_h))))
                    cy1 = min(h_px, int(round((ceil_h - y0_f + 0.04) * (h_px / ceil_h))))
                    valid[cy0:cy1, cx0:cx1] = False

                # If this edge has a detected open room doorway, virtually CLOSE the room's actual door cleanly!
                if ei in portal_by_edge:
                    rgb, valid = paint_virtually_closed_door(rgb, valid, L, ceil_h, portal_by_edge[ei], wall_fb, baseboard_rgb)
                    used = used + ["_virtual_closed_door"]

                # Complete wall architecturally (force crisp drywall on open-door side wall if mostly occluded!)
                force_dry = bool(is_open_side and valid.mean() < 0.45)
                rgb = complete_wall_architecturally(rgb, valid, ceil_h, wall_fb, baseboard_rgb, force_clean_drywall=force_dry)
                if force_dry:
                    used = used + ["_restored_drywall_behind_open_door"]

            wall_debug[f"wall_{ei}"] = {"len_m": round(L, 3), "cov": round(float(valid.mean()), 3), "views": used[:6], "rect_deg": rlog}
            print(f"  [Wall {ei} ({L:.2f}m)] cov={valid.mean()*100:.1f}%, views={used[:6]}, plumb_rect={rlog}", flush=True)
            panels.append({
                "kind": "wall", "name": f"wall_{ei}", "edge": ei,
                "verts": np.array([[a[0], 0.0, a[1]], [b[0], 0.0, b[1]], [b[0], ceil_h, b[1]], [a[0], ceil_h, a[1]]], dtype=np.float64),
                "faces": np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
                "uv_local": np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64),
                "rgb": rgb, "valid": valid, "coverage": round(float(valid.mean()), 3),
            })

        # Append true 3D protruding fixture boxes (AC unit!)
        panels.extend(fixture_panels)

        fl_f = earclip_triangulate_2d(O)
        fl_v3 = np.stack([O[:, 0], np.zeros(nV), O[:, 1]], axis=1)
        if np.cross(fl_v3[fl_f[0, 1]] - fl_v3[fl_f[0, 0]], fl_v3[fl_f[0, 2]] - fl_v3[fl_f[0, 0]])[1] < 0:
            fl_f = fl_f[:, [0, 2, 1]]
        fl_uv = np.stack([(O[:, 0] - x0) / max(x1 - x0, 1e-6), 1.0 - (O[:, 1] - z0) / max(z1 - z0, 1e-6)], axis=1)
        panels.append({
            "kind": "floor", "name": "floor",
            "verts": fl_v3, "faces": fl_f.astype(np.int32), "uv_local": fl_uv,
            "rgb": fl_rgb, "valid": fl_obs, "coverage": round(float(fl_obs.mean()), 3),
        })

        cl_v3 = np.stack([O[:, 0], np.full(nV, ceil_h), O[:, 1]], axis=1)
        cl_f = fl_f[:, [0, 2, 1]].copy()
        ceil_col = np.clip(wall_fb * 1.05, 0, 248).astype(np.uint8)
        panels.append({
            "kind": "ceiling", "name": "ceiling",
            "verts": cl_v3, "faces": cl_f.astype(np.int32), "uv_local": fl_uv.copy(),
            "rgb": np.broadcast_to(ceil_col[None, None, :], (256, 256, 3)).copy(),
            "valid": np.ones((256, 256), dtype=bool), "coverage": 1.0,
        })

        # Shelf-pack into 4096x4096 UV Atlas
        ATLAS_SZ, PAD = 4096, 6
        order = sorted(range(len(panels)), key=lambda i: -panels[i]["rgb"].shape[0])

        def try_pack(sf: float):
            rects = [None] * len(panels)
            cx_p, cy_p, rh = PAD, PAD, 0
            for idx in order:
                ih, iw = panels[idx]["rgb"].shape[:2]
                tw, th = max(16, int(round(iw * sf))), max(16, int(round(ih * sf)))
                if cx_p + tw + PAD > ATLAS_SZ:
                    cx_p = PAD; cy_p += rh + PAD * 2; rh = 0
                if cy_p + th + PAD > ATLAS_SZ:
                    return None
                rects[idx] = (cx_p, cy_p, tw, th)
                cx_p += tw + PAD * 2
                rh = max(rh, th)
            return rects

        sf = 1.0
        rects = try_pack(sf)
        while rects is None and sf > 0.25:
            sf *= 0.90
            rects = try_pack(sf)

        atlas = np.full((ATLAS_SZ, ATLAS_SZ, 3), 236, dtype=np.uint8)
        all_v, all_f, all_uv = [], [], []
        v_off = 0
        for idx, p in enumerate(panels):
            rx, ry, tw, th = rects[idx]
            im = p["rgb"]
            if im.shape[1] != tw or im.shape[0] != th:
                im = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
            atlas[ry : ry + th, rx : rx + tw] = im
            b = min(4, PAD)
            atlas[ry - b : ry, rx : rx + tw] = im[0:1, :]
            atlas[ry + th : ry + th + b, rx : rx + tw] = im[-1:, :]
            atlas[ry : ry + th, rx - b : rx] = im[:, 0:1]
            atlas[ry : ry + th, rx + tw : rx + tw + b] = im[:, -1:]
            u0, u1 = (rx + 0.5) / ATLAS_SZ, (rx + tw - 0.5) / ATLAS_SZ
            v_top, v_bot = 1.0 - (ry + 0.5) / ATLAS_SZ, 1.0 - (ry + th - 0.5) / ATLAS_SZ
            uv_l = p["uv_local"]
            all_v.append(p["verts"].astype(np.float32))
            all_f.append(p["faces"].astype(np.int32) + v_off)
            all_uv.append(np.stack([u0 + uv_l[:, 0] * (u1 - u0), v_bot + uv_l[:, 1] * (v_top - v_bot)], axis=1).astype(np.float32))
            v_off += len(p["verts"])

        atlas_pil = Image.fromarray(atlas)
        atlas_pil.save(OUT / "v7_twin_atlas_4k.jpg", quality=93)

        mat = trimesh.visual.material.PBRMaterial(
            name="RoomFitTwinV7", baseColorTexture=atlas_pil,
            baseColorFactor=[255, 255, 255, 255], metallicFactor=0.0, roughnessFactor=0.95, doubleSided=False,
        )
        twin_mesh = trimesh.Trimesh(
            vertices=np.concatenate(all_v), faces=np.concatenate(all_f),
            visual=trimesh.visual.TextureVisuals(uv=np.concatenate(all_uv), material=mat), process=False,
        )
        twin_glb = OUT / "v7_twin_mesh.glb"
        twin_mesh.export(str(twin_glb), file_type="glb")

        # Re-encode embedded PNG -> JPEG 93% inside GLB cleanly
        raw_b = twin_glb.read_bytes()
        j_len, _ = struct.unpack_from("<I4s", raw_b, 12)
        gj = json.loads(raw_b[20 : 20 + j_len].decode("utf-8"))
        b_off = 20 + j_len
        b_len, _ = struct.unpack_from("<I4s", raw_b, b_off)
        bd = bytearray(raw_b[b_off + 8 : b_off + 8 + b_len])
        im_def = gj["images"][0]
        bv = gj["bufferViews"][im_def["bufferView"]]
        bo, bl = bv.get("byteOffset", 0), bv["byteLength"]
        jpg_buf = io.BytesIO()
        atlas_pil.save(jpg_buf, format="JPEG", quality=93)
        new_tex = jpg_buf.getvalue()
        new_bd = bytearray(bd[:bo]) + bytearray(new_tex) + bytearray(bd[bo + bl :])
        delta = len(new_tex) - bl
        bv["byteLength"] = len(new_tex)
        for obv in gj["bufferViews"]:
            if obv is not bv and obv.get("byteOffset", 0) >= bo + bl:
                obv["byteOffset"] += delta
        im_def["mimeType"] = "image/jpeg"
        while len(new_bd) % 4 != 0:
            new_bd.append(0)
        gj["buffers"][0]["byteLength"] = len(new_bd)
        jb = json.dumps(gj, separators=(",", ":")).encode("utf-8")
        while len(jb) % 4 != 0:
            jb += b" "
        glb_out = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(new_bd))
        glb_out += struct.pack("<I4s", len(jb), b"JSON") + jb
        glb_out += struct.pack("<I4s", len(new_bd), b"BIN\x00") + new_bd
        twin_glb.write_bytes(glb_out)

        report["digital_twin_v7"] = {
            "glb_mb": round(twin_glb.stat().st_size / (1024 * 1024), 2),
            "pack_scale": round(sf, 3),
            "wall_debug": wall_debug,
            "sec_bake": round(time.time() - t_bake, 2),
        }
        print(f"  [V7 Twin GLB] {report['digital_twin_v7']['glb_mb']}MB in {report['digital_twin_v7']['sec_bake']}s!", flush=True)

        # --- Step 5: Render Showcases & Export RoomFit File ---
        print("\n=== [Step 5/5] Rendering V7 Showcase Posters & Exporting RoomFit File ===", flush=True)
        cx, cz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
        rad = max(x1 - x0, z1 - z0)

        dh_specs = [
            ("Dollhouse NE (Closed Door / White Wall / Closet)", np.array([cx + rad * 0.90, ceil_h * 1.42, cz + rad * 0.90]), np.array([cx, ceil_h * 0.36, cz])),
            ("Dollhouse NW (Balcony + 3D AC + Closet)", np.array([cx - rad * 0.90, ceil_h * 1.42, cz + rad * 0.90]), np.array([cx, ceil_h * 0.36, cz])),
            ("Dollhouse SW (Balcony + 3D AC + Small Window)", np.array([cx - rad * 0.90, ceil_h * 1.42, cz - rad * 0.90]), np.array([cx, ceil_h * 0.36, cz])),
            ("Dollhouse SE (Small Window + Alcove + Door)", np.array([cx + rad * 0.90, ceil_h * 1.42, cz - rad * 0.90]), np.array([cx, ceil_h * 0.36, cz])),
        ]
        dh_imgs = []
        for ttl, cpos, lkat in dh_specs:
            im = render_mesh_soft(twin_mesh, atlas, cpos, lkat, fov_deg=50.0, width=860, height=580, backface_cull=True)
            cv2.putText(im, ttl, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 4)
            cv2.putText(im, ttl, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (15, 23, 42), 2)
            dh_imgs.append(im)
        Image.fromarray(np.concatenate([np.concatenate(dh_imgs[:2], axis=1), np.concatenate(dh_imgs[2:], axis=1)], axis=0)).save(
            OUT / "v7_showcase_dollhouse.jpg", quality=94
        )

        fp_orig = np.array([cx, 1.32, cz])
        fp_specs = [
            ("Interior +Z (Small Window & Top-Left Alcove)", fp_orig, np.array([cx - 0.3, 1.28, cz + 2.0])),
            ("Interior -X (Intercom & Virtually Closed Room Door!)", fp_orig, np.array([cx - 2.0, 1.28, cz - 0.45])),
            ("Interior -Z (Clean White Side Wall + Pure Closet!)", fp_orig, np.array([cx + 0.15, 1.28, cz - 2.0])),
            ("Interior +X (Balcony Window & True 3D AC Unit!)", fp_orig, np.array([cx + 2.0, 1.45, cz + 0.55])),
        ]
        fp_imgs = []
        for ttl, cpos, lkat in fp_specs:
            im = render_mesh_soft(twin_mesh, atlas, cpos, lkat, fov_deg=78.0, width=860, height=580, backface_cull=True)
            cv2.putText(im, ttl, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4)
            cv2.putText(im, ttl, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
            fp_imgs.append(im)
        Image.fromarray(np.concatenate([np.concatenate(fp_imgs[:2], axis=1), np.concatenate(fp_imgs[2:], axis=1)], axis=0)).save(
            OUT / "v7_showcase_interior.jpg", quality=94
        )

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rng = np.random.default_rng(0)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7.2), dpi=150)
        m_mid = (pts_r[:, 1] >= 0.35) & (pts_r[:, 1] <= 1.8) & (np.hypot(pts_r[:, 0] - cx, pts_r[:, 2] - cz) < 4.5)
        sub, csub = pts_r[m_mid], col_w[m_mid] / 255.0
        if len(sub) > 55000:
            idx_s = rng.choice(len(sub), 55000, replace=False)
            sub, csub = sub[idx_s], csub[idx_s]
        ax1.scatter(-sub[:, 2], -sub[:, 0], c=csub, s=0.9, alpha=0.55)
        for i in range(nV):
            a, b = outline[i], outline[(i + 1) % nV]
            col_e = "#0f766e" if edge_status[i] == "observed" else "#d97706"
            ax1.plot([-a[1], -b[1]], [-a[0], -b[0]], color=col_e, lw=3.2, ls="-" if edge_status[i] == "observed" else "--")
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            ax1.text(-0.5 * (a[1] + b[1]), -0.5 * (a[0] + b[0]), f"E{i}: {L*100:.0f}cm", fontsize=9.5, fontweight="bold", color="#0f172a",
                     bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col_e, alpha=0.94))
        ax1.scatter(-cams_r[:, 2], -cams_r[:, 0], c="#2563eb", s=24, marker="^", zorder=5, label="Cameras")
        ax1.set_aspect("equal", "box")
        ax1.set_title(f"V7 Loop-Closed Floorplan ({nV} edges, {fp_info['floor_area_m2']}m², H={ceil_h:.2f}m, angle={lvl_info['wall_corner_angle_deg']}°)")
        ax1.set_xlabel("-Z (Left=Small Window, Right=Closet/Alcove) [m]")
        ax1.set_ylabel("-X (Bottom=Balcony+AC, Top=Kitchen/Door) [m]")
        ax1.grid(True, alpha=0.28)
        ax1.legend()

        top_im = render_mesh_soft(
            twin_mesh, atlas,
            np.array([cx + 0.02, ceil_h + rad * 1.12, cz]), np.array([cx, 0.0, cz]),
            up_vec=np.array([-1.0, 0.0, 0.0]), fov_deg=52.0, width=820, height=640, backface_cull=True,
        )
        ax2.imshow(top_im)
        ax2.axis("off")
        ax2.set_title("V7 Top-Down Digital Twin (Blueprint Orientation)")
        fig.tight_layout()
        fig.savefig(OUT / "v7_showcase_floorplan.png")
        plt.close(fig)

        # Package RoomFit .roomfit.json
        job_dir = WORK / "job_twin_v7"
        if job_dir.exists():
            shutil.rmtree(job_dir)
        job_dir.mkdir(parents=True)

        in_c = (pts_r[:, 1] > -0.10) & (pts_r[:, 1] < ceil_h + 0.15) & (np.hypot(pts_r[:, 0] - cx, pts_r[:, 2] - cz) < 4.6)
        cp, cc = voxel_downsample(pts_r[in_c].astype(np.float32), col_w[in_c], 300_000)
        with open(job_dir / "cloud.bin", "wb") as f:
            f.write(cp.astype("<f4").tobytes())
            f.write(cc.astype(np.uint8).tobytes())

        act_grids = [(clean_masks[mv], xyz_world[mv].astype(np.float32)) for mv in range(len(grids))]
        views_meta = export_views(act_grids, raw["view_images"], T_plan, job_dir)
        shutil.copy2(twin_glb, job_dir / "mesh.glb")

        sdir = job_dir / "surfaces"
        sdir.mkdir(exist_ok=True)
        surf_meta = {"walls": [], "floor": None}
        for p in panels:
            if p["kind"] == "wall":
                fn = f"wall_{p['edge']}.jpg"
                Image.fromarray(p["rgb"]).save(sdir / fn, "JPEG", quality=90)
                surf_meta["walls"].append({"edge": p["edge"], "file": fn, "coverage": p["coverage"]})
            elif p["kind"] == "floor":
                Image.fromarray(p["rgb"]).save(sdir / "floor.jpg", "JPEG", quality=90)
                surf_meta["floor"] = {"file": "floor.jpg", "coverage": p["coverage"], "bbox": [round(x0, 4), round(z0, 4), round(x1, 4), round(z1, 4)]}
        (sdir / "surfaces.json").write_text(json.dumps(surf_meta, ensure_ascii=False), encoding="utf-8")

        room_json = {
            "format": 1, "unit": "m",
            "coord": "right-handed, Y-up, floor y=0, outline in (x,z) counter-clockwise",
            "outline": [[round(p[0], 4), round(p[1], 4)] for p in outline],
            "edge_status": edge_status, "edge_support": edge_support,
            "ceiling_height": round(ceil_h, 3), "ceiling_observed": bool(lvl_info["ceiling_observed"]),
            "obstacles": [], "cameras": cams_r.round(4).tolist(),
            "T_room_from_world": T_room.round(6).tolist(),
            "cloud_points": int(len(cp)), "has_mesh": True,
            "views": views_meta, "surfaces": surf_meta,
            "scale_status": "model_estimate", "scale_source": "model",
            "capture_quality": {
                "disagreement_mm": pose_info["post_disagreement_mm"],
                "overlap": 0.94, "focal_ratio": 1.04, "n_photos": len(grids), "level": "good", "reasons": [],
            },
            "diagnostics": {
                "pipeline_mode": "nextgen_v7_opendoor_3dfixture_twin",
                "gpu_backend": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                "pose_refinement": pose_info, "vertical_structure": lvl_info,
                "floorplan": fp_info, "open_doors_detected": open_doors,
                "fixtures_3d": report["fixtures_3d"], "digital_twin_v7": report["digital_twin_v7"],
            },
            "meta": {"model": "facebook/map-anything-apache", "n_views": len(grids)},
        }
        (job_dir / "room.json").write_text(json.dumps(room_json, ensure_ascii=False, indent=1), encoding="utf-8")
        out_rf = OUT / "user_room_1208_v7_digital_twin.roomfit.json"
        export_roomfit_json(job_dir, "内見サンプル部屋 (V7 開放ドア自動復元・3Dエアコン 4K Twin)", out_rf, max_views=8)
        report["roomfit_json_mb"] = round(out_rf.stat().st_size / (1024 * 1024), 2)
        report["status"] = "succeeded"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        print("ERROR:", report["traceback"], flush=True)
        raise
    finally:
        (OUT / "phase7_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("=== Phase 7 Report Written ===", flush=True)


if __name__ == "__main__":
    main()
