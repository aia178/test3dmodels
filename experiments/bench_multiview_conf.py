"""Experiment 1: Zero-cost MapAnything levers benchmark (runs in server/.venv).

Part 1A: Exact `compute_multiview_depth_confidence` (`use_multiview_confidence=True` in MapAnything.infer)
  vs default learned confidence (`use_multiview_confidence=False`) on:
  - `experiments/out/home_1012` (13 real photos): 4 tape-measured items, ceiling height, wall-wall angle,
    wall/floor RMS planarity (outlier cleanliness), point retention.
  - `experiments/out/tum_room_half16` & `tum_half16_pose` (16 TUM frames): cross-view error, per-view spread,
    outlier tail (p90 cm).

Part 1B: Radial-undistorted TUM (`tum_half16`) + undistorted `K` (and `ray_directions` check)
  vs distorted TUM + pinhole `K` (`decision.tsv` #8) vs photo-only baseline (`tum_room_half16`).

Usage:
  server\\.venv\\Scripts\\python.exe experiments/bench_multiview_conf.py [mvconf|undist_k|all]
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OUT_ROOT = EXP / "out" / "sota_bench" / "exp1_mapanything"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(EXP))

from mapanything.utils.multiview_confidence import compute_multiview_depth_confidence  # noqa: E402
from roomfit.arcore_import import quat_to_rot  # noqa: E402
from roomfit.reconstruct import load_raw, run_mapanything, save_raw  # noqa: E402
from roomfit.structure import StructureError, build_room_structure  # noqa: E402
from roomfit.worker import capture_quality, view_grids  # noqa: E402
from tum_eval import associate, model_grid_to_source, pick_evenly, read_list, sample_nearest  # noqa: E402

TUM_FX, TUM_FY, TUM_CX, TUM_CY = 517.3, 516.5, 318.6, 255.3
TUM_DIST = np.array([0.262383, -0.953104, -0.005358, 0.002628, 1.163314], dtype=np.float64)
TUM_K = np.array([[TUM_FX, 0.0, TUM_CX], [0.0, TUM_FY, TUM_CY], [0.0, 0.0, 1.0]], dtype=np.float64)


def compute_mv_conf_for_raw(raw: dict, abs_thresh: float = 0.02, rel_thresh: float = 0.02) -> np.ndarray:
    """Compute exact MapAnything `use_multiview_confidence=True` confidence values for saved raw.npz."""
    has_bits = "valid_bits" in raw
    if has_bits:
        grids = view_grids(raw)
    else:
        pts_all = raw["points"].astype(np.float64)
        ci = raw["cam_index"]
        grids = []
        pixel_idx = []
        for v, (h, w) in enumerate(raw["image_hw"]):
            h, w = int(h), int(w)
            p = pts_all[ci == v]
            T = raw["cam2world"][v]
            K = raw["intrinsics"][v]
            pc = (p - T[:3, 3]) @ T[:3, :3]
            u = np.clip(np.round(K[0, 0] * pc[:, 0] / np.maximum(pc[:, 2], 1e-6) + K[0, 2] - 0.5).astype(int), 0, w - 1)
            vv = np.clip(np.round(K[1, 1] * pc[:, 1] / np.maximum(pc[:, 2], 1e-6) + K[1, 2] - 0.5).astype(int), 0, h - 1)
            mask = np.zeros((h, w), dtype=bool)
            xyz = np.full((h, w, 3), np.nan, dtype=np.float64)
            mask[vv, u] = True
            xyz[vv, u] = p
            grids.append((mask, xyz))
            pixel_idx.append((vv, u))

    depth_z_list, intr_list, pose_list, mask_list = [], [], [], []
    for v, (m, xyz) in enumerate(grids):
        T = raw["cam2world"][v]
        pc = (xyz.astype(np.float64) - T[:3, 3]) @ T[:3, :3]
        z = np.where(m & np.isfinite(pc[..., 2]) & (pc[..., 2] > 0.05), pc[..., 2], 0.0).astype(np.float32)
        depth_z_list.append(torch.from_numpy(z)[None, ..., None])
        intr_list.append(torch.from_numpy(raw["intrinsics"][v].astype(np.float32))[None])
        pose_list.append(torch.from_numpy(T.astype(np.float32))[None])
        mask_list.append(torch.from_numpy(m & (z > 0.05))[None])

    mv_confs = compute_multiview_depth_confidence(
        depth_z=depth_z_list,
        intrinsics=intr_list,
        camera_poses=pose_list,
        depth_assoc_abs_thresh=abs_thresh,
        depth_assoc_rel_thresh=rel_thresh,
        depth_masks=mask_list,
    )
    if has_bits:
        return np.concatenate([mv_confs[v][0].numpy().astype(np.float32)[m] for v, (m, _) in enumerate(grids)])
    out_conf = np.zeros(len(raw["points"]), dtype=np.float32)
    ci = raw["cam_index"]
    for v, (vv, u) in enumerate(pixel_idx):
        c = mv_confs[v][0].numpy().astype(np.float32)
        out_conf[ci == v] = c[vv, u]
    return out_conf


def wall_metrics_raw(points: np.ndarray, cam2world: np.ndarray) -> dict:
    up = -np.mean(cam2world[:, :3, 1], axis=0)
    up /= np.linalg.norm(up)
    y_ax = np.array([0.0, 1.0, 0.0])
    v = np.cross(up, y_ax); s = np.linalg.norm(v); c = float(up @ y_ax)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + vx + vx @ vx * ((1 - c) / max(s * s, 1e-12)) if s > 1e-8 else np.eye(3)
    P = points @ R.T
    P[:, 1] -= np.percentile(P[:, 1], 5)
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
    # Outlier fraction: points > 3cm off nearest of wall1/wall2/floor
    d1 = np.abs((W - in1.mean(0)) @ n1)
    d2 = np.abs((W - in2.mean(0)) @ n2)
    off_wall = float((np.minimum(d1, d2) > 0.03).mean())
    return {
        "n_pts": int(len(points)),
        "wall_wall_deg": ang(n1, n2),
        "wall1_rms_mm": round(r1 * 1000, 2),
        "wall2_rms_mm": round(r2 * 1000, 2),
        "floor_rms_mm": round(rf * 1000, 2),
        "wall_band_outlier_pct": round(off_wall * 100, 2),
    }


def eval_tum_raw(raw: dict, conf_keep_mask: np.ndarray | None, src: Path, pairs: list, gt_arr: np.ndarray,
                 undistorted: bool = False, K_undist: np.ndarray | None = None) -> dict:
    grids = view_grids(raw)
    if conf_keep_mask is not None:
        # Apply per-point mask back into grids
        pt0 = 0
        new_grids = []
        for m, xyz in grids:
            k = int(m.sum())
            sub_keep = conf_keep_mask[pt0:pt0 + k]
            pt0 += k
            m2 = m.copy()
            m2[m] = sub_keep
            xyz2 = xyz.copy()
            xyz2[~m2] = np.nan
            new_grids.append((m2, xyz2))
        grids = new_grids

    rng = np.random.default_rng(0)
    P_all, Q_all, V_all = [], [], []
    per_view_scale, all_r = [], []
    for v, ((mask, xyz), (t, _, dname)) in enumerate(zip(grids, pairs)):
        k = int(np.argmin(np.abs(gt_arr[:, 0] - t)))
        R_gt, tr_gt = quat_to_rot(gt_arr[k, 4:8]), gt_arr[k, 1:4]
        d_gt = np.asarray(Image.open(src / dname)).astype(np.float64) / 5000.0
        hs, ws = d_gt.shape
        hm, wm = xyz.shape[:2]
        xs, ys = model_grid_to_source(hm, wm, hs, ws)
        if undistorted and K_undist is not None:
            xn = (xs - K_undist[0, 2]) / K_undist[0, 0]
            yn = (ys - K_undist[1, 2]) / K_undist[1, 1]
            r2 = xn * xn + yn * yn
            k1, k2, p1, p2, k3 = TUM_DIST
            rad = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            xd = xn * rad + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
            yd = yn * rad + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
            xs_d = TUM_K[0, 0] * xd + TUM_K[0, 2]
            ys_d = TUM_K[1, 1] * yd + TUM_K[1, 2]
            inb = (xs_d >= 0) & (xs_d < ws) & (ys_d >= 0) & (ys_d < hs)
            z = np.where(inb, sample_nearest(d_gt, xs_d, ys_d), 0.0)
            Qc = np.stack([(xs_d - TUM_CX) / TUM_FX * z, (ys_d - TUM_CY) / TUM_FY * z, z], axis=-1)
        else:
            z = sample_nearest(d_gt, xs, ys)
            Qc = np.stack([(xs - TUM_CX) / TUM_FX * z, (ys - TUM_CY) / TUM_FY * z, z], axis=-1)

        ok = mask & (z > 0.3) & (z < 4.0) & np.isfinite(xyz).all(axis=-1)
        idx = np.argwhere(ok)
        if len(idx) < 500:
            continue
        sel = idx[rng.integers(0, len(idx), 3000)]
        P_all.append(xyz[sel[:, 0], sel[:, 1]].astype(np.float64))
        Q_all.append(Qc[sel[:, 0], sel[:, 1]] @ R_gt.T + tr_gt)
        V_all.append(np.full(len(sel), v))

        if len(idx) >= 2000:
            a = idx[rng.integers(0, len(idx), 40000)]
            b = idx[rng.integers(0, len(idx), 40000)]
            dp = np.linalg.norm(xyz[a[:, 0], a[:, 1]].astype(np.float64) - xyz[b[:, 0], b[:, 1]].astype(np.float64), axis=1)
            dq = np.linalg.norm(Qc[a[:, 0], a[:, 1]] - Qc[b[:, 0], b[:, 1]], axis=1)
            far = dq > 0.5
            if far.sum() > 200:
                r = dp[far] / dq[far]
                per_view_scale.append(float(np.median(r)))
                all_r.append(r)

    P, Q, V = np.concatenate(P_all), np.concatenate(Q_all), np.concatenate(V_all)
    i, j = rng.integers(0, len(P), 400000), rng.integers(0, len(P), 400000)
    dp = np.linalg.norm(P[i] - P[j], axis=1)
    dq = np.linalg.norm(Q[i] - Q[j], axis=1)
    same = V[i] == V[j]
    res = {"kept_pct": round(float(conf_keep_mask.mean() * 100), 1) if conf_keep_mask is not None else 100.0}
    for name, m in (
        ("same_>0.5m", same & (dq > 0.5)),
        ("cross_0.5-1.5m", ~same & (dq > 0.5) & (dq <= 1.5)),
        ("cross_1.5-3m", ~same & (dq > 1.5) & (dq <= 3.0)),
        ("cross_>3m", ~same & (dq > 3.0)),
    ):
        if m.sum() >= 500:
            r = dp[m] / dq[m]
            g = float(np.median(r))
            res[name] = {
                "error_pct": round((g - 1.0) * 100.0, 2),
                "abs_cm_med": round(float(np.median(np.abs(dp[m] - dq[m]))) * 100.0, 2),
                "p90_cm": round(float(np.percentile(np.abs(dp[m] - dq[m]), 90)) * 100.0, 2),
            }
    r_all = np.concatenate(all_r)
    g_sz = float(np.median(r_all))
    pv = np.array(per_view_scale)
    res["size"] = {
        "scale_err_pct": round((g_sz - 1.0) * 100.0, 2),
        "per_view_spread_pct": round(float((pv.max() - pv.min()) / pv.mean() * 100.0), 2),
        "pair_err_after_global_pct": round(float(np.median(np.abs(r_all / g_sz - 1.0))) * 100.0, 2),
    }
    return res


def run_part_1a_mvconf() -> dict:
    print("\n================ EXP 1A: use_multiview_confidence=True vs False ================", flush=True)
    out = {}

    # 1. home_1012
    raw_home = load_raw(EXP / "out" / "home_1012" / "raw.npz")
    t0 = time.time()
    mv_home = compute_mv_conf_for_raw(raw_home, abs_thresh=0.02, rel_thresh=0.02)
    t_mv = round(time.time() - t0, 2)
    print(f"home_1012 mv_conf computed in {t_mv}s | min={mv_home.min():.3f}, p15={np.percentile(mv_home, 15):.3f}, med={np.median(mv_home):.3f}, max={mv_home.max():.3f}", flush=True)

    home_variants = {}
    for name, mask in (
        ("default_learned_p15", raw_home["conf"] >= np.percentile(raw_home["conf"], 15)),
        ("mvconf_p15", mv_home >= np.percentile(mv_home, 15)),
        ("mvconf_ge_0.2", mv_home >= 0.2),
        ("mvconf_ge_0.4", mv_home >= 0.4),
    ):
        pts = raw_home["points"][mask].astype(np.float64)
        ci = raw_home["cam_index"][mask]
        wm = wall_metrics_raw(pts, raw_home["cam2world"])
        try:
            st = build_room_structure(pts, raw_home["cam2world"], ci)
            ceil_cm = round(st.ceiling_height * 100, 1) if st.ceiling_height else None
            n_obs = len(st.obstacles)
            n_edges = len(st.outline)
            st_ok = True
        except StructureError as e:
            ceil_cm, n_obs, n_edges, st_ok = None, 0, 0, f"FAIL:{e.code}"
        home_variants[name] = {
            "kept_pct": round(float(mask.mean() * 100), 1),
            **wm,
            "structure_ok": st_ok,
            "ceiling_cm": ceil_cm,
            "n_edges": n_edges,
            "n_obstacles": n_obs,
        }
        print(f"  [home_1012 / {name}] {home_variants[name]}", flush=True)
    out["home_1012"] = {"sec_mvconf": t_mv, "variants": home_variants}

    # 2. tum_room_half16 & tum_half16_pose
    src = EXP / "data" / "tum" / "rgbd_dataset_freiburg1_room"
    pairs = pick_evenly(associate(read_list(src / "rgb.txt"), read_list(src / "depth.txt")), 16, 0.0, 20.0)
    gt_arr = np.array([[float(x) for x in line.split()] for line in (src / "groundtruth.txt").read_text().splitlines() if not line.startswith("#")])

    for case in ("tum_room_half16", "tum_half16_pose"):
        raw = load_raw(EXP / "out" / case / "raw.npz")
        t0 = time.time()
        mv = compute_mv_conf_for_raw(raw, abs_thresh=0.02, rel_thresh=0.02)
        dt = round(time.time() - t0, 2)
        vs = {}
        for name, mask in (
            ("all_points", np.ones(len(raw["conf"]), dtype=bool)),
            ("default_learned_p15", raw["conf"] >= np.percentile(raw["conf"], 15)),
            ("mvconf_p15", mv >= np.percentile(mv, 15)),
            ("mvconf_ge_0.25", mv >= 0.25),
        ):
            vs[name] = eval_tum_raw(raw, mask, src, pairs, gt_arr)
            print(f"  [{case} / {name}] {vs[name]}", flush=True)
        out[case] = {"sec_mvconf": dt, "variants": vs}

    (OUT_ROOT / "exp1a_mvconf.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def run_part_1b_undistorted_k() -> dict:
    print("\n================ EXP 1B: Radial-Undistorted TUM + Undistorted K into MapAnything ================", flush=True)
    from mapanything.utils.image import preprocess_inputs

    src = EXP / "data" / "tum" / "rgbd_dataset_freiburg1_room"
    pairs = pick_evenly(associate(read_list(src / "rgb.txt"), read_list(src / "depth.txt")), 16, 0.0, 20.0)
    gt_arr = np.array([[float(x) for x in line.split()] for line in (src / "groundtruth.txt").read_text().splitlines() if not line.startswith("#")])

    imgs_raw = [np.asarray(Image.open(src / rgb).convert("RGB")) for _, rgb, _ in pairs]
    hs, ws = imgs_raw[0].shape[:2]
    K_undist, _ = cv2.getOptimalNewCameraMatrix(TUM_K, TUM_DIST, (ws, hs), alpha=0.0)
    imgs_und = [cv2.undistort(im, TUM_K, TUM_DIST, None, K_undist) for im in imgs_raw]

    out_dir = OUT_ROOT / "tum_half16_undist_k"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_paths = []
    raw_views = []
    K_t = torch.from_numpy(K_undist.astype(np.float32))
    for i, im in enumerate(imgs_und):
        p = out_dir / f"{i:03d}.png"
        Image.fromarray(im).save(p)
        img_paths.append(p)
        raw_views.append({"img": torch.from_numpy(im.copy()), "intrinsics": K_t.clone()})
    views = preprocess_inputs(raw_views)

    print("  Running MapAnything-Apache on undistorted tum_half16 + undistorted K (CPU)...", flush=True)
    t0 = time.time()
    raw = run_mapanything(img_paths, views=views)
    sec_tot = round(time.time() - t0, 1)
    save_raw(raw, out_dir / "raw.npz")
    gc.collect()

    mv = compute_mv_conf_for_raw(raw, abs_thresh=0.02, rel_thresh=0.02)
    ev_all = eval_tum_raw(raw, None, src, pairs, gt_arr, undistorted=True, K_undist=K_undist)
    ev_p15 = eval_tum_raw(raw, raw["conf"] >= np.percentile(raw["conf"], 15), src, pairs, gt_arr, undistorted=True, K_undist=K_undist)
    ev_mv15 = eval_tum_raw(raw, mv >= np.percentile(mv, 15), src, pairs, gt_arr, undistorted=True, K_undist=K_undist)
    q = capture_quality(raw)

    res = {
        "sec_total": sec_tot,
        "sec_inference": raw["meta"]["sec_inference"],
        "capture_quality": q,
        "eval_all": ev_all,
        "eval_learned_p15": ev_p15,
        "eval_mvconf_p15": ev_mv15,
    }
    print("  [tum_half16_undist_k]", json.dumps(res, ensure_ascii=False), flush=True)
    (OUT_ROOT / "exp1b_undist_k.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = {}
    if which in ("all", "mvconf"):
        res["exp1a_mvconf"] = run_part_1a_mvconf()
    if which in ("all", "undist_k"):
        res["exp1b_undist_k"] = run_part_1b_undistorted_k()
    (OUT_ROOT / "exp1_summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n=== EXP 1 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
