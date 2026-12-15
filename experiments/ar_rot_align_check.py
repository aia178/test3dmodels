"""bench_sota_hybrid の arcore_1021 で回転のずれが 28° になった原因の確認。
保存済みの COLMAP 結果と AR の姿勢を、(1) 位置だけで合わせる（元の方法）(2) 向きも使って合わせる、の 2 通りで比べる。"""
import json
import sys
from pathlib import Path

import numpy as np
import pycolmap

REPO = Path(sys.argv[1])
sys.path.insert(0, str(REPO / "server"))
sys.path.insert(0, str(REPO / "experiments"))
from bench_sota_hybrid import robust_sim3, rot_err_deg  # noqa: E402
from roomfit.arcore_import import GL_FROM_CV, quat_to_rot  # noqa: E402

ROT_CW = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
out = {}
for sess in ("20261021_100455", "20261021_100404"):
    cap = REPO / "experiments" / "ext" / "captures_1021" / sess
    frames = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(cap.glob("[0-9][0-9][0-9].json")) if (cap / f"{p.stem}.jpg").exists()]
    ar = []
    for f in frames:
        T = np.eye(4); T[:3, :3] = quat_to_rot(f["q"]) @ GL_FROM_CV @ ROT_CW.T; T[:3, 3] = f["t"]
        ar.append(T)
    sp = REPO / "experiments" / "out" / "sota_bench" / f"arcore_{sess}" / "colmap" / "sparse"
    recs = [d for d in sp.iterdir() if d.is_dir()] or [sp]
    rec = max((pycolmap.Reconstruction(str(d)) for d in recs), key=lambda r: r.num_reg_images())
    ba = {}
    for img in rec.images.values():
        if not img.has_pose:
            continue
        cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        M = np.eye(4); M[:3, :4] = cfw.matrix()
        ba[int(Path(img.name).stem)] = np.linalg.inv(M)
    idx = sorted(ba)
    Pb = np.stack([ba[i][:3, 3] for i in idx]); Pa = np.stack([ar[i][:3, 3] for i in idx])
    sv = np.linalg.svd(Pa - Pa.mean(0), compute_uv=False)
    # (1) 位置だけ
    s1, R1, t1, res1 = robust_sim3(Pb, Pa)
    e1 = [rot_err_deg(R1 @ ba[i][:3, :3], ar[i][:3, :3]) for i in idx]
    # (2) 向きも使う: R = 各コマの R_ar R_ba^T の平均（SVD で回転に戻す）。倍率と平行移動はその R で位置から
    A = sum(ar[i][:3, :3] @ ba[i][:3, :3].T for i in idx)
    U, _, Vt = np.linalg.svd(A); R2 = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    b, a = Pb - Pb.mean(0), Pa - Pa.mean(0)
    s2 = float(np.sum((b @ R2.T) * a) / np.sum(b * b))
    t2 = Pa.mean(0) - s2 * R2 @ Pb.mean(0)
    res2 = np.linalg.norm(s2 * Pb @ R2.T + t2 - Pa, axis=1)
    e2 = [rot_err_deg(R2 @ ba[i][:3, :3], ar[i][:3, :3]) for i in idx]
    out[sess] = {
        "n_reg": len(idx), "n_frames": len(frames),
        "ar_path_sv_m": sv.round(3).tolist(), "line_ratio(sv2/sv1)": round(float(sv[1] / sv[0]), 3),
        "pos_only": {"scale": round(s1, 4), "ate_cm_med": round(float(np.median(res1)) * 100, 2), "rot_deg_med": round(float(np.median(e1)), 2)},
        "with_rot": {"scale": round(s2, 4), "ate_cm_med": round(float(np.median(res2)) * 100, 2), "rot_deg_med": round(float(np.median(e2)), 2), "rot_deg_max": round(float(np.max(e2)), 2)},
        "angle_between_R1_R2_deg": round(rot_err_deg(R1, R2), 2),
    }
print(json.dumps(out, indent=1))
