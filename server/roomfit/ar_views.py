"""撮影アプリ（ARCore）の記録を、MapAnything の入力（写真＋内部パラメータ＋検算に通った区間の実寸の位置）にする。

写真だけの復元は、大きさを部屋によって ±5% 外す（docs/検証記録.md §22）。AR の位置は端末の動きから測った実寸なので、
入力に渡すと大きさと写真どうしのつながりが良くなる（§15）。ただし端末によっては「追跡中」のまま位置が飛ぶ・向きを取り違えるので、
roomfit.ar_check で写真と合うと確かめた 1 区間のコマにだけ位置を渡し、ほかのコマは写真と内部パラメータだけにする（§19）。
位置を渡した区間でカメラが 0.5m 未満しか動いていなければ、ar_check が scale_cue = "weak" を返し、質の判定が「大きさは要確認」を付ける。

向き: 記録の写真はセンサーの向き（横長）。縦持ちで撮る前提で時計回りに 90 度回して渡す（experiments/run_arcore_posed.py と同じ）。
回した後の画素 (u', v') = (H - v, u) なので、カメラ座標は (x', y', z) = (-y, x, z)、内部パラメータは fx' = fy, fy' = fx, cx' = H - cy, cy' = cx。
"""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from .arcore_import import GL_FROM_CV, CaptureError, quat_to_rot
from .reconstruct import MAX_SIDE

ROT_CW = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
MAX_VIEWS = 16           # 1 回の復元に渡す枚数の上限（16GB の PC で 1 回に収まる枚数。§2）
MIN_VIEWS = 8            # 重なりが十分でも、これだけは渡す（1 つの角で 6〜8 枚が良かった。§12）
CAPTURE_FILE = re.compile(r"(\d{3}\.(json|jpg|rawdepth16|conf8)|session\.json)")
MAX_CAPTURE_FILES = 2000
HW_DEPTH_MIN_CONF = 192  # ハードウェア深度（ToF/LiDAR）が明示されている端末でのみ使う高信頼しきい値


def extract_capture(zip_path: Path, dest: Path) -> Path:
    """記録の zip を展開する。中のフォルダ構成は問わず、NNN.json / NNN.jpg と session.json だけを平らに取り出す。"""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        if len(names) > MAX_CAPTURE_FILES:
            raise CaptureError("記録のファイルが多すぎます。1 回の記録だけを送ってください。")
        for n in names:
            base = Path(n).name
            if CAPTURE_FILE.fullmatch(base):
                (dest / base).write_bytes(z.read(n))
    return dest


def _frames(folder: Path) -> list[dict]:
    frames = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("[0-9][0-9][0-9].json"))]
    return [f for f in frames if (folder / f"{f['id']}.jpg").exists()]


def camera2_to_opencv_dist(lens_distortion) -> np.ndarray | None:
    """Android Camera2 LENS_DISTORTION [k1, k2, k3, p1, p2] を OpenCV 規約 [k1, k2, p1, p2, k3] へ変換する。
    未設定・要素数不足・すべてほぼ 0 の場合は None（歪み補正なし）を返す。"""
    if not isinstance(lens_distortion, (list, tuple, np.ndarray)) or len(lens_distortion) < 5:
        return None
    arr = np.asarray(lens_distortion[:5], dtype=np.float64)
    if not np.isfinite(arr).all() or float(np.max(np.abs(arr))) < 1e-7:
        return None
    k1, k2, k3, p1, p2 = arr
    return np.array([k1, k2, p1, p2, k3], dtype=np.float64)


def _load_session_dist(folder: Path) -> np.ndarray | None:
    sess_p = folder / "session.json"
    if not sess_p.exists():
        return None
    try:
        return camera2_to_opencv_dist(json.loads(sess_p.read_text(encoding="utf-8")).get("lensDistortion"))
    except Exception:
        return None


def _undistort_K(f: dict, dist_cv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """元のセンサー向きの内部パラメータ K_orig と、alpha=0 で歪み補正した後の K_undist を返す。"""
    import cv2

    K_orig = np.array([[f["fx"], 0.0, f["cx"]], [0.0, f["fy"], f["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_undist, _ = cv2.getOptimalNewCameraMatrix(K_orig, dist_cv, (int(f["w"]), int(f["h"])), alpha=0)
    return K_orig, np.asarray(K_undist, dtype=np.float64)


def _rotated(f: dict, K_override: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """縦向きに回した写真での内部パラメータ（OpenCV 0 始まり画素）と、OpenCV 規約の cam2world。
    PIL.Image.rotate(-90, expand=True) は画素 (u, v) を (H - 1 - v, u) へ移す。"""
    if K_override is not None:
        fx, fy, cx, cy = float(K_override[0, 0]), float(K_override[1, 1]), float(K_override[0, 2]), float(K_override[1, 2])
    else:
        fx, fy, cx, cy = float(f["fx"]), float(f["fy"]), float(f["cx"]), float(f["cy"])
    K = np.array([[fy, 0.0, f["h"] - 1.0 - cy], [0.0, fx, cx], [0.0, 0.0, 1.0]], dtype=np.float64)
    c2w = np.eye(4)
    c2w[:3, :3] = quat_to_rot(f["q"]) @ GL_FROM_CV @ ROT_CW.T
    c2w[:3, 3] = f["t"]
    return K, c2w


def _extent_m(positions: list[np.ndarray]) -> float | None:
    if len(positions) == 0:
        return None
    if len(positions) == 1:
        return 0.0
    P = np.asarray(positions, dtype=np.float64)
    return round(float(np.linalg.norm(P[:, None] - P[None], axis=-1).max()), 3)


def plan_views(folder: Path, check=None) -> dict:
    """どのコマを使い、どのコマに位置を渡すかを決める（重い推論の前の、写真と記録だけでできる部分）。
    戻り値: {"ids": 使うコマ, "posed": 位置を渡すか, "K": 縦向きの内部パラメータ, "c2w": 縦向きの姿勢, "pose_check": 検算の要約}"""
    from .ar_check import MIN_EXTENT_M, check_capture
    from .frame_select import fit_count, overlap_matrix, select_frames

    frames = _frames(folder)
    if len(frames) < 3:
        raise CaptureError("写真のある場面が少なすぎます。3 枚以上になるように、ゆっくり向きを変えながら記録してください。")
    chk = (check or check_capture)(folder)
    trust = {fid: bool(u) for fid, u in zip(chk["frame_ids"], chk["use_pose"])} if chk.get("status") not in ("unchecked", "rejected") else {}
    dist_cv = _load_session_dist(folder)
    K_origs, K_undists, Ks, c2ws = [], [], [], []
    for f in frames:
        if dist_cv is not None:
            ko, ku = _undistort_K(f, dist_cv)
            K_origs.append(ko)
            K_undists.append(ku)
            kr, c2w = _rotated(f, K_override=ku)
        else:
            K_origs.append(None)
            K_undists.append(None)
            kr, c2w = _rotated(f)
        Ks.append(kr)
        c2ws.append(c2w)
    c2w_arr, K_arr = np.stack(c2ws), np.stack(Ks)
    wh = (frames[0]["h"], frames[0]["w"])
    # 重なりは主に向きで決まり、向きは AR が飛ぶ端末でも 1〜2° で合う（§16）ので、全コマの AR の姿勢で選ぶ
    sel = list(select_frames(c2w_arr, K_arr, wh, max_frames=MAX_VIEWS)["idx"])
    target_min = min(len(frames), MIN_VIEWS)
    if len(sel) < target_min:
        M = overlap_matrix(c2w_arr, K_arr, wh)
        sel, _ = fit_count(M, target_min)

    # 検算に通った AR 区間がある場合、選択コマがその区間の広がり（ベースライン）を落とさないよう優先的に含める
    trusted_idx = [i for i, f in enumerate(frames) if trust.get(f["id"], False)]
    if len(trusted_idx) >= 2:
        sel_set = set(sel)
        sel_trusted = [i for i in sel if i in sel_set and trust.get(frames[i]["id"], False)]
        P_all = np.asarray([c2ws[i][:3, 3] for i in trusted_idx], dtype=np.float64)
        dists = np.linalg.norm(P_all[:, None] - P_all[None], axis=-1)
        full_ext = float(dists.max())
        cur_ext = _extent_m([c2ws[i][:3, 3] for i in sel_trusted]) or 0.0
        if len(sel_trusted) < 2 or (full_ext >= MIN_EXTENT_M and cur_ext < min(MIN_EXTENT_M, 0.8 * full_ext)):
            ia, ib = np.unravel_index(int(np.argmax(dists)), dists.shape)
            must = [trusted_idx[int(ia)], trusted_idx[int(ib)]]
            for idx in must:
                if idx not in sel_set:
                    sel.append(idx)
                    sel_set.add(idx)
            sel.sort()
            # MAX_VIEWS を超えた場合は、非信頼区間の中から最も隣と密な（冗長な）中間コマを落とす
            while len(sel) > MAX_VIEWS:
                removable = [k for k in range(1, len(sel) - 1) if sel[k] not in must and not trust.get(frames[sel[k]]["id"], False)]
                if not removable:
                    removable = [k for k in range(1, len(sel) - 1) if sel[k] not in must]
                if not removable:
                    break
                drop_k = min(removable, key=lambda k: sel[k + 1] - sel[k - 1])
                sel.pop(drop_k)

    ids = [frames[i]["id"] for i in sel]
    posed = [trust.get(fid, False) for fid in ids]
    # extent_m / scale_cue は全記録ではなく、実際に位置を渡す選択コマだけで再計算する
    posed_pos = [c2ws[i][:3, 3] for i, p in zip(sel, posed) if p]
    sel_extent = _extent_m(posed_pos)
    pose_check = {k: v for k, v in chk.items() if k not in ("pairs", "use_pose", "frame_ids", "segments")}
    if posed_pos:
        pose_check["extent_m"] = sel_extent
        pose_check["scale_cue"] = "ok" if (sel_extent is not None and sel_extent >= MIN_EXTENT_M and len(posed_pos) >= 2) else "weak"
    elif "extent_m" in pose_check:
        pose_check["extent_m"] = None
        pose_check["scale_cue"] = None
    out_plan = {"ids": ids, "posed": posed, "K": [Ks[i] for i in sel], "c2w": [c2ws[i] for i in sel],
                "pose_check": pose_check, "undistorted": dist_cv is not None}
    if dist_cv is not None:
        out_plan["K_orig"] = [K_origs[i] for i in sel]
        out_plan["K_undist"] = [K_undists[i] for i in sel]
    return out_plan


def _load_hw_depth_rot(folder: Path, fid: str, target_hw: tuple[int, int]) -> np.ndarray | None:
    """ハードウェア深度（ToF/LiDAR）が明示されている記録でのみ、高信頼な生深度を縦向き・RGB サイズへそろえて返す。"""
    import cv2

    from .arcore_import import MAX_DEPTH_M, MIN_DEPTH_M, RAW_MAX_POSE_DIFF_MS

    raw_p, conf_p, json_p = folder / f"{fid}.rawdepth16", folder / f"{fid}.conf8", folder / f"{fid}.json"
    if not (raw_p.exists() and conf_p.exists() and json_p.exists()):
        return None
    f = json.loads(json_p.read_text(encoding="utf-8"))
    if f.get("rawPoseDiffMs", 1e9) > RAW_MAX_POSE_DIFF_MS or "rawW" not in f or "rawH" not in f:
        return None
    depth = np.fromfile(raw_p, dtype="<u2").reshape(f["rawH"], f["rawW"]).astype(np.float32) / 1000.0
    conf = np.fromfile(conf_p, dtype=np.uint8).reshape(f["rawH"], f["rawW"])
    valid = (conf >= HW_DEPTH_MIN_CONF) & (depth > MIN_DEPTH_M) & (depth < MAX_DEPTH_M)
    depth = np.where(valid, depth, 0.0)
    if not (depth > 0).any():
        return None
    # センサー横向き → 縦向き（時計回り 90°）
    depth_rot = np.ascontiguousarray(np.rot90(depth, k=-1))
    th, tw = target_hw
    dh, dw = depth_rot.shape
    # 縦横比がずれる場合は中央クロップに合わせてリサイズ
    src_ar, dst_ar = dw / dh, tw / th
    if abs(src_ar - dst_ar) > 1e-3:
        if src_ar > dst_ar:
            new_w = max(1, int(round(dh * dst_ar)))
            x0 = (dw - new_w) // 2
            depth_rot = depth_rot[:, x0:x0 + new_w]
        else:
            new_h = max(1, int(round(dw / dst_ar)))
            y0 = (dh - new_h) // 2
            depth_rot = depth_rot[y0:y0 + new_h, :]
    return cv2.resize(depth_rot, (tw, th), interpolation=cv2.INTER_NEAREST).astype(np.float32)


def build_views(folder: Path, out_images: Path, plan: dict) -> tuple[list[Path], list]:
    """plan_views の結果から、縦向きにした写真（out_images）と MapAnything の入力を作る。"""
    import cv2
    import torch
    from mapanything.utils.image import preprocess_inputs

    out_images.mkdir(parents=True, exist_ok=True)
    has_hw_depth = False
    dist_cv = None
    sess_p = folder / "session.json"
    if sess_p.exists():
        try:
            sess = json.loads(sess_p.read_text(encoding="utf-8"))
            has_hw_depth = sess.get("hasHardwareDepth") is True
            dist_cv = camera2_to_opencv_dist(sess.get("lensDistortion"))
        except Exception:
            has_hw_depth = False
            dist_cv = None

    plan_ko = plan.get("K_orig")
    plan_ku = plan.get("K_undist")
    paths, views = [], []
    for i, (fid, posed, K, c2w) in enumerate(zip(plan["ids"], plan["posed"], plan["K"], plan["c2w"])):
        with Image.open(folder / f"{fid}.jpg") as im:
            im = im.convert("RGB")
            if dist_cv is not None:
                arr_raw = np.asarray(im)
                if plan_ko is not None and plan_ku is not None:
                    ko, ku = plan_ko[i], plan_ku[i]
                else:
                    f_meta = json.loads((folder / f"{fid}.json").read_text(encoding="utf-8"))
                    ko, ku = _undistort_K(f_meta, dist_cv)
                arr_ud = cv2.undistort(arr_raw, ko, dist_cv, None, ku)
                im = Image.fromarray(arr_ud)
            im = im.rotate(-90, expand=True)
            full_w, full_h = im.size
            im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
            dp = out_images / f"{i:03d}.jpg"
            im.save(dp, "JPEG", quality=92)
            arr = np.asarray(im)
        sx = arr.shape[1] / full_w
        sy = arr.shape[0] / full_h
        K_scaled = np.asarray(K, dtype=np.float64).copy()
        K_scaled[0, 0] *= sx
        K_scaled[1, 1] *= sy
        K_scaled[0, 2] = (K_scaled[0, 2] + 0.5) * sx - 0.5
        K_scaled[1, 2] = (K_scaled[1, 2] + 0.5) * sy - 0.5
        view = {"img": torch.from_numpy(arr.copy()),
                "intrinsics": torch.from_numpy(K_scaled.astype(np.float32))}
        if has_hw_depth:
            dz = _load_hw_depth_rot(folder, fid, (arr.shape[0], arr.shape[1]))
            if dz is not None:
                view["depth_z"] = torch.from_numpy(dz)
                view["is_metric_scale"] = torch.tensor([True])
        if posed:
            view["camera_poses"] = torch.from_numpy(c2w.astype(np.float32))
            view["is_metric_scale"] = torch.tensor([True])
        paths.append(dp)
        views.append(view)
    return paths, preprocess_inputs(views)
