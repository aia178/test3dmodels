"""印刷した AprilTag（縮尺マーカー）から、部屋の大きさを合わせる倍率を出す（メジャーを使わない縮尺合わせ。任意の機能）。

マーカーは docs/markers/ の A4 の紙（黒い四角の一辺 MARKER_SIZE_M、AprilTag 36h11）。利用者は印刷の大きさを
カード（ISO の ID-1、85.60×53.98mm）を重ねて確かめてから、平らな壁に貼って撮る。

測り方:
1. 元の写真（数千画素）でマーカーの 4 つの角を見つける（OpenCV の aruco、角は小数の画素まで詰める）。
2. 角の位置を、モデルの画素（392×518 前後）へ移す。モデルの 1 画素ごとの 3D の点は数 mm〜1cm 揺れるので、角の 4 点だけを拾わず、
   マーカーの周りの 3D の点に「画素 → 3D」の一次式（平らな壁の上なら、狭い範囲ではほぼ一次式）を当てはめて、その式で角の 3D を出す。
3. 4 辺の長さの平均と MARKER_SIZE_M の比が、その写真・そのマーカーでの倍率。4 辺の長さがそろわない（曲がって貼られた、
   手前に物がある、当てはめが崩れた）もの、モデルの画像で小さすぎるものは捨てる。
4. すべての写真・マーカーの倍率の中央値を使う。ばらつき（最大と最小の差 ÷ 中央値）も返す。

精度は実物でまだ確かめていない（docs/検証記録.md に結果を書く）。スイッチの板（規格の寸法と仮定）で同じことをしたときは、
見積もりが 0.97〜1.04 とばらついた（実測からの倍率は 0.962）。マーカーは大きさが確実で、角がはっきりしているので、それより良いと見込んでいる。
"""
from __future__ import annotations

import numpy as np

MARKER_SIZE_M = 0.150          # 印刷した黒い四角の一辺
MARKER_DICT = "DICT_APRILTAG_36h11"
MIN_MODEL_PX = 12.0            # モデルの画像でマーカーの一辺がこれ未満なら、3D が粗すぎるので使わない
MAX_SIDE_RATIO = 1.15          # 4 辺の長さの最大 ÷ 最小がこれを超えたら使わない
FIT_MARGIN = 0.6               # 当てはめに使う範囲: マーカーの外側へ、一辺のこの割合だけ広げる


def detect(photo: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """写真（H×W×3 または H×W）からマーカーを探す。戻り値: [(番号, 角 4×2（元の写真の画素、左上から時計回り）)]。"""
    import cv2

    g = photo if photo.ndim == 2 else cv2.cvtColor(np.ascontiguousarray(photo), cv2.COLOR_RGB2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, MARKER_DICT)), params)
    corners, ids, _ = det.detectMarkers(g)
    if ids is None:
        return []
    return [(int(i), c.reshape(4, 2).astype(np.float64)) for i, c in zip(ids.ravel(), corners)]


def _side_lengths(P: np.ndarray) -> np.ndarray:
    return np.linalg.norm(P - np.roll(P, -1, axis=0), axis=1)


def _fit_local_plane_ransac(pts: np.ndarray, iters: int = 120, thresh: float = 0.01) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """3D 点群に RANSAC で局所平面 (法線 n, 中心 c0, 内点マスク) を当てはめる。"""
    n_pts = len(pts)
    if n_pts < 20:
        return None
    rng = np.random.default_rng(0)
    best_inl = None
    best_cnt = 0
    for _ in range(iters):
        idx = rng.choice(n_pts, 3, replace=False)
        p0, p1, p2 = pts[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-6:
            continue
        normal /= norm
        dist = np.abs((pts - p0) @ normal)
        inl = dist < thresh
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt, best_inl = cnt, inl
    if best_inl is None or best_cnt < 20:
        return None
    c0 = pts[best_inl].mean(axis=0)
    _, _, vt = np.linalg.svd(pts[best_inl] - c0, full_matrices=False)
    n = vt[-1]
    n /= max(float(np.linalg.norm(n)), 1e-12)
    dist = np.abs((pts - c0) @ n)
    med = float(np.median(dist[best_inl]))
    inl = dist < max(3.0 * med, 0.005)
    if int(inl.sum()) < 20:
        inl = best_inl
    c0 = pts[inl].mean(axis=0)
    _, _, vt = np.linalg.svd(pts[inl] - c0, full_matrices=False)
    n = vt[-1]
    n /= max(float(np.linalg.norm(n)), 1e-12)
    return n, c0, inl


def measure_one(grid_room: np.ndarray, corners_model: np.ndarray) -> dict | None:
    """モデルの画素での角（4×2、画素 i の中心が i+0.5）から、マーカーの一辺の 3D の長さを出す。使えなければ reject を返す。
    斜めから撮った壁でも射影歪みのバイアスが出ないよう、局所 3D 平面へ射影した 2D 座標に対して
    画素 → 平面 2D の厳密な射影変換（ホモグラフィ）を当てはめて 4 角を復元する。"""
    import cv2

    hm, wm = grid_room.shape[:2]
    side_px = float(np.mean(_side_lengths(corners_model)))
    if side_px < MIN_MODEL_PX:
        return {"reject": "small", "side_px": round(side_px, 1)}
    lo = np.floor(corners_model.min(0) - FIT_MARGIN * side_px).astype(int)
    hi = np.ceil(corners_model.max(0) + FIT_MARGIN * side_px).astype(int)
    x0, y0 = max(0, lo[0]), max(0, lo[1])
    x1, y1 = min(wm, hi[0] + 1), min(hm, hi[1] + 1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return {"reject": "edge"}
    G = grid_room[y0:y1, x0:x1].reshape(-1, 3).astype(np.float64)
    vv, uu = np.mgrid[y0:y1, x0:x1]
    uv = np.c_[uu.ravel() + 0.5, vv.ravel() + 0.5].astype(np.float64)
    ok = np.isfinite(G).all(1)
    if ok.sum() < 30:
        return {"reject": "no_points"}
    G_ok, uv_ok = G[ok], uv[ok]
    plane = _fit_local_plane_ransac(G_ok)
    if plane is None:
        return {"reject": "no_plane"}
    n, c0, p_inl = plane
    # 平面上の正規直交基底 (e1, e2) を作る
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = ref - (ref @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    rel = G_ok[p_inl] - c0
    xy_plane = np.column_stack([rel @ e1, rel @ e2])
    H, h_inl = cv2.findHomography(uv_ok[p_inl], xy_plane, cv2.RANSAC, 0.015)
    if H is None or h_inl is None or int(h_inl.sum()) < 15:
        return {"reject": "no_homography"}
    q = np.c_[corners_model, np.ones(4)] @ H.T
    if (np.abs(q[:, 2]) < 1e-9).any():
        return {"reject": "no_homography"}
    s12 = q[:, :2] / q[:, 2:3]
    sides = _side_lengths(s12)
    if sides.max() / max(sides.min(), 1e-9) > MAX_SIDE_RATIO:
        return {"reject": "skewed", "sides_m": [round(float(s), 4) for s in sides]}
    # 平面内点に対するホモグラフィ再投影残差 [m]
    h_mask = h_inl.ravel().astype(bool)
    pred_q = np.c_[uv_ok[p_inl][h_mask], np.ones(int(h_mask.sum()))] @ H.T
    pred_xy = pred_q[:, :2] / pred_q[:, 2:3]
    res = np.linalg.norm(pred_xy - xy_plane[h_mask], axis=1)
    return {"side_m": float(np.mean(sides)), "side_px": round(side_px, 1),
            "fit_residual_mm": round(float(np.median(res)) * 1000, 1)}


def estimate_scale(views: list, size_m: float = MARKER_SIZE_M) -> dict | None:
    """views: textures.ViewData の並び（grid_room・photo・to_photo を使う）。マーカーが 1 つも使えなければ None。
    戻り値: {"factor": 部屋に掛ける倍率, "n": 使えた数, "spread_pct": ばらつき, "size_m": マーカーの一辺, "detections": [...]}"""
    from .textures import photo_to_model_xy

    rows = []
    for vi, vd in enumerate(views):
        for mid, c in detect(vd.photo):
            # OpenCV detectMarkers の角は画素中心 0 始まりなので +0.5 して縁座標 (i+0.5) へそろえてからモデル座標へ移す
            mx, my = photo_to_model_xy(c[:, 0] + 0.5, c[:, 1] + 0.5, vd.to_photo)
            cm = np.column_stack([mx, my])
            r = measure_one(vd.grid_room, cm)
            if r is None:
                continue
            r.update(view=vi, id=mid)
            if "side_m" in r:
                r["factor"] = round(size_m / r["side_m"], 4)
                r["side_m"] = round(r["side_m"], 4)
            rows.append(r)
    f = np.array([r["factor"] for r in rows if "factor" in r])
    if len(f) == 0:
        return {"factor": None, "n": 0, "size_m": size_m, "detections": rows} if rows else None
    med = float(np.median(f))
    return {"factor": round(med, 4), "n": int(len(f)), "spread_pct": round(float((f.max() - f.min()) / med * 100), 1),
            "size_m": size_m, "detections": rows}
