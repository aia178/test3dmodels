"""公開データ（TUM freiburg1_room）での枚数スイープと悪条件ストレステスト。

neon の public_dataset_test_prompt.txt の Test 1 を、CPU で回せる規模に絞ったもの。
- 入力は「AR 相当の誤差つきの位置」（tum_posed.py の noisy と同じ: 大きさ×1.03・ゆらぎ 2cm/1°・ずれ 5mm/秒）。製品で AR の位置を渡す前提。
- コマの選び方・評価は frame_select.py と同じもの（サーバーの roomfit.frame_select を使う）。
- 各 Run の出力: experiments/out/pub_bench_<日付>/<run>/metrics.json（統一形式）・frames.json（元画像への参照）・room.json・raw.npz。
- 判定エンジン（web/src/core/judge.ts の roomTolerance / byTolerance）と同じ規則で、配置判定の一致率も出す。

使い方（server フォルダで）:
  uv run python ../experiments/pub_bench.py run <run名>        → 1 本復元して評価（CPU で 6〜15 分）
  uv run python ../experiments/pub_bench.py eval <run名>       → 保存済み raw.npz から評価だけやり直す
  uv run python ../experiments/pub_bench.py list               → run 名の一覧
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "server"))
sys.path.insert(0, str(here))
from frame_select import evaluate, load_tum, overlap_matrix, select  # noqa: E402

OUT = here / "out" / "pub_bench_20261211"
SEED = 0
# AR 相当の位置の誤差（tum_posed.py の *_pose_noisy と同じ値。docs/検証記録.md §15）
POSE_NOISE = {"scale": 1.03, "jit_t": 0.02, "jit_r_deg": 1.0, "drift_mps": 0.005}

# 判定エンジンと同じ定数（web/src/core/judge.ts）
UNCALIBRATED_SCALE_ERROR, POOR_UNCALIBRATED_ERROR, POOR_CALIBRATED_ERROR, SEVERE_ERROR = 0.06, 0.15, 0.08, 0.2
DELTAS_CM = (-20, -10, -5, -2, 2, 5, 10, 20)

RUNS = {
    # 名前: (枚数, 選び方, 悪条件)
    "base16": (16, "even", None),
    "n8": (8, "even", None),            # = stress_few8
    "n12": (12, "even", None),
    "n24": (24, "even", None),
    "ov16": (16, "overlap", None),
    "missing_wall16": (16, "even", "missing_wall"),
    "blur16": (16, "even", "blur"),
    "exposure16": (16, "even", "exposure"),
}


def rot_vec(v: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def yaw_deg(c2w: np.ndarray, up: np.ndarray) -> float:
    """カメラの向き（光軸）を水平面に落とした方位。TUM の世界座標の上下は up で与える。"""
    f = c2w[:3, 2] - (c2w[:3, 2] @ up) * up
    a = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    return float(np.degrees(np.arctan2(f @ b, f @ a)) % 360)


def spec(name: str) -> tuple[int, str, str | None, int]:
    """run 名 → (枚数, 選び方, 悪条件, 開始のずらし)。
    RUNS にある名前のほか、n<枚数>_s<ずらし>（等間隔）と th<しきい値×100>_s<ずらし>（製品と同じ select_frames: 隣の重なりが
    しきい値以上になるまで足す。上限 40 枚）も受け付ける。"""
    if name in RUNS:
        n, how, stress = RUNS[name]
        return n, how, stress, 0
    head, _, s = name.partition("_s")
    shift = int(s) if s else 0
    if head.startswith("th"):
        return 0, f"auto{int(head[2:]) / 100:.2f}", None, shift
    if head.startswith("n"):
        return int(head[1:]), "even", None, shift
    raise KeyError(name)


def choose(frames: list[dict], n: int, how: str, stress: str | None, shift: int = 0) -> tuple[list[int], dict]:
    info: dict = {"shift": shift}
    cand = list(range(shift, len(frames)))
    if how.startswith("auto"):
        from roomfit.frame_select import MAX_FRAMES, select_frames
        sub = [frames[i] for i in cand]
        r = select_frames(np.array([f["c2w"] for f in sub]), np.array([f["K"] for f in sub]), sub[0]["wh"], min_overlap=float(how[4:]))
        idx = [cand[i] for i in r["idx"]]
        M = overlap_matrix([frames[i] for i in idx])
        cons = [float(M[a, b]) for a, b in zip(range(len(idx)), range(1, len(idx)))]
        info.update({"min_overlap": float(how[4:]), "max_frames": MAX_FRAMES, "capped": r["capped"], "n_selected": len(idx),
                     "consecutive_overlap_min": round(min(cons), 3), "consecutive_overlap_median": round(float(np.median(cons)), 3)})
        return idx, info
    if stress == "missing_wall":
        # 方位 90° 分のコマを候補から全部消す（その方向の壁を撮り忘れた場合）。消す方位は、候補の約 25% が入る 90°
        # （一周を均等に撮ったときの 1 面分。いちばん多い 90° を消すと TUM では 62% が消え、「1 面の撮り忘れ」ではなくなる）
        from frame_select import up_axis
        up = up_axis(frames)
        yaws = np.array([yaw_deg(f["c2w"], up) for f in frames])
        best = min(range(0, 360, 15), key=lambda s: abs(int((((yaws - s) % 360) < 90).sum()) - 0.25 * len(frames)))
        cand = [i for i in cand if ((yaws[i] - best) % 360) >= 90]
        info = {"removed_yaw_deg": [best, (best + 90) % 360], "removed_frames": len(frames) - len(cand)}
    sub = [frames[i] for i in cand]
    sel = select(sub, how, n)
    idx = [cand[i] for i in sel["idx"]]
    info.update({k: v for k, v in sel.items() if k not in ("idx", "seconds", "how")})
    return idx, info


def degrade(img: np.ndarray, stress: str | None, k: int, rng: np.random.Generator, picked: set[int]) -> tuple[np.ndarray, dict]:
    if stress == "blur" and k in picked:
        # 横方向の手ぶれ（15 画素の箱型）
        L = 15
        acc = np.zeros_like(img, dtype=np.float64)
        for s in range(-(L // 2), L // 2 + 1):
            acc += np.roll(img, s, axis=1)
        return (acc / L).clip(0, 255).astype(np.uint8), {"blur_px": L}
    if stress == "exposure":
        gain = float(rng.uniform(0.7, 1.3))
        temp = float(rng.uniform(-0.1, 0.1))     # 色温度のずれ: R と B を逆向きに
        mul = np.array([gain * (1 + temp), gain, gain * (1 - temp)])
        return (img.astype(np.float64) * mul).clip(0, 255).astype(np.uint8), {"gain": round(gain, 3), "temp": round(temp, 3)}
    return img, {}


def sharpness(img: np.ndarray) -> float:
    g = img.astype(np.float64).mean(-1)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def judge_metrics(raw: dict, frames: list[dict], quality: dict, max_dim: float) -> dict:
    """judge.ts と同じ規則で「この距離に、幅 L_gt−δ の家具を置けるか」を判定し、正解（δ≥0 なら置ける）と比べる。

    距離は写真をまたぐ 2 点（0.5〜4m）。正解は深度センサー＋モーションキャプチャ、予測は復元。
    - 縮尺未補正: 誤差の見込み tol は roomTolerance と同じ（良好 max(5cm, 6%×最長辺)、要注意 15%（focal を含めば 20%））
    - 1 か所補正: 1〜3m の 1 組の実測で全体を合わせる（50 通りの平均）。tol は 5cm、要注意なら 8%×最長辺（focal 20%）
    危険誤判定 = 本当は置けない（δ<0）のに clear。即断 = needs_check 以外で、正解と一致。
    """
    from roomfit.worker import view_grids
    from tum_eval import model_grid_to_source

    rng = np.random.default_rng(SEED)
    P_all, Q_all, V_all = [], [], []
    for v, ((mask, xyz), fr) in enumerate(zip(view_grids(raw), frames)):
        gt_full = np.asarray(Image.open(fr["depth"])).astype(np.float64) / fr["depth_scale"]
        w, h = fr["wh"]
        xs, ys = model_grid_to_source(mask.shape[0], mask.shape[1], h, w)
        gt = gt_full[np.clip(ys.astype(int), 0, h - 1), np.clip(xs.astype(int), 0, w - 1)]
        ok = mask & (gt > 0.3) & (gt < 6.0) & np.isfinite(xyz).all(-1)
        if ok.sum() < 2000:
            continue
        K = fr["K"]
        Qc = np.stack([(xs - K[0, 2]) / K[0, 0] * gt, (ys - K[1, 2]) / K[1, 1] * gt, gt], -1)
        idx = np.argwhere(ok)
        sel = idx[rng.integers(0, len(idx), 2000)]
        P_all.append(xyz[sel[:, 0], sel[:, 1]].astype(np.float64))
        Q_all.append(Qc[sel[:, 0], sel[:, 1]] @ fr["c2w"][:3, :3].T + fr["c2w"][:3, 3])
        V_all.append(np.full(len(sel), v))
    P, Q, V = map(np.concatenate, (P_all, Q_all, V_all))
    i, j = rng.integers(0, len(P), 200000), rng.integers(0, len(P), 200000)
    dp, dq = np.linalg.norm(P[i] - P[j], axis=1), np.linalg.norm(Q[i] - Q[j], axis=1)
    m = (V[i] != V[j]) & (dq > 0.5) & (dq < 4.0)
    dp, dq = dp[m], dq[m]

    poor = quality.get("level") == "poor"
    severe = poor and "focal" in quality.get("reasons", [])

    def score(pred: np.ndarray, tol: float) -> dict:
        crit, act, false_prob, per = 0, 0, 0, {}
        n_fit = n_nofit = 0
        for d in DELTAS_CM:
            d_m = d / 100
            clr = pred - (dq - d_m)            # 予測の余裕 = 予測の長さ − 家具の幅
            st = np.where(clr < -tol, 2, np.where(clr <= tol, 1, 0))   # 0 clear / 1 needs_check / 2 problem
            truth_fit = d_m >= 0
            c = int((st == 0).sum()) if not truth_fit else 0
            fp = int((st == 2).sum()) if truth_fit else 0
            a = int(((st == 0) & truth_fit).sum() + ((st == 2) & (not truth_fit)).sum())
            crit += c; false_prob += fp; act += a
            n_fit += len(st) if truth_fit else 0
            n_nofit += len(st) if not truth_fit else 0
            per[str(d)] = {"clear": round(float((st == 0).mean()), 3), "needs_check": round(float((st == 1).mean()), 3), "problem": round(float((st == 2).mean()), 3)}
        return {"tol_cm": round(tol * 100, 1), "judge_critical_err_rate": round(crit / max(n_nofit, 1), 4),
                "judge_false_problem_rate": round(false_prob / max(n_fit, 1), 4),
                "judge_actionable_rate": round(act / (n_fit + n_nofit), 4), "by_delta_cm": per}

    tol_u = max(0.05, (SEVERE_ERROR if severe else POOR_UNCALIBRATED_ERROR) * max_dim) if poor else max(0.05, UNCALIBRATED_SCALE_ERROR * max_dim)
    tol_c = max(0.05, (SEVERE_ERROR if severe else POOR_CALIBRATED_ERROR) * max_dim) if poor else 0.05
    unc = score(dp, tol_u)
    # 1 か所補正: 1〜3m の組を 1 つ選んで倍率を決める。50 回の平均
    pool = np.where((dq > 1.0) & (dq < 3.0))[0]
    picks = rng.choice(pool, 50, replace=False)
    cal_runs = [score(dp * (dq[k] / dp[k]), tol_c) for k in picks]
    cal = {key: round(float(np.mean([r[key] for r in cal_runs])), 4) for key in ("judge_critical_err_rate", "judge_false_problem_rate", "judge_actionable_rate")}
    crit = np.array([r["judge_critical_err_rate"] for r in cal_runs])
    cal["judge_critical_err_rate_worst"] = round(float(crit.max()), 4)
    cal["judge_critical_err_rate_median"] = round(float(np.median(crit)), 4)
    cal["share_of_calibrations_with_crit_gt_1pct"] = round(float((crit > 0.01).mean()), 3)
    # 1 か所で合わせたときの倍率（正しい全体倍率 1/global に対する比）。外れた 1 組で合わせると部屋全体が大きくずれる
    f = dq[picks] / dp[picks] * float(np.median(dp / dq))
    cal["cal_factor_rel_p5_p50_p95"] = [round(float(x), 3) for x in np.percentile(f, [5, 50, 95])]
    # 外れた合わせ方を弾く案: モデルの推定から ±10% を超える倍率は採用しない（採用されなかったら未補正の判定のまま）
    ok = np.abs(dq[picks] / dp[picks] - 1) <= 0.10
    guarded = [r if o else unc for r, o in zip(cal_runs, ok)]
    cal["guard10_critical_err_rate_worst"] = round(float(max(r["judge_critical_err_rate"] for r in guarded)), 4)
    cal["guard10_rejected_share"] = round(float(1 - ok.mean()), 3)
    cal["tol_cm"] = round(tol_c * 100, 1)
    return {"pairs": int(len(dq)), "max_dim_m": round(max_dim, 2), "uncalibrated": unc, "calibrated_1pt": cal}


def metrics_for(name: str, raw: dict, frames: list[dict], extra: dict) -> dict:
    from roomfit.structure import StructureError
    from roomfit.worker import capture_quality, structure_from_raw

    ev = evaluate(raw, frames)
    q = capture_quality(raw)
    tmp = OUT / name / "_structure"
    tmp.mkdir(parents=True, exist_ok=True)
    struct, max_dim = {"structure_ok": False}, None
    try:
        room = structure_from_raw(raw, tmp)
        shutil.copy(tmp / "room.json", OUT / name / "room.json")
        o = np.array(room["outline"])
        max_dim = float(max(np.ptp(o[:, 0]), np.ptp(o[:, 1])))
        st = room["edge_status"]
        struct = {"structure_ok": True, "n_edges": len(st), "observed_edge_ratio": round(st.count("observed") / len(st), 3),
                  "ceiling_m": room["ceiling_height"], "ceiling_observed": room["ceiling_observed"], "max_dim_m": round(max_dim, 2)}
    except StructureError as e:
        struct = {"structure_ok": False, "failed": e.code}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if max_dim is None:  # 形を作れなかった場合は、正解の点の広がりで代用
        max_dim = 4.0
    jm = judge_metrics(raw, frames, q, max_dim)
    g = lambda k: (ev.get(k) or {}).get("abs_error_cm_median")  # noqa: E731
    meta = raw.get("meta", {})
    return {
        "run": name, "dataset": "tum_fr1_room", "gt_pose_independent": True, "seed": SEED,
        "input_mode": "pose_noisy", "pose_noise": POSE_NOISE, **extra,
        "n_views": len(frames), "device": meta.get("device", "cpu"),
        "cross_05_15_med_cm": g("cross_0.5-1.5m"), "cross_15_30_med_cm": g("cross_1.5-3m"), "cross_30p_med_cm": g("cross_>3m"),
        "cross_after_scale_cm": {k: (ev.get(k) or {}).get("abs_error_cm_after_scale") for k in ("cross_0.5-1.5m", "cross_1.5-3m", "cross_>3m")},
        "scale_err_pct": round((ev["global_scale"] - 1) * 100, 2),
        "view_scale_spread_pct": ev["scale_iqr_pct"], "view_scale_range_pct": ev["scale_spread_pct"],
        **struct,
        "capture_quality": q,
        "judge": jm,
        "sec_inference": meta.get("sec_inference"), "sec_total": meta.get("sec_total"),
        "not_measured": ["wall_angle_err_*", "floor_resid_p90_cm", "floor_view_gap_cm", "gt_coverage_pct", "wall_tex_cov_mean", "peak_vram_gb"],
    }


def run(name: str) -> None:
    import torch
    from mapanything.utils.image import preprocess_inputs

    from roomfit.reconstruct import run_mapanything, save_raw

    n, how, stress, shift = spec(name)
    frames_all = load_tum()
    idx, sel_info = choose(frames_all, n, how, stress, shift)
    frames = [frames_all[i] for i in idx]
    rng = np.random.default_rng(SEED)
    picked = set(rng.choice(len(frames), int(round(0.3 * len(frames))), replace=False).tolist()) if stress == "blur" else set()
    drift_dir = rng.normal(size=3); drift_dir /= np.linalg.norm(drift_dir)
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    views, paths, fr_json, p0, t_start = [], [], [], None, frames[0]["ts"]
    for k, fr in enumerate(frames):
        img = np.asarray(Image.open(fr["rgb"]).convert("RGB"))
        img, deg = degrade(img, stress, k, rng, picked)
        R, tr = fr["c2w"][:3, :3].copy(), fr["c2w"][:3, 3].copy()
        if p0 is None:
            p0 = tr.copy()
        tr = p0 + (tr - p0) * POSE_NOISE["scale"] + drift_dir * POSE_NOISE["drift_mps"] * (fr["ts"] - t_start) + rng.normal(scale=POSE_NOISE["jit_t"], size=3)
        R = R @ rot_vec(np.radians(POSE_NOISE["jit_r_deg"]) * rng.normal(size=3))
        c2w = np.eye(4, dtype=np.float32); c2w[:3, :3], c2w[:3, 3] = R, tr
        views.append({"img": torch.from_numpy(img.copy()), "intrinsics": torch.from_numpy(fr["K"].astype(np.float32)),
                      "camera_poses": torch.from_numpy(c2w), "is_metric_scale": torch.tensor([True])})
        paths.append(fr["rgb"])
        fr_json.append({"rgb": str(Path(fr["rgb"]).relative_to(here)).replace("\\", "/"), "ts": fr["ts"], "sharpness": round(sharpness(img), 1), **deg})
    (out / "frames.json").write_text(json.dumps({"selection": sel_info, "stress": stress, "frames": fr_json}, ensure_ascii=False, indent=1), encoding="utf-8")
    t = time.time()
    print(f"{name}: {len(frames)} 枚 / {how} / stress={stress}", flush=True)
    raw = run_mapanything(paths, views=preprocess_inputs(views))
    raw["meta"].update({"sec_total": round(time.time() - t, 1), "input_mode": "pose_noisy", "selection": how, "stress": stress})
    save_raw(raw, out / "raw.npz")
    m = metrics_for(name, raw, frames, {"selection": how, "stress": stress, "selection_info": sel_info})
    (out / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: m[k] for k in ("cross_05_15_med_cm", "cross_15_30_med_cm", "cross_30p_med_cm", "scale_err_pct", "view_scale_spread_pct", "structure_ok")}, ensure_ascii=False), flush=True)


def reeval(name: str) -> None:
    from roomfit.reconstruct import load_raw

    n, how, stress, shift = spec(name)
    frames_all = load_tum()
    idx, sel_info = choose(frames_all, n, how, stress, shift)
    frames = [frames_all[i] for i in idx]
    raw = load_raw(OUT / name / "raw.npz")
    m = metrics_for(name, raw, frames, {"selection": how, "stress": stress, "selection_info": sel_info})
    (OUT / name / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(name, json.dumps({k: m[k] for k in ("cross_15_30_med_cm", "scale_err_pct", "structure_ok")}), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "list":
        print("\n".join(RUNS))
    elif cmd == "run":
        run(sys.argv[2])
    elif cmd == "eval":
        reeval(sys.argv[2])
    elif cmd == "all":
        # 1 本ずつ別プロセスで（メモリを毎回解放する。並列にするとページングファイル不足で落ちた: 検証記録 §20）
        import subprocess
        names = sys.argv[2:] or list(RUNS)
        OUT.mkdir(parents=True, exist_ok=True)
        for nm in names:
            if (OUT / nm / "metrics.json").exists():
                print(f"skip {nm}", flush=True)
                continue
            with open(OUT / f"{nm}.log", "w", encoding="utf-8") as log:
                rc = subprocess.call([sys.executable, __file__, "run", nm], stdout=log, stderr=subprocess.STDOUT)
            print(f"done {nm} rc={rc}", flush=True)
        print("ALL_DONE", flush=True)
