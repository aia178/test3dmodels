"""experiments/out/ に散らばった評価結果を 1 枚の表（leaderboard.csv / leaderboard.md）にまとめる。標準ライブラリだけで動く。

読むもの（フォルダごと。あるものだけ）:
  metrics.json（統一形式。pub_bench.py 以降）/ eval.json（frame_select.py）/ tum_eval.json・tum_cross_eval.json・tum_size_eval.json /
  arkit_eval.json / quality.json / room.json の capture_quality
再計算はしない。数字は各ファイルに書かれている値そのまま。どの値をどのファイルから取ったかは source 列に残す。

使い方: python experiments/build_leaderboard.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
COLS = ["run", "dataset", "n_views", "input_mode", "cross_05_15_cm", "cross_15_30_cm", "cross_30p_cm", "scale_err_pct",
        "view_scale_spread_pct", "quality_level", "disagreement_mm", "overlap", "structure_ok", "observed_edge_ratio",
        "judge_crit_uncal", "judge_act_uncal", "judge_crit_cal1", "judge_act_cal1", "sec_inference", "source"]


def load(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def put(r: dict, k: str, v) -> None:
    """まだ値が無いときだけ入れる（先に読んだファイルを優先）。"""
    if r.get(k) is None and v is not None:
        r[k] = v


def band(d: dict, *needles: str):
    """日本語・英語どちらのキーでも、距離帯の誤差（中央値 cm）を探す。"""
    for k, v in d.items():
        if isinstance(v, dict) and all(n in k for n in needles) and "abs_error_cm_median" in v:
            return v["abs_error_cm_median"]
    return None


def dataset_of(name: str) -> str:
    for pre, ds in (("tum", "tum"), ("arkit", "arkitscenes"), ("home_1012", "home_1012"), ("home", "home"), ("arcore", "arcore"),
                    ("user_sample_1208", "user_1208"), ("pub_bench", "tum"), ("p1_", "arcore"), ("frame_select", "")):
        if name.startswith(pre):
            return ds
    return ""


def row_for(d: Path) -> dict | None:
    r: dict = {"run": str(d.relative_to(OUT)).replace("\\", "/"), "source": []}
    m = load(d / "metrics.json")
    if m:
        r.update(dataset=m.get("dataset"), n_views=m.get("n_views"), input_mode=m.get("input_mode"),
                 cross_05_15_cm=m.get("cross_05_15_med_cm"), cross_15_30_cm=m.get("cross_15_30_med_cm"), cross_30p_cm=m.get("cross_30p_med_cm"),
                 scale_err_pct=m.get("scale_err_pct"), view_scale_spread_pct=m.get("view_scale_spread_pct"),
                 structure_ok=m.get("structure_ok"), observed_edge_ratio=m.get("observed_edge_ratio"), sec_inference=m.get("sec_inference"))
        q = m.get("capture_quality") or {}
        r.update(quality_level=q.get("level"), disagreement_mm=q.get("disagreement_mm"), overlap=q.get("overlap"))
        j = m.get("judge") or {}
        r.update(judge_crit_uncal=(j.get("uncalibrated") or {}).get("judge_critical_err_rate"), judge_act_uncal=(j.get("uncalibrated") or {}).get("judge_actionable_rate"),
                 judge_crit_cal1=(j.get("calibrated_1pt") or {}).get("judge_critical_err_rate"), judge_act_cal1=(j.get("calibrated_1pt") or {}).get("judge_actionable_rate"))
        r["source"].append("metrics")
    e = load(d / "eval.json")
    if e and "metrics" not in r["source"]:
        put(r, "cross_05_15_cm", band(e, "0.5-1.5")); put(r, "cross_15_30_cm", band(e, "1.5-3")); put(r, "cross_30p_cm", band(e, ">3"))
        if "global_scale" in e:
            put(r, "scale_err_pct", round((e["global_scale"] - 1) * 100, 2))
        put(r, "view_scale_spread_pct", e.get("scale_iqr_pct"))
        q = e.get("capture_quality") or {}
        put(r, "quality_level", q.get("level")); put(r, "disagreement_mm", q.get("disagreement_mm")); put(r, "overlap", q.get("overlap"))
        put(r, "n_views", q.get("n_photos")); put(r, "sec_inference", e.get("sec_inference"))
        r["source"].append("eval")
    c = load(d / "tum_cross_eval.json")
    if c:
        put(r, "cross_05_15_cm", band(c, "別の写真", "0.5")); put(r, "cross_15_30_cm", band(c, "別の写真", "1.5"))
        put(r, "cross_30p_cm", band(c, "別の写真", "3m 以上")); put(r, "n_views", c.get("n_views"))
        r["source"].append("tum_cross")
    s = load(d / "tum_size_eval.json")
    if s:
        put(r, "scale_err_pct", s.get("size_scale_error_pct")); put(r, "view_scale_spread_pct", s.get("per_view_spread_pct"))
        r["source"].append("tum_size")
    for fn in ("tum_eval.json", "arkit_eval.json"):
        t = load(d / fn)
        if t:
            q = t.get("capture_quality") or {}
            put(r, "quality_level", q.get("level")); put(r, "disagreement_mm", q.get("disagreement_mm")); put(r, "overlap", q.get("overlap"))
            put(r, "n_views", q.get("n_photos")); put(r, "input_mode", t.get("input_mode")); put(r, "sec_inference", t.get("sec_inference"))
            st = t.get("structure") or {}
            if st:
                put(r, "structure_ok", "failed" not in st)
                if isinstance(st.get("edges"), int) and st["edges"]:
                    put(r, "observed_edge_ratio", round(st.get("edges_observed", 0) / st["edges"], 3))
            r["source"].append(fn.split(".")[0])
    rm = load(d / "room.json")
    if rm and isinstance(rm, dict):
        q = rm.get("capture_quality") or {}
        put(r, "quality_level", q.get("level")); put(r, "disagreement_mm", q.get("disagreement_mm")); put(r, "overlap", q.get("overlap"))
        st = rm.get("edge_status") or []
        if st:
            put(r, "structure_ok", True); put(r, "observed_edge_ratio", round(st.count("observed") / len(st), 3))
        r["source"].append("room")
    if not r["source"]:
        return None
    put(r, "dataset", dataset_of(r["run"].split("/")[-1]) or dataset_of(r["run"]))
    r["source"] = "+".join(r["source"])
    return r


def main() -> None:
    rows = []
    for d in sorted(p for p in OUT.rglob("*") if p.is_dir() and len(p.relative_to(OUT).parts) <= 3):
        if any(part in ("images", "views", "colmap", "surfaces", "_structure") for part in d.relative_to(OUT).parts):
            continue
        r = row_for(d)
        if r:
            rows.append({k: r.get(k) for k in COLS})
    rows.sort(key=lambda r: (r["dataset"] or "zz", r["run"]))
    with open(HERE / "leaderboard.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)
    fmt = lambda v: "" if v is None else str(v)  # noqa: E731
    lines = ["# 実験結果の一覧（自動生成: experiments/build_leaderboard.py）", "",
             "誤差は「別々の写真に写った 2 点の距離」の中央値（cm）。judge_* は pub_bench.py の配置判定（危険誤判定率・即断率）。空欄は記録なし。", "",
             "| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
    lines += ["| " + " | ".join(fmt(r[k]) for k in COLS) + " |" for r in rows]
    (HERE / "leaderboard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(rows)} 行 → experiments/leaderboard.csv, leaderboard.md")


if __name__ == "__main__":
    main()
