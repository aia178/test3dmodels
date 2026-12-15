"""pub_bench.py の一部の run を Colab の GPU でまとめて回し、metrics.json などだけを持ち帰る。

CPU では重い「しきい値（製品の MIN_OVERLAP）× 開始のずらし」と「枚数 × ずらし」を、GPU で一度に回すためのもの。
送るもの: server/roomfit/*.py、experiments の pub_bench.py・frame_select.py・tum_eval.py、TUM の候補コマ（5 コマおき）だけ（約 70MB）。
持ち帰るもの: 各 run の metrics.json・frames.json・room.json・ログ（raw.npz は持ち帰らない）。
終わったら必ずセッションを止める（コンピューティング ユニットの節約）。

使い方: experiments/ext/colabenv/Scripts/python.exe experiments/run_colab_pubbench.py <run名> [<run名> ...] [--gpu=T4]
"""
from __future__ import annotations

import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import run_colab_1208 as rc  # noqa: E402

rc.SESSION = "roomfit-pubbench"
READY = HERE / "out" / "colab_ready"
LOCAL_OUT = HERE / "out" / "pub_bench_20261211"
TUM = HERE / "data" / "tum" / "rgbd_dataset_freiburg1_room"
BATCH = 5   # 1 回の exec で回す run の数（exec のタイムアウトに収める）

SETUP = r'''
import subprocess, sys, zipfile, time
from pathlib import Path
t0 = time.time()
try:
    import mapanything  # noqa
except Exception:
    pkgs = ["huggingface-hub>=0.29", "hydra-core>=1.3", "natsort>=8.4", "orjson>=3.10", "python-box>=7.0", "uniception==0.1.7",
            "kornia>=0.7", "timm>=1.0", "einops>=0.8", "safetensors>=0.4", "shapely>=2.0", "scikit-learn>=1.5", "plyfile>=1.1", "trimesh>=4.6"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/facebookresearch/map-anything.git"], check=True)
rf = Path("/content/rf")
if not (rf / "experiments" / "pub_bench.py").exists():
    for z in ("/content/pb_code.zip", "/content/pb_tum.zip"):
        zipfile.ZipFile(z).extractall(rf)
import torch
print("SETUP_OK", round(time.time() - t0, 1), torch.cuda.get_device_name(0), flush=True)
'''

RUN_TMPL = r'''
import subprocess, sys, zipfile
from pathlib import Path
rf = Path("/content/rf")
out = rf / "experiments" / "out" / "pub_bench_20261211"
names = {names!r}
for nm in names:
    if (out / nm / "metrics.json").exists():
        print("skip", nm, flush=True); continue
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{{nm}}.log", "w") as log:
        rc = subprocess.call([sys.executable, str(rf / "experiments" / "pub_bench.py"), "run", nm], stdout=log, stderr=subprocess.STDOUT, cwd=str(rf / "server"))
    print("done", nm, rc, open(out / f"{{nm}}.log").read()[-600:], flush=True)
res = Path("/content/out_pubbench"); res.mkdir(exist_ok=True)
with zipfile.ZipFile(res / "results.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for p in out.rglob("*"):
        if p.is_file() and (p.name in ("metrics.json", "frames.json", "room.json") or p.suffix == ".log"):
            zf.write(p, p.relative_to(out))
print("ZIPPED", flush=True)
'''


def make_archives() -> tuple[Path, Path]:
    READY.mkdir(parents=True, exist_ok=True)
    code = READY / "pb_code.zip"
    with zipfile.ZipFile(code, "w", zipfile.ZIP_DEFLATED) as zf:
        for py in sorted((REPO / "server" / "roomfit").glob("*.py")):
            zf.write(py, f"server/roomfit/{py.name}")
        for name in ("pub_bench.py", "frame_select.py", "tum_eval.py"):
            zf.write(HERE / name, f"experiments/{name}")
    tum = READY / "pb_tum.zip"
    if not tum.exists():
        # 候補コマの一覧は server の Python（numpy あり）で出す。この CLI 用の環境には numpy が無い
        import subprocess
        lst = subprocess.run(["uv", "run", "python", "-c",
                              "import sys;sys.path.insert(0,'../experiments');import frame_select as f;"
                              "[print(x['rgb'], x['depth'], sep=chr(10)) for x in f.load_tum()]"],
                             cwd=REPO / "server", capture_output=True, text=True, check=True).stdout.split()
        with zipfile.ZipFile(tum, "w", zipfile.ZIP_STORED) as zf:
            for fn in ("rgb.txt", "depth.txt", "groundtruth.txt"):
                zf.write(TUM / fn, f"experiments/data/tum/rgbd_dataset_freiburg1_room/{fn}")
            for s in lst:
                p = Path(s)
                zf.write(p, f"experiments/data/tum/rgbd_dataset_freiburg1_room/{p.relative_to(TUM).as_posix()}")
    return code, tum


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    gpu = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--gpu=")), "T4")
    code, tum = make_archives()
    print(f"code {code.stat().st_size / 1024:.0f}KB, tum {tum.stat().st_size / 1024 ** 2:.1f}MB", flush=True)
    res = rc.run_colab(["new", "-s", rc.SESSION, "--gpu", gpu], check=False, timeout=300)
    if res.returncode != 0:
        raise SystemExit(f"GPU ({gpu}) を確保できませんでした")
    try:
        rc.exec_code("from pathlib import Path; Path('/content/_parts').mkdir(exist_ok=True)", timeout=60)
        rc.upload_chunked(code, "/content/pb_code.zip")
        rc.upload_chunked(tum, "/content/pb_tum.zip")
        rc.exec_code(SETUP, timeout=900)
        for i in range(0, len(args), BATCH):
            rc.exec_code(RUN_TMPL.format(names=args[i:i + BATCH]), timeout=3000)
            with tempfile.TemporaryDirectory() as td:
                rc.download_remote_dir("/content/out_pubbench", Path(td))
                z = Path(td) / "results.zip"
                if z.exists():
                    zipfile.ZipFile(z).extractall(LOCAL_OUT / "colab")
                    print(f"saved → {LOCAL_OUT / 'colab'}", flush=True)
    finally:
        print("=== Colab セッションを停止 ===", flush=True)
        rc.run_colab(["stop", "-s", rc.SESSION], check=False, timeout=60)
        rc.run_colab(["usage"], check=False, timeout=60)


if __name__ == "__main__":
    main()
