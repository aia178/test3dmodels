"""写真から点群とカメラ姿勢を推定する（MapAnything, CPU）。

- 使う重み: facebook/map-anything-apache（Apache 2.0 として公開されているもの）。
  CC BY-NC の facebook/map-anything は使わない。
- GPU は前提にしない。CUDA があれば使うが、無くても CPU で実行する。
- 出力の縮尺はモデルの推定値。実測で確認するまで「未補正」として扱う。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MODEL_ID = "facebook/map-anything-apache"
MAX_SIDE = 1024

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass


def _exif_datetime_from_image(im: Image.Image) -> str | None:
    """EXIF の撮影日時（DateTimeOriginal / DateTimeDigitized / DateTime）を返す。無ければ None。"""
    try:
        exif = im.getexif()
        if not exif:
            return None
        sub = exif.get_ifd(0x8769)  # ExifOffset IFD
        for tag in (36867, 36868):  # DateTimeOriginal, DateTimeDigitized
            val = sub.get(tag) if sub else None
            if isinstance(val, str) and val.strip():
                return val.strip()
        val = exif.get(306)         # DateTime
        if isinstance(val, str) and val.strip():
            return val.strip()
    except Exception:
        return None
    return None


def exif_datetime(path: Path) -> str | None:
    try:
        with Image.open(path) as im:
            return _exif_datetime_from_image(im)
    except Exception:
        return None


def sort_paths_by_exif(paths: list[Path]) -> list[Path]:
    """EXIF の撮影日時（無ければファイル名順）で写真を並べ替える。EXIF が 2 枚以上あるときだけ時刻順を使う。"""
    if len(paths) < 2:
        return list(paths)
    dts = [exif_datetime(p) for p in paths]
    if sum(d is not None for d in dts) < 2:
        return list(paths)
    indexed = list(enumerate(zip(paths, dts)))
    indexed.sort(key=lambda item: (item[1][1] is None, item[1][1] or "", item[1][0].name, item[0]))
    return [item[1][0] for item in indexed]


def choose_target_size(image_paths: list[Path], resolution_set: int = 518) -> tuple[int, int]:
    """複数チャンクで解像度が食い違わないよう、全写真の平均アスペクト比から共通の入力サイズ (W, H) を決める。"""
    from mapanything.utils.image import find_closest_aspect_ratio

    ars = []
    for p in image_paths:
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
            ars.append(w / max(h, 1))
    avg_ar = sum(ars) / max(len(ars), 1)
    return find_closest_aspect_ratio(avg_ar, resolution_set)


def preprocess_images(src_paths: list[Path], out_dir: Path) -> list[Path]:
    """EXIF の向きを画素へ反映し、EXIF（位置情報など）を落として保存する。壊れた画像は例外にする。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for i, sp in enumerate(src_paths):
        with Image.open(sp) as im:
            im.load()
            im = ImageOps.exif_transpose(im).convert("RGB")
            if max(im.size) > MAX_SIDE:
                r = MAX_SIDE / max(im.size)
                im = im.resize((round(im.width * r), round(im.height * r)), Image.LANCZOS)
            dp = out_dir / f"{i:03d}.jpg"
            im.save(dp, "JPEG", quality=92)
            out.append(dp)
    return out


def load_model():
    """モデルを読み込む。範囲に分けて何回か復元するとき、読み込みを 1 回で済ませるために分けてある。"""
    import torch
    from mapanything.models import MapAnything

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return MapAnything.from_pretrained(MODEL_ID).to(device).eval()


def run_mapanything(image_paths: list[Path], on_stage=lambda s: None, focal_35mm: float | None = None,
                    model=None, views=None, target_size: tuple[int, int] | None = None) -> dict:
    """focal_35mm: 写真の EXIF にある 35mm 換算の焦点距離。渡すと、カメラの画角を推定に任せず既知として与える。
    model: load_model() で読み込み済みのモデル。渡さなければここで読み込む。
    views: 写真に加えてカメラ情報・位置・奥行きなどを付けた入力（mapanything の preprocess_inputs の結果）。渡すと image_paths の代わりに使う。
    target_size: (W, H) を渡すと全チャンクで同一解像度にそろえる（縦横混在でチャンク間の画像サイズが食い違うのを防ぐ）。"""
    import torch
    from mapanything.utils.image import load_images

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    if model is None:
        on_stage("loading_model")
        model = load_model()
    t_load = time.time() - t0

    resize_kw = {"resize_mode": "fixed_size", "size": target_size} if target_size is not None else {}
    if views is not None:
        pass
    elif focal_35mm:
        import math

        from mapanything.utils.image import preprocess_inputs

        raw_views = []
        for p in image_paths:
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB"))
            h, w = arr.shape[:2]
            f = focal_35mm / 43.267 * math.hypot(w, h)  # 35mm 換算は対角 43.267mm が基準
            K = torch.tensor([[f, 0, (w - 1) / 2.0], [0, f, (h - 1) / 2.0], [0, 0, 1]], dtype=torch.float32)
            raw_views.append({"img": torch.from_numpy(arr.copy()), "intrinsics": K})
        views = preprocess_inputs(raw_views, **resize_kw)
    else:
        views = load_images([str(p) for p in image_paths], **resize_kw)

    # MapAnything はいずれかの view に camera_poses がある場合、view 0 にも camera_poses が必須。
    # 部分的な AR 信頼区間（view 0 が未信頼）で落ちないよう、先頭へ信頼済み view を移してから推論し、結果を元の順へ戻す。
    posed_idx = [i for i, v in enumerate(views) if "camera_poses" in v]
    perm: list[int] | None = None
    infer_views = views
    if posed_idx and 0 not in posed_idx:
        ref = posed_idx[0]
        perm = [ref] + [i for i in range(len(views)) if i != ref]
        infer_views = [views[i] for i in perm]

    use_amp = False
    amp_dtype = "bf16"
    if device == "cuda":
        cap = torch.cuda.get_device_capability(0)
        # Turing (T4, sm_75) reports software-emulated bf16=True in PyTorch 2.14,
        # which disables Flash/MemEfficient SDPA and blows up attention memory (16GB+ OOM).
        # Require Ampere+ (sm_80) for bf16; use fp16 on sm_70..75 so O(N) SDPA stays active.
        if cap >= (8, 0) and torch.cuda.is_bf16_supported():
            use_amp, amp_dtype = True, "bf16"
        elif cap >= (7, 0):
            use_amp, amp_dtype = True, "fp16"

    on_stage("inferring")
    t1 = time.time()
    with torch.inference_mode():
        preds_raw = model.infer(
            infer_views,
            memory_efficient_inference=True,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            apply_mask=True,
            mask_edges=True,
            apply_confidence_mask=False,
        )
    t_inf = time.time() - t1

    if perm is not None:
        preds = [None] * len(views)
        for pos, orig_i in enumerate(perm):
            preds[orig_i] = preds_raw[pos]
    else:
        preds = preds_raw

    pts, cols, conf, cam_idx, poses, intr, sizes, masks, view_imgs = [], [], [], [], [], [], [], [], []
    for vi, pr in enumerate(preds):
        p3 = pr["pts3d"][0].float().cpu().numpy()            # (H,W,3) world
        img = pr["img_no_norm"][0].float().cpu().numpy()     # (H,W,3) 0..1
        cf = pr["conf"][0].float().cpu().numpy()             # (H,W)
        mk = pr["mask"][0].cpu().numpy().reshape(cf.shape).astype(bool)
        ok = mk & np.isfinite(p3).all(axis=-1)
        pts.append(p3[ok].astype(np.float32))
        cols.append((np.clip(img[ok], 0, 1) * 255).astype(np.uint8))
        conf.append(cf[ok].astype(np.float32))
        cam_idx.append(np.full(int(ok.sum()), vi, dtype=np.int32))
        poses.append(pr["camera_poses"][0].float().cpu().numpy())
        intr.append(pr["intrinsics"][0].float().cpu().numpy())
        sizes.append(list(cf.shape))
        masks.append(np.packbits(ok.ravel()))
        view_imgs.append((np.clip(img, 0, 1) * 255).astype(np.uint8))
    msf = preds[0].get("metric_scaling_factor")
    return {
        "points": np.concatenate(pts),
        "colors": np.concatenate(cols),
        "conf": np.concatenate(conf),
        "cam_index": np.concatenate(cam_idx),
        "cam2world": np.stack(poses).astype(np.float64),
        "intrinsics": np.stack(intr).astype(np.float64),
        "image_hw": np.array(sizes),
        # view ごとの有効画素（行優先・ビット詰め）。points はこの順に並んでいる
        "valid_bits": np.concatenate(masks),
        # モデルが見た画像（view ごとに同じ大きさ）。写真の上で位置を選ぶ機能で使う
        "view_images": np.stack(view_imgs),
        "meta": {
            "model": MODEL_ID,
            "device": device,
            "n_views": len(preds),
            "sec_model_load": round(t_load, 1),
            "sec_inference": round(t_inf, 1),
            "metric_scaling_factor": None if msf is None else float(np.asarray(msf.float().cpu()).ravel()[0]),
            "focal_35mm_given": focal_35mm,
        },
    }


def save_raw(result: dict, path: Path) -> None:
    arrays = {k: v for k, v in result.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(path, **arrays, meta=json.dumps(result["meta"]))


def load_raw(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    out = {k: z[k] for k in z.files if k != "meta"}
    out["meta"] = json.loads(str(z["meta"]))
    return out
