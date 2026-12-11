"""撮影アプリの記録を MapAnything の入力にする処理（roomfit.ar_views）と、その受付・ジョブの流れのテスト。作り物の記録を使う（精度の証明ではない）。"""
import io
import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from roomfit import ar_views, worker
from roomfit.ar_views import extract_capture, plan_views
from roomfit.arcore_import import GL_FROM_CV, CaptureError, quat_to_rot

W, H = 640, 480
FX, FY, CX, CY = 480.0, 470.0, 322.0, 236.0


def _frame(i: int, x: float) -> dict:
    return {"id": f"{i:03d}", "timestampNs": int(i * 5e8), "tracking": "TRACKING", "t": [x, 1.4, 0.0], "q": [0.0, 0.0, 0.0, 1.0],
            "fx": FX, "fy": FY, "cx": CX, "cy": CY, "w": W, "h": H}


def _capture(folder, n=6, step=0.2):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (folder / f"{i:03d}.json").write_text(json.dumps(_frame(i, i * step)), encoding="utf-8")
        Image.new("RGB", (W, H), (20 * i, 100, 150)).save(folder / f"{i:03d}.jpg")
    return folder


def _check(trusted):
    def check(folder):
        ids = sorted(p.stem for p in folder.glob("[0-9][0-9][0-9].json"))
        return {"status": "ok", "frame_ids": ids, "use_pose": [i in trusted for i in ids], "extent_m": 1.0, "scale_cue": "ok", "pairs": []}
    return check


def _zip(files: dict) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return b.getvalue()


def test_extract_keeps_only_capture_files_flat(tmp_path):
    zp = tmp_path / "c.zip"
    zp.write_bytes(_zip({"rec/001.json": "{}", "rec/001.jpg": b"x", "rec/session.json": "{}", "../evil.json": "{}", "rec/notes.txt": "x"}))
    out = extract_capture(zp, tmp_path / "capture")
    assert sorted(p.name for p in out.iterdir()) == ["001.jpg", "001.json", "session.json"]
    assert not (tmp_path / "evil.json").exists()


def test_rotated_pose_and_intrinsics_project_like_the_original_photo(tmp_path):
    """縦向きに回した写真の OpenCV 0 始まり画素 (u', v') は、元の写真の (H - 1 - v, u) になる。"""
    f = _frame(0, 0.0)
    f["q"] = [0.1, 0.2, -0.05, 0.97]
    f["q"] = list(np.array(f["q"]) / np.linalg.norm(f["q"]))
    K_rot, c2w_rot = ar_views._rotated(f)
    c2w = np.eye(4)
    c2w[:3, :3] = quat_to_rot(f["q"]) @ GL_FROM_CV
    c2w[:3, 3] = f["t"]
    P = c2w[:3, :3] @ np.array([0.3, -0.2, 2.0]) + c2w[:3, 3]

    def project(T, K):
        pc = (P - T[:3, 3]) @ T[:3, :3]
        uv = K @ pc
        return uv[:2] / uv[2]
    u, v = project(c2w, np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]]))
    u2, v2 = project(c2w_rot, K_rot)
    assert np.allclose([u2, v2], [H - 1.0 - v, u], atol=1e-6)


def test_positions_go_only_to_frames_that_passed_the_check(tmp_path):
    folder = _capture(tmp_path / "cap")
    plan = plan_views(folder, check=_check({"002", "003", "004"}))
    assert len(plan["ids"]) >= 3
    assert plan["posed"] == [fid in {"002", "003", "004"} for fid in plan["ids"]]
    assert "pairs" not in plan["pose_check"] and plan["pose_check"]["status"] == "ok"


@pytest.mark.parametrize("status", ["unchecked", "rejected"])
def test_no_positions_when_the_check_cannot_vouch(tmp_path, status):
    folder = _capture(tmp_path / "cap")
    chk = _check({"000", "001", "002", "003", "004", "005"})
    plan = plan_views(folder, check=lambda f: {**chk(f), "status": status})
    assert not any(plan["posed"])


def test_too_few_photos_is_a_capture_error(tmp_path):
    folder = _capture(tmp_path / "cap", n=2)
    with pytest.raises(CaptureError):
        plan_views(folder, check=_check(set()))


def test_job_from_capture_passes_positions_and_marks_scale_source(tmp_path, monkeypatch):
    job = tmp_path / "job"
    (job / "upload").mkdir(parents=True)
    src = _capture(tmp_path / "cap")
    (job / "upload" / "000.zip").write_bytes(_zip({p.name: p.read_bytes() for p in src.iterdir()}))
    monkeypatch.setattr("roomfit.ar_check.check_capture", _check({"001", "002", "003", "004"}))
    seen = {}

    def fake_run(paths, on_stage=lambda s: None, views=None, **kw):
        seen["n"], seen["posed"] = len(paths), ["camera_poses" in v for v in views]
        return {"meta": {"model": "fake"}}
    monkeypatch.setattr("roomfit.reconstruct.run_mapanything", fake_run)
    raw = worker.run_ar_capture(job / "upload" / "000.zip", job)
    assert seen["n"] == len(raw["meta"]["ar_frames"]["ids"]) and seen["posed"] == raw["meta"]["ar_frames"]["posed"]
    assert any(seen["posed"]) and not all(seen["posed"])
    assert worker.scale_source(raw["meta"]) == "ar_pose"
    assert worker.scale_source({**raw["meta"], "pose_check": {"scale_cue": "weak"}}) == "ar_pose_weak"
    assert worker.scale_source({"model": "x"}) == "model"


def test_run_mapanything_permutes_view0_when_partial_ar_posed(tmp_path):
    """部分的な AR 区間で view 0 に camera_poses が無い場合でも、推論前に view 0 へ入れ替えてから元順へ戻すこと。"""
    import torch
    from mapanything.utils.inference import validate_input_views_for_inference
    from roomfit.reconstruct import run_mapanything

    class StrictDummyModel:
        def infer(self, views, **kw):
            validate_input_views_for_inference(views)
            out = []
            for v in views:
                tag = float(v["idx"][0])
                out.append({
                    "pts3d": torch.full((1, 4, 4, 3), tag),
                    "img_no_norm": torch.full((1, 4, 4, 3), tag / 10.0),
                    "conf": torch.ones((1, 4, 4)),
                    "mask": torch.ones((1, 4, 4, 1), dtype=torch.bool),
                    "camera_poses": torch.eye(4).unsqueeze(0) * 1.0,
                    "intrinsics": torch.eye(3).unsqueeze(0),
                    "metric_scaling_factor": torch.tensor([1.0]),
                })
                out[-1]["camera_poses"][0, 0, 3] = tag
            return out

    views = []
    for i in range(4):
        v = {"img": torch.zeros((1, 3, 4, 4)), "data_norm_type": ["dinov2"], "idx": [i]}
        if i in (2, 3):  # view 0 は未信頼、view 2, 3 だけ posed
            v["camera_poses"] = torch.eye(4).unsqueeze(0)
        views.append(v)
    res = run_mapanything([tmp_path / f"{i}.jpg" for i in range(4)], model=StrictDummyModel(), views=views)
    # 出力は元の時系列順 0, 1, 2, 3 へ戻っている
    assert np.allclose(res["cam2world"][:, 0, 3], [0.0, 1.0, 2.0, 3.0])
    assert res["meta"]["n_views"] == 4


def test_plan_views_recomputes_extent_on_selected_posed_frames(tmp_path):
    """extent_m と scale_cue は全記録ではなく、実際に選んだ posed コマだけで再計算されること。"""
    folder = _capture(tmp_path / "cap", n=6, step=0.1)
    # 信頼区間は 001..003 (幅 0.2m < 0.5m) だが check() は仮に大きな extent_m=2.0 を返しているケース
    def fake_check(f):
        ids = sorted(p.stem for p in f.glob("[0-9][0-9][0-9].json"))
        return {"status": "partial", "frame_ids": ids, "use_pose": [i in {"001", "002", "003"} for i in ids],
                "extent_m": 2.0, "scale_cue": "ok", "pairs": []}
    plan = plan_views(folder, check=fake_check)
    assert plan["pose_check"]["extent_m"] == pytest.approx(0.2, abs=1e-3)
    assert plan["pose_check"]["scale_cue"] == "weak"


def test_build_views_gates_depth_strictly_on_hardware_depth_flag(tmp_path):
    """非 ToF 端末のソフトウェア深度は MapAnything へ渡さず、hasHardwareDepth=True のときだけ渡すこと。"""
    folder = _capture(tmp_path / "cap", n=4, step=0.2)
    for i in range(4):
        fid = f"{i:03d}"
        j = json.loads((folder / f"{fid}.json").read_text(encoding="utf-8"))
        j.update({"rawW": 16, "rawH": 12, "rawPoseDiffMs": 5.0})
        (folder / f"{fid}.json").write_text(json.dumps(j), encoding="utf-8")
        np.full((12, 16), 2000, dtype="<u2").tofile(folder / f"{fid}.rawdepth16")
        np.full((12, 16), 255, dtype=np.uint8).tofile(folder / f"{fid}.conf8")
    plan = plan_views(folder, check=_check({"000", "001", "002", "003"}))
    # session.json に hasHardwareDepth が無い → depth_z は渡さない
    _, views_no_hw = ar_views.build_views(folder, tmp_path / "out1", plan)
    assert all("depth_z" not in v for v in views_no_hw)
    # session.json に hasHardwareDepth=True がある → depth_z を渡す
    (folder / "session.json").write_text(json.dumps({"hasHardwareDepth": True}), encoding="utf-8")
    _, views_hw = ar_views.build_views(folder, tmp_path / "out2", plan)
    assert all("depth_z" in v for v in views_hw)


def test_job_views_supports_arcore_capture_zip_layout(tmp_path):
    """ARCore 記録ジョブ（upload/000.zip + capture/NNN.jpg）でも job_views が動作し、テクスチャとマーカー縮尺が使えること。"""
    job = tmp_path / "job"
    (job / "upload").mkdir(parents=True)
    (job / "upload" / "000.zip").write_bytes(b"zip")
    cap = _capture(job / "capture", n=3, step=0.2)
    (job / "images").mkdir()
    for i in range(3):
        with Image.open(cap / f"{i:03d}.jpg") as im:
            im.convert("RGB").rotate(-90, expand=True).save(job / "images" / f"{i:03d}.jpg")
    hm, wm = 16, 12
    masks = [np.ones((hm, wm), dtype=bool) for _ in range(3)]
    raw = {
        "points": np.zeros((3 * hm * wm, 3), dtype=np.float32),
        "cam2world": np.stack([np.eye(4)] * 3),
        "intrinsics": np.stack([np.eye(3)] * 3),
        "image_hw": np.array([[hm, wm]] * 3),
        "valid_bits": np.concatenate([np.packbits(m.ravel()) for m in masks]),
        "meta": {"ar_frames": {"ids": ["000", "001", "002"], "posed": [True, True, True]}},
    }
    room = {"T_room_from_world": np.eye(4).tolist()}
    views = worker.job_views(raw, room, job)
    assert views is not None and len(views) == 3
    # 元の 640×480 写真が縦向き（480×640 -> shape (640, 480, 3)）で読み込まれている
    assert views[0].photo.shape == (W, H, 3)


def test_camera2_lens_distortion_undistorts_and_propagates_K_undist(tmp_path):
    """Camera2 [k1, k2, k3, p1, p2] -> OpenCV [k1, k2, p1, p2, k3] 変換と歪み補正・K_undist 伝播、および未設定/ゼロ時の無変更を検証する。"""
    assert ar_views.camera2_to_opencv_dist(None) is None
    assert ar_views.camera2_to_opencv_dist([0.0, 0.0, 0.0, 0.0, 0.0]) is None
    assert ar_views.camera2_to_opencv_dist([0.1, 0.2]) is None
    cv_dist = ar_views.camera2_to_opencv_dist([-0.2, 0.05, -0.01, 0.002, -0.003])
    assert np.allclose(cv_dist, [-0.2, 0.05, 0.002, -0.003, -0.01])

    # 市松模様を描いた写真で、ゼロ歪み時は無変更、非ゼロ歪み時は画素と K_undist が両方変わることを確認
    folder = _capture(tmp_path / "cap", n=4, step=0.2)
    yy, xx = np.mgrid[0:H, 0:W]
    checker = (((xx // 20 + yy // 20) % 2) * 200 + 25).astype(np.uint8)
    rgb_img = np.repeat(checker[..., None], 3, axis=-1)
    for i in range(4):
        Image.fromarray(rgb_img).save(folder / f"{i:03d}.jpg")

    # 1) 歪みなし（all-zero）: no-op
    (folder / "session.json").write_text(json.dumps({"lensDistortion": [0.0, 0.0, 0.0, 0.0, 0.0]}), encoding="utf-8")
    plan_zero = plan_views(folder, check=_check({"000", "001", "002", "003"}))
    assert plan_zero["undistorted"] is False
    paths0, views0 = ar_views.build_views(folder, tmp_path / "out_zero", plan_zero)

    # 2) 非ゼロ歪み（樽型 k1=-0.22）: undistort 適用 + K_undist が plan["K"] と preprocess_inputs 後 intrinsics へ伝播
    (folder / "session.json").write_text(json.dumps({"lensDistortion": [-0.22, 0.06, -0.01, 0.001, -0.001]}), encoding="utf-8")
    plan_ud = plan_views(folder, check=_check({"000", "001", "002", "003"}))
    assert plan_ud["undistorted"] is True
    assert not np.allclose(plan_ud["K"][0], plan_zero["K"][0])
    paths1, views1 = ar_views.build_views(folder, tmp_path / "out_ud", plan_ud)
    assert not np.allclose(views1[0]["intrinsics"].numpy(), views0[0]["intrinsics"].numpy())
    # 保存画像も歪み補正により変化している
    im0 = np.asarray(Image.open(paths0[0]))
    im1 = np.asarray(Image.open(paths1[0]))
    assert float(np.abs(im1.astype(float) - im0.astype(float)).mean()) > 5.0
