"""Unit and integration tests for RoomFit Colab GPU pipeline, server, and notebook."""
from __future__ import annotations

import base64
import io
import json
import py_compile
import sys
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
COLAB_DIR = REPO_ROOT / "colab"
SERVER_DIR = REPO_ROOT / "server"
for p in (str(REPO_ROOT), str(SERVER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from colab.colab_server import PIPELINE_VERSION, create_app
from colab.gpu_pipeline import (
    MAX_PHOTOS,
    _build_raw_from_ba_depths,
    _finalize_outputs,
    align_per_view_depths_log_ratio,
    estimate_ba_apriltag_scale,
    export_roomfit_json,
    package_bundle_zip,
    ransac_sim3,
    triangulate_multiview_dlt,
    umeyama_sim3,
)
from PIL import Image
from roomfit.ar_views import _rotated, _undistort_K, camera2_to_opencv_dist
from roomfit.remote_gpu import _safe_extract_bundle, probe_remote_gpu, run_remote_gpu_job


# ---------------------------------------------------------------------------
# 1. Syntax, Notebook Validation, and Commercial License Audit
# ---------------------------------------------------------------------------

def test_colab_python_files_compile():
    for fname in ("gpu_pipeline.py", "colab_server.py"):
        py_compile.compile(str(COLAB_DIR / fname), doraise=True)


def test_colab_notebook_valid_json_and_code_cells_compile():
    nb_path = COLAB_DIR / "RoomFit_GPU_Worker.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 4
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) >= 4
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        # Strip IPython line magics / shell escapes before Python compile()
        cleaned = "\n".join(
            "" if line.lstrip().startswith(("!", "%")) else line
            for line in src.splitlines()
        )
        compile(cleaned, f"RoomFit_GPU_Worker.ipynb#cell_{idx}", "exec")


def test_commercial_safe_licenses_no_nc_models():
    forbidden = (
        "DA3-Large",
        "DA3-Giant",
        "DA3-Nested",
        "SuperPoint",
        "MASt3R",
        "Pi3X",
        "naver/mast3r",
        "depth-anything/DA3-LARGE",
        "depth-anything/DA3-GIANT",
    )
    for fname in ("gpu_pipeline.py", "colab_server.py", "RoomFit_GPU_Worker.ipynb"):
        text = (COLAB_DIR / fname).read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in text, f"Non-commercial reference {bad!r} found in {fname}"


# ---------------------------------------------------------------------------
# 2. Pure-Math Geometry Unit Tests
# ---------------------------------------------------------------------------

def test_umeyama_sim3_exact_recovery():
    rng = np.random.default_rng(42)
    src = rng.uniform(-3.0, 3.0, size=(20, 3))
    R_true = Rotation.from_euler("xyz", [25.0, -40.0, 15.0], degrees=True).as_matrix()
    s_true = 2.35
    t_true = np.array([1.2, -0.7, 3.4])
    dst = s_true * (src @ R_true.T) + t_true

    s, R, t = umeyama_sim3(src, dst, with_scale=True)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-9)
    assert np.isclose(s, s_true, rtol=1e-6)
    assert np.allclose(R, R_true, atol=1e-6)
    assert np.allclose(t, t_true, atol=1e-6)

    # Rigid mode (with_scale=False)
    dst_rigid = (src @ R_true.T) + t_true
    s_r, R_r, t_r = umeyama_sim3(src, dst_rigid, with_scale=False)
    assert s_r == 1.0
    assert np.allclose(R_r, R_true, atol=1e-6)
    assert np.allclose(t_r, t_true, atol=1e-6)


def test_ransac_sim3_rejects_jump_outliers():
    rng = np.random.default_rng(123)
    n = 24
    src = rng.uniform(-2.5, 2.5, size=(n, 3))
    R_true = Rotation.from_euler("yxz", [60.0, 12.0, -18.0], degrees=True).as_matrix()
    s_true = 1.82
    t_true = np.array([-0.5, 1.3, 2.1])
    dst = s_true * (src @ R_true.T) + t_true + rng.normal(0.0, 0.005, size=(n, 3))

    # Inject 4 severe 5-meter ARCore tracking jump outliers
    jump_idx = [3, 9, 15, 21]
    dst[jump_idx] += np.array([5.0, -4.0, 3.0])

    s, R, t, inl, res = ransac_sim3(src, dst, inlier_thresh_m=0.06, rounds=300, seed=7)
    assert abs(s - s_true) / s_true < 0.005
    assert np.linalg.norm(t - t_true) < 0.02
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6)
    for j in jump_idx:
        assert not inl[j], f"Jump outlier {j} should be rejected"
    assert inl.sum() == n - len(jump_idx)
    assert float(np.median(res[inl])) < 0.02


def _make_lookat_c2w(pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    z = target - pos
    z /= np.linalg.norm(z)
    up_ref = np.array([0.0, -1.0, 0.0])  # OpenCV camera -Y is world +Y
    x = np.cross(up_ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = pos
    return T


def _project(K: np.ndarray, c2w: np.ndarray, X: np.ndarray) -> np.ndarray:
    R_cw = c2w[:3, :3].T
    t_cw = -R_cw @ c2w[:3, 3]
    pc = R_cw @ X + t_cw
    uv = K @ pc
    return uv[:2] / uv[2]


def test_triangulate_multiview_dlt_and_cheirality():
    K = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 480.0], [0.0, 0.0, 1.0]])
    target = np.array([0.0, 0.0, 2.5])
    cam_positions = [
        np.array([-1.0, 0.1, 0.0]),
        np.array([-0.3, -0.1, 0.1]),
        np.array([0.4, 0.2, -0.1]),
        np.array([1.1, 0.0, 0.05]),
    ]
    c2ws = [_make_lookat_c2w(p, target) for p in cam_positions]
    Ps = []
    uvs = []
    X_true = np.array([0.25, -0.15, 2.6])
    for T in c2ws:
        R_cw = T[:3, :3].T
        t_cw = -R_cw @ T[:3, 3]
        Ps.append(K @ np.hstack([R_cw, t_cw[:, None]]))
        uvs.append(_project(K, T, X_true))

    X_est, err_px, ok_z = triangulate_multiview_dlt(Ps, uvs, c2ws)
    assert ok_z is True
    assert err_px < 1e-6
    assert np.allclose(X_est, X_true, atol=1e-6)

    # Point behind cameras -> cheirality check fails
    X_behind = np.array([0.0, 0.0, -3.0])
    uvs_b = [_project(K, T, X_behind) for T in c2ws]
    _, _, ok_z_b = triangulate_multiview_dlt(Ps, uvs_b, c2ws)
    assert ok_z_b is False


def test_estimate_ba_apriltag_scale_multi_and_single_tag():
    rng = np.random.default_rng(77)
    K = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 480.0], [0.0, 0.0, 1.0]])
    s_true = 2.75  # Metric = s_true * BA_unit
    side_m = 0.150
    side_ba = side_m / s_true

    # Two planar square tags in BA coordinates
    tag0 = np.array([
        [0.0, 0.0, 1.2],
        [side_ba, 0.0, 1.2],
        [side_ba, side_ba, 1.2],
        [0.0, side_ba, 1.2],
    ])
    tag1 = np.array([
        [-0.3, -0.1, 1.3],
        [-0.3 + side_ba, -0.1, 1.3],
        [-0.3 + side_ba, -0.1 + side_ba, 1.3],
        [-0.3, -0.1 + side_ba, 1.3],
    ])
    center = np.array([-0.1, 0.0, 1.25])
    cams = {
        i: _make_lookat_c2w(np.array([-0.6 + 0.4 * i, 0.05 * (i % 2), 0.0]), center)
        for i in range(4)
    }

    dets: dict[int, list[tuple[int, np.ndarray]]] = {}
    for vi, T in cams.items():
        c0 = np.stack([_project(K, T, X) for X in tag0]) + rng.normal(0.0, 0.2, size=(4, 2))
        c1 = np.stack([_project(K, T, X) for X in tag1]) + rng.normal(0.0, 0.2, size=(4, 2))
        dets[vi] = [(0, c0), (1, c1)]

    res = estimate_ba_apriltag_scale({}, cams, K, size_m=side_m, detections_override=dets)
    assert res is not None
    assert res["factor"] is not None
    assert abs(res["factor"] - s_true) / s_true < 0.005
    assert res["n"] == 8  # 2 tags x 4 views
    assert res["n_tags"] == 2
    assert res["spread_pct"] < 1.0

    # Single tag seen from 4 views -> still multi-view calibrated (n=4 >= 2)
    dets_one = {vi: [dets[vi][0]] for vi in cams}
    res_one = estimate_ba_apriltag_scale({}, cams, K, size_m=side_m, detections_override=dets_one)
    assert res_one is not None and res_one["factor"] is not None
    assert abs(res_one["factor"] - s_true) / s_true < 0.005
    assert res_one["n"] == 4
    assert res_one["n_tags"] == 1

    # Single-view tag only -> rejected
    dets_single_view = {0: [dets[0][0]]}
    res_sv = estimate_ba_apriltag_scale({}, cams, K, size_m=side_m, detections_override=dets_single_view)
    assert res_sv is not None and res_sv["factor"] is None
    assert res_sv["detections"][0]["reject"] == "single_view"

    # Skewed rectangle -> rejected
    skew_tag = np.array([
        [0.0, 0.0, 1.2],
        [side_ba * 1.4, 0.0, 1.2],
        [side_ba * 1.4, side_ba, 1.2],
        [0.0, side_ba, 1.2],
    ])
    dets_skew = {
        vi: [(9, np.stack([_project(K, T, X) for X in skew_tag]))]
        for vi, T in cams.items()
    }
    res_sk = estimate_ba_apriltag_scale({}, cams, K, size_m=side_m, detections_override=dets_skew)
    assert res_sk is not None and res_sk["factor"] is None
    assert res_sk["detections"][0]["reject"] == "skewed"


def test_align_per_view_depths_log_ratio_no_eiv_shrinkage():
    rng = np.random.default_rng(99)
    h, w = 120, 160
    true_scales = [1.80, 1.95, 1.65]
    depths = []
    masks = []
    obs_by_view = {}
    for vi, sc in enumerate(true_scales):
        # Smooth depth plane + heavy multiplicative noise (tests EIV bias resistance)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        z_true = 2.0 + 0.005 * xx + 0.003 * yy
        z_model = (z_true / sc) * np.exp(rng.normal(0.0, 0.06, size=(h, w)))
        depths.append(z_model)
        masks.append(np.ones((h, w), dtype=bool))
        obs = []
        for _ in range(120):
            u = float(rng.uniform(5, w - 5))
            v = float(rng.uniform(5, h - 5))
            z_ba = 2.0 + 0.005 * (u - 0.5) + 0.003 * (v - 0.5)
            obs.append((u, v, z_ba))
        obs_by_view[vi] = obs

    aligned, info = align_per_view_depths_log_ratio(depths, masks, obs_by_view, (w, h), input_is_undistorted=True)
    assert len(aligned) == 3
    for est, true_s in zip(info["per_view_scales"], true_scales):
        assert abs(est - true_s) / true_s < 0.025


# ---------------------------------------------------------------------------
# 3. Packaging, Bundle Whitelist, and Standalone .roomfit.json Tests
# ---------------------------------------------------------------------------

def _populate_dummy_job_dir(job_dir: Path) -> None:
    job_dir.mkdir(parents=True, exist_ok=True)
    room = {
        "outline": [[0.0, 0.0], [3.0, 0.0], [3.0, 4.0], [0.0, 4.0]],
        "edge_status": ["observed"] * 4,
        "ceiling_height": 2.45,
        "ceiling_observed": True,
        "obstacles": [],
        "has_mesh": True,
        "scale_source": "ba_marker",
        "meta": {"model": "mapanything-apache", "n_views": 3},
        "diagnostics": {"gpu_backend": "Tesla T4 (15.0GB)", "pipeline_mode": "hybrid_ba_mapanything-apache_tsdf"},
        "surfaces": {
            "walls": [{"edge": 0, "file": "wall_0.jpg", "coverage": 0.9}],
            "floor": {"file": "floor.jpg", "coverage": 0.8, "bbox": [0.0, 0.0, 3.0, 4.0]},
        },
    }
    (job_dir / "room.json").write_text(json.dumps(room), encoding="utf-8")
    (job_dir / "cloud.bin").write_bytes(b"\x00\x01\x02\x03" * 16)
    (job_dir / "mesh.glb").write_bytes(b"glTF\x02\x00\x00\x00" + b"\x00" * 32)
    (job_dir / "views").mkdir(exist_ok=True)
    (job_dir / "views" / "views.json").write_text(json.dumps([{"n": 0, "w": 8, "h": 6}]), encoding="utf-8")
    (job_dir / "views" / "000.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    (job_dir / "views" / "000.xyz").write_bytes(np.zeros((6, 8, 3), dtype=np.float32).tobytes())
    (job_dir / "surfaces").mkdir(exist_ok=True)
    (job_dir / "surfaces" / "wall_0.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    (job_dir / "surfaces" / "floor.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    # Disallowed files that MUST be excluded from bundle.zip
    (job_dir / "surfaces" / "surfaces.json").write_text("{}", encoding="utf-8")
    (job_dir / "views" / "debug.png").write_bytes(b"png")
    (job_dir / "secret.txt").write_text("nope", encoding="utf-8")


def test_package_bundle_zip_matches_remote_gpu_whitelist(tmp_path: Path):
    job_dir = tmp_path / "src_job"
    _populate_dummy_job_dir(job_dir)
    bundle = package_bundle_zip(job_dir, tmp_path / "bundle.zip")

    with zipfile.ZipFile(bundle, "r") as zf:
        names = set(zf.namelist())
    assert names == {
        "room.json",
        "cloud.bin",
        "mesh.glb",
        "views/views.json",
        "views/000.jpg",
        "views/000.xyz",
        "surfaces/wall_0.jpg",
        "surfaces/floor.jpg",
    }

    # Verify server/roomfit/remote_gpu._safe_extract_bundle accepts it with 0 errors
    dst_dir = tmp_path / "extracted_job"
    dst_dir.mkdir()
    room = _safe_extract_bundle(bundle, dst_dir)
    assert room["has_mesh"] is True
    assert (dst_dir / "mesh.glb").read_bytes().startswith(b"glTF")
    assert (dst_dir / "surfaces" / "wall_0.jpg").is_file()


def test_export_roomfit_json_roundtrip(tmp_path: Path):
    job_dir = tmp_path / "job"
    _populate_dummy_job_dir(job_dir)
    out = export_roomfit_json(job_dir, "テスト部屋", tmp_path / "out.roomfit.json")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["app"] == "roomfit"
    assert data["kind"] == "recon"
    assert data["name"] == "テスト部屋"
    assert data["jobResult"]["has_mesh"] is True
    assert base64.b64decode(data["meshGlbB64"]).startswith(b"glTF")
    assert base64.b64decode(data["cloudB64"]) == (job_dir / "cloud.bin").read_bytes()
    assert len(data["views"]) == 1
    assert set(data["surfacesB64"].keys()) == {"wall_0.jpg", "floor.jpg"}


# ---------------------------------------------------------------------------
# 4. FastAPI colab_server.py Auth, Endpoints, and End-to-End remote_gpu Wire Test
# ---------------------------------------------------------------------------

def test_colab_server_refuses_start_without_token(monkeypatch):
    monkeypatch.delenv("ROOMFIT_GPU_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="ROOMFIT_GPU_TOKEN"):
        create_app(token="")


def test_colab_server_auth_health_and_reconstruct():
    calls: list[tuple[str, str, int]] = []

    def fake_photo_runner(paths: list[Path], job_dir: Path, mode: str) -> dict:
        calls.append(("photos", mode, len(paths)))
        _populate_dummy_job_dir(job_dir)
        return json.loads((job_dir / "room.json").read_text(encoding="utf-8"))

    def fake_capture_runner(zip_path: Path, job_dir: Path, mode: str) -> dict:
        calls.append(("capture", mode, zip_path.stat().st_size))
        _populate_dummy_job_dir(job_dir)
        return json.loads((job_dir / "room.json").read_text(encoding="utf-8"))

    token = "secret-colab-token-12345"
    app = create_app(
        token=token,
        photo_runner=fake_photo_runner,
        capture_runner=fake_capture_runner,
        gpu_detector=lambda: ("NVIDIA L4", 24.0),
    )
    client = TestClient(app)
    hdr = {"Authorization": f"Bearer {token}"}

    # Auth enforcement
    assert client.get("/health").status_code == 401
    assert client.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/health", headers={"Authorization": f"Basic {token}"}).status_code == 401

    # /health contract
    r = client.get("/health", headers=hdr)
    assert r.status_code == 200
    body = r.json()
    assert body == {
        "ok": True,
        "gpu": "NVIDIA L4",
        "vram_gb": 24.0,
        "pipeline": PIPELINE_VERSION,
        "max_photos": MAX_PHOTOS,
    }
    assert token not in r.text

    # /reconstruct validation (<2 and >MAX_PHOTOS)
    r_few = client.post(
        "/reconstruct",
        headers=hdr,
        files=[("photos", ("a.jpg", b"\xff\xd8\xff\xd9", "image/jpeg"))],
        data={"mode": "auto"},
    )
    assert r_few.status_code == 400

    r_many = client.post(
        "/reconstruct",
        headers=hdr,
        files=[("photos", (f"{i:03d}.jpg", b"\xff\xd8\xff\xd9", "image/jpeg")) for i in range(MAX_PHOTOS + 1)],
        data={"mode": "auto"},
    )
    assert r_many.status_code == 400

    # /reconstruct valid
    r_ok = client.post(
        "/reconstruct",
        headers=hdr,
        files=[("photos", (f"{i}.jpg", b"\xff\xd8\xff\xd9", "image/jpeg")) for i in range(3)],
        data={"mode": "hybrid"},
    )
    assert r_ok.status_code == 200
    assert r_ok.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(r_ok.content), "r") as zf:
        assert "room.json" in zf.namelist()
        assert "mesh.glb" in zf.namelist()
    assert calls[-1] == ("photos", "hybrid", 3)

    # /reconstruct_capture empty rejected
    r_bad_cap = client.post(
        "/reconstruct_capture",
        headers=hdr,
        files={"capture": ("cap.zip", b"tiny", "application/zip")},
        data={"mode": "auto"},
    )
    assert r_bad_cap.status_code == 400

    # /reconstruct_capture valid
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("session.json", "{}")
    r_cap = client.post(
        "/reconstruct_capture",
        headers=hdr,
        files={"capture": ("cap.zip", buf.getvalue(), "application/zip")},
        data={"mode": "fast_da3"},
    )
    assert r_cap.status_code == 200
    assert r_cap.headers["content-type"] == "application/zip"
    assert calls[-1][0] == "capture" and calls[-1][1] == "fast_da3"


def test_cross_track_remote_gpu_client_against_colab_server(tmp_path: Path):
    """End-to-end wire check: server/roomfit/remote_gpu.py <-> colab/colab_server.py."""
    token = "e2e-wire-token-9876"
    app = create_app(
        token=token,
        photo_runner=lambda paths, job_dir, mode: (_populate_dummy_job_dir(job_dir) or {}),
        capture_runner=lambda zp, job_dir, mode: (_populate_dummy_job_dir(job_dir) or {}),
        gpu_detector=lambda: ("Tesla T4", 15.0),
    )

    cfg = {
        "url": "http://127.0.0.1:8788",
        "token": token,
        "mode": "hybrid",
        "enabled": True,
        "fallback_to_cpu": True,
    }
    with TestClient(app, base_url="http://127.0.0.1:8788") as tc:
        probe = probe_remote_gpu(cfg, client=tc)
        assert probe["ok"] is True
        assert probe["gpu"] == "Tesla T4"
        assert probe["vram_gb"] == 15.0
        assert probe["max_photos"] == MAX_PHOTOS

        # Photos job end-to-end
        job_dir = tmp_path / "job_photos"
        (job_dir / "upload").mkdir(parents=True)
        for i in range(3):
            (job_dir / "upload" / f"{i:03d}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        stages: list[str] = []
        room = run_remote_gpu_job(cfg, job_dir, is_capture=False, progress_cb=stages.append, client=tc)
        assert room["has_mesh"] is True
        assert (job_dir / "mesh.glb").is_file()
        assert (job_dir / "cloud.bin").is_file()
        assert (job_dir / "surfaces" / "wall_0.jpg").is_file()
        assert len(stages) >= 2

        # Capture zip job end-to-end
        cap_job = tmp_path / "job_cap"
        (cap_job / "upload").mkdir(parents=True)
        cap_zip = cap_job / "upload" / "capture.zip"
        with zipfile.ZipFile(cap_zip, "w") as zf:
            zf.writestr("session.json", "{}")
        room_cap = run_remote_gpu_job(cfg, cap_job, is_capture=True, client=tc)
        assert room_cap["has_mesh"] is True
        assert (cap_job / "mesh.glb").is_file()


# ---------------------------------------------------------------------------
# 5. Real Cross-Module Integration Tests (_finalize_outputs & _undistort_K)
# ---------------------------------------------------------------------------

def _ray_box_depth(origin: np.ndarray, dirs: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Distance along unit camera rays from `origin` inside axis-aligned room box [lo, hi]."""
    inv_d = np.where(np.abs(dirs) > 1e-9, 1.0 / np.where(np.abs(dirs) > 1e-9, dirs, 1.0), np.inf)
    t1 = (lo - origin) * inv_d
    t2 = (hi - origin) * inv_d
    tmax = np.maximum(t1, t2)
    t_hit = np.min(np.where(tmax > 1e-4, tmax, np.inf), axis=-1)
    return t_hit


def test_finalize_outputs_real_structure_from_raw_with_up_hint_and_no_upload_dir(tmp_path: Path):
    """Exercises real roomfit.worker.structure_from_raw + surfaces with up_hint and NO job_dir/upload."""
    # Synthetic 4m x 3m x 2.5m room in world coords (Y-up: x in [0,4], y in [0,2.5], z in [0,3])
    lo = np.array([0.0, 0.0, 0.0])
    hi = np.array([4.0, 2.5, 3.0])
    h, w = 96, 128
    K = np.array([[85.0, 0.0, 64.0], [0.0, 85.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # 6 cameras inside the room looking horizontally toward all 4 walls + floor/ceiling
    cam_specs = [
        (np.array([2.0, 1.2, 1.5]), np.array([4.0, 1.1, 1.5])),
        (np.array([2.0, 1.2, 1.5]), np.array([0.0, 1.1, 1.5])),
        (np.array([2.0, 1.2, 1.5]), np.array([2.0, 1.1, 3.0])),
        (np.array([2.0, 1.2, 1.5]), np.array([2.0, 1.1, 0.0])),
        (np.array([1.2, 1.2, 1.0]), np.array([3.8, 0.9, 2.8])),
        (np.array([2.8, 1.2, 2.0]), np.array([0.2, 0.9, 0.2])),
    ]
    c2ws = [_make_lookat_c2w(p, tgt) for p, tgt in cam_specs]

    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)
    rays_cam = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], axis=-1)
    rays_cam /= np.linalg.norm(rays_cam, axis=-1, keepdims=True)

    depths, masks, confs, imgs = [], [], [], []
    src_dir = tmp_path / "external_photos"
    src_dir.mkdir()
    photo_paths: list[Path] = []
    for i, T in enumerate(c2ws):
        rays_w = rays_cam @ T[:3, :3].T
        dist_ray = _ray_box_depth(T[:3, 3], rays_w, lo, hi)
        z_cam = dist_ray * rays_cam[..., 2]
        m = np.isfinite(z_cam) & (z_cam > 0.2) & (z_cam < 8.0)
        depths.append(np.where(m, z_cam, np.nan))
        masks.append(m)
        confs.append(np.ones((h, w), dtype=np.float32) * 5.0)
        img = np.full((h, w, 3), [170 + i * 5, 155, 140], dtype=np.uint8)
        imgs.append(img)
        p = src_dir / f"{i:03d}.jpg"
        Image.fromarray(img).save(p, "JPEG", quality=92)
        photo_paths.append(p)

    raw = _build_raw_from_ba_depths(
        depths_m=depths,
        masks=masks,
        confs=confs,
        view_images=np.stack(imgs),
        c2ws=c2ws,
        src_wh=(w, h),
        K_undist=K,
        meta={"model": "test-synthetic", "n_views": len(c2ws)},
    )

    job_dir = tmp_path / "job_out"
    job_dir.mkdir()
    assert not (job_dir / "upload").exists()

    room = _finalize_outputs(
        raw=raw,
        job_dir=job_dir,
        src_photos=photo_paths,
        pre_images=photo_paths,
        pipeline_mode="hybrid_ba_test_tsdf",
        gpu_info={"gpu": "TestGPU", "vram_gb": 16.0, "device": "cpu"},
        scale_src="ba_ar_sim3",
        up_hint=np.array([0.0, 1.0, 0.0]),
        tsdf_inputs=None,
    )

    assert len(room["outline"]) >= 4
    assert room["scale_source"] == "ba_ar_sim3"
    assert raw["meta"]["ar_up_world"] == [0.0, 1.0, 0.0]
    assert (job_dir / "room.json").is_file()
    assert (job_dir / "cloud.bin").is_file()
    assert (job_dir / "views" / "views.json").is_file()
    assert "surfaces" in room and (len(room["surfaces"]["walls"]) > 0 or room["surfaces"]["floor"] is not None)
    assert any((job_dir / "surfaces").glob("*.jpg"))

    # Verify packaged bundle passes remote_gpu strict whitelist extraction cleanly
    bundle = package_bundle_zip(job_dir, tmp_path / "real_bundle.zip")
    ext_dir = tmp_path / "real_extracted"
    ext_dir.mkdir()
    extracted_room = _safe_extract_bundle(bundle, ext_dir)
    assert extracted_room["scale_source"] == "ba_ar_sim3"


def test_ar_views_undistort_K_signature_matches_colab_usage():
    """Verifies exact roomfit.ar_views._undistort_K(f, dist_cv) tuple return & cv2.undistort flow."""
    import cv2

    f = {"w": 640, "h": 480, "fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0, "q": [0.0, 0.0, 0.0, 1.0], "t": [0.0, 0.0, 0.0]}
    dist_cv = camera2_to_opencv_dist([-0.08, 0.02, 0.0, 0.001, -0.001])
    assert dist_cv is not None
    K_orig, K_use = _undistort_K(f, dist_cv)
    assert K_orig.shape == (3, 3) and K_use.shape == (3, 3)
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    und = cv2.undistort(img, K_orig, dist_cv, None, K_use)
    assert und.shape == (480, 640, 3)
    K_rot, c2w = _rotated(f, K_override=K_use)
    assert K_rot.shape == (3, 3) and c2w.shape == (4, 4)

