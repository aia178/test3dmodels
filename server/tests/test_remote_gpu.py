"""リモート GPU ブリッジ（roomfit.remote_gpu）と /api/gpu・mesh.glb 配信・CPU フォールバックのテスト。"""
from __future__ import annotations

import io
import json
import sys
import time
import zipfile
from pathlib import Path

import httpx
import pytest
from PIL import Image

from roomfit import remote_gpu, worker
from roomfit.remote_gpu import (
    REMOTE_MAX_PHOTOS,
    RemoteGpuError,
    load_gpu_config,
    mask_gpu_config,
    probe_remote_gpu,
    run_remote_gpu_job,
    save_gpu_config,
    validate_gpu_url,
)

OWNER_A = "a" * 40
OWNER_B = "b" * 40
SECRET_TOK = "super-secret-colab-token-98765"


def _make_bundle(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in entries.items():
            z.writestr(name, data)
    return buf.getvalue()


def _valid_bundle_bytes(with_mesh: bool = True) -> bytes:
    entries = {
        "room.json": json.dumps({"format": 1, "outline": [[0, 0], [3, 0], [3, 2], [0, 2]]}).encode("utf-8"),
        "cloud.bin": b"\x00" * 32,
        "views/views.json": b"[]",
        "views/000.jpg": b"\xff\xd8\xff",
        "views/000.xyz": b"\x00\x00\x00\x00\x00\x00",
        "surfaces/wall_0.jpg": b"\xff\xd8\xff",
    }
    if with_mesh:
        entries["mesh.glb"] = b"glTF\x02\x00\x00\x00fake-glb"
    return _make_bundle(entries)


def _jpg_bytes(size=(320, 240), color=(120, 140, 160)) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", size, color).save(b, "JPEG")
    return b.getvalue()


# ------------------------------------------------------------ 1. SSRF 検証


@pytest.mark.parametrize(
    "good_url,expected",
    [
        ("https://abc-def.trycloudflare.com/", "https://abc-def.trycloudflare.com"),
        ("https://gpu.example.org:8443/prefix/", "https://gpu.example.org:8443/prefix"),
        ("http://127.0.0.1:8788/", "http://127.0.0.1:8788"),
        ("http://localhost:8788", "http://localhost:8788"),
    ],
)
def test_validate_gpu_url_accepts_safe_urls(good_url, expected):
    assert validate_gpu_url(good_url) == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "file:///etc/passwd",
        "ftp://gpu.example.com",
        "http://abc.trycloudflare.com",            # 外部は https のみ
        "https://169.254.169.254/latest/meta-data",  # リンクローカル
        "https://10.0.0.5:8788",                   # プライベート IP
        "https://192.168.1.10:8788",               # プライベート IP
        "https://172.16.0.2:8788",                 # プライベート IP
        "https://0.0.0.0:8788",
        "https://metadata.google.internal",
        "https://user:pass@abc.trycloudflare.com",  # 認証情報埋込禁止
        "https://abc.trycloudflare.com?token=1",    # クエリ禁止
    ],
)
def test_validate_gpu_url_blocks_ssrf(bad_url):
    with pytest.raises(RemoteGpuError) as exc:
        validate_gpu_url(bad_url)
    assert exc.value.code == "invalid_gpu_url"


# ------------------------------------------------------------ 2. 設定・プローブ・転送・Zip-Slip


def test_gpu_config_env_seed_and_token_masking(tmp_path, monkeypatch):
    monkeypatch.setenv("ROOMFIT_GPU_URL", "https://seed.trycloudflare.com/")
    monkeypatch.setenv("ROOMFIT_GPU_TOKEN", SECRET_TOK)
    cfg = load_gpu_config(tmp_path)
    assert cfg["url"] == "https://seed.trycloudflare.com" and cfg["enabled"] is True
    masked = mask_gpu_config(cfg)
    assert masked["configured"] is True and masked["token_set"] is True
    assert SECRET_TOK not in json.dumps(masked)


def test_probe_remote_gpu_auth_and_success():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.headers.get("authorization") != f"Bearer {SECRET_TOK}":
            return httpx.Response(401, json={"detail": "unauthorized"})
        assert req.url.path == "/health"
        return httpx.Response(200, json={"ok": True, "gpu": "Tesla T4", "vram_gb": 15.0, "pipeline": "hybrid-ba-tsdf-v1", "max_photos": 80})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    bad = probe_remote_gpu({"url": "https://ok.trycloudflare.com", "token": "wrong"}, client=client)
    assert bad["ok"] is False and "トークン" in bad["error"]
    ok = probe_remote_gpu({"url": "https://ok.trycloudflare.com", "token": SECRET_TOK}, client=client)
    assert ok["ok"] is True and ok["gpu"] == "Tesla T4" and ok["vram_gb"] == 15.0 and ok["max_photos"] == 80


def test_run_remote_gpu_job_photos_and_capture(tmp_path):
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("authorization") == f"Bearer {SECRET_TOK}"
        body = req.read()
        seen.append((req.url.path, b'name="mode"' in body, b'name="photos"' in body, b'name="capture"' in body))
        return httpx.Response(200, content=_valid_bundle_bytes(with_mesh=True), headers={"content-type": "application/zip"})

    cfg = {"url": "https://gpu.trycloudflare.com", "token": SECRET_TOK, "mode": "hybrid", "enabled": True}

    # 写真ジョブ
    job1 = tmp_path / "j1"
    (job1 / "upload").mkdir(parents=True)
    for i in range(3):
        (job1 / "upload" / f"{i:03d}.jpg").write_bytes(_jpg_bytes())
    stages = []
    client1 = httpx.Client(transport=httpx.MockTransport(handler))
    room1 = run_remote_gpu_job(cfg, job1, is_capture=False, progress_cb=stages.append, client=client1)
    assert room1["has_mesh"] is True
    assert (job1 / "mesh.glb").read_bytes().startswith(b"glTF")
    assert (job1 / "surfaces" / "wall_0.jpg").exists()
    assert seen[-1] == ("/reconstruct", True, True, False)
    assert any("Colab GPU" in s for s in stages)

    # ARCore capture zip ジョブ
    job2 = tmp_path / "j2"
    (job2 / "upload").mkdir(parents=True)
    (job2 / "upload" / "000.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    client2 = httpx.Client(transport=httpx.MockTransport(handler))
    room2 = run_remote_gpu_job(cfg, job2, is_capture=True, client=client2)
    assert room2["has_mesh"] is True
    assert seen[-1] == ("/reconstruct_capture", True, False, True)


@pytest.mark.parametrize(
    "evil_entries",
    [
        {"room.json": b"{}", "../escape.txt": b"pwn"},
        {"room.json": b"{}", "/abs/evil.txt": b"pwn"},
        {"room.json": b"{}", "views/../../evil.txt": b"pwn"},
        {"room.json": b"{}", "payload.sh": b"rm -rf /"},
        {"cloud.bin": b"abc"},  # room.json 欠落
    ],
)
def test_bundle_extract_rejects_zip_slip_and_disallowed_files(tmp_path, evil_entries):
    bundle = _make_bundle(evil_entries)
    job = tmp_path / "j"
    (job / "upload").mkdir(parents=True)
    (job / "upload" / "000.jpg").write_bytes(_jpg_bytes())
    client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, content=bundle)))
    cfg = {"url": "https://gpu.trycloudflare.com", "token": SECRET_TOK, "mode": "auto", "enabled": True}
    with pytest.raises(RemoteGpuError) as exc:
        run_remote_gpu_job(cfg, job, is_capture=False, client=client)
    assert exc.value.code in ("unsafe_bundle", "corrupt_bundle")
    assert not (tmp_path / "escape.txt").exists()


# ------------------------------------------------------------ 3. FastAPI エンドポイント & mesh.glb 配信


@pytest.fixture()
def api_client(tmp_path, monkeypatch):
    monkeypatch.setenv("ROOMFIT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ROOMFIT_WEB_DIST", str(tmp_path / "no-web"))
    monkeypatch.delenv("ROOMFIT_GPU_URL", raising=False)
    monkeypatch.delenv("ROOMFIT_GPU_TOKEN", raising=False)
    for m in [k for k in sys.modules if k.startswith("roomfit.app")]:
        del sys.modules[m]
    import roomfit.jobs as jobs
    from fastapi.testclient import TestClient

    fake = tmp_path / "fake_worker.py"
    fake.write_text(
        "import json,sys,pathlib\n"
        "d=pathlib.Path(sys.argv[1])\n"
        "(d/'room.json').write_text(json.dumps({'outline':[[0,0],[1,0],[1,1],[0,1]],'has_mesh':True}))\n"
        "(d/'cloud.bin').write_bytes(b'')\n"
        "(d/'mesh.glb').write_bytes(b'glTF\\x02\\x00\\x00\\x00meshdata')\n"
        "(d/'status.json').write_text(json.dumps({'stage':'done'}))\n",
        encoding="utf-8",
    )
    real_popen = jobs.subprocess.Popen
    monkeypatch.setattr(
        jobs.subprocess,
        "Popen",
        lambda args, **kw: real_popen([sys.executable, str(fake), args[-1]], **{k: v for k, v in kw.items() if k != "cwd"}),
    )
    import roomfit.app as app_mod

    return TestClient(app_mod.app), app_mod


def _wait_done(client, job_id, owner=OWNER_A, timeout=15):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{job_id}", headers={"X-Owner": owner}).json()
        if j["state"] in ("done", "failed"):
            return j
        time.sleep(0.15)
    raise AssertionError("timeout")


def test_gpu_endpoints_health_max_photos_and_mesh_serving(api_client, monkeypatch):
    c, app_mod = api_client
    # 初期状態: ローカル CPU (max_photos=40, gpu_enabled=False)
    h0 = c.get("/api/health").json()
    assert h0["gpu_enabled"] is False and h0["max_photos"] == 40
    assert "外部のサービスへは送信しません" in h0["photo_destination"]
    g0 = c.get("/api/gpu").json()
    assert g0["configured"] is False and g0["token_set"] is False and "token" not in g0

    # SSRF URL は 400 で拒否
    assert c.post("/api/gpu", json={"url": "http://169.254.169.254", "token": SECRET_TOK}, headers={"X-Owner": OWNER_A}).status_code == 400
    # オーナーヘッダ無しは 401
    assert c.post("/api/gpu", json={"url": "https://gpu.trycloudflare.com", "token": SECRET_TOK}).status_code == 401

    # プローブ成功で保存・有効化
    monkeypatch.setattr(
        app_mod,
        "probe_remote_gpu",
        lambda cfg: {"ok": True, "gpu": "NVIDIA L4", "vram_gb": 24.0, "pipeline": "hybrid-ba-tsdf-v1", "max_photos": 80, "error": None},
    )
    r = c.post(
        "/api/gpu",
        json={"url": "https://gpu.trycloudflare.com/subpath", "token": SECRET_TOK, "mode": "hybrid", "enabled": True, "fallback_to_cpu": True},
        headers={"X-Owner": OWNER_A},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True and body["health"]["gpu"] == "NVIDIA L4"
    assert body["config"]["token_set"] is True and SECRET_TOK not in json.dumps(body)

    # GET /api/gpu でも生トークンは出ない
    g1 = c.get("/api/gpu").json()
    assert g1["enabled"] is True and g1["token_set"] is True and SECRET_TOK not in json.dumps(g1)

    # token 省略 + 同一 URL で mode 変更しても保存トークンが維持される
    r_upd = c.post(
        "/api/gpu",
        json={"url": "https://gpu.trycloudflare.com/subpath", "mode": "auto", "enabled": True},
        headers={"X-Owner": OWNER_A},
    )
    assert r_upd.status_code == 200 and load_gpu_config(app_mod.DATA_DIR)["token"] == SECRET_TOK

    # /api/health が動的に max_photos=80・gpu_url(scheme+hostのみ)・送信先を更新し、ローカル torch 無しでも recon_available=True
    monkeypatch.setattr(app_mod, "_local_recon_available", lambda: (False, "no torch"))
    h1 = c.get("/api/health").json()
    assert h1["gpu_enabled"] is True and h1["max_photos"] == REMOTE_MAX_PHOTOS == 80
    assert h1["gpu_url"] == "https://gpu.trycloudflare.com"
    assert h1["recon_available"] is True and "リモート GPU" in h1["photo_destination"]

    # 45 枚アップロード（ローカル上限 40 を超えるが GPU 有効時は 80 まで受付）＋ mesh.glb の所有者保護ダウンロード
    img = _jpg_bytes()
    files = [("photos", (f"p{i:02d}.jpg", img, "image/jpeg")) for i in range(45)]
    created = c.post("/api/jobs", files=files, headers={"X-Owner": OWNER_A})
    assert created.status_code == 200
    jid = created.json()["id"]
    st = _wait_done(c, jid)
    assert st["state"] == "done" and st["has_mesh"] is True

    m_ok = c.get(f"/api/jobs/{jid}/mesh.glb", headers={"X-Owner": OWNER_A})
    assert m_ok.status_code == 200 and m_ok.headers["content-type"] == "model/gltf-binary"
    assert m_ok.content.startswith(b"glTF")
    assert c.get(f"/api/jobs/{jid}/mesh.glb", headers={"X-Owner": OWNER_B}).status_code == 404

    # DELETE /api/gpu でローカル CPU へ戻る
    d = c.delete("/api/gpu", headers={"X-Owner": OWNER_A})
    assert d.status_code == 200 and d.json()["config"]["enabled"] is False
    h2 = c.get("/api/health").json()
    assert h2["gpu_enabled"] is False and h2["max_photos"] == 40


# ------------------------------------------------------------ 4. worker.main のリモート実行 & CPU フォールバック


def test_worker_remote_gpu_and_cpu_fallback(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    job_dir = data_dir / "jobs" / "job1"
    (job_dir / "upload").mkdir(parents=True)
    for i in range(3):
        (job_dir / "upload" / f"{i:03d}.jpg").write_bytes(_jpg_bytes())
    monkeypatch.setenv("ROOMFIT_DATA_DIR", str(data_dir))

    # 1) fallback_to_cpu=False で GPU 接続失敗 → 日本語メッセージで失敗終了 (rc=2)、トークン漏洩なし
    save_gpu_config(data_dir, {"url": "https://down.trycloudflare.com", "token": SECRET_TOK, "mode": "auto", "enabled": True, "fallback_to_cpu": False})
    monkeypatch.setattr(
        remote_gpu,
        "run_remote_gpu_job",
        lambda *a, **kw: (_ for _ in ()).throw(RemoteGpuError("gpu_unreachable", "Colab GPU に接続できませんでした。")),
    )
    rc = worker.main(job_dir)
    assert rc == 2
    st = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
    assert st["stage"] == "failed" and st["error_code"] == "gpu_unreachable"
    assert SECRET_TOK not in json.dumps(st)

    # 2) fallback_to_cpu=True で GPU 接続失敗 → ローカル CPU パイプラインへ自動切替し gpu_fallback.log にトークンを書かない
    save_gpu_config(data_dir, {"url": "https://down.trycloudflare.com", "token": SECRET_TOK, "mode": "auto", "enabled": True, "fallback_to_cpu": True})
    monkeypatch.setattr(worker, "_local_recon_available", lambda: True)
    cpu_called = {"ran": False}

    def fake_cpu(imgs, **kw):
        cpu_called["ran"] = True
        return {"points": [[0, 0, 0]], "colors": [[0, 0, 0]], "conf": [1.0], "cam_index": [0], "cam2world": [[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]], "meta": {}}

    monkeypatch.setattr("roomfit.reconstruct.preprocess_images", lambda src, out: [Path(p) for p in src])
    monkeypatch.setattr("roomfit.reconstruct.run_mapanything", fake_cpu)
    monkeypatch.setattr("roomfit.reconstruct.save_raw", lambda raw, p: None)
    monkeypatch.setattr(worker, "structure_from_raw", lambda raw, jd: {"outline": [], "has_mesh": False})
    monkeypatch.setattr(worker, "job_views", lambda raw, room, jd: None)
    rc2 = worker.main(job_dir)
    assert rc2 == 0 and cpu_called["ran"] is True
    fb_log = (job_dir / "gpu_fallback.log").read_text(encoding="utf-8")
    assert "fallback_to_cpu" in fb_log and SECRET_TOK not in fb_log
