"""RoomFit Remote GPU FastAPI Server (runs on Google Colab T4 / L4 / A100).

Implements the exact wire contract with `server/roomfit/remote_gpu.py`:
  - Constant-time Bearer token auth (`Authorization: Bearer <ROOMFIT_GPU_TOKEN>`)
  - `GET /health` -> GPU name, VRAM GB, pipeline version, max_photos (80)
  - `POST /reconstruct` -> multipart `photos` + optional `mode` -> `application/zip` (`bundle.zip`)
  - `POST /reconstruct_capture` -> multipart `capture` (.zip) + optional `mode` -> `application/zip` (`bundle.zip`)
  - Serializes GPU jobs with an `asyncio.Lock` and flushes CUDA cache between runs.

Launch on Colab:
  ROOMFIT_GPU_TOKEN=<secret> uvicorn colab.colab_server:app --host 127.0.0.1 --port 8788
"""
from __future__ import annotations

import asyncio
import gc
import hmac
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response

try:
    from colab.gpu_pipeline import (
        ALLOWED_MODES,
        MAX_PHOTOS,
        package_bundle_zip,
        reconstruct_capture_zip,
        reconstruct_photos,
    )
except ImportError:  # Running directly from inside colab/
    from gpu_pipeline import (  # type: ignore
        ALLOWED_MODES,
        MAX_PHOTOS,
        package_bundle_zip,
        reconstruct_capture_zip,
        reconstruct_photos,
    )

PIPELINE_VERSION = "hybrid-ba-tsdf-v1"
MAX_UPLOAD_MB = 300


def _detect_gpu() -> tuple[str, float]:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return props.name, round(props.total_memory / (1024 ** 3), 2)
    except Exception:
        pass
    return "CPU", 0.0


def _clear_gpu_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def create_app(
    token: str | None = None,
    photo_runner: Callable[[list[Path], Path, str], dict[str, Any]] | None = None,
    capture_runner: Callable[[Path, Path, str], dict[str, Any]] | None = None,
    gpu_detector: Callable[[], tuple[str, float]] | None = None,
) -> FastAPI:
    """Create the RoomFit Remote GPU FastAPI app. Refuses to start if no Bearer token is set."""
    expected_token = (token if token is not None else os.environ.get("ROOMFIT_GPU_TOKEN", "")).strip()
    if not expected_token:
        raise RuntimeError(
            "ROOMFIT_GPU_TOKEN environment variable is required to start colab_server.py "
            "(refusing to start without authentication)."
        )

    run_photos = photo_runner or reconstruct_photos
    run_capture = capture_runner or reconstruct_capture_zip
    detect_gpu = gpu_detector or _detect_gpu
    gpu_lock = asyncio.Lock()

    app = FastAPI(title="RoomFit Remote GPU Worker", version=PIPELINE_VERSION)

    def require_bearer(authorization: str | None = Header(default=None)) -> None:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing or malformed Bearer token")
        supplied = authorization[7:].strip()
        if not hmac.compare_digest(supplied.encode("utf-8"), expected_token.encode("utf-8")):
            raise HTTPException(status_code=401, detail="Invalid Bearer token")

    @app.get("/health")
    def health(_: None = Depends(require_bearer)) -> dict[str, Any]:
        gpu_name, vram_gb = detect_gpu()
        return {
            "ok": True,
            "gpu": gpu_name,
            "vram_gb": vram_gb,
            "pipeline": PIPELINE_VERSION,
            "max_photos": MAX_PHOTOS,
        }

    @app.post("/reconstruct")
    async def reconstruct(
        photos: list[UploadFile] = File(...),
        mode: str = Form(default="auto"),
        _: None = Depends(require_bearer),
    ) -> Response:
        if len(photos) < 2:
            raise HTTPException(status_code=400, detail="At least 2 photos are required")
        if len(photos) > MAX_PHOTOS:
            raise HTTPException(status_code=400, detail=f"Too many photos (max {MAX_PHOTOS})")
        mode_clean = mode if mode in ALLOWED_MODES else "auto"

        async with gpu_lock:
            with tempfile.TemporaryDirectory(prefix="roomfit_gpu_photos_") as td:
                td_path = Path(td)
                up_dir = td_path / "upload"
                job_dir = td_path / "job"
                up_dir.mkdir(parents=True, exist_ok=True)
                job_dir.mkdir(parents=True, exist_ok=True)

                saved: list[Path] = []
                total_bytes = 0
                for idx, uf in enumerate(photos):
                    raw_bytes = await uf.read()
                    total_bytes += len(raw_bytes)
                    if total_bytes > MAX_UPLOAD_MB * 1024 * 1024:
                        raise HTTPException(status_code=413, detail=f"Upload exceeds {MAX_UPLOAD_MB} MB limit")
                    ext = Path(uf.filename or f"{idx:03d}.jpg").suffix.lower()
                    if ext not in (".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"):
                        ext = ".jpg"
                    # Preserve original stem order in filename suffix for deterministic fallback sorting
                    dst = up_dir / f"{idx:03d}{ext}"
                    dst.write_bytes(raw_bytes)
                    saved.append(dst)

                try:
                    await asyncio.to_thread(run_photos, saved, job_dir, mode_clean)
                    bundle_path = package_bundle_zip(job_dir, td_path / "bundle.zip")
                    bundle_bytes = bundle_path.read_bytes()
                except HTTPException:
                    raise
                except Exception as exc:
                    raise HTTPException(status_code=500, detail=f"GPU reconstruction failed: {exc}") from exc
                finally:
                    _clear_gpu_cache()

        return Response(
            content=bundle_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="bundle.zip"'},
        )

    @app.post("/reconstruct_capture")
    async def reconstruct_capture(
        capture: UploadFile = File(...),
        mode: str = Form(default="auto"),
        _: None = Depends(require_bearer),
    ) -> Response:
        mode_clean = mode if mode in ALLOWED_MODES else "auto"

        async with gpu_lock:
            with tempfile.TemporaryDirectory(prefix="roomfit_gpu_cap_") as td:
                td_path = Path(td)
                zip_path = td_path / "capture.zip"
                job_dir = td_path / "job"
                job_dir.mkdir(parents=True, exist_ok=True)

                raw_bytes = await capture.read()
                if len(raw_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(status_code=413, detail=f"Capture zip exceeds {MAX_UPLOAD_MB} MB limit")
                if len(raw_bytes) < 22:
                    raise HTTPException(status_code=400, detail="Invalid or empty capture zip")
                zip_path.write_bytes(raw_bytes)

                try:
                    await asyncio.to_thread(run_capture, zip_path, job_dir, mode_clean)
                    bundle_path = package_bundle_zip(job_dir, td_path / "bundle.zip")
                    bundle_bytes = bundle_path.read_bytes()
                except HTTPException:
                    raise
                except Exception as exc:
                    raise HTTPException(status_code=500, detail=f"GPU capture reconstruction failed: {exc}") from exc
                finally:
                    _clear_gpu_cache()

        return Response(
            content=bundle_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="bundle.zip"'},
        )

    return app


def main() -> None:
    import uvicorn

    host = os.environ.get("ROOMFIT_GPU_HOST", "127.0.0.1")
    port = int(os.environ.get("ROOMFIT_GPU_PORT", "8788"))
    app_inst = create_app()
    uvicorn.run(app_inst, host=host, port=port, log_level="info")


# Module-level app for `uvicorn colab.colab_server:app` (only instantiated when token is present)
if os.environ.get("ROOMFIT_GPU_TOKEN", "").strip():
    app = create_app()


if __name__ == "__main__":
    main()
