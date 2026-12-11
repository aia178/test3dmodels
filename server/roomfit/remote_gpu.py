"""リモート GPU サーバー（Google Colab 等）との安全な接続管理・復元ジョブ転送。

- 設定は DATA_DIR/gpu_config.json に保存（未作成時は環境変数 ROOMFIT_GPU_URL / ROOMFIT_GPU_TOKEN を参照）。
- Bearer トークンはログ出力・GET API 応答へ絶対に含めない。
- URL は厳格な SSRF 検証（https:// のみ、ローカルテスト用の loopback http://127.0.0.1 / localhost のみ許可、プライベート/リンクローカル IP・埋込認証情報は拒否）。
- 返却された bundle.zip は Zip-Slip（.. / 絶対パス）およびホワイトリスト外ファイルを完全に拒否してから展開する。
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
import urllib.parse
import zipfile
from pathlib import Path
from typing import Callable

import httpx

REMOTE_MAX_PHOTOS = 80
ALLOWED_MODES = ("auto", "hybrid", "mapanything", "fast_da3", "high_mapanything")
GPU_CONFIG_FILENAME = "gpu_config.json"
HEALTH_TIMEOUT_SEC = 10.0
RECON_TIMEOUT_SEC = 600.0
MAX_BUNDLE_FILES = 2000
MAX_BUNDLE_UNCOMPRESSED_BYTES = 1024 * 1024 * 1024  # 1 GB 上限（zip bomb 対策）

# bundle.zip 内に許可するファイルパスの厳格なホワイトリスト
_ALLOWED_BUNDLE_MEMBER = re.compile(
    r"^(room\.json|cloud\.bin|mesh\.glb|views/views\.json|views/\d{3}\.(jpg|xyz)|surfaces/(wall_\d{1,3}|floor)\.jpg)$"
)
_BLOCKED_HOSTS = {"metadata.google.internal", "metadata", "169.254.169.254"}
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


class RemoteGpuError(Exception):
    """リモート GPU サーバーとの通信・検証で起きた、利用者へ伝えられるエラー。"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _is_loopback_host(host: str) -> bool:
    h = host.lower().strip("[]")
    if h in _LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def validate_gpu_url(url: str) -> str:
    """SSRF 対策込みで GPU サーバーの URL を検証し、末尾スラッシュを除いた正規化 URL を返す。"""
    raw = (url or "").strip()
    if not raw:
        raise RemoteGpuError("invalid_gpu_url", "Colab GPU の URL を入力してください。")
    parsed = urllib.parse.urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("https", "http"):
        raise RemoteGpuError("invalid_gpu_url", "URL は https:// で始まるアドレスを指定してください。")
    if parsed.username or parsed.password:
        raise RemoteGpuError("invalid_gpu_url", "URL にユーザー名やパスワードを含めることはできません。")
    host = (parsed.hostname or "").lower()
    if not host:
        raise RemoteGpuError("invalid_gpu_url", "URL のホスト名が不正です。")
    if host in _BLOCKED_HOSTS:
        raise RemoteGpuError("invalid_gpu_url", "このホストへの接続は許可されていません。")

    is_loopback = _is_loopback_host(host)
    if scheme == "http" and not is_loopback:
        raise RemoteGpuError("invalid_gpu_url", "外部サーバーには https:// のみ接続できます（http:// は localhost / 127.0.0.1 のみ許可）。")

    if not is_loopback:
        try:
            ip = ipaddress.ip_address(host.strip("[]"))
        except ValueError:
            ip = None
        if ip is not None and (
            ip.is_private
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
            or ip.is_loopback
        ):
            raise RemoteGpuError("invalid_gpu_url", "プライベート IP やリンクローカル IP への接続は許可されていません。")

    if parsed.query or parsed.fragment:
        raise RemoteGpuError("invalid_gpu_url", "URL にクエリ文字列やフラグメントは含められません。")

    clean_path = (parsed.path or "").rstrip("/")
    netloc = parsed.netloc
    return f"{scheme}://{netloc}{clean_path}"


def gpu_url_origin(url: str) -> str:
    """画面・ヘルス表示用に scheme://host[:port] のみを返す（パスや認証情報は出さない）。"""
    if not url:
        return ""
    parsed = urllib.parse.urlparse(url)
    if not parsed.scheme or not parsed.hostname:
        return ""
    host = parsed.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme.lower()}://{host}{port}"


def _default_config() -> dict:
    env_url = os.environ.get("ROOMFIT_GPU_URL", "").strip()
    env_tok = os.environ.get("ROOMFIT_GPU_TOKEN", "").strip()
    env_mode = os.environ.get("ROOMFIT_GPU_MODE", "auto").strip()
    if env_mode not in ALLOWED_MODES:
        env_mode = "auto"
    url = ""
    enabled = False
    if env_url:
        try:
            url = validate_gpu_url(env_url)
            enabled = bool(url and env_tok)
        except RemoteGpuError:
            url = ""
            enabled = False
    return {
        "url": url,
        "token": env_tok,
        "mode": env_mode,
        "enabled": enabled,
        "fallback_to_cpu": True,
    }


def config_path(data_dir: Path) -> Path:
    return Path(data_dir) / GPU_CONFIG_FILENAME


def load_gpu_config(data_dir: Path) -> dict:
    """DATA_DIR/gpu_config.json から設定を読む（無ければ環境変数から初期値を生成）。"""
    p = config_path(data_dir)
    if not p.exists():
        return _default_config()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return _default_config()
    except Exception:
        return _default_config()
    mode = raw.get("mode", "auto")
    if mode not in ALLOWED_MODES:
        mode = "auto"
    url = str(raw.get("url") or "").strip()
    if url:
        try:
            url = validate_gpu_url(url)
        except RemoteGpuError:
            url = ""
    token = str(raw.get("token") or "").strip()
    enabled = bool(raw.get("enabled", False)) and bool(url)
    return {
        "url": url,
        "token": token,
        "mode": mode,
        "enabled": enabled,
        "fallback_to_cpu": bool(raw.get("fallback_to_cpu", True)),
    }


def save_gpu_config(data_dir: Path, cfg: dict) -> dict:
    """設定を原子的に保存する。POSIX 環境では所有者のみ読み書き可能 (0600) にする。"""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    mode = cfg.get("mode", "auto")
    if mode not in ALLOWED_MODES:
        raise RemoteGpuError("invalid_mode", f"不正な復元モードです: {mode}")
    url = str(cfg.get("url") or "").strip()
    if url:
        url = validate_gpu_url(url)
    clean = {
        "url": url,
        "token": str(cfg.get("token") or "").strip(),
        "mode": mode,
        "enabled": bool(cfg.get("enabled", False)) and bool(url),
        "fallback_to_cpu": bool(cfg.get("fallback_to_cpu", True)),
    }
    p = config_path(data_dir)
    tmp = data_dir / f"{GPU_CONFIG_FILENAME}.tmp"
    tmp.write_text(json.dumps(clean, ensure_ascii=False), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, p)
    return clean


def clear_gpu_config(data_dir: Path) -> dict:
    """リモート GPU 設定を消去してローカル CPU モードへ戻す。"""
    return save_gpu_config(
        data_dir,
        {"url": "", "token": "", "mode": "auto", "enabled": False, "fallback_to_cpu": True},
    )


def mask_gpu_config(cfg: dict) -> dict:
    """API 応答用の安全な設定辞書（生トークンは決して返さない）。"""
    url = str(cfg.get("url") or "")
    token_set = bool(cfg.get("token"))
    configured = bool(url and token_set)
    return {
        "configured": configured,
        "enabled": bool(cfg.get("enabled", False)) and bool(url),
        "url": url,
        "token_set": token_set,
        "mode": cfg.get("mode", "auto"),
        "fallback_to_cpu": bool(cfg.get("fallback_to_cpu", True)),
    }


def _auth_headers(token: str) -> dict[str, str]:
    tok = (token or "").strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def probe_remote_gpu(cfg: dict, client: httpx.Client | None = None) -> dict:
    """GET {url}/health へ問い合わせ、GPU 名・VRAM・上限枚数などを返す。"""
    url = validate_gpu_url(cfg.get("url", ""))
    headers = _auth_headers(cfg.get("token", ""))
    close_client = client is None
    if client is None:
        client = httpx.Client(timeout=HEALTH_TIMEOUT_SEC, follow_redirects=False)
    try:
        r = client.get(f"{url}/health", headers=headers)
        if r.status_code in (401, 403):
            return {"ok": False, "error": "認証に失敗しました。Colab に表示されたトークンを確認してください。"}
        if r.status_code >= 400:
            return {"ok": False, "error": f"リモート GPU サーバーがエラーを返しました (HTTP {r.status_code})。"}
        data = r.json()
        if not isinstance(data, dict) or not data.get("ok"):
            return {"ok": False, "error": "リモート GPU サーバーの応答形式が不正です。"}
        return {
            "ok": True,
            "gpu": str(data.get("gpu") or "GPU"),
            "vram_gb": data.get("vram_gb"),
            "pipeline": str(data.get("pipeline") or ""),
            "max_photos": int(data.get("max_photos") or REMOTE_MAX_PHOTOS),
            "error": None,
        }
    except httpx.TimeoutException:
        return {"ok": False, "error": "リモート GPU サーバーへの接続がタイムアウトしました。Colab が起動中か確認してください。"}
    except httpx.HTTPError:
        return {"ok": False, "error": "リモート GPU サーバーに接続できませんでした。URL と Colab の起動状態を確認してください。"}
    except Exception:
        return {"ok": False, "error": "リモート GPU サーバーの応答を読み取れませんでした。"}
    finally:
        if close_client:
            client.close()


def _safe_extract_bundle(bundle_path: Path, job_dir: Path) -> dict:
    """bundle.zip の全エントリを厳格に検証（Zip-Slip・ホワイトリスト・展開サイズ上限）して job_dir へ展開し room.json を返す。"""
    try:
        zf = zipfile.ZipFile(bundle_path, "r")
    except zipfile.BadZipFile as e:
        raise RemoteGpuError("corrupt_bundle", "リモート GPU から返された結果ファイル（zip）が壊れています。") from e

    with zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        if len(infos) > MAX_BUNDLE_FILES:
            raise RemoteGpuError("corrupt_bundle", "リモート GPU の結果ファイル数が上限を超えています。")
        total_size = sum(info.file_size for info in infos)
        if total_size > MAX_BUNDLE_UNCOMPRESSED_BYTES:
            raise RemoteGpuError("corrupt_bundle", "リモート GPU の結果ファイルサイズが大きすぎます。")

        root = job_dir.resolve()
        has_room_json = False
        validated: list[tuple[zipfile.ZipInfo, Path]] = []
        for info in infos:
            name = info.filename.replace("\\", "/")
            if name.startswith("/") or name.startswith("..") or "/../" in f"/{name}/" or ":" in name:
                raise RemoteGpuError("unsafe_bundle", f"不正なパスが含まれています: {info.filename}")
            if not _ALLOWED_BUNDLE_MEMBER.fullmatch(name):
                raise RemoteGpuError("unsafe_bundle", f"許可されていないファイルが含まれています: {name}")
            dest = (root / name).resolve()
            try:
                dest.relative_to(root)
            except ValueError as e:
                raise RemoteGpuError("unsafe_bundle", f"展開先がジョブフォルダ外です: {name}") from e
            if name == "room.json":
                has_room_json = True
            validated.append((info, dest))

        if not has_room_json:
            raise RemoteGpuError("corrupt_bundle", "リモート GPU の結果に room.json が含まれていません。")

        for info, dest in validated:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, open(dest, "wb") as dst_f:
                while True:
                    chunk = src_f.read(65536)
                    if not chunk:
                        break
                    dst_f.write(chunk)

    room_path = job_dir / "room.json"
    try:
        room = json.loads(room_path.read_text(encoding="utf-8"))
        if not isinstance(room, dict):
            raise ValueError("room.json is not an object")
    except Exception as e:
        raise RemoteGpuError("corrupt_bundle", "リモート GPU の room.json を読み取れませんでした。") from e

    room["has_mesh"] = (job_dir / "mesh.glb").exists()
    room_path.write_text(json.dumps(room, ensure_ascii=False), encoding="utf-8")
    return room


def run_remote_gpu_job(
    cfg: dict,
    job_dir: Path,
    is_capture: bool,
    progress_cb: Callable[[str], None] = lambda s: None,
    client: httpx.Client | None = None,
) -> dict:
    """アップロード済みの写真または ARCore zip をリモート GPU へ送り、返却された bundle.zip を検証・展開する。"""
    url = validate_gpu_url(cfg.get("url", ""))
    mode = cfg.get("mode", "auto")
    if mode not in ALLOWED_MODES:
        mode = "auto"
    headers = _auth_headers(cfg.get("token", ""))
    up_dir = job_dir / "upload"
    src_files = sorted(up_dir.iterdir()) if up_dir.exists() else []
    if not src_files:
        raise RemoteGpuError("no_input", "送信する入力ファイルが見つかりません。")

    endpoint = f"{url}/reconstruct_capture" if is_capture else f"{url}/reconstruct"
    bundle_path = job_dir / "remote_bundle.zip"
    progress_cb("Colab GPU へ送信中...")

    close_client = client is None
    if client is None:
        timeout = httpx.Timeout(connect=15.0, read=RECON_TIMEOUT_SEC, write=120.0, pool=15.0)
        client = httpx.Client(timeout=timeout, follow_redirects=False)

    open_handles = []
    try:
        if is_capture:
            f_handle = open(src_files[0], "rb")
            open_handles.append(f_handle)
            files = [("capture", (src_files[0].name, f_handle, "application/zip"))]
        else:
            files = []
            for p in src_files:
                f_handle = open(p, "rb")
                open_handles.append(f_handle)
                files.append(("photos", (p.name, f_handle, "application/octet-stream")))

        progress_cb("Colab GPU で超高精度復元中...")
        with client.stream("POST", endpoint, headers=headers, files=files, data={"mode": mode}) as resp:
            if resp.status_code in (401, 403):
                raise RemoteGpuError(
                    "gpu_auth_failed",
                    "Colab GPU の認証に失敗しました。Colab が起動中か、URLとトークンを確認してください。",
                )
            if resp.status_code >= 400:
                detail = ""
                try:
                    body = resp.read().decode("utf-8", errors="ignore")[:240]
                    parsed_err = json.loads(body)
                    if isinstance(parsed_err, dict) and parsed_err.get("detail"):
                        detail = str(parsed_err["detail"])
                except Exception:
                    detail = ""
                msg = f"Colab GPU での復元に失敗しました (HTTP {resp.status_code})" + (f": {detail}" if detail else "。")
                raise RemoteGpuError("gpu_server_error", msg)

            with open(bundle_path, "wb") as out_f:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    if chunk:
                        out_f.write(chunk)
    except RemoteGpuError:
        raise
    except httpx.TimeoutException as e:
        raise RemoteGpuError(
            "gpu_timeout",
            "Colab GPU の応答がタイムアウトしました。枚数を減らすか、Colab の実行状態を確認してください。",
        ) from e
    except httpx.HTTPError as e:
        raise RemoteGpuError(
            "gpu_unreachable",
            "Colab GPU に接続できませんでした。Colab が起動中か、URLとトークンを確認してください。",
        ) from e
    finally:
        for fh in open_handles:
            try:
                fh.close()
            except Exception:
                pass
        if close_client:
            client.close()

    try:
        return _safe_extract_bundle(bundle_path, job_dir)
    finally:
        try:
            if bundle_path.exists():
                bundle_path.unlink()
        except OSError:
            pass
