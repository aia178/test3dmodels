import { diag, ownerToken } from './db';

export class ApiError extends Error {
  status: number;
  files?: string[];
  /** offline: サーバーに届かない / http: サーバーが理由つきで断った */
  kind: 'offline' | 'http';
  constructor(kind: 'offline' | 'http', status: number, message: string, files?: string[]) {
    super(message);
    this.kind = kind; this.status = status; this.files = files;
  }
}

async function call(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  headers.set('X-Owner', await ownerToken());
  let res: Response;
  try {
    res = await fetch(path, { ...init, headers });
  } catch {
    diag(`api offline ${path}`);
    throw new ApiError('offline', 0, 'サーバーに接続できません。通信の状態と、RoomFit サーバーが起動しているかを確認してください。');
  }
  if (!res.ok) {
    let message = `サーバーでエラーが起きました（${res.status}）。`;
    let files: string[] | undefined;
    try {
      const body = await res.json();
      const d = body?.detail;
      if (typeof d === 'string') message = d;
      else if (d?.message) { message = d.message; files = d.files; }
    } catch { /* 本文なし */ }
    if (res.status === 502 || res.status === 504) message = 'RoomFit サーバーが起動していないようです。起動してからもう一度お試しください。';
    diag(`api ${res.status} ${path}`);
    throw new ApiError(res.status >= 502 && res.status <= 504 ? 'offline' : 'http', res.status, message, files);
  }
  return res;
}

export interface Health {
  recon_available: boolean;
  recon_unavailable_reason: string | null;
  pipeline: string;
  min_photos: number;
  max_photos: number;
  products: { rakuten: boolean };
  photo_destination: string;
  gpu_configured?: boolean;
  gpu_enabled?: boolean;
  gpu_url?: string | null;
}
export const health = async (): Promise<Health> => (await call('/api/health')).json();

export interface GpuConfig {
  configured: boolean;
  enabled: boolean;
  url: string;
  token_set: boolean;
  mode: string;
  fallback_to_cpu: boolean;
}

export interface GpuProbeResult {
  ok: boolean;
  gpu?: string | null;
  vram_gb?: number | null;
  pipeline?: string | null;
  max_photos?: number | null;
  error?: string | null;
}

export interface GpuSetPayload {
  url: string;
  token?: string;
  mode?: string;
  enabled?: boolean;
  fallback_to_cpu?: boolean;
}

export interface GpuSetResponse {
  config?: GpuConfig;
  probe?: GpuProbeResult;
  health?: GpuProbeResult;
  configured?: boolean;
  enabled?: boolean;
  url?: string;
  token_set?: boolean;
  mode?: string;
  fallback_to_cpu?: boolean;
  ok?: boolean;
  gpu?: string | null;
  vram_gb?: number | null;
  pipeline?: string | null;
  max_photos?: number | null;
  error?: string | null;
}

/** POST /api/gpu の応答（ネスト形式・フラット形式の両方に対応）から config と probe を取り出す。 */
export function normalizeGpuSetResponse(raw: GpuSetResponse): { config: GpuConfig; probe: GpuProbeResult | null } {
  const c = raw.config ?? raw;
  const config: GpuConfig = {
    configured: Boolean(c.configured ?? c.url),
    enabled: Boolean(c.enabled),
    url: typeof c.url === 'string' ? c.url : '',
    token_set: Boolean(c.token_set),
    mode: typeof c.mode === 'string' ? c.mode : 'auto',
    fallback_to_cpu: c.fallback_to_cpu !== false,
  };
  const p = raw.probe ?? raw.health ?? (raw.ok !== undefined || raw.gpu !== undefined ? {
    ok: raw.ok ?? Boolean(raw.gpu),
    gpu: raw.gpu,
    vram_gb: raw.vram_gb,
    pipeline: raw.pipeline,
    max_photos: raw.max_photos,
    error: raw.error,
  } : null);
  return { config, probe: p };
}

export const getGpu = async (): Promise<GpuConfig> => (await call('/api/gpu')).json();
export const setGpu = async (payload: GpuSetPayload): Promise<GpuSetResponse> =>
  (await call('/api/gpu', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) })).json();
export const clearGpu = async (): Promise<GpuConfig | { ok: boolean }> => (await call('/api/gpu', { method: 'DELETE' })).json();

export interface JobInfo {
  id: string;
  state: 'queued' | 'running' | 'done' | 'failed' | 'cancelled' | 'interrupted';
  stage: string | null;
  /** 写真が多く、範囲に分けて復元しているとき: 何範囲中の何番目か */
  chunk?: number | null;
  chunks?: number;
  n_photos: number;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  queue_ahead?: number;
  error_code?: string;
  error_message?: string;
  error_detail?: string;
}

export async function createJob(photos: { name: string; blob: Blob }[]): Promise<{ id: string; reused: boolean }> {
  const fd = new FormData();
  for (const p of photos) fd.append('photos', p.blob, p.name);
  return (await call('/api/jobs', { method: 'POST', body: fd })).json();
}
export async function createCaptureJob(zip: Blob, name = 'capture.zip'): Promise<{ id: string; reused: boolean; frames?: number }> {
  const fd = new FormData();
  fd.append('capture', zip, name);
  return (await call('/api/jobs/capture', { method: 'POST', body: fd })).json();
}
export const getJob = async (id: string): Promise<JobInfo> => (await call(`/api/jobs/${id}`)).json();
export const cancelJob = async (id: string) => { await call(`/api/jobs/${id}/cancel`, { method: 'POST' }); };
export const retryJob = async (id: string) => { await call(`/api/jobs/${id}/retry`, { method: 'POST' }); };
export const deleteJob = async (id: string) => { await call(`/api/jobs/${id}`, { method: 'DELETE' }); };
export const deleteAllJobs = async (): Promise<number> => (await (await call('/api/jobs', { method: 'DELETE' })).json()).deleted;

export interface JobRoom {
  outline: [number, number][];
  edge_status: ('observed' | 'unobserved')[];
  ceiling_height: number | null;
  ceiling_observed: boolean;
  obstacles: { kind: string; rect: [number, number, number, number]; yMin: number; yMax: number }[];
  cloud_points: number;
  has_mesh?: boolean;
  views?: { n: number; w: number; h: number }[];
  scale_source?: string;
  capture_quality?: { level: 'good' | 'poor'; reasons: string[]; disagreement_mm: number | null; overlap: number; n_photos: number; chunks?: number };
  surfaces?: { walls: { edge: number; file: string; coverage: number }[]; floor: { file: string; coverage: number; bbox: [number, number, number, number] } | null };
  marker_scale?: { factor: number | null; n: number; spread_pct?: number; size_m: number };
  diagnostics: Record<string, unknown>;
  meta: { model: string; n_views: number; sec_inference?: number };
}
export const getJobRoom = async (id: string): Promise<JobRoom> => (await call(`/api/jobs/${id}/room.json`)).json();
export const getJobViewImage = async (id: string, n: number): Promise<Blob> => (await call(`/api/jobs/${id}/views/${String(n).padStart(3, '0')}.jpg`)).blob();
export const getJobViewXyz = async (id: string, n: number): Promise<ArrayBuffer> => (await call(`/api/jobs/${id}/views/${String(n).padStart(3, '0')}.xyz`)).arrayBuffer();
export const getJobSurface = async (id: string, file: string): Promise<Blob> => (await call(`/api/jobs/${id}/surfaces/${file}`)).blob();
export const getJobCloud = async (id: string): Promise<ArrayBuffer> => (await call(`/api/jobs/${id}/cloud.bin`)).arrayBuffer();
export async function fetchMesh(id: string): Promise<ArrayBuffer | null> {
  const headers = new Headers();
  headers.set('X-Owner', await ownerToken());
  let res: Response;
  try {
    res = await fetch(`/api/jobs/${id}/mesh.glb`, { headers });
  } catch {
    diag(`api offline /api/jobs/${id}/mesh.glb`);
    throw new ApiError('offline', 0, 'サーバーに接続できません。通信の状態と、RoomFit サーバーが起動しているかを確認してください。');
  }
  if (res.status === 404) return null;
  if (!res.ok) {
    diag(`api ${res.status} /api/jobs/${id}/mesh.glb`);
    throw new ApiError(res.status >= 502 && res.status <= 504 ? 'offline' : 'http', res.status, `3D メッシュの取得に失敗しました（${res.status}）。`);
  }
  return res.arrayBuffer();
}

export interface ProductHit { title: string; price: number; shop: string; url: string; affiliate: boolean; image: string | null; caption: string; fetchedAt: string }
export const searchProducts = async (q: string): Promise<{ items: ProductHit[]; count: number; source: string }> =>
  (await call(`/api/products/search?q=${encodeURIComponent(q)}`)).json();
