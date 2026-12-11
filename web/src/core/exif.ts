// 依存なしの JPEG EXIF 読み取り（撮影日時・焦点距離・向き）、並び順補正、レンズ混在検出、および鮮明さ検査。
// EXIF はブラウザ側での事前チェックと並び順補正のみに使い、アップロード画像自体は加工しない。

export interface PhotoExif {
  /** EXIF DateTimeOriginal (例: "2026:10:12 14:23:05") */
  dateTime?: string;
  /** 実焦点距離 [mm] (tag 0x920A) */
  focalLengthMm?: number;
  /** 35mm 換算焦点距離 [mm] (tag 0xA405) */
  focalLength35mm?: number;
  /** EXIF Orientation (1..8, tag 0x0112) */
  orientation?: number;
}

/** JPEG の APP1 (EXIF) セグメントから撮影日時・焦点距離・向きを取り出す。JPEG でない・EXIF 無しなら空オブジェクト。 */
export function parseJpegExif(buf: ArrayBuffer): PhotoExif {
  const view = new DataView(buf);
  const len = view.byteLength;
  if (len < 12 || view.getUint16(0, false) !== 0xffd8) return {};

  let off = 2;
  while (off + 4 <= len) {
    const marker = view.getUint16(off, false);
    if (marker === 0xffda || marker === 0xffd9) break; // SOS / EOI
    if ((marker & 0xff00) !== 0xff00) break;
    // スタンドアロンマーカー（RST0..7, TEM）は長さを持たない
    if (marker === 0xff01 || (marker >= 0xffd0 && marker <= 0xffd7)) { off += 2; continue; }
    const segLen = view.getUint16(off + 2, false);
    if (segLen < 2 || off + 2 + segLen > len) break;

    if (marker === 0xffe1 && segLen >= 16) {
      // "Exif\0\0"
      if (
        view.getUint32(off + 4, false) === 0x45786966 &&
        view.getUint16(off + 8, false) === 0x0000
      ) {
        return parseTiff(view, off + 10, off + 2 + segLen);
      }
    }
    off += 2 + segLen;
  }
  return {};
}

function parseTiff(view: DataView, tiffStart: number, segEnd: number): PhotoExif {
  if (tiffStart + 8 > segEnd) return {};
  const endian = view.getUint16(tiffStart, false);
  const le = endian === 0x4949;
  if (!le && endian !== 0x4d4d) return {};
  if (view.getUint16(tiffStart + 2, le) !== 42) return {};

  const ifd0Off = view.getUint32(tiffStart + 4, le);
  const out: PhotoExif = {};
  let exifIfdOff = 0;
  let fallbackDate: string | undefined;

  readIfd(view, tiffStart, segEnd, ifd0Off, le, (tag, type, count, valOff) => {
    if (tag === 0x0112 && type === 3 && count >= 1) {
      out.orientation = view.getUint16(valOff, le);
    } else if (tag === 0x0132 && type === 2) {
      fallbackDate = readAscii(view, tiffStart, segEnd, count, valOff, le);
    } else if (tag === 0x8769 && type === 4 && count >= 1) {
      exifIfdOff = view.getUint32(valOff, le);
    }
  });

  if (exifIfdOff > 0) {
    let digitizedDate: string | undefined;
    readIfd(view, tiffStart, segEnd, exifIfdOff, le, (tag, type, count, valOff) => {
      if (tag === 0x9003 && type === 2) {
        out.dateTime = readAscii(view, tiffStart, segEnd, count, valOff, le);
      } else if (tag === 0x9004 && type === 2) {
        digitizedDate = readAscii(view, tiffStart, segEnd, count, valOff, le);
      } else if (tag === 0x920a && type === 5 && count >= 1) {
        const ptr = tiffStart + view.getUint32(valOff, le);
        if (ptr + 8 <= segEnd) {
          const num = view.getUint32(ptr, le);
          const den = view.getUint32(ptr + 4, le);
          if (den > 0 && num > 0) out.focalLengthMm = num / den;
        }
      } else if (tag === 0xa405 && type === 3 && count >= 1) {
        const v = view.getUint16(valOff, le);
        if (v > 0) out.focalLength35mm = v;
      }
    });
    if (!out.dateTime) out.dateTime = digitizedDate;
  }
  if (!out.dateTime && fallbackDate) out.dateTime = fallbackDate;
  return out;
}

function readIfd(
  view: DataView,
  tiffStart: number,
  segEnd: number,
  relOff: number,
  le: boolean,
  onEntry: (tag: number, type: number, count: number, valOff: number) => void,
) {
  const base = tiffStart + relOff;
  if (relOff === 0 || base + 2 > segEnd) return;
  const n = view.getUint16(base, le);
  for (let i = 0; i < n; i++) {
    const e = base + 2 + i * 12;
    if (e + 12 > segEnd) break;
    const tag = view.getUint16(e, le);
    const type = view.getUint16(e + 2, le);
    const count = view.getUint32(e + 4, le);
    onEntry(tag, type, count, e + 8);
  }
}

function readAscii(
  view: DataView,
  tiffStart: number,
  segEnd: number,
  count: number,
  valOff: number,
  le: boolean,
): string | undefined {
  if (count <= 0 || count > 64) return undefined;
  const start = count <= 4 ? valOff : tiffStart + view.getUint32(valOff, le);
  if (start < tiffStart || start + count > segEnd) return undefined;
  let s = '';
  for (let i = 0; i < count; i++) {
    const c = view.getUint8(start + i);
    if (c === 0) break;
    s += String.fromCharCode(c);
  }
  const trimmed = s.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

/** ISO BMFF の ftyp ボックスを見て、壊れていない HEIC / HEIF ファイルか判定する。 */
export function isValidHeifHeader(buf: ArrayBuffer): boolean {
  if (buf.byteLength < 12) return false;
  const view = new DataView(buf);
  // bytes 4..7 === "ftyp"
  if (view.getUint32(4, false) !== 0x66747970) return false;
  const brand = String.fromCharCode(
    view.getUint8(8), view.getUint8(9), view.getUint8(10), view.getUint8(11),
  );
  return /^(heic|heix|hevc|hevx|mif1|msf1|heim|heis|hevm|hevs)$/.test(brand);
}

/** EXIF の撮影日時（無ければファイル名の自然順）で写真を並べる。範囲分割の復元で順序崩れを防ぐ。 */
export function sortPhotosByExif<T extends { name: string; exif?: PhotoExif }>(items: T[]): T[] {
  return [...items].sort((a, b) => {
    const da = a.exif?.dateTime;
    const db = b.exif?.dateTime;
    if (da && db && da !== db) return da.localeCompare(db);
    if (da && !db) return -1;
    if (!da && db) return 1;
    return a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' });
  });
}

export interface MixedLensResult {
  mixed: boolean;
  ratio: number;
  minMm: number;
  maxMm: number;
  kind: '35mm' | 'actual';
}

/** 複数枚の EXIF 焦点距離から、広角・標準・ズームのレンズ混在（比 > maxRatio）を送信前に検出する。 */
export function detectMixedLenses(
  items: { exif?: PhotoExif }[],
  maxRatio = 1.15,
): MixedLensResult | null {
  const f35 = items.map((x) => x.exif?.focalLength35mm).filter((v): v is number => typeof v === 'number' && v > 0);
  const vals = f35.length >= 2 ? f35 : items.map((x) => x.exif?.focalLengthMm).filter((v): v is number => typeof v === 'number' && v > 0);
  if (vals.length < 2) return null;
  const minMm = Math.min(...vals);
  const maxMm = Math.max(...vals);
  const ratio = maxMm / minMm;
  return {
    mixed: ratio > maxRatio,
    ratio,
    minMm,
    maxMm,
    kind: f35.length >= 2 ? '35mm' : 'actual',
  };
}

/**
 * 640px 相当に縮小した画像データから、明るさ・ぶれ・模様の少なさを判定する。
 * 白い壁が大半を占める部屋の写真でも、扉や家具の輪郭（勾配の大きい画素）の鮮鋭度を見て
 * 「白い壁での誤警告」と「160px 縮小によるぶれ見逃し」を両方減らす。
 */
export function analyzeImageQuality(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  origW: number,
  origH: number,
): string[] {
  const nPx = w * h;
  if (nPx === 0) return ['画像として開けない'];
  const g = new Float32Array(nPx);
  let sum = 0;
  let clipped = 0;
  for (let i = 0; i < nPx; i++) {
    const r = rgba[i * 4], gr = rgba[i * 4 + 1], b = rgba[i * 4 + 2];
    const lum = 0.299 * r + 0.587 * gr + 0.114 * b;
    g[i] = lum;
    sum += lum;
    if (lum >= 252) clipped++;
  }
  const mean = sum / nPx;
  const warn: string[] = [];
  if (mean < 45) warn.push('暗い');
  if (mean > 235 || clipped / nPx > 0.35) warn.push('白とびしている');

  if (w >= 3 && h >= 3) {
    const innerN = (w - 2) * (h - 2);
    let edgeCount = 0;
    let edgeLapSum = 0;
    let totalLapSum = 0;
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        const gx = g[i + 1] - g[i - 1];
        const gy = g[i + w] - g[i - w];
        const grad = Math.abs(gx) + Math.abs(gy);
        const lap = 4 * g[i] - g[i - 1] - g[i + 1] - g[i - w] - g[i + w];
        const lap2 = lap * lap;
        totalLapSum += lap2;
        if (grad > 20) {
          edgeCount++;
          edgeLapSum += lap2;
        }
      }
    }
    const edgeDensity = edgeCount / innerN;
    if (edgeDensity < 0.004 && totalLapSum / innerN < 10) {
      warn.push('模様の少ない面だけが写っている');
    } else if (edgeCount > 0 && edgeLapSum / edgeCount < 220) {
      // 輪郭があるのに 2 次微分（鮮鋭度）が弱い → ピンぼけ・手ぶれ
      warn.push('ぶれているか、ピントが合っていない');
    }
  }

  if (Math.min(origW, origH) < 480) warn.push('画像が小さい');
  return warn;
}
