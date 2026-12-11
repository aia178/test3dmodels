import { describe, expect, it } from 'vitest';
import {
  analyzeImageQuality,
  detectMixedLenses,
  isValidHeifHeader,
  parseJpegExif,
  sortPhotosByExif,
} from './exif';

/** テスト用の最小 JPEG + EXIF (APP1) バッファを生成する。 */
function makeJpegWithExif(opts: {
  le?: boolean;
  dateTime?: string;
  focalNum?: number;
  focalDen?: number;
  focal35?: number;
  orientation?: number;
}): ArrayBuffer {
  const le = opts.le ?? true;
  const buf = new ArrayBuffer(512);
  const v = new DataView(buf);
  const u8 = new Uint8Array(buf);
  // SOI + APP1
  v.setUint16(0, 0xffd8, false);
  v.setUint16(2, 0xffe1, false);
  // "Exif\0\0"
  v.setUint32(6, 0x45786966, false);
  v.setUint16(10, 0x0000, false);

  const tiff = 12;
  v.setUint16(tiff, le ? 0x4949 : 0x4d4d, false);
  v.setUint16(tiff + 2, 42, le);
  v.setUint32(tiff + 4, 8, le); // IFD0 at tiff + 8

  // IFD0: Orientation (optional) + ExifIFDPointer
  const ifd0 = tiff + 8;
  const n0 = opts.orientation != null ? 2 : 1;
  v.setUint16(ifd0, n0, le);
  let p = ifd0 + 2;
  if (opts.orientation != null) {
    v.setUint16(p, 0x0112, le); v.setUint16(p + 2, 3, le); v.setUint32(p + 4, 1, le); v.setUint16(p + 8, opts.orientation, le);
    p += 12;
  }
  const exifIfdRel = 8 + 2 + n0 * 12 + 4;
  v.setUint16(p, 0x8769, le); v.setUint16(p + 2, 4, le); v.setUint32(p + 4, 1, le); v.setUint32(p + 8, exifIfdRel, le);
  v.setUint32(p + 12, 0, le);

  // Exif SubIFD
  const exifEntries: { tag: number; type: number; count: number; writeVal: (off: number) => void }[] = [];
  let dataRel = exifIfdRel + 2 + 4 * 12 + 4;
  if (opts.dateTime) {
    const str = `${opts.dateTime}\0`;
    const strRel = dataRel;
    for (let i = 0; i < str.length; i++) u8[tiff + strRel + i] = str.charCodeAt(i);
    dataRel += str.length + (str.length % 2);
    exifEntries.push({ tag: 0x9003, type: 2, count: str.length, writeVal: (o) => v.setUint32(o, strRel, le) });
  }
  if (opts.focalNum != null && opts.focalDen != null) {
    const ratRel = dataRel;
    v.setUint32(tiff + ratRel, opts.focalNum, le);
    v.setUint32(tiff + ratRel + 4, opts.focalDen, le);
    dataRel += 8;
    exifEntries.push({ tag: 0x920a, type: 5, count: 1, writeVal: (o) => v.setUint32(o, ratRel, le) });
  }
  if (opts.focal35 != null) {
    exifEntries.push({ tag: 0xa405, type: 3, count: 1, writeVal: (o) => v.setUint16(o, opts.focal35!, le) });
  }

  const exifBase = tiff + exifIfdRel;
  v.setUint16(exifBase, exifEntries.length, le);
  let ep = exifBase + 2;
  for (const e of exifEntries) {
    v.setUint16(ep, e.tag, le);
    v.setUint16(ep + 2, e.type, le);
    v.setUint32(ep + 4, e.count, le);
    e.writeVal(ep + 8);
    ep += 12;
  }
  v.setUint32(ep, 0, le);

  const segEnd = tiff + dataRel;
  v.setUint16(4, segEnd - 4, false); // APP1 length
  v.setUint16(segEnd, 0xffd9, false); // EOI
  return buf.slice(0, segEnd + 2);
}

describe('JPEG EXIF 読み取り・並び順・レンズ混在検出', () => {
  it('リトルエンディアン / ビッグエンディアン双方の EXIF を正しく読む', () => {
    for (const le of [true, false]) {
      const buf = makeJpegWithExif({ le, dateTime: '2026:10:12 14:23:05', focalNum: 686, focalDen: 100, focal35: 24, orientation: 6 });
      const ex = parseJpegExif(buf);
      expect(ex.dateTime).toBe('2026:10:12 14:23:05');
      expect(ex.focalLengthMm).toBeCloseTo(6.86, 4);
      expect(ex.focalLength35mm).toBe(24);
      expect(ex.orientation).toBe(6);
    }
  });

  it('JPEG 以外や壊れたデータでは空オブジェクトを返す', () => {
    expect(parseJpegExif(new ArrayBuffer(4))).toEqual({});
    expect(parseJpegExif(new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0, 0, 0, 0, 0, 0, 0, 0]).buffer)).toEqual({});
  });

  it('HEIC / HEIF の ftyp ヘッダを判定できる', () => {
    const good = new Uint8Array([0, 0, 0, 24, 0x66, 0x74, 0x79, 0x70, 0x68, 0x65, 0x69, 0x63]); // ftypheic
    const bad = new Uint8Array([0, 0, 0, 24, 0x00, 0x00, 0x00, 0x00, 0x68, 0x65, 0x69, 0x63]);
    expect(isValidHeifHeader(good.buffer)).toBe(true);
    expect(isValidHeifHeader(bad.buffer)).toBe(false);
  });

  it('DateTimeOriginal 順（無ければファイル名の自然順）に並べ替える', () => {
    const items = [
      { name: 'IMG_10.jpg', exif: { dateTime: '2026:10:12 14:23:10' } },
      { name: 'IMG_2.jpg', exif: { dateTime: '2026:10:12 14:23:02' } },
      { name: 'IMG_5.jpg', exif: { dateTime: '2026:10:12 14:23:05' } },
    ];
    expect(sortPhotosByExif(items).map((x) => x.name)).toEqual(['IMG_2.jpg', 'IMG_5.jpg', 'IMG_10.jpg']);

    const noExif = [{ name: 'photo10.jpg' }, { name: 'photo2.jpg' }, { name: 'photo1.jpg' }];
    expect(sortPhotosByExif(noExif).map((x) => x.name)).toEqual(['photo1.jpg', 'photo2.jpg', 'photo10.jpg']);
  });

  it('超広角と標準レンズの混在（比 > 1.15）を検出する', () => {
    const mixed = detectMixedLenses([{ exif: { focalLength35mm: 13 } }, { exif: { focalLength35mm: 24 } }]);
    expect(mixed?.mixed).toBe(true);
    expect(mixed?.ratio).toBeCloseTo(24 / 13, 3);

    const same = detectMixedLenses([{ exif: { focalLength35mm: 24 } }, { exif: { focalLength35mm: 25 } }]);
    expect(same?.mixed).toBe(false);
  });
});

describe('640px 輪郭鮮鋭度による画質チェック', () => {
  function makeRoomImage(w: number, h: number, blurPasses: number): Uint8ClampedArray {
    // 85% が白い壁（明るさ 215）、中央に暗い扉（明るさ 75）を置いた日本の賃貸部屋の典型画像
    const g = new Float32Array(w * h).fill(215);
    const x0 = Math.round(w * 0.38), x1 = Math.round(w * 0.62);
    const y0 = Math.round(h * 0.25), y1 = Math.round(h * 0.85);
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) g[y * w + x] = 75;
    // ぼけをシミュレート（水平＋垂直の移動平均）
    let cur = g;
    for (let p = 0; p < blurPasses; p++) {
      const nxt = new Float32Array(w * h);
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          let s = 0, c = 0;
          for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
            const xx = x + dx, yy = y + dy;
            if (xx >= 0 && xx < w && yy >= 0 && yy < h) { s += cur[yy * w + xx]; c++; }
          }
          nxt[y * w + x] = s / c;
        }
      }
      cur = nxt;
    }
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      const val = Math.round(cur[i]);
      rgba[i * 4] = val; rgba[i * 4 + 1] = val; rgba[i * 4 + 2] = val; rgba[i * 4 + 3] = 255;
    }
    return rgba;
  }

  it('白い壁が大半でも扉の輪郭が鮮明ならぶれ誤警告を出さない', () => {
    const rgba = makeRoomImage(320, 240, 0);
    expect(analyzeImageQuality(rgba, 320, 240, 3000, 2250)).toEqual([]);
  });

  it('手ぶれ・ピンぼけで輪郭がなまった画像を検出する', () => {
    const rgba = makeRoomImage(320, 240, 4);
    const w = analyzeImageQuality(rgba, 320, 240, 3000, 2250);
    expect(w.some((s) => s.includes('ぶれ'))).toBe(true);
  });

  it('真っ白な一面の壁だけの画像は模様不足として警告する', () => {
    const rgba = new Uint8ClampedArray(160 * 120 * 4);
    for (let i = 0; i < 160 * 120; i++) { rgba[i * 4] = 200; rgba[i * 4 + 1] = 200; rgba[i * 4 + 2] = 200; rgba[i * 4 + 3] = 255; }
    const w = analyzeImageQuality(rgba, 160, 120, 1600, 1200);
    expect(w.some((s) => s.includes('模様の少ない'))).toBe(true);
  });
});
