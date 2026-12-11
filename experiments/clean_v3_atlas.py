"""Clean artificial black Telea bleed from v3_twin_mesh.glb 4K atlas, repack GLB + .roomfit.json, and render final preview."""
from __future__ import annotations

import base64
import io
import json
import math
import struct
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

OUT = Path(__file__).resolve().parents[1] / "experiments" / "out" / "user_sample_1208"


def render_glb_soft(verts, faces, uvs, atlas_rgb, cam_pos, look_at, fov_deg=52.0, width=840, height=580, backface_cull=True, bg_rgb=(244, 241, 236)):
    up_vec = np.array([0.0, 1.0, 0.0])
    fwd = look_at - cam_pos; fwd /= max(np.linalg.norm(fwd), 1e-9)
    right = np.cross(fwd, up_vec); right /= max(np.linalg.norm(right), 1e-9)
    down = np.cross(fwd, right)
    R_cw = np.stack([right, down, fwd], axis=0)
    pc = (verts - cam_pos[None, :]) @ R_cw.T
    f_px = 0.5 * width / math.tan(math.radians(fov_deg) * 0.5)
    cx, cy = width * 0.5, height * 0.5
    img = np.full((height, width, 3), bg_rgb, dtype=np.uint8)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    ah, aw = atlas_rgb.shape[:2]
    Z_NEAR = 0.05

    def clip_near(pts_c, attrs):
        op, oa = [], []
        n = len(pts_c)
        for i in range(n):
            pA, aA = pts_c[i], attrs[i]
            pB, aB = pts_c[(i + 1) % n], attrs[(i + 1) % n]
            inA, inB = pA[2] >= Z_NEAR, pB[2] >= Z_NEAR
            if inA and inB:
                op.append(pB); oa.append(aB)
            elif inA and not inB:
                t = (Z_NEAR - pA[2]) / (pB[2] - pA[2])
                op.append(pA + t * (pB - pA)); oa.append(aA + t * (aB - aA))
            elif not inA and inB:
                t = (Z_NEAR - pA[2]) / (pB[2] - pA[2])
                op.append(pA + t * (pB - pA)); oa.append(aA + t * (aB - aA))
                op.append(pB); oa.append(aB)
        return op, oa

    for fi in range(len(faces)):
        i0, i1, i2 = faces[fi]
        p0, p1, p2 = pc[i0], pc[i1], pc[i2]
        if backface_cull and float(np.dot(np.cross(p1 - p0, p2 - p0), -p0)) <= 0.0:
            continue
        if p0[2] < Z_NEAR and p1[2] < Z_NEAR and p2[2] < Z_NEAR:
            continue
        poly_p, poly_a = clip_near([p0, p1, p2], [uvs[i0], uvs[i1], uvs[i2]])
        if len(poly_p) < 3:
            continue
        for k in range(1, len(poly_p) - 1):
            tp = [poly_p[0], poly_p[k], poly_p[k + 1]]
            ta = [poly_a[0], poly_a[k], poly_a[k + 1]]
            invz = [1.0 / p[2] for p in tp]
            sx = [p[0] * iz * f_px + cx for p, iz in zip(tp, invz)]
            sy = [p[1] * iz * f_px + cy for p, iz in zip(tp, invz)]
            x0, x1 = max(0, int(math.floor(min(sx)))), min(width - 1, int(math.ceil(max(sx))))
            y0, y1 = max(0, int(math.floor(min(sy)))), min(height - 1, int(math.ceil(max(sy))))
            if x1 < x0 or y1 < y0:
                continue
            denom = (sy[1] - sy[2]) * (sx[0] - sx[2]) + (sx[2] - sx[1]) * (sy[0] - sy[2])
            if abs(denom) < 1e-6:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float64) + 0.5, np.arange(y0, y1 + 1, dtype=np.float64) + 0.5)
            w0 = ((sy[1] - sy[2]) * (gx - sx[2]) + (sx[2] - sx[1]) * (gy - sy[2])) / denom
            w1 = ((sy[2] - sy[0]) * (gx - sx[2]) + (sx[0] - sx[2]) * (gy - sy[2])) / denom
            w2 = 1.0 - w0 - w1
            ins = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not ins.any():
                continue
            iz_p = w0 * invz[0] + w1 * invz[1] + w2 * invz[2]
            z_p = (1.0 / np.maximum(iz_p, 1e-8)).astype(np.float32)
            sub_z = zbuf[y0 : y1 + 1, x0 : x1 + 1]
            draw = ins & (z_p < sub_z)
            if not draw.any():
                continue
            sub_z[draw] = z_p[draw]
            u_p = (w0[draw] * ta[0][0] * invz[0] + w1[draw] * ta[1][0] * invz[1] + w2[draw] * ta[2][0] * invz[2]) * z_p[draw]
            v_p = (w0[draw] * ta[0][1] * invz[0] + w1[draw] * ta[1][1] * invz[1] + w2[draw] * ta[2][1] * invz[2]) * z_p[draw]
            tx = np.clip(u_p * (aw - 1), 0, aw - 1.001)
            ty = np.clip((1.0 - v_p) * (ah - 1), 0, ah - 1.001)
            tx0, ty0 = np.floor(tx).astype(np.int32), np.floor(ty).astype(np.int32)
            fx_b, fy_b = (tx - tx0)[:, None], (ty - ty0)[:, None]
            col = (
                (1 - fx_b) * (1 - fy_b) * atlas_rgb[ty0, tx0].astype(np.float32)
                + fx_b * (1 - fy_b) * atlas_rgb[ty0, tx0 + 1].astype(np.float32)
                + (1 - fx_b) * fy_b * atlas_rgb[ty0 + 1, tx0].astype(np.float32)
                + fx_b * fy_b * atlas_rgb[ty0 + 1, tx0 + 1].astype(np.float32)
            )
            img[y0 : y1 + 1, x0 : x1 + 1][draw] = np.clip(col, 0, 255).astype(np.uint8)
    return img


def main() -> None:
    glb_path = OUT / "v3_twin_mesh.glb"
    raw = glb_path.read_bytes()
    magic, ver, total_len = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF"
    j_len, j_type = struct.unpack_from("<I4s", raw, 12)
    gltf_json = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    bin_off = 20 + j_len
    b_len, b_type = struct.unpack_from("<I4s", raw, bin_off)
    bin_data = bytearray(raw[bin_off + 8 : bin_off + 8 + b_len])

    # Extract geometry buffers (verts, faces, uvs) for re-rendering
    prim = gltf_json["meshes"][0]["primitives"][0]
    def read_acc(ai: int):
        acc = gltf_json["accessors"][ai]
        bv_a = gltf_json["bufferViews"][acc["bufferView"]]
        off = bv_a.get("byteOffset", 0) + acc.get("byteOffset", 0)
        ct_map = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}
        nc_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}
        dt = ct_map[acc["componentType"]]
        nc = nc_map[acc["type"]]
        n = acc["count"]
        arr = np.frombuffer(bin_data, dtype=dt, count=n * nc, offset=off)
        return arr.reshape(n, nc) if nc > 1 else arr

    verts = read_acc(prim["attributes"]["POSITION"]).astype(np.float64)
    uvs = read_acc(prim["attributes"]["TEXCOORD_0"]).astype(np.float64)
    faces = read_acc(prim["indices"]).reshape(-1, 3).astype(np.int32)
    # Note: glTF UV v=0 is TOP of image in glTF spec, while trimesh flips v -> check orientation!
    # Our trimesh export stored OpenGL UV (v=1 top, v=0 bottom) and trimesh GLB exporter flips v = 1 - v in glTF!
    # Let's check v_gltf -> convert back to OpenGL v_gl = 1 - v_gltf for our renderer!
    uvs_gl = uvs.copy()
    uvs_gl[:, 1] = 1.0 - uvs[:, 1]

    img_def = gltf_json["images"][0]
    bv = gltf_json["bufferViews"][img_def["bufferView"]]
    bo = bv.get("byteOffset", 0)
    bl = bv["byteLength"]
    atlas = np.asarray(Image.open(OUT / "v3_twin_atlas_4k.jpg").convert("RGB"))
    H, W = atlas.shape[:2]
    print(f"Loaded original V3 4K atlas: {W}x{H}, verts={len(verts)}, tris={len(faces)}")

    clean = atlas.copy().astype(np.float64)
    # Use the exact UV rectangles of each panel from the mesh UVs!
    # Group faces by disjoint UV islands (connected components of vertex UVs)
    n_tris = len(faces)
    # Each wall/floor/ceiling panel's pixel bbox in atlas:
    # Simply detect panels via exact non-bg (236) bounding boxes!
    non_bg = np.any(np.abs(atlas.astype(int) - 236) > 2, axis=2)
    lab_p, n_p = ndimage.label(non_bg)
    # Merge into rectangles
    for k in range(1, n_p + 1):
        ys, xs = np.nonzero(lab_p == k)
        if len(ys) < 15000:
            continue
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        pw, ph = x1 - x0, y1 - y0
        if pw < 300 and ph < 300:
            continue
        if x0 < 50 and y0 < 50:
            continue  # Floor panel (oak wood!)
        sub = clean[y0:y1, x0:x1].copy()
        lum = sub.mean(axis=2)
        sat = np.ptp(sub, axis=2)
        # Detect ONLY pure-black artificial Telea bleed (lum < 18, sat < 10, large blob >= 19x19)
        # Never touch dark bronze window mullions (lum 35-65, thin lines)!
        very_dark = (lum < 18) & (sat < 10)
        big_black = ndimage.binary_opening(very_dark, structure=np.ones((19, 19), bool))
        if not big_black.any():
            continue
        big_black = ndimage.binary_dilation(big_black, structure=np.ones((11, 11), bool))
        # Expand ONLY into smooth neutral dark-gray Telea ramp (< 80 lum, < 12 sat) in top/bottom margins!
        margin_zone = np.ones((ph, pw), dtype=bool)
        margin_zone[int(0.22 * ph) : int(0.72 * ph), :] = False
        dark_halo = (lum < 80) & (sat < 12) & margin_zone
        l_dh, _ = ndimage.label(dark_halo | big_black)
        touching = np.unique(l_dh[big_black & (l_dh > 0)])
        bad = big_black | np.isin(l_dh, touching)
        bad = ndimage.binary_dilation(bad, structure=np.ones((7, 7), bool))
        print(f"  Cleaning wall panel ({x0},{y0})-({x1},{y1}) [{pw}x{ph}]: {bad.mean()*100:.1f}% pure-black bleed removed!")

        good = ~bad
        g_px = sub[good]
        neut = (np.ptp(g_px, axis=1) < 35) & (g_px.mean(axis=1) > 135)
        wall_c = np.median(g_px[neut], axis=0) if neut.sum() > 200 else np.array([216.0, 211.0, 204.0])

        filled = sub.copy()
        for x in range(pw):
            gv = np.flatnonzero(good[:, x])
            if len(gv) == 0:
                filled[:, x] = wall_c
                continue
            yt = gv[0]
            if yt > 0:
                bc = np.median(sub[yt : min(ph, yt + 16), x], axis=0)
                t = np.linspace(0.0, 1.0, yt)[:, None]
                top_c = 0.55 * bc + 0.45 * wall_c
                filled[:yt, x] = top_c[None, :] * (1.0 - t) + bc[None, :] * t
            yb = gv[-1]
            if yb < ph - 1:
                bb = np.median(sub[max(0, yb - 16) : yb + 1, x], axis=0)
                filled[yb + 1 :, x] = bb[None, :]
            bad_col = np.flatnonzero(bad[:, x])
            for y in bad_col:
                if yt < y < yb:
                    ia = gv[gv < y][-1]; ib = gv[gv > y][0]
                    al = (y - ia) / max(ib - ia, 1)
                    filled[y, x] = sub[ia, x] * (1.0 - al) + sub[ib, x] * al

        blur_f = cv2.GaussianBlur(filled.astype(np.float32), (0, 0), sigmaX=20.0, sigmaY=10.0).astype(np.float64)
        dist_b = cv2.distanceTransform(bad.astype(np.uint8), cv2.DIST_L2, 5)
        bw = np.clip(dist_b / 18.0, 0.0, 1.0)[..., None]
        res = np.where(good[..., None], sub, filled * (1.0 - 0.82 * bw) + blur_f * (0.82 * bw))
        ao_h = max(4, int(0.03 * ph))
        res[:ao_h] *= np.linspace(0.94, 1.0, ao_h)[:, None, None]
        clean[y0:y1, x0:x1] = res

    clean_u8 = np.clip(clean, 0, 255).astype(np.uint8)
    Image.fromarray(clean_u8).save(OUT / "v3_twin_atlas_4k_clean.jpg", quality=93)

    # Re-embed cleaned JPEG atlas into v3_twin_mesh.glb
    buf_jpg = io.BytesIO()
    Image.fromarray(clean_u8).save(buf_jpg, format="JPEG", quality=93)
    new_tex = buf_jpg.getvalue()

    new_bin = bytearray(bin_data[:bo]) + bytearray(new_tex) + bytearray(bin_data[bo + bl :])
    delta = len(new_tex) - bl
    bv["byteLength"] = len(new_tex)
    for other_bv in gltf_json["bufferViews"]:
        if other_bv is not bv and other_bv.get("byteOffset", 0) >= bo + bl:
            other_bv["byteOffset"] += delta
    img_def["mimeType"] = "image/jpeg"
    while len(new_bin) % 4 != 0:
        new_bin.append(0)
    gltf_json["buffers"][0]["byteLength"] = len(new_bin)

    json_bytes = json.dumps(gltf_json, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "
    total_new = 12 + 8 + len(json_bytes) + 8 + len(new_bin)
    out_glb = bytearray()
    out_glb += struct.pack("<4sII", b"glTF", 2, total_new)
    out_glb += struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes
    out_glb += struct.pack("<I4s", len(new_bin), b"BIN\x00") + new_bin
    glb_path.write_bytes(bytes(out_glb))
    print(f"Repacked spotless v3_twin_mesh.glb ({len(out_glb)/1024**2:.2f} MB)!")

    # Update meshGlbB64 inside user_room_1208_v3_digital_twin.roomfit.json!
    rf_p = OUT / "user_room_1208_v3_digital_twin.roomfit.json"
    if rf_p.is_file():
        rf = json.loads(rf_p.read_text(encoding="utf-8"))
        rf["meshGlbB64"] = base64.b64encode(bytes(out_glb)).decode("ascii")
        rf_p.write_text(json.dumps(rf, ensure_ascii=False), encoding="utf-8")
        print(f"Updated {rf_p.name} ({rf_p.stat().st_size/1024**2:.2f} MB)!")

    # Re-render spotless Dollhouse 4-angle + Interior 4-view posters!
    cx = 0.5 * (verts[:, 0].min() + verts[:, 0].max())
    cz = 0.5 * (verts[:, 2].min() + verts[:, 2].max())
    ceil_h = float(verts[:, 1].max())
    rad = max(float(verts[:, 0].max() - verts[:, 0].min()), float(verts[:, 2].max() - verts[:, 2].min()))

    dh_specs = [
        ("Dollhouse NE", np.array([cx + rad * 0.92, ceil_h * 1.42, cz + rad * 0.92]), np.array([cx, ceil_h * 0.38, cz])),
        ("Dollhouse NW", np.array([cx - rad * 0.92, ceil_h * 1.42, cz + rad * 0.92]), np.array([cx, ceil_h * 0.38, cz])),
        ("Dollhouse SW", np.array([cx - rad * 0.92, ceil_h * 1.42, cz - rad * 0.92]), np.array([cx, ceil_h * 0.38, cz])),
        ("Dollhouse SE", np.array([cx + rad * 0.92, ceil_h * 1.42, cz - rad * 0.92]), np.array([cx, ceil_h * 0.38, cz])),
    ]
    dh_imgs = []
    for ttl, cpos, lkat in dh_specs:
        im = render_glb_soft(verts, faces, uvs_gl, clean_u8, cpos, lkat, fov_deg=50.0, width=840, height=580, backface_cull=True)
        cv2.putText(im, ttl, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 4)
        cv2.putText(im, ttl, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 23, 42), 2)
        dh_imgs.append(im)
    Image.fromarray(np.concatenate([np.concatenate(dh_imgs[:2], axis=1), np.concatenate(dh_imgs[2:], axis=1)], axis=0)).save(
        OUT / "v3_clean_dollhouse.jpg", quality=94
    )

    fp_orig = np.array([cx, 1.32, cz])
    fp_specs = [
        ("Interior +Z (Small Window)", fp_orig, np.array([cx, 1.28, cz + 2.0])),
        ("Interior -X (Column & Intercom)", fp_orig, np.array([cx - 2.0, 1.28, cz])),
        ("Interior -Z (Closet & Door)", fp_orig, np.array([cx, 1.28, cz - 2.0])),
        ("Interior +X (Balcony - Person Erased!)", fp_orig, np.array([cx + 2.0, 1.28, cz])),
    ]
    fp_imgs = []
    for ttl, cpos, lkat in fp_specs:
        im = render_glb_soft(verts, faces, uvs_gl, clean_u8, cpos, lkat, fov_deg=76.0, width=840, height=580, backface_cull=True)
        cv2.putText(im, ttl, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(im, ttl, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        fp_imgs.append(im)
    Image.fromarray(np.concatenate([np.concatenate(fp_imgs[:2], axis=1), np.concatenate(fp_imgs[2:], axis=1)], axis=0)).save(
        OUT / "v3_clean_interior.jpg", quality=94
    )
    print("Rendered v3_clean_dollhouse.jpg & v3_clean_interior.jpg!")


if __name__ == "__main__":
    main()
