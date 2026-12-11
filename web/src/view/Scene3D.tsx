// 3D 表示。座標は部屋データと同じ（右手系・Y 上・床 y=0・単位 m）で、変換を挟まない。
import { useEffect, useRef, useState } from 'preact/hooks';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { Furniture, Issue, Placement, Room, Vec2 } from '../core/types';
import { bbox, polyCentroid } from '../core/geom';
import { fixturePosition } from '../core/judge';
import type { SurfaceImages } from '../ui/cloud';

export interface SceneProps {
  room: Room;
  cloud?: Float32Array | null;
  cloudColors?: Uint8Array | null;
  /** 1.5cm TSDF 等で生成した 3D メッシュ（mesh.glb, 部屋座標・縮尺補正前） */
  meshGlb?: ArrayBuffer | null;
  showMesh?: boolean;
  items: { p: Placement; f: Furniture }[];
  selectedId: string | null;
  issue: Issue | null;
  issueTargets: Map<string, 'problem' | 'needs_check'>;
  showCloud: boolean;
  /** 天井面を表示する（下から見上げたときだけ見える片面表示。既定 true） */
  showCeiling?: boolean;
  /** 壁・床に写真を貼って表示する（見た目のため。寸法は部屋データのまま）。渡すと点の代わりにこちらを表示する */
  surfaces?: SurfaceImages | null;
  onSelect: (id: string | null) => void;
  onMove: (id: string, x: number, z: number, done: boolean) => void;
}

const WALL_H_FALLBACK = 2.4;

function disposeMaterial(mat: THREE.Material) {
  const m = mat as THREE.MeshStandardMaterial & THREE.MeshBasicMaterial & THREE.MeshLambertMaterial;
  m.map?.dispose?.();
  m.normalMap?.dispose?.();
  m.roughnessMap?.dispose?.();
  m.metalnessMap?.dispose?.();
  m.emissiveMap?.dispose?.();
  m.aoMap?.dispose?.();
  mat.dispose();
}

function disposeGroup(g: THREE.Group) {
  g.traverse((o) => {
    const m = o as THREE.Mesh;
    m.geometry?.dispose?.();
    const mat = m.material as THREE.Material | THREE.Material[] | undefined;
    if (Array.isArray(mat)) mat.forEach(disposeMaterial); else if (mat) disposeMaterial(mat);
  });
  g.clear();
}

export function Scene3D(props: SceneProps) {
  const host = useRef<HTMLDivElement>(null);
  const [camMode, setCamMode] = useState<'dollhouse' | 'interior'>('dollhouse');
  const api = useRef<{
    sync: (p: SceneProps) => void;
    focus: (i: Issue | null, room: Room) => void;
    setViewMode: (m: 'dollhouse' | 'interior', room: Room) => void;
  } | null>(null);
  const propsRef = useRef(props);
  propsRef.current = props;

  useEffect(() => {
    const el = host.current!;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch {
      el.innerHTML = '<p class="scene-fallback">この端末・ブラウザでは 3D 表示を使えません。平面図に切り替えてご利用ください。</p>';
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.0;
    renderer.setClearColor(0xf6f3ee);
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(50, 1, 0.05, 100);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.maxPolarAngle = Math.PI * 0.85;
    controls.enableDamping = true;
    scene.add(new THREE.AmbientLight(0xffffff, 0.35));
    scene.add(new THREE.HemisphereLight(0xffffff, 0xd8d2c6, 1.0));
    const sun = new THREE.DirectionalLight(0xffffff, 1.1); sun.position.set(3, 6, 2); scene.add(sun);

    const roomG = new THREE.Group(), furnG = new THREE.Group(), hlG = new THREE.Group(), cloudG = new THREE.Group(), meshG = new THREE.Group();
    scene.add(roomG, meshG, cloudG, furnG, hlG);
    let roomKey = '', cloudKey = '', furnStructKey = '', hlKey = '', framed = '';
    let loadedMeshBuf: ArrayBuffer | null = null;
    let meshLoadToken = 0;
    let disposed = false;
    const meshById = new Map<string, THREE.Mesh>();
    let selRing: THREE.Mesh | null = null;

    const loader = new THREE.TextureLoader();
    const gltfLoader = new GLTFLoader();
    const photoMat = (url: string, side: THREE.Side, offsetForCloud = false) => {
      const tex = loader.load(url);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      return new THREE.MeshBasicMaterial({
        map: tex,
        side,
        polygonOffset: offsetForCloud,
        polygonOffsetFactor: offsetForCloud ? 2 : 0,
        polygonOffsetUnits: offsetForCloud ? 2 : 0,
      });
    };

    const buildRoom = (room: Room, cloudShown: boolean, surf: SurfaceImages | null | undefined, showCeiling: boolean) => {
      disposeGroup(roomG);
      if (room.outline.length < 3) return;
      const H = room.ceiling.height ?? WALL_H_FALLBACK;
      const shape = new THREE.Shape(room.outline.map((p) => new THREE.Vector2(p.x, p.z)));
      const floorGeo = new THREE.ShapeGeometry(shape);
      // ShapeGeometry を rotation.x = +PI/2 で床に寝かせると法線は -Y 向きになるため、上から見えるよう BackSide を使う
      let floorMat: THREE.Material = new THREE.MeshLambertMaterial({ color: cloudShown ? 0xf1eee8 : 0xe9e2d5, side: THREE.BackSide });
      if (surf?.floor) {
        // 床の写真は輪郭を囲む長方形で作ってある（左→右が x、上→下が z）。形の頂点ごとに画像の位置を当てる
        const [x0, z0, x1, z1] = surf.floor.bbox;
        const pos = floorGeo.getAttribute('position') as THREE.BufferAttribute;
        const uv = new Float32Array(pos.count * 2);
        for (let i = 0; i < pos.count; i++) { uv[i * 2] = (pos.getX(i) - x0) / (x1 - x0); uv[i * 2 + 1] = 1 - (pos.getY(i) - z0) / (z1 - z0); }
        floorGeo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
        floorMat = photoMat(surf.floor.url, THREE.BackSide, cloudShown);
      }
      const floor = new THREE.Mesh(floorGeo, floorMat);
      if (cloudShown) floor.position.y = -0.03; // 復元した床の点を隠さないよう、少し下に置く
      floor.rotation.x = Math.PI / 2; // Shape の (x,y) を (x, 0, z) へ。y→z なので向きは保たれる
      floor.name = 'floor'; roomG.add(floor);
      // 天井（高さが分かっているとき、室内から見上げたときだけ見える FrontSide で表示。上から俯瞰すると透過する）
      if (showCeiling && room.ceiling.height != null && !cloudShown) {
        const ceilGeo = new THREE.ShapeGeometry(shape);
        const ceilMat = new THREE.MeshLambertMaterial({ color: 0xf4f1eb, transparent: true, opacity: 0.72, side: THREE.FrontSide });
        const ceil = new THREE.Mesh(ceilGeo, ceilMat);
        ceil.position.y = H;
        ceil.rotation.x = Math.PI / 2; // 法線が -Y（室内向き）になる
        roomG.add(ceil);
        const ceilLoop = room.outline.map((p) => new THREE.Vector3(p.x, H, p.z));
        ceilLoop.push(ceilLoop[0].clone());
        roomG.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(ceilLoop), new THREE.LineBasicMaterial({ color: 0x9aa39f })));
      }
      room.outline.forEach((a, i) => {
        const b = room.outline[(i + 1) % room.outline.length];
        const st = room.edges[i]?.status ?? 'manual';
        const L = Math.hypot(b.x - a.x, b.z - a.z);
        if (L < 1e-4) return;
        const wallUrl = surf?.walls.get(i);
        // 点群表示中は壁面を隠して床の輪郭線だけ描く（点群と写真壁の Z ファイティングを防ぐ）
        if (cloudShown) {
          const line = new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(a.x, 0.01, a.z), new THREE.Vector3(b.x, 0.01, b.z)]),
            st === 'unobserved' ? new THREE.LineDashedMaterial({ color: 0xb3541e, dashSize: 0.12, gapSize: 0.1 }) : new THREE.LineBasicMaterial({ color: 0x2f6f5e }));
          line.computeLineDistances(); roomG.add(line);
          return;
        }
        if (wallUrl) {   // 写真を貼った壁（CCW 輪郭で法線は室内向きなので FrontSide にし、外側から見たとき室内を遮らない）
          const wall = new THREE.Mesh(new THREE.PlaneGeometry(L, H), photoMat(wallUrl, THREE.FrontSide));
          wall.position.set((a.x + b.x) / 2, H / 2, (a.z + b.z) / 2);
          wall.rotation.y = -Math.atan2(b.z - a.z, b.x - a.x);
          roomG.add(wall);
          return;
        }
        const geo = new THREE.PlaneGeometry(L, H);
        const unobs = st === 'unobserved';
        if (surf && unobs) {   // 写真で表示しているときは、形の分からない壁は点線の枠だけ（色を重ねると写真がくすむ）
          const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineDashedMaterial({ color: 0xb3541e, dashSize: 0.12, gapSize: 0.1 }));
          edges.computeLineDistances();
          edges.position.set((a.x + b.x) / 2, H / 2, (a.z + b.z) / 2); edges.rotation.y = -Math.atan2(b.z - a.z, b.x - a.x);
          roomG.add(edges);
          return;
        }
        // 未確認の壁は面を塗らず、枠と斜線の柄で「形が分からない」ことを示す（FrontSide で外側からの視界を遮らない）
        const mat = new THREE.MeshLambertMaterial({ color: unobs ? 0xb3541e : st === 'observed' ? 0xd9d6cc : 0xcfd3cc, transparent: true, opacity: unobs ? 0.12 : 0.65, side: THREE.FrontSide, depthWrite: false });
        const wall = new THREE.Mesh(geo, mat);
        wall.position.set((a.x + b.x) / 2, H / 2, (a.z + b.z) / 2);
        wall.rotation.y = -Math.atan2(b.z - a.z, b.x - a.x);
        roomG.add(wall);
        const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo), unobs
          ? new THREE.LineDashedMaterial({ color: 0xb3541e, dashSize: 0.12, gapSize: 0.1 })
          : new THREE.LineBasicMaterial({ color: st === 'observed' ? 0x8a948f : 0x3d4a45 }));
        edges.computeLineDistances(); edges.position.copy(wall.position); edges.rotation.copy(wall.rotation); roomG.add(edges);
      });
      for (const ob of room.obstacles) {
        const [x0, z0, x1, z1] = ob.rect;
        const geo = new THREE.BoxGeometry(x1 - x0, ob.yMax - ob.yMin, z1 - z0);
        const m = new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ color: ob.confirm === 'auto' ? 0xc98a5e : 0x7d8a84, transparent: true, opacity: 0.85 }));
        m.position.set((x0 + x1) / 2, (ob.yMin + ob.yMax) / 2, (z0 + z1) / 2); roomG.add(m);
      }
      for (const fx of room.fixtures) {
        const pos = fixturePosition(room, fx);
        const color = { outlet: 0xffffff, lan: 0xffffff, tv: 0xffffff, door: 0x2f6f5e, window: 0x8fb8d6, aircon: 0xf2f2f2 }[fx.type];
        const depth = fx.type === 'aircon' ? 0.22 : 0.02;
        const m = new THREE.Mesh(new THREE.BoxGeometry(fx.width, fx.height, depth), new THREE.MeshLambertMaterial({ color, transparent: fx.type === 'door' || fx.type === 'window', opacity: fx.type === 'door' ? 0.45 : fx.type === 'window' ? 0.6 : 1 }));
        m.position.set(pos.center.x + pos.inward.x * depth / 2, fx.bottom + fx.height / 2, pos.center.z + pos.inward.z * depth / 2);
        m.rotation.y = -Math.atan2(pos.dir.z, pos.dir.x);
        roomG.add(m);
        const outline = new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({ color: 0x2a2f2c }));
        outline.position.copy(m.position); outline.rotation.copy(m.rotation); roomG.add(outline);
      }
    };

    const buildCloud = (P: SceneProps) => {
      disposeGroup(cloudG);
      if (!P.cloud || !P.showCloud) return;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(P.cloud, 3));
      if (P.cloudColors) geo.setAttribute('color', new THREE.BufferAttribute(P.cloudColors, 3, true));
      const pts = new THREE.Points(geo, new THREE.PointsMaterial({ size: 0.024, vertexColors: !!P.cloudColors, color: P.cloudColors ? 0xffffff : 0x6f7f78 }));
      pts.scale.setScalar(P.room.scale.factor); // 点群は縮尺補正前の値で保存しているので、表示のとき同じ縮尺を掛ける
      cloudG.add(pts);
    };

    const syncMesh = (P: SceneProps) => {
      const wantMesh = !!P.showMesh && !!P.meshGlb;
      if (!wantMesh) {
        if (loadedMeshBuf !== null || meshG.children.length > 0) {
          meshLoadToken++;
          loadedMeshBuf = null;
          disposeGroup(meshG);
        }
        return;
      }
      if (loadedMeshBuf === P.meshGlb) {
        // 既に読み込み済みの GLB なら縮尺だけ即時反映する
        for (const child of meshG.children) child.scale.setScalar(P.room.scale.factor);
        return;
      }
      loadedMeshBuf = P.meshGlb!;
      const tok = ++meshLoadToken;
      const copy = P.meshGlb!.slice(0);
      gltfLoader.parse(
        copy,
        '',
        (gltf) => {
          if (disposed || tok !== meshLoadToken) { disposeGroup(gltf.scene); return; }
          disposeGroup(meshG);
          gltf.scene.traverse((obj) => {
            const m = obj as THREE.Mesh;
            if (!m.isMesh || !m.geometry) return;
            if (!m.geometry.getAttribute('normal')) m.geometry.computeVertexNormals();
            const hasColor = !!m.geometry.getAttribute('color');
            const fixMat = (mat: THREE.Material): THREE.Material => {
              const std = mat as THREE.MeshStandardMaterial;
              if (std.map) {
                // 高解像度フォト UV アトラス付き 3D Digital Twin: 元の写真の色味と片面ドールハウス（FrontSide）をそのまま活かす
                std.map.colorSpace = THREE.SRGBColorSpace;
                std.map.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
                std.map.needsUpdate = true;
                const keepSide = mat.side === THREE.FrontSide ? THREE.FrontSide : THREE.DoubleSide;
                const basic = new THREE.MeshBasicMaterial({ map: std.map, side: keepSide });
                // 元の標準マテリアルの他のテクスチャ参照を外してから破棄（std.map は引き継ぐ）
                std.map = null;
                disposeMaterial(mat);
                return basic;
              }
              mat.side = THREE.DoubleSide;
              if (hasColor) std.vertexColors = true;
              if ('roughness' in std && typeof std.roughness === 'number') std.roughness = Math.max(std.roughness, 0.85);
              if ('metalness' in std && typeof std.metalness === 'number') std.metalness = 0;
              mat.needsUpdate = true;
              return mat;
            };
            if (Array.isArray(m.material)) m.material = m.material.map(fixMat);
            else if (m.material) m.material = fixMat(m.material);
            else m.material = new THREE.MeshStandardMaterial({ vertexColors: hasColor, color: hasColor ? 0xffffff : 0xd9d6cc, roughness: 0.9, metalness: 0, side: THREE.DoubleSide });
          });
          gltf.scene.scale.setScalar(propsRef.current.room.scale.factor);
          meshG.add(gltf.scene);
        },
        () => {
          if (tok === meshLoadToken) { loadedMeshBuf = null; disposeGroup(meshG); }
        },
      );
    };

    const buildFurniture = (P: SceneProps) => {
      disposeGroup(furnG); meshById.clear(); selRing = null;
      for (const { p, f } of P.items) {
        const flag = P.issueTargets.get(p.id);
        const geo = new THREE.BoxGeometry(f.w, f.h, f.d);
        const mesh = new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ color: new THREE.Color(f.color), transparent: !f.dimConfirmed, opacity: f.dimConfirmed ? 1 : 0.7 }));
        mesh.position.set(p.x, p.elevation + f.h / 2, p.z);
        mesh.rotation.y = p.rotY;
        mesh.userData.pid = p.id;
        furnG.add(mesh); meshById.set(p.id, mesh);
        const sel = P.selectedId === p.id;
        const lineColor = sel ? 0x2f6f5e : flag === 'problem' ? 0xb3261e : flag === 'needs_check' ? 0xa15c00 : 0x4c5651;
        const edge = new THREE.LineSegments(new THREE.EdgesGeometry(geo), flag === 'needs_check' && !sel
          ? new THREE.LineDashedMaterial({ color: lineColor, dashSize: 0.08, gapSize: 0.05 }) : new THREE.LineBasicMaterial({ color: lineColor }));
        edge.computeLineDistances(); mesh.add(edge);
        // 正面の印
        const front = new THREE.Mesh(new THREE.PlaneGeometry(Math.min(0.3, f.w * 0.5), Math.min(0.08, f.h * 0.3)), new THREE.MeshBasicMaterial({ color: 0x2a2f2c, transparent: true, opacity: 0.5 }));
        front.position.set(0, f.h / 2 - Math.min(0.1, f.h * 0.3), f.d / 2 + 0.002); mesh.add(front);
        if (sel) {
          const ring = new THREE.Mesh(new THREE.RingGeometry(Math.hypot(f.w, f.d) / 2 + 0.03, Math.hypot(f.w, f.d) / 2 + 0.06, 48), new THREE.MeshBasicMaterial({ color: 0x2f6f5e, side: THREE.DoubleSide }));
          ring.rotation.x = -Math.PI / 2; ring.position.set(p.x, 0.005, p.z); furnG.add(ring); selRing = ring;
        }
      }
    };

    const syncFurnitureTransforms = (P: SceneProps) => {
      for (const { p, f } of P.items) {
        const mesh = meshById.get(p.id);
        if (!mesh) continue;
        mesh.position.set(p.x, p.elevation + f.h / 2, p.z);
        mesh.rotation.y = p.rotY;
        if (selRing && P.selectedId === p.id) selRing.position.set(p.x, 0.005, p.z);
      }
    };

    const buildHighlight = (P: SceneProps) => {
      disposeGroup(hlG);
      const hl = P.issue?.highlight; if (!hl) return;
      const color = P.issue!.status === 'problem' ? 0xb3261e : 0xa15c00;
      const line = (pts: Vec2[], closed: boolean) => {
        const arr = pts.map((q) => new THREE.Vector3(q.x, 0.02, q.z));
        if (closed) arr.push(arr[0].clone());
        const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(arr), new THREE.LineDashedMaterial({ color, dashSize: 0.08, gapSize: 0.05 }));
        l.computeLineDistances(); hlG.add(l);
      };
      if (hl.polygon) {
        line(hl.polygon, true);
        const sh = new THREE.Mesh(new THREE.ShapeGeometry(new THREE.Shape(hl.polygon.map((q) => new THREE.Vector2(q.x, q.z)))), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.22, side: THREE.DoubleSide, depthWrite: false }));
        sh.rotation.x = Math.PI / 2; sh.position.y = 0.015; hlG.add(sh);
      }
      if (hl.path) line(hl.path, false);
      if (hl.point) {
        const pin = new THREE.Mesh(new THREE.ConeGeometry(0.06, 0.25, 4), new THREE.MeshBasicMaterial({ color }));
        pin.rotation.x = Math.PI; pin.position.set(hl.point.x, 0.4, hl.point.z); hlG.add(pin);
        const ring = new THREE.Mesh(new THREE.RingGeometry(0.1, 0.13, 32), new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide }));
        ring.rotation.x = -Math.PI / 2; ring.position.set(hl.point.x, 0.02, hl.point.z); hlG.add(ring);
      }
    };

    const frame = (room: Room) => {
      if (!room.outline.length) return;
      const b = bbox(room.outline);
      const cx = (b.x0 + b.x1) / 2, cz = (b.z0 + b.z1) / 2, r = Math.max(b.x1 - b.x0, b.z1 - b.z0);
      // 復元できた壁と、撮っていない側（未確認の辺）の両方がある部屋は、撮っていない側から壁を見る
      const mid = (i: number) => { const a = room.outline[i], q = room.outline[(i + 1) % room.outline.length]; return { x: (a.x + q.x) / 2, z: (a.z + q.z) / 2, w: Math.hypot(q.x - a.x, q.z - a.z) }; };
      const mean = (idx: number[]) => { let x = 0, z = 0, w = 0; for (const i of idx) { const m = mid(i); x += m.x * m.w; z += m.z * m.w; w += m.w; } return { x: x / w, z: z / w }; };
      const un = room.edges.map((e, i) => (e.status === 'unobserved' ? i : -1)).filter((i) => i >= 0);
      const ob = room.edges.map((e, i) => (e.status !== 'unobserved' ? i : -1)).filter((i) => i >= 0);
      if (un.length && ob.length) {
        const u = mean(un), o = mean(ob);
        const dx = u.x - o.x, dz = u.z - o.z, l = Math.hypot(dx, dz) || 1;
        controls.target.set(o.x * 0.6 + cx * 0.4, 1.0, o.z * 0.6 + cz * 0.4);
        camera.position.set(cx + (dx / l) * r * 1.1, r * 0.55 + 1.4, cz + (dz / l) * r * 1.1);
        return;
      }
      controls.target.set(cx, 0.6, cz);
      camera.position.set(cx + r * 0.2, r * 1.15 + 1, cz + r * 1.05);
    };

    const sync = (P: SceneProps) => {
      const meshShown = !!P.showMesh && !!P.meshGlb;
      const cloudShown = !meshShown && P.showCloud && !!P.cloud;
      const hideFlatShell = meshShown || cloudShown;
      const showCeiling = P.showCeiling !== false;
      const sk = !hideFlatShell && P.surfaces ? `${[...P.surfaces.walls.values()].join(',')}:${P.surfaces.floor?.url ?? ''}` : '';
      const rk = `${P.room.id}:${P.room.geometryVersion}:${P.room.updatedAt}:${hideFlatShell}:${showCeiling}:${sk}`;
      if (rk !== roomKey) { roomKey = rk; buildRoom(P.room, hideFlatShell, hideFlatShell ? null : P.surfaces, showCeiling); }
      const ck = `${P.room.id}:${cloudShown}:${cloudShown ? P.cloud?.length ?? 0 : 0}:${P.room.scale.factor}`;
      if (ck !== cloudKey) { cloudKey = ck; buildCloud(cloudShown ? P : { ...P, showCloud: false }); }
      syncMesh(P);
      if (framed !== P.room.id) { framed = P.room.id; frame(P.room); }
      const fk = `${P.selectedId ?? ''}|${P.items.map(({ p, f }) => `${p.id}:${f.w}:${f.h}:${f.d}:${f.color}:${f.dimConfirmed}:${P.issueTargets.get(p.id) ?? ''}`).join(';')}`;
      if (fk !== furnStructKey) { furnStructKey = fk; buildFurniture(P); }
      else syncFurnitureTransforms(P);
      const hk = P.issue ? `${P.issue.id}:${P.issue.status}:${JSON.stringify(P.issue.highlight ?? null)}` : '';
      if (hk !== hlKey) { hlKey = hk; buildHighlight(P); }
    };

    const focus = (issue: Issue | null, room: Room) => {
      const hl = issue?.highlight; if (!hl) return;
      const c = hl.point ?? (hl.polygon ? polyCentroid(hl.polygon) : hl.path ? hl.path[Math.floor(hl.path.length / 2)] : null);
      if (!c) return;
      const rc = polyCentroid(room.outline);
      const dir = new THREE.Vector3(rc.x - c.x, 0, rc.z - c.z);
      if (dir.lengthSq() < 0.01) dir.set(0, 0, 1);
      dir.normalize();
      controls.target.set(c.x, 0.5, c.z);
      camera.position.set(c.x + dir.x * 2.2, 2.4, c.z + dir.z * 2.2);
    };
    const setViewMode = (mode: 'dollhouse' | 'interior', room: Room) => {
      if (!room.outline.length) return;
      if (mode === 'interior') {
        const c = polyCentroid(room.outline);
        const eyeY = Math.min(1.42, (room.ceiling.height ?? WALL_H_FALLBACK) * 0.58);
        camera.fov = 68;
        camera.updateProjectionMatrix();
        controls.maxPolarAngle = Math.PI * 0.96;
        camera.position.set(c.x, eyeY, c.z);
        controls.target.set(c.x, eyeY, c.z - 0.12);
        controls.update();
      } else {
        camera.fov = 50;
        camera.updateProjectionMatrix();
        controls.maxPolarAngle = Math.PI * 0.85;
        frame(room);
        controls.update();
      }
    };
    api.current = { sync, focus, setViewMode };

    // 家具をつまんで床の上を動かす
    const ray = new THREE.Raycaster(), floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
    let dragging: { id: string; dx: number; dz: number } | null = null, downXY = { x: 0, y: 0 }, moved = false;
    const ndc = (e: PointerEvent) => { const r = renderer.domElement.getBoundingClientRect(); return new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1); };
    const onFloor = (e: PointerEvent) => { ray.setFromCamera(ndc(e), camera); const o = new THREE.Vector3(); return ray.ray.intersectPlane(floorPlane, o) ? o : null; };
    const down = (e: PointerEvent) => {
      downXY = { x: e.clientX, y: e.clientY }; moved = false;
      ray.setFromCamera(ndc(e), camera);
      const hit = ray.intersectObjects([...meshById.values()], false)[0];
      if (hit) {
        const id = hit.object.userData.pid as string;
        propsRef.current.onSelect(id);
        const f = onFloor(e); const m = meshById.get(id)!;
        if (f) { dragging = { id, dx: m.position.x - f.x, dz: m.position.z - f.z }; controls.enabled = false; try { renderer.domElement.setPointerCapture(e.pointerId); } catch { /* 取得できなくても続ける */ } }
      }
    };
    const move = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - downXY.x, e.clientY - downXY.y) > 4) moved = true;
      if (!dragging || !moved) return;
      const f = onFloor(e); if (f) propsRef.current.onMove(dragging.id, f.x + dragging.dx, f.z + dragging.dz, false);
    };
    const up = (e: PointerEvent) => {
      if (dragging) {
        const f = onFloor(e);
        if (moved && f) propsRef.current.onMove(dragging.id, f.x + dragging.dx, f.z + dragging.dz, true);
        dragging = null; controls.enabled = true;
      } else if (!moved) {
        ray.setFromCamera(ndc(e), camera);
        if (!ray.intersectObjects([...meshById.values()], false).length) propsRef.current.onSelect(null);
      }
    };
    renderer.domElement.addEventListener('pointerdown', down);
    renderer.domElement.addEventListener('pointermove', move);
    renderer.domElement.addEventListener('pointerup', up);
    renderer.domElement.addEventListener('pointercancel', up);

    const resize = () => { const w = el.clientWidth, h = el.clientHeight; if (!w || !h) return; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); };
    const ro = new ResizeObserver(resize); ro.observe(el); resize();
    let raf = 0;
    const loop = () => { raf = requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); };
    loop();
    sync(propsRef.current);
    return () => { disposed = true; meshLoadToken++; cancelAnimationFrame(raf); ro.disconnect(); controls.dispose(); [roomG, furnG, hlG, cloudG, meshG].forEach(disposeGroup); renderer.dispose(); renderer.domElement.remove(); api.current = null; };
  }, []);

  useEffect(() => {
    api.current?.sync(props);
  }, [props.room, props.cloud, props.cloudColors, props.meshGlb, props.showMesh, props.items, props.selectedId, props.issue, props.issueTargets, props.showCloud, props.showCeiling, props.surfaces]);
  useEffect(() => { api.current?.focus(props.issue, props.room); }, [props.issue?.id, props.issue?.title]);

  return (
    <div class="scene-wrap">
      <div ref={host} class="scene" aria-label="部屋の3D表示" />
      <div class="scene-hud" role="group" aria-label="視点の切り替え">
        <button type="button" class={camMode === 'dollhouse' ? 'on' : ''} onClick={() => { setCamMode('dollhouse'); api.current?.setViewMode('dollhouse', props.room); }}>俯瞰</button>
        <button type="button" class={camMode === 'interior' ? 'on' : ''} onClick={() => { setCamMode('interior'); api.current?.setViewMode('interior', props.room); }}>室内目線</button>
      </div>
    </div>
  );
}
