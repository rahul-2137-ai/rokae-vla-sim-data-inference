import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import loadMujoco from '@mujoco/mujoco';

const $ = (id) => document.getElementById(id);
const BASE = import.meta.env.BASE_URL;

// ---------- renderer: the scene is pre-lit (Cycles bake), so everything is unlit + cheap
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance', preserveDrawingBuffer: new URLSearchParams(location.search).has('cine') });
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0b0c);
const camera = new THREE.PerspectiveCamera(70, 1, 0.05, 60);
let pixelRatio = Math.min(window.devicePixelRatio || 1, 1.5);
function resize() {
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(innerWidth, innerHeight);
  camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
}
addEventListener('resize', resize); resize();

// Blender/MuJoCo frame is Z-up; three is Y-up:  three = (x, z, -y)
const b2t = (x, y, z) => new THREE.Vector3(x, z, -y);

// ---------- state
const st = {
  pos: [0, 0, 1.6],        // eye position (blender frame)
  yaw: Math.PI / 2, pitch: 0,
  fly: false,
  invert: localStorage.getItem('reverseDrag') !== '0',     // reversed (drag-the-world) by default
  eye: 1.6,
};

// ---------- load scene + physics in parallel
const q = new URLSearchParams(location.search).get('q');
// default = 'fast' (2K ETC1S, ~3.5 MB) so the page opens quickly over a slow link; ?q=hi (4K) and ?q=lo (2K UASTC) on request
const quality = ['hi', 'lo', 'fast'].includes(q) ? q : 'fast';
const lowRes = quality !== 'hi';
const sceneFile = { hi: 'scene/factory.glb', lo: 'scene/factory_lo.glb', fast: 'scene/factory_fast.glb' }[quality];
const ktx2 = new KTX2Loader().setTranscoderPath(BASE + 'basis/').detectSupport(renderer);
const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).setKTX2Loader(ktx2);
const [robotGltf, episode, cfg] = await Promise.all([
  loader.loadAsync(BASE + 'robot/robot.glb').catch(() => null),
  fetch(BASE + 'scene/episode.json').then((r) => (r.ok ? r.json() : null)).catch(() => null),
  // per-scene viewer settings written by scripts/build_scene_umi.py: start view, extra views, robot blocker, light probe
  fetch(BASE + 'scene/viewer.json').then((r) => (r.ok ? r.json() : {})).catch(() => ({})),
]);
if (cfg.title) { document.title = cfg.title + ' · MuJoCo sim'; $('title').textContent = cfg.title; }
const [gltf, meta, mujoco] = await Promise.all([
  loader.loadAsync(BASE + sceneFile, (e) => {
    if (e.total) document.getElementById('load').textContent = `Loading scene… ${(100 * e.loaded / e.total).toFixed(0)}%`;
  }),
  fetch(BASE + 'scene/scene.json').then((r) => r.json()),
  loadMujoco(),
]);

const aniso = renderer.capabilities.getMaxAnisotropy();
const matCache = new Map();
let tris = 0;
gltf.scene.traverse((o) => {
  if (!o.isMesh) return;
  const src = o.material;
  let m = matCache.get(src);
  if (!m) {
    const map = src.map; if (map) { map.anisotropy = Math.min(8, aniso); map.colorSpace = THREE.SRGBColorSpace; }
    m = new THREE.MeshBasicMaterial({ map, side: THREE.DoubleSide });
    matCache.set(src, m); src.dispose();
  }
  o.material = m;
  o.matrixAutoUpdate = false; o.updateMatrix();
  tris += o.geometry.index ? o.geometry.index.count / 3 : o.geometry.attributes.position.count / 3;
});
scene.add(gltf.scene);
gltf.scene.updateMatrixWorld(true);

// ---------- robot + packing-task playback (recorded MuJoCo episode)
const zup = new THREE.Group(); zup.rotation.x = -Math.PI / 2; scene.add(zup);        // MuJoCo Z-up frame inside three's Y-up world
const robotNodes = {}, taskNodes = {};
const qC = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2), qCi = qC.clone().invert();
if (robotGltf) {
  zup.add(robotGltf.scene);
  robotGltf.scene.traverse((o) => { if (o.isMesh) { o.castShadow = false; if (o.material) o.material.envMapIntensity = 1.3; } });
}
if (episode) {
  for (const n of episode.bodies) {
    const rn = robotGltf && robotGltf.scene.getObjectByName(n);
    if (rn) { robotNodes[n] = rn; continue; }
    const tn = gltf.scene.getObjectByName(n);
    if (tn) { tn.matrixAutoUpdate = true; taskNodes[n] = tn; }
  }
}
function applyFrame(k) {
  if (!episode) return;
  const f = episode.frames[Math.max(0, Math.min(episode.frames.length - 1, k))], B = episode.bodies;
  for (let i = 0; i < B.length; i++) {
    const o = 7 * i, p = [f[o], f[o + 1], f[o + 2]], q = new THREE.Quaternion(f[o + 4], f[o + 5], f[o + 6], f[o + 3]);
    const rn = robotNodes[B[i]];
    if (rn) { rn.position.set(...p); rn.quaternion.copy(q); continue; }
    const tn = taskNodes[B[i]];
    if (tn) { tn.position.copy(b2t(...p)); tn.quaternion.copy(qC).multiply(q).multiply(qCi); }   // glTF Y-up basis change
  }
}
applyFrame(0);
// light the robot with the baked room itself: cube capture at the robot, prefiltered for PBR
{
  const rt = new THREE.WebGLCubeRenderTarget(256, { type: THREE.HalfFloatType }); const cc = new THREE.CubeCamera(0.05, 30, rt);
  cc.position.copy(b2t(...(cfg.probe || [0, -0.6, 1.2]))); zup.visible = false; cc.update(renderer, scene); zup.visible = true;
  const pm = new THREE.PMREMGenerator(renderer); scene.environment = pm.fromCubemap(rt.texture).texture;
}
const task = { playing: false, t0: 0 };
const START_VIEW = cfg.start || { name: 'table', pos: [1.15, -1.95, 1.75], yaw: 2.17, pitch: -0.41 };
const PACK_VIEW = START_VIEW;                 // the view used while an episode replays
const hasEpisode = !!(episode && episode.frames.length > 1);   // a one-frame file only poses the robot

// ---------- MuJoCo world: static collision boxes from the bake + a capsule "walker"
function buildMJCF(start) {
  const g = [];
  for (const ob of meta.collision) {
    if (ob.sim === 'visual') continue;
    ob.boxes.forEach(([c, h], i) => {
      g.push(`<geom name="${ob.name.replace(/[^\w]/g, '_')}_${i}" type="box" pos="${c.join(' ')}" size="${h.join(' ')}" group="3"/>`);
    });
  }
  return `<mujoco model="shoe_factory">
  <option timestep="0.004" gravity="0 0 0"/>
  <default><geom contype="1" conaffinity="0" friction="0.0 0 0" solref="0.004 1" rgba="0.2 0.8 1 0.35"/></default>
  <worldbody>
    ${g.join('\n    ')}
    ${cfg.robot_box ? `<geom name="robot_static" type="box" pos="${cfg.robot_box.pos.join(' ')}" size="${cfg.robot_box.size.join(' ')}" group="3"/>` : ''}
    <body name="walker" pos="${start[0]} ${start[1]} 0">
      <joint name="wx" type="slide" axis="1 0 0"/>
      <joint name="wy" type="slide" axis="0 1 0"/>
      <geom name="walker" type="capsule" fromto="0 0 0.45 0 0 1.5" size="0.22" contype="0" conaffinity="1" mass="70" rgba="1 0.6 0.1 0.5"/>
    </body>
  </worldbody>
</mujoco>`;
}

let model, data;
function initPhysics(start) {
  if (data) { data.delete(); model.delete(); }
  model = mujoco.MjModel.from_xml_string(buildMJCF(start));
  data = new mujoco.MjData(model);
  st.start0 = start[0]; st.start1 = start[1];
  mujoco.mj_forward(model, data);
  // spawned inside furniture? spiral outwards to the nearest free spot
  if (data.ncon > 0) {
    search: for (let r = 0.1; r < 3; r += 0.1) for (let a = 0; a < 16; a++) {
      data.qpos[0] = r * Math.cos(a * Math.PI / 8); data.qpos[1] = r * Math.sin(a * Math.PI / 8);
      mujoco.mj_forward(model, data);
      if (data.ncon === 0) break search;
    }
  }
}

// cameras baked into the scene file -> viewpoint presets
const views = [START_VIEW, ...(cfg.views || [])].concat(Object.entries(meta.cameras || {}).map(([name, c]) => {
  const e = new THREE.Euler(c.rot[0], c.rot[1], c.rot[2], 'ZYX');
  const d = new THREE.Vector3(0, 0, -1).applyEuler(e);
  return { name, pos: c.loc, yaw: Math.atan2(d.y, d.x), pitch: Math.asin(THREE.MathUtils.clamp(d.z, -1, 1)) };
}));
const sel = $('views');
views.forEach((v, i) => sel.add(new Option(v.name.replace('cam_', '').replace(/^/, 'view: '), i)));
function goView(v) {
  st.pos = [...v.pos]; st.yaw = v.yaw; st.pitch = v.pitch;
  if (!st.fly) st.pos[2] = st.eye;
  initPhysics(st.pos);
}
window.dbg = () => ({ ncon: data.ncon, q: [data.qpos[0], data.qpos[1]], pos: st.pos, start: [st.start0, st.start1] });
sel.onchange = () => goView(views[+sel.value]);
goView(START_VIEW);

// collider debug meshes
const colGroup = new THREE.Group(); colGroup.visible = false; scene.add(colGroup);
{
  const mat = new THREE.MeshBasicMaterial({ color: 0x22ccff, wireframe: true });
  const geo = new THREE.BoxGeometry(1, 1, 1);
  for (const ob of meta.collision) for (const [c, h] of ob.boxes) {
    const m = new THREE.Mesh(geo, mat); m.position.copy(b2t(...c)); m.scale.set(2 * h[0], 2 * h[2], 2 * h[1]); colGroup.add(m);
  }
}
$('mjv').textContent = mujoco.mj_versionString ? mujoco.mj_versionString() : '';
$('load').remove();

// ---------- input
const keys = new Set();
addEventListener('keydown', (e) => { keys.add(e.code); });
addEventListener('keyup', (e) => keys.delete(e.code));
addEventListener('blur', () => keys.clear());
let joy = [0, 0], vert = 0;
const isTouch = matchMedia('(pointer:coarse)').matches;
if (isTouch) document.body.classList.add('touch');

const canvas = renderer.domElement;
const look = new Map();
canvas.addEventListener('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); look.set(e.pointerId, [e.clientX, e.clientY]); });
canvas.addEventListener('pointermove', (e) => {
  const p = look.get(e.pointerId); if (!p) return;
  const dx = e.clientX - p[0], dy = e.clientY - p[1]; look.set(e.pointerId, [e.clientX, e.clientY]);
  const k = (st.invert ? -1 : 1) * 0.0045 * (isTouch ? 1.3 : 1);
  st.yaw += dx * k; st.pitch = THREE.MathUtils.clamp(st.pitch + dy * k, -1.45, 1.45);
});
const endLook = (e) => look.delete(e.pointerId);
canvas.addEventListener('pointerup', endLook); canvas.addEventListener('pointercancel', endLook);

// joystick
const jEl = $('joy'), knob = $('knob'); let jId = null;
jEl.addEventListener('pointerdown', (e) => { jId = e.pointerId; jEl.setPointerCapture(jId); moveJoy(e); });
jEl.addEventListener('pointermove', (e) => { if (e.pointerId === jId) moveJoy(e); });
const endJoy = (e) => { if (e.pointerId !== jId) return; jId = null; joy = [0, 0]; knob.style.transform = ''; };
jEl.addEventListener('pointerup', endJoy); jEl.addEventListener('pointercancel', endJoy);
function moveJoy(e) {
  const r = jEl.getBoundingClientRect(), R = r.width / 2;
  let x = (e.clientX - r.left - R) / R, y = (e.clientY - r.top - R) / R; const l = Math.hypot(x, y); if (l > 1) { x /= l; y /= l; }
  joy = [x, -y]; knob.style.transform = `translate(${x * R * 0.7}px,${y * R * 0.7}px)`;
}
for (const [id, v] of [['bUp', 1], ['bDn', -1]]) {
  const b = $(id); b.onpointerdown = () => (vert = v); b.onpointerup = b.onpointerleave = () => (vert = 0);
}

// buttons
const setMode = (fly) => {
  st.fly = fly; $('bFly').classList.toggle('on', fly); $('bWalk').classList.toggle('on', !fly);
  document.body.classList.toggle('fly', fly);
  if (!fly) { st.pos[2] = st.eye; initPhysics(st.pos); }
};
$('bWalk').onclick = () => setMode(false); $('bFly').onclick = () => setMode(true);
$('bInv').checked = st.invert;
$('bInv').onchange = () => { st.invert = $('bInv').checked; localStorage.setItem('reverseDrag', st.invert ? '1' : '0'); };
if (!hasEpisode) $('bTask').style.display = 'none';      // no recorded episode for this scene yet
$('bTask').onclick = () => {
  if (!hasEpisode) return;
  task.playing = !task.playing; task.t0 = performance.now();
  $('bTask').classList.toggle('on', task.playing); $('bTask').textContent = task.playing ? '■ Stop task' : '▶ Replay task';
  if (task.playing) { if (!st.fly) $('bFly').click(); goView(PACK_VIEW); sel.value = views.indexOf(PACK_VIEW); }
  if (!task.playing) applyFrame(0);
};
$('bCol').onclick = () => { colGroup.visible = !colGroup.visible; $('bCol').classList.toggle('on', colGroup.visible); };

// ---------- loop
const clock = new THREE.Timer();
let acc = 0, fpsT = 0, fpsN = 0, fps = 60;
const fwd = new THREE.Vector3();
function frame() {
  clock.update(); const dt = Math.min(clock.getDelta(), 0.1);
  // desired planar velocity in world (blender) frame
  let f = joy[1], s = joy[0], u = vert;
  if (keys.has('KeyW') || keys.has('ArrowUp')) f += 1;
  if (keys.has('KeyS') || keys.has('ArrowDown')) f -= 1;
  if (keys.has('KeyD') || keys.has('ArrowRight')) s += 1;
  if (keys.has('KeyA') || keys.has('ArrowLeft')) s -= 1;
  if (keys.has('KeyE') || keys.has('Space')) u += 1;
  if (keys.has('KeyQ') || keys.has('KeyC')) u -= 1;
  const speed = (keys.has('ShiftLeft') || keys.has('ShiftRight') ? 2.6 : 1.3);
  const cy = Math.cos(st.yaw), sy = Math.sin(st.yaw);
  let vx = (f * cy + s * sy) * speed, vy = (f * sy - s * cy) * speed;
  const vl = Math.hypot(vx, vy); if (vl > speed) { vx *= speed / vl; vy *= speed / vl; }

  if (st.fly) {
    st.pos[0] += vx * dt; st.pos[1] += vy * dt; st.pos[2] += u * speed * dt;
  } else {
    // MuJoCo: drive the walker capsule's slide joints with the desired velocity; contacts stop it at walls/furniture
    acc += dt; const h = model.opt.timestep;
    const qv = data.qvel, qp = data.qpos;
    while (acc >= h) { qv[0] = vx; qv[1] = vy; mujoco.mj_step(model, data); acc -= h; }
    st.pos[0] = qp[0] + st.start0; st.pos[1] = qp[1] + st.start1;
  }
  if (task.playing && episode) {
    const k = Math.floor(((performance.now() - task.t0) / 1000) * episode.fps);
    if (k >= episode.frames.length + episode.fps * 2) task.t0 = performance.now();      // loop with a 2 s pause at the end
    applyFrame(k);
  }
  camera.position.copy(b2t(...st.pos));
  const cp = Math.cos(st.pitch);
  fwd.copy(b2t(cp * cy, cp * sy, Math.sin(st.pitch)));
  camera.lookAt(camera.position.clone().add(fwd));
  renderer.render(scene, camera);

  // stats + adaptive resolution
  fpsN++; fpsT += dt;
  if (fpsT > 1) {
    fps = fpsN / fpsT; fpsN = 0; fpsT = 0;
    if (fps < 40 && pixelRatio > 0.6) { pixelRatio = Math.max(0.6, pixelRatio - 0.15); resize(); }
    else if (fps > 58 && pixelRatio < Math.min(devicePixelRatio, 1.5)) { pixelRatio = Math.min(pixelRatio + 0.1, Math.min(devicePixelRatio, 1.5)); resize(); }
    $('stats').textContent = `${fps.toFixed(0)} fps · ${(tris / 1000).toFixed(0)}k tris · ${renderer.info.render.calls} draws · res ×${pixelRatio.toFixed(2)} · ${quality} tex · ${st.fly ? 'fly' : 'walk (physics)'} · (${st.pos[0].toFixed(1)}, ${st.pos[1].toFixed(1)})`;
  }
  if (!CINE) requestAnimationFrame(frame);
}
// ---------- ?cine=1 : deterministic offline rendering for recorded fly-throughs (driven by cine.mjs)
const CINE = new URLSearchParams(location.search).has('cine');
if (CINE) {
  for (const id of ['hud', 'joy', 'updown']) { const e = $(id); if (e) e.style.display = 'none'; }
  pixelRatio = 1; resize();
  window.cineRender = (pos, look, fov, k) => {          // Blender/MuJoCo coords (Z-up)
    if (k != null) applyFrame(k);
    camera.fov = fov; camera.near = 0.02; camera.updateProjectionMatrix();
    camera.position.copy(b2t(...pos)); camera.up.set(0, 1, 0); camera.lookAt(b2t(...look));
    renderer.render(scene, camera);
    return true;
  };
  window.cineBounds = (names) => Object.fromEntries(names.map((n) => {
    const o = gltf.scene.getObjectByName(n) || (robotGltf && robotGltf.scene.getObjectByName(n)); if (!o) return [n, null];
    const b = new THREE.Box3().setFromObject(o); const c = b.getCenter(new THREE.Vector3()), z = b.getSize(new THREE.Vector3());
    return [n, { c: [c.x, -c.z, c.y].map((v) => +v.toFixed(2)), size: [z.x, z.z, z.y].map((v) => +v.toFixed(2)) }];
  }));
  window.cineEpisodeLen = episode ? episode.frames.length : 0;
  window.cineReady = true;
} else requestAnimationFrame(frame);
