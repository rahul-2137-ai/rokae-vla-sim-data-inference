// Offline cinematic fly-through: node cine.mjs <outdir> [W H] [--stills]
import { chromium } from 'playwright-core'; import fs from 'fs';
const [out, W = 1920, H = 1080] = process.argv.slice(2).filter(a => !a.startsWith('--'));
const STILLS = process.argv.includes('--stills');
const FPS = 30, T = 30;
const ease = (u) => u * u * (3 - 2 * u);
const lerp = (a, b, u) => a.map((v, i) => v + (b[i] - v) * u);
// shots: [t0, t1, camFrom, camTo, lookFrom, lookTo, fovFrom, fovTo]   (Z-up metres; robot at (-0.1,-1.04), packing table (-0.1,-1.6))
const SHOTS = [
  [0, 6,   [1.9, 6.2, 3.35], [1.1, 4.4, 2.75], [-0.6, 1.2, 0.6], [-0.4, -0.6, 0.8], 70, 62],   // establishing: high from the back corner down the hall
  [6, 11,  [0.15, 5.7, 1.55], [0.25, 2.5, 1.45], [1.3, 4.6, 1.05], [1.1, 1.2, 1.0], 58, 58],   // tracking past the clicker presses
  [11, 16, [-0.7, 3.4, 2.3], [-0.45, 0.55, 1.75], [-1.4, 1.2, 0.85], [-0.1, -1.3, 0.95], 60, 55],// over the insole worktable, reveal the robot
  [16, 22, null, null, [-0.1, -1.35, 0.95], [-0.1, -1.45, 0.95], 50, 46],                    // orbit the robot
  [22, 30, [0.75, -1.98, 1.72], [0.12, -1.98, 1.58], [0.0, -1.5, 0.95], [0.08, -1.58, 0.9], 52, 44],// push in: second shoe into the box
];
function camAt(t) {
  const s = SHOTS.find(x => t >= x[0] && t < x[1]) || SHOTS[SHOTS.length - 1];
  const u = ease(Math.min(1, (t - s[0]) / (s[1] - s[0])));
  let pos;
  if (!s[2]) { const a = 3.45 - 1.35 * u, r = 1.35; pos = [-0.1 + r * Math.cos(a), -1.25 + r * Math.sin(a), 1.75 - 0.2 * u]; }
  else pos = lerp(s[2], s[3], u);
  return [pos, lerp(s[4], s[5], u), s[6] + (s[7] - s[6]) * u];
}
const epFrame = (t) => Math.max(0, Math.round((t - 22.5) * 30 + 440));
const dir = process.env.HOME + '/.cache/ms-playwright';
const exe = fs.readdirSync(dir).filter(d => d.startsWith('chromium-')).sort().pop();
const b = await chromium.launch({ executablePath: `${dir}/${exe}/chrome-linux64/chrome`, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const p = await b.newPage({ viewport: { width: +W, height: +H } });
p.on('pageerror', e => console.log('[pageerror]', e.message));
await p.goto('http://127.0.0.1:8790/?cine=1&q=hi');
await p.waitForFunction(() => window.cineReady, null, { timeout: 300000 });
await p.waitForTimeout(1500);
fs.mkdirSync(out, { recursive: true });
const times = STILLS ? SHOTS.flatMap(s => [s[0] + 0.01, (s[0] + s[1]) / 2, s[1] - 0.05]) : [...Array(FPS * T).keys()].map(i => i / FPS);
const t0 = Date.now();
for (let i = 0; i < times.length; i++) {
  const t = times[i], [pos, look, fov] = camAt(t);
  await p.evaluate(([a, b2, c, k]) => window.cineRender(a, b2, c, k), [pos, look, fov, epFrame(t)]);
  await p.screenshot({ path: `${out}/f${String(i).padStart(4, '0')}.jpg`, type: 'jpeg', quality: 93 });
  if (i % 30 === 0) console.log(`frame ${i}/${times.length}  t=${t.toFixed(2)}  ${((Date.now() - t0) / 1000 / (i + 1)).toFixed(2)} s/frame`);
}
await b.close();
