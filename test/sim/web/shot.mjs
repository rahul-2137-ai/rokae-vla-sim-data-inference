// usage: node shot.mjs <url> <out.png> [js-to-eval-after-load]
import { chromium } from 'playwright-core';
import fs from 'fs';
const [url, out, js] = process.argv.slice(2);
const dir = process.env.HOME + '/.cache/ms-playwright';
const exe = fs.readdirSync(dir).filter(d => d.startsWith('chromium-')).sort().pop();
const b = await chromium.launch({ executablePath: `${dir}/${exe}/chrome-linux64/chrome`, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const p = await b.newPage({ viewport: { width: 1280, height: 800 } });
p.on('console', m => console.log('[console]', m.type(), m.text().slice(0, 300)));
p.on('response', r => { if (r.status() >= 400) console.log('[404]', r.url()); });
p.on('pageerror', e => console.log('[pageerror]', e.message));
await p.goto(url);
await p.waitForFunction(() => !document.getElementById('load'), null, { timeout: 120000 }).catch(e => console.log('load timeout'));
await p.waitForTimeout(3000);
if (js) { await p.evaluate(js); await p.waitForTimeout(2500); }
console.log('stats:', await p.textContent('#stats').catch(() => ''));
await p.screenshot({ path: out });
await b.close();
