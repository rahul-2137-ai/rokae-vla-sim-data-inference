// usage: node shot.mjs <url> <out.png> [js-to-eval-after-load]
import { chromium } from 'playwright-core';
import fs from 'fs';
const [url, out, js] = process.argv.slice(2);
// browser: $CHROME, else Playwright's chromium if installed, else the system Chrome
const dir = process.env.HOME + '/.cache/ms-playwright';
const exe = fs.existsSync(dir) ? fs.readdirSync(dir).filter(d => d.startsWith('chromium-')).sort().pop() : null;
const chrome = process.env.CHROME || (exe ? `${dir}/${exe}/chrome-linux64/chrome` : '/usr/bin/google-chrome');
let bad = 0;
const b = await chromium.launch({ executablePath: chrome, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const p = await b.newPage({ viewport: { width: 1280, height: 800 } });
p.on('console', m => { if (m.type() === 'error') bad++; console.log('[console]', m.type(), m.text().slice(0, 300)); });
p.on('response', r => { if (r.status() >= 400) { bad++; console.log('[404]', r.url()); } });
p.on('pageerror', e => { bad++; console.log('[pageerror]', e.message); });
await p.goto(url);
await p.waitForFunction(() => !document.getElementById('load'), null, { timeout: 120000 }).catch(e => { bad++; console.log('load timeout'); });
await p.waitForTimeout(3000);
if (js) { await p.evaluate(js); await p.waitForTimeout(2500); }
console.log('stats:', await p.textContent('#stats').catch(() => ''));
await p.screenshot({ path: out });
await b.close();
console.log(bad ? `SHOT FAILED: ${bad} error(s)` : 'SHOT OK: no console errors, no failed requests');
process.exit(bad ? 1 : 0);
