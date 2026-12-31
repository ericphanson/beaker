import { createRequire } from 'node:module'; import { serve } from '../../evaluation/web/serve.mjs'; import { readdirSync } from 'node:fs';
const p = createRequire(import.meta.url)('playwright'); const [dir, model, threads, pause] = process.argv.slice(2);
const s = await serve({ '/': import.meta.dirname + '/../../evaluation/web', '/runtime/': dir }, { isolated: true }); const file = readdirSync(dir).find(n => n.includes(model) && n.endsWith('.model'));
const b = await p.webkit.launch(); const g = await b.newPage(); g.on('console', m => console.log(m.text())); await g.goto(s.url + '/blank.html');
console.log(threads, pause, await g.evaluate(({ file, threads, pause }) => new Promise((ok, no) => {
  const code = `onmessage = async ({ data: { file, base, threads, pause } }) => { const [{ open }, { decompress }] = await Promise.all(['engine', 'fzstd'].map(n => import(base + n + '.js')));
    const m = await open(decompress(new Uint8Array(await (await fetch(base + file)).arrayBuffer())), { threads }); const x = m.facts.inputs.map(q => new Float32Array(q.reduce((a, b) => a * b)).fill(.3)); const t = [];
    for (let i = 0; i < 6; i++) { if (pause) await new Promise(r => setTimeout(r, pause)); const s = performance.now(); m.run(x); t.push(Math.round(performance.now() - s)); } postMessage([crossOriginIsolated, navigator.hardwareConcurrency, ...t].join(' ')); }`;
  const w = new Worker(URL.createObjectURL(new Blob([code], { type: 'text/javascript' })), { type: 'module' }); w.onmessage = e => ok(e.data); w.onerror = e => no(new Error(e.message)); w.postMessage({ file, base: location.origin + '/runtime/', threads, pause });
}), { file, threads: +threads, pause: +pause })); process.exit();
