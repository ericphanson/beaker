"""Times storing 120 MB of model files in the Cache API and the origin private file system, and reading them back, in each browser."""

import json
from playwright.sync_api import sync_playwright

JS = """async()=>{const N=12,S=10*2**20,part=new Uint8Array(S);for(let i=0;i<S;i+=65536)crypto.getRandomValues(part.subarray(i,i+65536));const R={},t=async(k,f)=>{const a=performance.now(),r=await f();R[k]=Math.round(performance.now()-a);return r};
await t('fetch part from server',async()=>{const r=await fetch('m/detect.onnx');R.detect_bytes=(await r.arrayBuffer()).byteLength});
const c=await caches.open('x');await t('cache write 120 MB',async()=>{for(let i=0;i<N;i++)await c.put('/part'+i,new Response(part))});
await t('cache read 120 MB',async()=>{const a=await Promise.all(Array.from({length:N},async(_,i)=>(await(await c.match('/part'+i)).arrayBuffer()).byteLength));if(a.some(x=>x!=S))throw Error('short')});
await t('cache read into one array',async()=>{const all=new Uint8Array(N*S);let at=0;for(let i=0;i<N;i++){const r=(await c.match('/part'+i)).body.getReader();for(;;){const{done,value}=await r.read();if(done)break;all.set(value,at);at+=value.length}}if(at!=N*S)throw Error('short')});
try{const d=await navigator.storage.getDirectory(),h=await d.getFileHandle('x',{create:true});await t('OPFS write 120 MB',async()=>{const w=await h.createWritable();for(let i=0;i<N;i++)await w.write(part);await w.close()});await t('OPFS read 120 MB',async()=>(await(await h.getFile()).arrayBuffer()).byteLength)}catch(e){R.opfs=String(e).slice(0,120)}
await t('sha256 of 120 MB',async()=>{for(let i=0;i<N;i++)await crypto.subtle.digest('SHA-256',part)});
const g=await(await new Response(new Blob([part]).stream().pipeThrough(new CompressionStream('gzip')))).arrayBuffer();await t('gunzip 10 MB',async()=>(await new Response(new Blob([g]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()).byteLength);
const e=await navigator.storage.estimate();R.quota_GB=+(e.quota/1e9).toFixed(1);R.usage_MB=Math.round(e.usage/1e6);R.persist=await Promise.race([navigator.storage.persist(),new Promise(r=>setTimeout(()=>r('no answer'),3000))]);return R}"""
with sync_playwright() as pw:
    for n in ("chromium", "firefox", "webkit"):
        b = getattr(pw, n).launch()
        g = b.new_page()
        g.set_default_timeout(120000)
        g.goto("http://127.0.0.1:8471/run.html")
        try:
            print(n, b.version, json.dumps(g.evaluate(JS)), flush=True)
        except Exception as e:
            print(n, "failed", str(e)[:300])
        b.close()
