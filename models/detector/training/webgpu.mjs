// Runs ONNX files with the WebGPU backend of ONNX Runtime Web in headless Chromium:
//     ORT=.../onnxruntime-web/dist node webgpu.mjs FILE...        (needs playwright; BROWSER_ARGS for the GPU)
// Prints one JSON line per file: the operators that WebGPU leaves to the CPU, the time to open the model and run it once,
// and the median time of later runs in milliseconds, with and without graph capture.
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { createRequire } from 'node:module';

const { chromium } = createRequire(path.join(process.env.NODE_PATH, 'x.js'))('playwright');
const files = process.argv.slice(2);
const types = { '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.onnx': 'application/octet-stream' };
const server = http.createServer((request, response) => {
    const name = path.basename(new URL(request.url, 'http://x').pathname);
    response.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    response.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
    if (!name) return response.setHeader('Content-Type', 'text/html').end('<!doctype html>');
    const file = files.find((f) => path.basename(f) === name) ?? path.join(process.env.ORT, name);
    if (!fs.existsSync(file)) return response.writeHead(404).end();
    response.setHeader('Content-Type', types[path.extname(name)] ?? 'text/plain');
    fs.createReadStream(file).pipe(response);
}).listen(8099);
const args = (process.env.BROWSER_ARGS ?? '--no-sandbox --enable-unsafe-webgpu --use-webgpu-adapter=swiftshader').split(' ');

async function measure({ name, side, capture, runs }) {
    const ort = await import('/ort.webgpu.min.mjs');
    ort.env.logLevel = capture ? 'error' : 'verbose';
    ort.env.wasm.numThreads = 1;
    const bytes = new Uint8Array(await (await fetch('/' + name)).arrayBuffer());
    const before = performance.now();
    const options = { executionProviders: ['webgpu'], logSeverityLevel: capture ? 3 : 0 };
    if (capture) Object.assign(options, { enableGraphCapture: true, preferredOutputLocation: 'gpu-buffer' });
    const session = await ort.InferenceSession.create(bytes, options);
    const values = Float32Array.from({ length: 3 * side * side }, () => Math.random());
    const device = await ort.env.webgpu.device;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const buffer = device.createBuffer({ size: values.byteLength, usage });
    const shape = [1, 3, side, side];
    const times = [];
    let opened;
    for (let k = 0; k <= runs; k++) {
        const start = performance.now();
        let photo;
        if (capture) {
            device.queue.writeBuffer(buffer, 0, values);
            photo = ort.Tensor.fromGpuBuffer(buffer, { dataType: 'float32', dims: shape });
        } else photo = new ort.Tensor('float32', values, shape);
        const outputs = await session.run({ [session.inputNames[0]]: photo });
        for (const output of Object.values(outputs)) await output.getData();
        if (k) times.push(performance.now() - start);
        else opened = performance.now() - before;
    }
    times.sort((a, b) => a - b);
    return { ms: +times[times.length >> 1].toFixed(1), opened: +opened.toFixed(0) };
}

for (const file of files) {
    const name = path.basename(file);
    const side = +(name.match(/-(\d+)\.onnx$/)?.[1] ?? 576);
    const result = { name: path.basename(file, '.onnx') };
    for (const capture of [false, true]) {
        const browser = await chromium.launch({ headless: true, channel: 'chromium', args });
        try {
            const page = await browser.newPage();
            const lines = [];
            page.on('console', (message) => lines.push(message.text()));
            await page.goto('http://localhost:8099/');
            const adapter = await page.evaluate(async () => {
                const info = (await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' }))?.info;
                return info ? `${info.vendor} ${info.architecture} ${info.description}` : 'none';
            });
            result.adapter = adapter;
            const runs = +(process.env.RUNS ?? 20);
            const wait = new Promise((_, reject) => setTimeout(() => reject(new Error('over 100 s')), 100000));
            const found = await Promise.race([page.evaluate(measure, { name, side, capture, runs }), wait]);
            result[capture ? 'captured' : 'plain'] = found;
            if (!capture) {
                const text = lines.join('\n');
                const cpu = text.split(/Node\(s\) placed on \[/).slice(1).filter((t) => t.startsWith('CPU')).join('\n');
                const kinds = {};
                for (const [, kind] of cpu.matchAll(/\]\s+(\w+) \(/g)) kinds[kind] = (kinds[kind] ?? 0) + 1;
                result.cpu = kinds;
                if (process.env.LOG) fs.writeFileSync(`${process.env.LOG}/${name}.log`, text);
            }
        } catch (error) {
            result[capture ? 'captured' : 'plain'] = String(error.message).slice(0, 200);
        }
        await browser.close();
    }
    console.log(JSON.stringify(result));
}
process.exit(0);
