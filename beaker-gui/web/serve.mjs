// Serves the site on this computer the way GitHub Pages does: below the root, without the headers for shared memory,
// compressed with gzip, and behind a CDN that keeps every answer for ten minutes.
//
//   node serve.mjs SITE [PORT]

import { readFileSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { extname, join, normalize } from 'node:path';
import { promisify } from 'node:util';
import { gzip } from 'node:zlib';

const BASE = '/beaker/';
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm',
  '.webp': 'image/webp',
};
const PIECE = 8192;

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

// `site` returns the directory for a path, so that a test can put another version in its place. With null, the connection
// breaks. `line` is a slow connection, with `bits` per second and `trip` milliseconds from a request to its answer. All
// requests share it, whichever part of the browser they come from. An answer waits for the promise that `hold` returns for its
// path, if it does. `log` gets an entry for each answer, whose promise `closed` is kept when nothing is sent any more, and `seen`
// waits until the log is as it should be.
export async function serve(site, port = 0, { line, hold, log = [] } = {}) {
  const looks = new Set();
  const note = () => looks.forEach(look => look());
  const seen = is => new Promise(resolve => {
    const look = () => is(log) && looks.delete(look) && resolve();
    looks.add(look);
    look();
  });
  const cdn = new Map(); // The file for each spelling of a path, or undefined if there was none
  const small = new Map(); // The compressed files, by path and time
  const find = (folder, path) => {
    const file = join(folder, path.slice(BASE.length));
    const stat = path.startsWith(BASE) && statSync(file, { throwIfNoEntry: false });
    if (stat && stat.isDirectory() && path.endsWith('/')) return find(folder, `${path}index.html`);
    return stat ? file : undefined;
  };
  // Pages compresses with this level. The number of bytes was the same for all files that we compared.
  const compress = (file, etag) => {
    if (!small.has(file + etag)) small.set(file + etag, promisify(gzip)(readFileSync(file), { level: 5 }));
    return small.get(file + etag);
  };
  let free = 0; // When the line has sent everything so far
  const send = async (response, body, entry) => {
    for (let at = 0; at < body.length && !response.destroyed; at += PIECE) {
      const piece = body.subarray(at, at + PIECE);
      if (line) {
        const now = performance.now();
        free = Math.max(free, now - 20) + 8000 * piece.length / line.bits; // Timers are late, so it may catch up a little
        if (free > now) await sleep(free - now);
      }
      response.write(piece);
      entry.bytes += piece.length;
    }
    response.end();
    entry.end = Date.now();
    note();
  };
  const server = createServer(async (request, response) => {
    const { pathname } = new URL(request.url, 'http://localhost');
    const path = normalize(decodeURIComponent(pathname));
    const folder = site(path);
    if (folder === null) return response.destroy();
    const closed = new Promise(resolve => response.on('close', resolve));
    const entry = { path: path.slice(BASE.length) || 'index.html', start: Date.now(), bytes: 0, status: 200, closed };
    log.push(entry);
    note();
    await hold?.(entry.path);
    if (line) await sleep(line.trip);
    const answer = (status, headers) => {
      entry.status = status;
      return response.writeHead(status, { 'Cache-Control': 'max-age=600', ...headers });
    };
    if (!cdn.has(pathname)) {
      cdn.set(pathname, find(folder, path));
      setTimeout(() => cdn.delete(pathname), 600_000).unref();
    }
    const file = cdn.get(pathname), stat = file && statSync(file);
    if (!stat) return answer(404).end();
    if (stat.isDirectory()) return answer(301, { Location: `${path}/` }).end();
    const etag = `"${stat.mtimeMs}-${stat.size}"`;
    if (request.headers['if-none-match'] === etag) return answer(304, { ETag: etag }).end();
    const type = TYPES[extname(file)] ?? 'application/octet-stream';
    const headers = { 'Content-Type': type, ETag: etag, 'Accept-Ranges': 'bytes', Vary: 'Accept-Encoding' };
    const isSmall = type !== 'image/webp' && /\bgzip\b/.test(request.headers['accept-encoding']);
    if (isSmall) headers['Content-Encoding'] = 'gzip';
    let body = isSmall ? await compress(file, etag) : readFileSync(file);
    // As on Pages, these are parts of the compressed file, if it is compressed.
    const from = Number(request.headers.range?.match(/^bytes=(\d+)-$/)?.[1] ?? 0);
    if (from && from < body.length) headers['Content-Range'] = `bytes ${from}-${body.length - 1}/${body.length}`;
    body = body.subarray(headers['Content-Range'] ? from : 0);
    answer(headers['Content-Range'] ? 206 : 200, { ...headers, 'Content-Length': body.length });
    await send(response, body, entry);
  });
  await new Promise(resolve => server.listen(port, '127.0.0.1', resolve));
  const close = () => { server.close(); server.closeAllConnections(); };
  return { address: `http://localhost:${server.address().port}${BASE}`, close, seen };
}

if (import.meta.main) {
  const [site, port = 8080] = process.argv.slice(2);
  console.log((await serve(() => site, Number(port))).address);
}
