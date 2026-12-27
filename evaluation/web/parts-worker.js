// Runs beaker-web's `parts` on photos in a web worker, as an app would.
import init, { parts } from '/pkg/beaker_web.js';

const start = performance.now();
const { memory } = await init();
postMessage({ ready: performance.now() - start });
onmessage = async ({ data: name }) => {
  const bytes = new Uint8Array(await (await fetch('/photos/' + encodeURIComponent(name))).arrayBuffer());
  let line;
  try {
    line = parts(bytes, name);
  } catch (error) {
    line = error.message;
  }
  postMessage({ line, memory: memory.buffer.byteLength });
};
