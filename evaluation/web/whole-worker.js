// Detects, identifies, scores, culls and makes a collage of some photos in a web worker, as an app would.
import init, { Photo, Finder, Names, Quality, Collage, cull, onProgress, missing } from '/pkg/beaker_web.js';

const lap = {};
const timed = async (step, work) => {
  const start = performance.now();
  const result = await work();
  (lap[step] ??= []).push(performance.now() - start);
  return result;
};
const at = path => new URL(path, location).href;

onmessage = async ({ data: { names, device, size, collage: wantsCollage } }) => {
  try {
    const { memory } = await init();
    const progress = new Set();
    onProgress(text => text && progress.add(text.replace(/:.*/, '')));
    const open = (kind, role) => timed(`open ${role}`, () => kind.open(at('/models/'), at('/ort/'), device));
    const missed = await missing('detect');
    const finder = await open(Finder, 'detect'), namer = await open(Names, 'identify'), scorer = await open(Quality, 'quality');
    const collage = wantsCollage && await open(Collage, 'cutout');
    const lines = [];
    for (const photoName of names) {
      const file = new Uint8Array(await (await fetch('/photos/' + encodeURIComponent(photoName))).arrayBuffer());
      const photo = await timed('decode', () => new Photo(file, photoName));
      await timed('find', () => finder.find(photo, false, 0));
      await timed('name', () => namer.name(photo));
      const line = await timed('score', () => scorer.score(photo));
      if (collage) await timed('cut out', () => collage.add(photo, ...size));
      photo.free();
      lines.push(line);
    }
    const culled = await timed('cull', () => cull(lines.join('')));
    let picture;
    if (collage) {
      const made = await timed('compose', () => collage.compose(...size, 0));
      picture = { width: made.width, height: made.height, rgba: made.rgba() };
    }
    postMessage({ culled, lap, picture, memory: memory.buffer.byteLength, device: finder.device(), missed, progress: [...progress] });
  } catch (error) {
    postMessage({ error: String(error?.stack ?? error) });
  }
};
