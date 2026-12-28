// What the address with ?frames shows: a line that says how smoothly the last scroll went, and a button that copies it.
// It is for phones, where nobody can look inside the browser. page.js loads it before the program starts.

const DRAWN = 150; // A scroll has ended when nothing was drawn for this long, in milliseconds
let frames = [], times = { work: 0, uploads: 0 }, counts = { draws: 0, bytes: 0, pixels: 0 };
let touched = 0, isScrolling = false, lastDrawn = 0, lastFrame = 0;
let last = null; // The report about the last scroll
let drawn = 0; // All frames in which something was drawn

const pick = (all, share) => [...all].sort((a, b) => a - b)[Math.min(all.length - 1, Math.floor(share * all.length))] ?? 0;
const both = all => ({ median: pick(all, 0.5), worst: pick(all, 1) });

// Adds the time that a function takes to `times[what]`.
function timed(what, act) {
  return function (...details) {
    const start = performance.now();
    try {
      return act.apply(this, details);
    } finally {
      times[what] += performance.now() - start;
    }
  };
}

// With ?frames&density=2, beaker draws with two pixels per point, to see whether the number of pixels matters.
const density = Number(new URLSearchParams(location.search).get('density'));
if (density) {
  Object.defineProperty(window, 'devicePixelRatio', { get: () => density });
  delete ResizeObserverEntry.prototype.devicePixelContentBoxSize; // eframe would prefer it
}

// ── What is measured ─────────────────────────────────────────────────────────

// The time that a graphics chip needs is only known in some browsers.
let graphics, timer;
const asked = [], known = [];

function lookAtGraphics(canvas) {
  const get = canvas.getContext;
  canvas.getContext = kind => {
    graphics = get.call(canvas, kind);
    timer = graphics?.getExtension('EXT_disjoint_timer_query_webgl2');
    return graphics;
  };
  const own = WebGL2RenderingContext.prototype;
  for (const name of ['texImage2D', 'texSubImage2D', 'generateMipmap']) {
    const act = timed('uploads', own[name]);
    own[name] = function (...details) {
      if (name === 'texImage2D') counts.pixels += details[3] * details[4];
      if (name === 'texSubImage2D') counts.pixels += details[4] * details[5];
      return act.apply(this, details);
    };
  }
  const { bufferData, drawElements } = own;
  own.bufferData = function (...details) {
    counts.bytes += details[1]?.byteLength ?? 0;
    return bufferData.apply(this, details);
  };
  own.drawElements = function (...details) {
    counts.draws++;
    return drawElements.apply(this, details);
  };
}

const request = requestAnimationFrame.bind(window);
window.requestAnimationFrame = act => request(now => {
  const query = isScrolling && timer && asked.length < 8 ? graphics.createQuery() : null;
  if (query) graphics.beginQuery(timer.TIME_ELAPSED_EXT, query);
  timed('work', act)(now);
  if (query) {
    graphics.endQuery(timer.TIME_ELAPSED_EXT);
    asked.push(query);
  }
  while (asked.length && graphics.getQueryParameter(asked[0], graphics.QUERY_RESULT_AVAILABLE)) {
    known.push(graphics.getQueryParameter(asked[0], graphics.QUERY_RESULT) / 1e6);
    graphics.deleteQuery(asked.shift());
  }
  note(now);
});

function note(now) {
  const uploads = times.uploads, work = times.work - uploads;
  if (counts.draws) [lastDrawn, drawn] = [now, drawn + 1];
  if (isScrolling) {
    const gap = now - lastFrame;
    frames.push({ gap, work, uploads, waited: touched ? Math.max(0, now - touched) : null, ...counts });
    if (now - lastDrawn > DRAWN) {
      isScrolling = false;
      const [first, end] = [1, frames.findLastIndex(frame => frame.draws)];
      if (end - first > 10) tell(frames.slice(first, end + 1));
    }
  }
  [lastFrame, touched, times, counts] = [now, 0, { work: 0, uploads: 0 }, { draws: 0, bytes: 0, pixels: 0 }];
}

for (const type of ['touchmove', 'wheel']) {
  addEventListener(type, ({ timeStamp }) => {
    if (!isScrolling) [isScrolling, frames, lastDrawn, known.length] = [true, [], performance.now(), 0];
    touched = timeStamp;
  }, { capture: true, passive: true });
}

// ── What is shown ────────────────────────────────────────────────────────────

const box = Object.assign(document.createElement('div'), { id: 'frames' });
box.style.cssText = `position: fixed; z-index: 1; left: 0; right: 0; top: env(safe-area-inset-top); display: flex; gap: 8px;
  align-items: center; padding: 2px 8px; font: 11px/1.3 system-ui, sans-serif; background: #000c; color: #fff; pointer-events: none`;
const text = Object.assign(document.createElement('span'), { textContent: 'Scroll, and this line says how it went' });
text.style.flex = '1';
const button = Object.assign(document.createElement('button'), { textContent: 'Copy' });
button.style.cssText = 'pointer-events: auto; min-width: 56px; min-height: 44px; font: inherit; font-size: 13px';
button.onclick = async () => {
  const all = `${text.textContent}\n${navigator.userAgent}\n${location.href}`;
  try {
    await navigator.clipboard.writeText(all);
    button.textContent = 'Copied';
  } catch {
    prompt('Copy this text', all);
  }
  setTimeout(() => { button.textContent = 'Copy'; }, 2000);
};
box.append(text, button);
document.body.append(box);

function tell(scroll) {
  const all = key => scroll.map(frame => frame[key]);
  const gap = both(all('gap')), total = all('gap').reduce((sum, one) => sum + one, 0);
  const rest = scroll.map(({ gap, work, uploads }) => Math.max(0, gap - work - uploads));
  const waited = all('waited').filter(one => one !== null);
  last = {
    frames: scroll.length, perSecond: 1000 * scroll.length / total, gap,
    late: all('gap').filter(one => one > 1.5 * gap.median).length,
    work: both(all('work')), uploads: both(all('uploads')), rest: both(rest), waited: both(waited), graphics: both(known),
    draws: both(all('draws')), bytes: both(all('bytes')), pixels: both(all('pixels')),
  };
  const of = ({ median, worst }) => `${median.toFixed(1)} (worst ${worst.toFixed(1)})`;
  const { width, height } = graphics.canvas;
  const chip = graphics.getExtension('WEBGL_debug_renderer_info');
  text.textContent = [
    `${last.perSecond.toFixed()} frames per second, ${last.late} of ${last.frames} late`,
    `ms per frame: ${of(gap)}; beaker ${of(last.work)}, uploads ${of(last.uploads)}, rest ${of(last.rest)}`
      + (known.length ? `, graphics chip ${of(last.graphics)}` : '') + `; from the finger to the frame ${of(last.waited)}`,
    `${width} × ${height} pixels, ${devicePixelRatio} per point`,
    chip ? graphics.getParameter(chip.UNMASKED_RENDERER_WEBGL) : graphics.getParameter(graphics.RENDERER),
  ].join(' · ');
}

// Starts to measure. `program` has the functions of beaker-gui, and the returned object the same ones.
export function watch(canvas, program) {
  lookAtGraphics(canvas);
  return { ...program, hear: timed('work', (...details) => program.hear(...details)) };
}
export const report = () => ({ ...last, drawn });
