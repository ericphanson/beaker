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
box.style.cssText = `position: fixed; z-index: 1; right: 0; width: min(100%, 480px); box-sizing: border-box; display: flex;
  gap: 8px; align-items: center; padding: 0 8px; font: 11px/1.4 system-ui, sans-serif; background: #000c; color: #fff;
  pointer-events: none; top: calc(env(safe-area-inset-top) + ${innerWidth < 700 ? 0 : 60}px)`;
const text = Object.assign(document.createElement('span'), { textContent: 'Scroll, and this line says how it went' });
text.style.cssText = 'flex: 1; white-space: pre-line';
let all = ''; // More than the line shows, to be copied
const button = Object.assign(document.createElement('button'), { textContent: 'Copy' });
button.style.cssText = 'pointer-events: auto; min-width: 56px; min-height: 44px; font: inherit; font-size: 13px';
button.onclick = async () => {
  const whole = [all || text.textContent, navigator.userAgent, location.href].join('\n');
  try {
    await navigator.clipboard.writeText(whole);
    button.textContent = 'Copied';
  } catch {
    prompt('Copy this text', whole);
  }
  setTimeout(() => { button.textContent = 'Copy'; }, 2000);
};
box.append(text, button);
document.body.append(box);

function tell(scroll) {
  const each = key => scroll.map(frame => frame[key]);
  const gap = both(each('gap')), total = each('gap').reduce((sum, one) => sum + one, 0);
  const rest = scroll.map(({ gap, work, uploads }) => Math.max(0, gap - work - uploads));
  const waited = each('waited').filter(one => one !== null);
  last = {
    frames: scroll.length, perSecond: 1000 * scroll.length / total, gap,
    late: each('gap').filter(one => one > 1.5 * gap.median).length,
    work: both(each('work')), uploads: both(each('uploads')), rest: both(rest), waited: both(waited), graphics: both(known),
    draws: both(each('draws')), bytes: both(each('bytes')), pixels: both(each('pixels')),
  };
  const { width, height } = graphics.canvas;
  const info = graphics.getExtension('WEBGL_debug_renderer_info');
  const chip = graphics.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : graphics.RENDERER);
  const one = value => value.toFixed(1);
  const of = ({ median, worst }) => `median ${one(median)} ms, worst ${one(worst)} ms`;
  const speed = `${last.perSecond.toFixed()} frames per second, ${last.late} of ${last.frames} late`;
  text.textContent = `${speed}; median ${one(gap.median)}, worst ${one(gap.worst)} ms
    beaker ${one(last.work.median)}, uploads ${one(last.uploads.median)}, rest ${one(last.rest.median)} ms; density ${devicePixelRatio}; ${chip.slice(0, 30)}`;
  all = [
    speed, `Frame: ${of(gap)}`, `Beaker: ${of(last.work)}`, `Uploads: ${of(last.uploads)}`, `Rest: ${of(last.rest)}`,
    known.length ? `Graphics chip: ${of(last.graphics)}` : 'Graphics chip: this browser does not say how long it needs',
    `From the finger to the frame: ${of(last.waited)}`,
    `${width} × ${height} pixels, density ${devicePixelRatio}, ${chip}`,
  ].join('\n');
}

// Starts to measure. `program` has the functions of beaker-gui, and the returned object the same ones.
export function watch(canvas, program) {
  lookAtGraphics(canvas);
  return { ...program, hear: timed('work', (...details) => program.hear(...details)) };
}
export const report = () => ({ ...last, drawn });
