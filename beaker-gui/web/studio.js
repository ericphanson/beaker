// The web worker that makes the pictures of collages. It runs the same program as the one for photos: see
// beaker-gui/src/collage/studio/web.rs.

import init, { studio_step, studio_take } from './beaker-work.js';

const inbox = [];
let isReady = false, isRunning = false;

globalThis.beaker = {
  tellPage: (text, bytes) => postMessage([text, bytes], bytes ? [bytes.buffer] : []),
};

// Unlike a timer, a message to oneself is not delayed. New orders are heard meanwhile.
const { port1, port2 } = new MessageChannel();
port1.onmessage = work;

function work() {
  isRunning = false;
  inbox.splice(0).forEach(message => studio_take(...message));
  if (studio_step()) go();
}

function go() {
  if (isRunning || !isReady) return;
  isRunning = true;
  port2.postMessage(0);
}

onmessage = async ({ data: [text, bytes, module] }) => {
  if (module) {
    await init({ module_or_path: module });
    isReady = true;
    postMessage([]);
  } else {
    inbox.push([text, bytes]);
  }
  go();
};
