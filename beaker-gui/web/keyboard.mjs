// Tests that a phone can type into the text fields of the site in target/site. The browsers of Playwright have no on-screen
// keyboard, so this makes the visible part of the page smaller while a field has the focus. Safari and Chrome only change
// `visualViewport` then, and some other browsers make the whole page smaller.

import assert from 'node:assert/strict';
import { join } from 'node:path';
import { test } from 'node:test';
import playwright from 'playwright';
import { serve } from './serve.mjs';

const SITE = process.env.SITE ?? join(import.meta.dirname, '../../target/site');
const [WIDTH, HEIGHT, KEYBOARD] = [390, 664, 334];
const WORD = 'heron';

// Runs in the page, before beaker.
function simulate({ keyboard, resizesPage }) {
  const isField = element => element?.type === 'text';
  const whole = Object.getOwnPropertyDescriptor(window, 'innerHeight').get.bind(window);
  let covered = 0;
  const events = new EventTarget();
  const view = {
    scale: 1, offsetTop: 0, offsetLeft: 0,
    get width() { return innerWidth; },
    get height() { return whole() - covered; },
    addEventListener: (...listener) => events.addEventListener(...listener),
  };
  Object.defineProperty(window, 'visualViewport', { value: view });
  if (resizesPage) Object.defineProperty(window, 'innerHeight', { get: () => view.height });
  const change = () => {
    const wanted = isField(document.activeElement) ? keyboard : 0;
    if (wanted === covered) return;
    covered = wanted;
    // Everything in the page is `fixed`, which then refers to this element.
    if (resizesPage) Object.assign(document.body.style, { height: `${view.height}px`, transform: 'translate(0)' });
    events.dispatchEvent(new Event('resize'));
    if (resizesPage) dispatchEvent(new Event('resize'));
  };
  addEventListener('focusin', () => setTimeout(change, 250));
  window.notes = { blurs: 0, titles: [] };
  addEventListener('focusout', ({ target }) => {
    notes.blurs += isField(target);
    setTimeout(change, 250);
  });
  const watch = () => {
    if (!window.beaker?.typing) return setTimeout(watch, 10);
    const { typing, askStudio } = beaker;
    let sides;
    beaker.typing = (...now) => {
      // A frame begins without a field.
      if (now[2] === 0) notes.sides = sides;
      sides = now[2] > now[0] ? now : null;
      typing(...now);
    };
    beaker.askStudio = (id, text, bytes) => {
      notes.titles.push(...Array.from(text.matchAll(/"title":"([^"]*)"/g), ([, title]) => title));
      askStudio(id, text, bytes);
    };
  };
  addEventListener('DOMContentLoaded', watch);
}

for (const [name, resizesPage] of [['webkit', false], ['chromium', false], ['chromium', true]]) {
  const how = resizesPage ? ' in a page that gets smaller' : '';
  test(`${name} keeps the keyboard while somebody types the title of a collage${how}`, async t => {
    const browser = await playwright[name].launch();
    const server = await serve(() => SITE);
    t.after(async () => {
      await browser.close();
      server.close();
    });
    const context = await browser.newContext({ viewport: { width: WIDTH, height: HEIGHT }, hasTouch: true, isMobile: true });
    const page = await context.newPage();
    const shot = async name => process.env.SHOTS && page.screenshot({ path: `${process.env.SHOTS}/${name}.png` });
    await page.addInitScript(simulate, { keyboard: KEYBOARD, resizesPage });
    await page.goto(`${server.address}#collages`);
    await page.waitForFunction(() => crossOriginIsolated && window.started);
    await page.waitForFunction(() => notes.titles.length, null, { timeout: 60_000 }); // The first collage
    const look = () => page.evaluate(() => {
      const input = document.querySelector('input[type=text]');
      return {
        ...notes, text: input.value, hasFocus: document.activeElement === input, height: visualViewport.height,
        bottom: input.getBoundingClientRect().bottom,
      };
    });
    const settle = height => page.waitForFunction(height => visualViewport.height === height, height, { timeout: 10_000 })
      .then(() => page.waitForTimeout(500));

    // The title is below one of the last tabs. A touch on the first, which is open, would close them.
    for (let x = WIDTH - 30; x > 0 && !(await look()).sides; x -= 60) {
      await page.touchscreen.tap(x, 395);
      await page.waitForTimeout(700);
    }
    const before = await look();
    await shot('before');
    assert.ok(before.sides, 'there is no text field');
    const [left, top, right, bottom] = before.sides;
    await page.touchscreen.tap((left + right) / 2, (top + bottom) / 2);
    await settle(HEIGHT - KEYBOARD);
    await shot('keyboard');

    const open = await look();
    assert.ok(open.hasFocus);
    assert.ok(open.bottom <= HEIGHT - KEYBOARD, `Safari moves the page to show its field at ${open.bottom}`);
    assert.deepEqual([open.sides[0], open.sides[2]], [left, right], 'another layout');
    const under = HEIGHT - KEYBOARD - open.sides[3];
    assert.ok(under >= 0 && under < 20, `the field ends ${under} points above the keyboard`);
    for (const letter of WORD) {
      await page.keyboard.type(letter);
      await page.waitForTimeout(150);
      await shot(`typed-${letter}`);
    }
    const typed = await look();
    assert.deepEqual([typed.text, typed.hasFocus, typed.blurs, typed.sides], [WORD, true, open.blurs, open.sides]);
    await page.waitForFunction(word => notes.titles.at(-1) === word, WORD, { timeout: 10_000 });
    await page.waitForTimeout(2000);
    await shot('typed');

    await page.evaluate(() => document.activeElement.blur()); // As the check mark above the keyboard does
    await settle(HEIGHT);
    await shot('after');
    assert.deepEqual((await look()).sides, before.sides);
  });
}
