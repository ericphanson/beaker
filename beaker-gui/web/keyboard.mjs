// Tests that a phone can type into the text fields of the site in target/site. The browsers of Playwright have no on-screen
// keyboard, so this makes the visible part of the page smaller while a field has the focus. Safari and Chrome only change
// `visualViewport` then, as WebKit does here, and some other browsers make the whole page smaller, as Chromium does here.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import playwright from 'playwright';
import { calm, SITE } from './orders.mjs';
import { serve } from './serve.mjs';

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
  // On a phone, the keyboard comes some time after the focus, so the test calls this.
  window.moveKeyboard = () => {
    covered = isField(document.activeElement) ? keyboard : 0;
    // Everything in the page is `fixed`, which then refers to this element.
    if (resizesPage) Object.assign(document.body.style, { height: `${view.height}px`, transform: 'translate(0)' });
    events.dispatchEvent(new Event('resize'));
    if (resizesPage) dispatchEvent(new Event('resize'));
  };
  window.blurs = 0;
  addEventListener('focusout', ({ target }) => { blurs += isField(target); });
}

// Notes where the last text field was, or a button that opens one, and what the workers draw. A frame begins without a field.
const note = () => {
  const { typing, askStudio } = beaker;
  window.drawn = '';
  beaker.askStudio = (id, text, bytes) => {
    drawn += text;
    askStudio(id, text, bytes);
  };
  let sides = null;
  beaker.typing = (...now) => {
    if (now[2] === 0) window.sides = sides;
    sides = now[2] > now[0] ? now : null;
    typing(...now);
  };
};

for (const [name, resizesPage] of [['webkit', false], ['chromium', true]]) {
  test(`${name} keeps the keyboard while somebody types the title of a collage`, async t => {
    const browser = await playwright[name].launch();
    const server = await serve(() => SITE);
    t.after(async () => {
      await browser.close();
      server.close();
    });
    const context = await browser.newContext({
      viewport: { width: WIDTH, height: HEIGHT }, hasTouch: true, isMobile: true, reducedMotion: 'reduce',
    });
    const page = await context.newPage();
    await page.addInitScript(simulate, { keyboard: KEYBOARD, resizesPage });
    await page.goto(`${server.address}#collages`);
    await calm(page);
    await page.evaluate(note);
    const look = async () => {
      await calm(page);
      return page.evaluate(() => {
        const input = document.querySelector('input[type=text]');
        return {
          sides, blurs, text: input.value, hasFocus: document.activeElement === input, height: visualViewport.height,
          bottom: input.getBoundingClientRect().bottom,
        };
      });
    };

    // The title is below one of the tabs after "Design". A second touch on a tab would close it, and one on the tab at the edge
    // would move the others.
    let before = {};
    for (let x = 170; x < WIDTH - 50 && !before.sides; x += 60) {
      await page.touchscreen.tap(x, HEIGHT - 302);
      before = await look();
    }
    assert.ok(before.sides, 'there is no text field');
    const [left, top, right, bottom] = before.sides;
    await page.touchscreen.tap((left + right) / 2, (top + bottom) / 2);
    await calm(page);
    await page.evaluate(() => moveKeyboard());

    const open = await look();
    assert.equal(open.height, HEIGHT - KEYBOARD);
    assert.ok(open.hasFocus);
    assert.ok(open.bottom <= HEIGHT - KEYBOARD, `Safari moves the page to show its field at ${open.bottom}`);
    assert.deepEqual([open.sides[0], open.sides[2]], [left, right], 'another layout');
    const under = HEIGHT - KEYBOARD - open.sides[3];
    assert.ok(under >= 0 && under < 20, `the field ends ${under} points above the keyboard`);
    for (const letter of WORD) {
      await page.keyboard.type(letter);
      await calm(page);
    }
    const typed = await look();
    assert.deepEqual([typed.text, typed.hasFocus, typed.blurs, typed.sides], [WORD, true, open.blurs, open.sides]);
    assert.ok(await page.evaluate(word => drawn.includes(JSON.stringify(word)), WORD), 'the collage has another title');

    await page.evaluate(() => document.activeElement.blur()); // As the check mark above the keyboard does
    await calm(page);
    await page.evaluate(() => moveKeyboard());
    assert.deepEqual((await look()).sides, before.sides);
  });
}
