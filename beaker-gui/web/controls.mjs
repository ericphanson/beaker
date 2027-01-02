import assert from 'node:assert/strict';
import { calm } from './orders.mjs';

// The controls of a kind from left to right, row by row. Their roles are those of AccessKit, such as `Button`.
export async function controls(page, role) {
  await page.evaluate(() => { beaker.controls(); }); // The first call only asks for them
  await calm(page);
  const all = await page.evaluate(() => beaker.controls());
  const own = all.filter(([its]) => its === role).map(([, name, [x, y, right, bottom], isOn]) => (
    { name, isOn, area: { x, y, width: right - x, height: bottom - y } }
  ));
  return own.sort(({ area: a }, { area: b }) => a.y - b.y || a.x - b.x);
}

// `name` is a text or a pattern.
export async function find(page, role, name) {
  const all = await controls(page, role);
  const one = all.find(one => (name instanceof RegExp ? name.test(one.name) : one.name === name));
  assert.ok(one, `There is no ${role} "${name}", but ${all.map(({ name }) => name).join(', ') || 'none at all'}`);
  return one;
}

// Touches a control, which has to be on the screen.
export async function press(page, role, name) {
  const { isOn, area: { x, y, width, height } } = await find(page, role, name);
  assert.ok(isOn, `"${name}" can't be used`);
  const at = [x + width / 2, y + height / 2], screen = page.viewportSize();
  assert.ok(at[0] > 0 && at[0] < screen.width && at[1] > 0 && at[1] < screen.height, `"${name}" is not on the screen`);
  await (page.hasTouch ? page.touchscreen.tap(...at) : page.mouse.click(...at));
}
