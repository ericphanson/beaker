// Draws an animation that beaker has made. It needs no other files, and leaves nothing behind but the canvas: everything about
// how the birds move is in `scene`, which `live/mod.rs` writes. Nothing here is specific to birds.
//
// A script with this in a page puts the animation in its own place. With `data-canvas="#birds"`, it draws on that canvas, and with
// `data-credits="#credits"`, it writes there where the pictures come from. `canvas.beaker` has `play()`, `pause()` and `time`.
function play(scene) {
  "use strict";
  const script = document.currentScript;
  const wishes = script ? script.dataset : {};
  const [width, height] = scene.size;
  // All points are in a unit of which the longer side has 840.
  const [wide, high] = scene.size.map((side) => (side * 840) / Math.max(width, height));
  const bytes = (text) => Uint8Array.from(atob(text), (letter) => letter.charCodeAt(0));

  // ---- The numbers: an adaptive range decoder, the opposite of `live/numbers.rs`

  const COUNTS = 0, CORNERS = 1, PLACES = 2, SHAPES = 3, CURVES = 4;

  function reader(bytes) {
    let at = 1, range = 0xffffffff, code = 0;
    while (at < 5) code = code * 256 + bytes[at++];
    const sets = [0, 0, 0, 0, 0].map(() => ({ chances: new Uint16Array(195 + 576).fill(2048), last: 0, before: 0, sign: 0 }));
    const bit = (chances, k) => {
      const bound = (range >>> 12) * chances[k];
      const is = code >= bound;
      if (is) {
        code -= bound;
        range -= bound;
        chances[k] -= chances[k] >> 5;
      } else {
        range = bound;
        chances[k] += (4096 - chances[k]) >> 5;
      }
      while (range < 0x1000000) {
        range *= 256;
        code = code * 256 + (bytes[at++] || 0);
      }
      return is ? 1 : 0;
    };
    // First how many bits it has, then the bits, then the sign.
    const number = (sort) => {
      const set = sets[sort], chances = set.chances;
      const near = 24 * Math.min((set.last + set.before + 1) >> 1, 7);
      let long = 0;
      while (bit(chances, near + long)) long++;
      let size = long ? 1 : 0;
      for (let k = long - 2; k >= 0; k--) size = 2 * size + bit(chances, 195 + 24 * long + k);
      set.before = set.last;
      set.last = long;
      if (!long) return 0;
      const isNegative = bit(chances, 192 + set.sign);
      set.sign = isNegative ? 2 : 1;
      return isNegative ? -size : size;
    };
    const count = () => number(COUNTS);
    // Each number differs by this from 0, from the last one, or from where a line through the last two leads.
    const row = (sort, length) => {
      const order = count(), all = new Int32Array(length);
      let a = 0, b = 0;
      for (let k = 0; k < length; k++) {
        const guess = order === 0 ? 0 : order === 1 ? b : 2 * b - a;
        a = b;
        all[k] = b = guess + number(sort);
      }
      return all;
    };
    return { count, row, number: () => number(COUNTS) };
  }

  // A mesh has vertices, triangles, and shapes: a number for each vertex. Where the vertices are is a sum of its shapes, each times a
  // number that changes over time. The first shapes are always 1, and the two coordinates in the picture.
  function readMesh(from) {
    const [vertices, triangles, more] = [from.count(), from.count(), from.count()];
    const groups = Math.ceil(more / 4), stride = 2 + 4 * groups;
    const points = new Int16Array(vertices * stride);
    const put = (row, place) => row.forEach((value, k) => (points[k * stride + place] = value));
    put(from.row(PLACES, vertices), 0);
    put(from.row(PLACES, vertices), 1);
    const first = from.row(CORNERS, triangles);
    const corners = new Uint16Array(3 * triangles);
    first.forEach((corner, k) => (corners[3 * k] = corner));
    for (const place of [1, 2]) {
      from.row(CORNERS, triangles).forEach((off, k) => (corners[3 * k + place] = first[k] + off));
    }
    const scales = [1, 1 / 4096, 1 / 4096];
    for (let k = 0; k < more; k++) {
      scales.push(2 ** -from.count());
      put(from.row(SHAPES, vertices), 2 + k);
    }
    return { points, corners, scales, groups, stride };
  }

  function read(numbers) {
    const from = reader(numbers);
    const meshes = Array.from({ length: from.count() }, () => readMesh(from));
    const frames = from.count();
    const things = Array.from({ length: from.count() }, () => {
      const [picture, mesh] = [from.count(), meshes[from.count()]];
      const thing = { picture, mesh, curves: null };
      // Otherwise, it moves like the stage, which is the first thing.
      if (from.count()) {
        thing.curves = [0, 1, 2].map(() =>
          mesh.scales.map(() => {
            const sort = from.count();
            return from.row(CURVES, sort ? (frames * 2 ** sort) / 32 : 1);
          }),
        );
      }
      return thing;
    });
    for (const thing of things) thing.curves = thing.curves || things[0].curves;
    let frame = 0;
    const orders = Array.from({ length: from.count() }, () => {
      frame += from.count();
      let next = 0;
      const order = Array.from({ length: from.count() }, () => {
        const number = next + from.number();
        next = number + 1;
        return things[number];
      });
      return { from: frame / frames, order };
    });
    return { meshes, orders };
  }

  // A smooth curve through numbers that are equally far apart, and begin again after the last one. `at` goes from 0 to 1.
  function between(numbers, at) {
    const count = numbers.length;
    if (count === 1) return numbers[0];
    const first = Math.floor(at * count), s = at * count - first;
    const a = numbers[(first + count - 1) % count], b = numbers[first % count];
    const c = numbers[(first + 1) % count], d = numbers[(first + 2) % count];
    return b + 0.5 * s * (c - a + s * (2 * a - 5 * b + 4 * c - d + s * (3 * (b - c) + d - a)));
  }

  // How much there is of a shape. Curves have 32 steps for each unit, and an opacity of 1 is 32 units.
  const share = (thing, side, shape, at) =>
    (between(thing.curves[side][shape], at) * thing.mesh.scales[shape]) / (side === 2 ? 1024 : 32);

  // What is there at a moment, from back to front. The first order is from the beginning.
  function orderAt(orders, at) {
    let k = orders.length - 1;
    while (k > 0 && orders[k].from > at) k--;
    return orders[k].order;
  }

  // ---- The pictures

  function decoded(address) {
    if (!address) return null;
    const [, type, data] = /^data:(.*);base64,(.*)$/.exec(address);
    const file = new Blob([bytes(data)], { type });
    // This isn't a request, so it also works if the page doesn't allow pictures from `data:` or `blob:`.
    if (window.createImageBitmap) return createImageBitmap(file);
    return new Promise((done, failed) => {
      const image = new Image();
      image.onload = () => done(image);
      image.onerror = failed;
      image.src = URL.createObjectURL(file);
    });
  }

  const decode = () =>
    Promise.all(scene.pictures.map((picture) => Promise.all([decoded(picture.colors), decoded(picture.mask)])));

  // ---- Drawing with WebGL

  function painter(gl, { meshes }, files) {
    const groups = Math.max(...meshes.map((mesh) => mesh.groups));
    const each = (text) => Array.from({ length: groups }, (_, k) => text.replace(/#/g, k).replace(/@/g, k + 1)).join("\n");
    const program = gl.createProgram();
    for (const [type, text] of [
      [gl.VERTEX_SHADER, `
        attribute vec2 place;
        ${each("attribute vec4 shapes#;")}
        uniform vec4 x[${groups + 1}], y[${groups + 1}], shown[${groups + 1}], part;
        uniform vec2 size;
        varying vec2 inMask, inColors;
        varying float opacity;
        void main() {
          vec4 first = vec4(1., place, 0.);
          vec3 sum = vec3(dot(x[0], first), dot(y[0], first), dot(shown[0], first));
          ${each("sum += vec3(dot(x[@], shapes#), dot(y[@], shapes#), dot(shown[@], shapes#));")}
          gl_Position = vec4(sum.x / size.x * 2. - 1., 1. - sum.y / size.y * 2., 0., 1.);
          inMask = place / 4096.;
          inColors = part.xy + inMask * part.zw;
          opacity = sum.z;
        }`],
      [gl.FRAGMENT_SHADER, `
        precision highp float;
        uniform sampler2D colors, mask;
        varying vec2 inMask, inColors;
        varying float opacity;
        void main() {
          // A little sharper than usual where a picture is larger than on the screen.
          float alpha = clamp(opacity, 0., 1.) * texture2D(mask, inMask, -.5).a;
          gl_FragColor = vec4(texture2D(colors, inColors, -.5).rgb * alpha, alpha);
        }`],
    ]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, text);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    }
    gl.bindAttribLocation(program, 0, "place");
    for (let k = 0; k < groups; k++) gl.bindAttribLocation(program, k + 1, `shapes${k}`);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
    gl.useProgram(program);
    const uniform = (name) => gl.getUniformLocation(program, name);
    const sides = ["x", "y", "shown"].map(uniform);
    const part = uniform("part");
    gl.uniform2f(uniform("size"), wide, high);
    gl.uniform1i(uniform("mask"), 1);

    // Only WebGL 2 makes smaller versions of pictures whose sides aren't powers of two.
    const isNew = "drawBuffers" in gl;
    const texture = (format, source) => {
      const texture = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      if (source instanceof Uint8Array) gl.texImage2D(gl.TEXTURE_2D, 0, format, 1, 1, 0, format, gl.UNSIGNED_BYTE, source);
      else gl.texImage2D(gl.TEXTURE_2D, 0, format, format, gl.UNSIGNED_BYTE, source);
      if (isNew) gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, isNew ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return texture;
    };
    const opaque = texture(gl.ALPHA, new Uint8Array([255]));
    const pictures = files.map(([colors, mask], k) => {
      const { color, part } = scene.pictures[k];
      return {
        colors: colors ? texture(gl.RGB, colors) : color && texture(gl.RGB, new Uint8Array(color)),
        mask: mask ? texture(gl.ALPHA, mask) : opaque,
        part: part || [0, 0, 1, 1],
      };
    });
    scene.pictures.forEach(({ like }, k) => {
      if (like !== undefined) pictures[k] = { ...pictures[like], mask: pictures[k].mask };
    });
    const buffer = (target, data) => {
      const buffer = gl.createBuffer();
      gl.bindBuffer(target, buffer);
      gl.bufferData(target, data, gl.STATIC_DRAW);
      return buffer;
    };
    const buffers = new Map(
      meshes.map((mesh) => [mesh, [buffer(gl.ARRAY_BUFFER, mesh.points), buffer(gl.ELEMENT_ARRAY_BUFFER, mesh.corners)]]),
    );
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.enableVertexAttribArray(0);

    const values = new Float32Array(4 * (groups + 1));
    return (order, at) => {
      gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
      for (const thing of order) {
        const { mesh } = thing, picture = pictures[thing.picture], [points, corners] = buffers.get(mesh);
        sides.forEach((side, k) => {
          values.fill(0);
          // The first group has only three shapes.
          mesh.scales.forEach((_, shape) => (values[shape < 3 ? shape : shape + 1] = share(thing, k, shape, at)));
          gl.uniform4fv(side, values);
        });
        gl.uniform4fv(part, picture.part);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, picture.mask);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, picture.colors);
        gl.bindBuffer(gl.ARRAY_BUFFER, points);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, corners);
        gl.vertexAttribPointer(0, 2, gl.SHORT, false, 2 * mesh.stride, 0);
        for (let k = 0; k < groups; k++) {
          if (k < mesh.groups) {
            gl.enableVertexAttribArray(k + 1);
            gl.vertexAttribPointer(k + 1, 4, gl.SHORT, false, 2 * mesh.stride, 4 + 8 * k);
          } else {
            gl.disableVertexAttribArray(k + 1);
            gl.vertexAttrib4f(k + 1, 0, 0, 0, 0);
          }
        }
        gl.drawElements(gl.TRIANGLES, mesh.corners.length, gl.UNSIGNED_SHORT, 0);
      }
    };
  }

  // ---- Without WebGL: a still picture. Each bird is as in its photo, in its place

  function still(canvas, { orders }, files) {
    const pen = canvas.getContext("2d");
    canvas.width = width;
    canvas.height = height;
    for (const thing of orders[0].order) {
      const [colors, mask] = files[thing.picture], { part } = scene.pictures[thing.picture];
      if (!colors) continue;
      let picture = colors;
      if (mask) {
        picture = document.createElement("canvas");
        picture.width = colors.width;
        picture.height = colors.height;
        const cut = picture.getContext("2d");
        cut.drawImage(colors, 0, 0);
        cut.globalCompositeOperation = "destination-in";
        cut.drawImage(mask, 0, 0, colors.width, colors.height);
      }
      const [x, y, shown] = [0, 1, 2].map((side) => [0, 1, 2].map((shape) => share(thing, side, shape, 0) * (shape ? 4096 : 1)));
      const [left, top, across, down] = part;
      pen.globalAlpha = Math.min(Math.max(shown[0] + shown[1] / 2 + shown[2] / 2, 0), 1);
      pen.setTransform(width / wide, 0, 0, height / high, 0, 0);
      pen.transform(x[1], y[1], x[2], y[2], x[0], y[0]);
      pen.drawImage(
        picture, left * colors.width, top * colors.height, across * colors.width, down * colors.height, 0, 0, 1, 1,
      );
    }
  }

  // ---- In the page

  function begin() {
    let canvas = wishes.canvas && document.querySelector(wishes.canvas);
    if (!canvas) {
      canvas = document.createElement("canvas");
      // These aren't styles in the page, so a strict policy allows them.
      Object.assign(canvas.style, { display: "block", width: "100%", height: "auto" });
      if (script && script.parentNode && !document.head.contains(script)) script.after(canvas);
      else document.body.append(canvas);
    }
    canvas.width = width;
    canvas.height = height;
    if (!canvas.hasAttribute("role")) canvas.setAttribute("role", "img");
    if (!canvas.hasAttribute("aria-label")) canvas.setAttribute("aria-label", scene.text);
    const credits = wishes.credits && document.querySelector(wishes.credits);
    if (credits) credits.textContent = scene.credits.join("; ");

    const moving = read(bytes(scene.numbers));
    const calm = matchMedia("(prefers-reduced-motion: reduce)");
    let draw = null, at = 0, last = null, waits = 0, isVisible = true, isPaused = false;

    const goes = () => isVisible && !isPaused && !calm.matches && !document.hidden;
    const tick = (now) => {
      waits = 0;
      if (!draw) return;
      if (goes() && last !== null) at = (at + (now - last) / 1000 / scene.seconds) % 1;
      last = goes() ? now : null;
      draw(orderAt(moving.orders, at), at);
      if (goes()) next();
    };
    const next = () => (waits = waits || requestAnimationFrame(tick));

    // As many pixels as the screen has there, but not many more than the pictures.
    const fit = () => {
      const scale = Math.max(canvas.clientWidth / width, canvas.clientHeight / height) * devicePixelRatio;
      const size = Math.round(width * Math.min(scale || 1, scene.finest || 2));
      if (!draw || canvas.width === size) return;
      canvas.width = size;
      canvas.height = Math.round((size * height) / width);
      // Changing the size clears it, so it is drawn again at once.
      cancelAnimationFrame(waits);
      tick(performance.now());
    };

    const load = async () => {
      const files = await decode();
      const wanted = { alpha: false, antialias: false, powerPreference: "low-power" };
      const gl = canvas.getContext("webgl2", wanted) || canvas.getContext("webgl", wanted);
      draw = gl && !gl.isContextLost() && painter(gl, moving, files);
      if (!gl) still(canvas, moving, files);
      for (const file of files.flat()) if (file && file.close) file.close();
      if (!draw) return;
      fit();
      next();
    };
    canvas.addEventListener("webglcontextlost", (event) => {
      event.preventDefault();
      draw = null;
    });
    canvas.addEventListener("webglcontextrestored", load);
    new ResizeObserver(fit).observe(canvas);
    new IntersectionObserver(([entry]) => {
      isVisible = entry.isIntersecting;
      next();
    }).observe(canvas);
    document.addEventListener("visibilitychange", next);
    calm.addEventListener("change", next);

    canvas.beaker = {
      credits: scene.credits,
      seconds: scene.seconds,
      play() { isPaused = false; next(); },
      pause() { isPaused = true; },
      get isPaused() { return isPaused; },
      get time() { return at * scene.seconds; },
      set time(time) { at = (((time / scene.seconds) % 1) + 1) % 1; next(); },
      ready: load(),
    };
  }

  if (wishes.canvas && document.readyState === "loading" && !document.querySelector(wishes.canvas)) {
    document.addEventListener("DOMContentLoaded", begin);
  } else begin();
}
