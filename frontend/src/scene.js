// WebGL model of the connected server. Coordinates come in as x, y up, z to the back.
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";

const TINT = {
  chosen: 0x5ff5d6,
  free: 0x7fa8e8,
  busy: 0xff9d4d,
  link: 0x59d4ff,
  back: 0x63f0b4,
  slow: 0xff3347,
  peer: 0xb79bff,
};
export const CARD = { height: 2.55, front: 0.9, back: 5.6, width: 0.95 };

// The same small parts and scratches on every visit.
function random(seed) {
  return () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
}

function paint(width, height, draw, color = true) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  draw(canvas.getContext("2d"), width, height);
  const texture = new THREE.CanvasTexture(canvas);
  if (color) texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

function brushed(repeatX, repeatY) {
  const next = random(5);
  const texture = paint(512, 512, (g, w, h) => {
    g.fillStyle = "#8c8c8c";
    g.fillRect(0, 0, w, h);
    for (let i = 0; i < 2600; i++) {
      const v = 95 + Math.floor(next() * 100);
      g.fillStyle = `rgba(${v},${v},${v},.35)`;
      g.fillRect(next() * w - 100, next() * h, 80 + next() * 300, 1);
    }
  }, false);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(repeatX, repeatY);
  return texture;
}

// Copper, solder mask and print follow the parts: every bundle of traces leads from
// one part to another. The second picture holds heights for the same drawing.
function boardArt([x0, x1, z0, z1], { items, links, name }, relief) {
  const W = relief ? 2048 : 4096,
    unit = W / (x1 - x0),
    H = Math.round((z1 - z0) * unit),
    next = random(11),
    X = (x) => (x - x0) * unit,
    Y = (z) => (z1 - z) * unit;
  const tone = (color, height) => (relief ? height : color);
  const texture = paint(W, H, (g) => {
    g.fillStyle = tone("#0a0e10", "#606060");
    g.fillRect(0, 0, W, H);
    g.lineJoin = "round";
    const block = (x, z, w, d, color, height) => {
      g.fillStyle = tone(color, height);
      g.fillRect(X(x - w / 2), Y(z + d / 2), w * unit, d * unit);
    };
    const wire = (points, color, height, width) => {
      g.strokeStyle = tone(color, height);
      g.lineWidth = width * unit;
      g.beginPath();
      points.forEach(([x, z], i) => (i ? g.lineTo(X(x), Y(z)) : g.moveTo(X(x), Y(z))));
      g.stroke();
    };
    const via = (x, z, r = 0.022) => {
      for (const [size, color, height] of [[r, "#6d5a34", "#989898"], [r * 0.48, "#050708", "#202020"]]) {
        g.fillStyle = tone(color, height);
        g.beginPath();
        g.arc(X(x), Y(z), size * unit, 0, 7);
        g.fill();
      }
    };
    const print = (text, x, z, size, turn = 0, align = "center") => {
      if (relief) return;
      g.save();
      g.translate(X(x), Y(z));
      g.rotate(turn);
      g.font = `600 ${size * unit}px "Arial Narrow", Arial, sans-serif`;
      g.textAlign = align;
      g.textBaseline = "middle";
      g.fillStyle = "#c9d3d6";
      g.fillText(text, 0, 0);
      g.restore();
    };
    const outline = (x, z, w, d) => {
      if (relief) return;
      g.strokeStyle = "#aab6ba";
      g.lineWidth = 0.018 * unit;
      g.strokeRect(X(x - w / 2), Y(z + d / 2), w * unit, d * unit);
    };

    // Copper areas under the mask, with the gap a real layout keeps around them.
    const areas = [];
    for (let x = x0 + 0.35; x < x1 - 1; x += 2.05) for (let z = z0 + 0.35; z < z1 - 1; z += 1.93) areas.push([x + 0.95, z + 0.88, 1.9, 1.76]);
    for (const [x, z, w, d] of areas) block(x, z, w, d, next() > 0.5 ? "#0d1316" : "#0c1114", "#6a6a6a");

    // Traces: parallel lanes that keep their order through 45 degree corners.
    const bundle = (path, lanes, pitch, pairs) => {
      const cutOff = 0.2;
      for (let i = 0; i < lanes; i++) {
        const o = (i - (lanes - 1) / 2) * pitch + (pairs ? (i % 2 ? -1 : 1) * pitch * 0.2 : 0),
          turn = path.length > 2 ? -Math.sign((path[2][0] - path[1][0]) * (path[1][1] - path[0][1])) || 1 : 1,
          moved = path.map(([x, z], k) => {
            const before = path[Math.max(0, k - 1)],
              after = path[Math.min(path.length - 1, k + 1)],
              across = Math.abs(before[0] - x) > 0.01 || Math.abs(after[0] - x) > 0.01,
              along = Math.abs(before[1] - z) > 0.01 || Math.abs(after[1] - z) > 0.01;
            return [x + (along ? o : 0), z + (across ? o * turn : 0)];
          }),
          points = [moved[0]];
        for (let k = 1; k < moved.length - 1; k++) {
          const [a, b, c] = [moved[k - 1], moved[k], moved[k + 1]],
            step = (p, q) => {
              const far = Math.hypot(q[0] - p[0], q[1] - p[1]) || 1,
                r = Math.min(cutOff, far / 2) / far;
              return [p[0] + (q[0] - p[0]) * r, p[1] + (q[1] - p[1]) * r];
            };
          points.push(step(b, a), step(b, c));
        }
        points.push(moved[moved.length - 1]);
        wire(points, "#1d3a40", "#7c7c7c", pitch * 0.42);
      }
    };
    for (const { path } of links) bundle(path, path.length > 2 ? 16 : 34, path.length > 2 ? 0.045 : 0.05, path.length > 2);
    for (const o of items) {
      if (o.kind === "memory") {
        // Length matching towards the slots.
        const cpu = items.filter((c) => c.kind === "cpu").sort((a, b) => Math.abs(a.x - o.x) - Math.abs(b.x - o.x))[0];
        if (!cpu) continue;
        const side = Math.sign(o.x - cpu.x),
          from = cpu.x + (side * cpu.w) / 2,
          to = o.x + (side * o.w) / 2;
        for (let i = 0; i < 52; i++) {
          const z = o.z - o.d * 0.44 + (i / 51) * o.d * 0.88,
            points = [[from, z]];
          if (i % 3 === 0) {
            const start = from + side * (0.25 + (i % 4) * 0.12);
            for (let k = 0; k < 7; k++) points.push([start + side * k * 0.07, z + (k % 2 ? 0.024 : -0.024)]);
          }
          points.push([to, z]);
          wire(points, i % 8 ? "#1d3a40" : "#27494f", "#7c7c7c", 0.02);
        }
      }
    }

    // Vias stand in rows: along the edge, around sockets and at the end of bundles.
    for (let x = x0 + 0.14; x < x1; x += 0.2) for (const z of [z0 + 0.12, z1 - 0.12]) via(x, z);
    for (let z = z0 + 0.14; z < z1; z += 0.2) for (const x of [x0 + 0.12, x1 - 0.12]) via(x, z);
    for (const [x, z, w, d] of areas)
      for (let i = 0; i < 5; i++) for (const s of [-1, 1]) via(x + (i - 2) * (w / 5.4), z + s * (d / 2 - 0.07), 0.018);
    for (const { path } of links)
      for (const [x, z] of [path[0], path[path.length - 1]]) for (let i = 0; i < 16; i++) via(x + (i - 7.5) * 0.05, z + (i % 2 ? 0.05 : -0.05), 0.017);

    // Ceramic capacitors in ordered fields: silver ends, brown body.
    const ceramic = (x, z, upright) => {
      const [w, d] = upright ? [0.045, 0.09] : [0.09, 0.045];
      block(x, z, w, d, "#b9bfc2", "#a0a0a0");
      block(x, z, upright ? w : w * 0.5, upright ? d * 0.5 : d, "#5e4a38", "#c8c8c8");
    };
    const field = (x, z, columns, rows, dx, dz, upright) => {
      for (let i = 0; i < columns; i++) for (let k = 0; k < rows; k++) ceramic(x + (i - (columns - 1) / 2) * dx, z + (k - (rows - 1) / 2) * dz, upright);
    };
    let slot = 0,
      bank = 0;
    for (const o of items) {
      if (o.kind === "cpu") {
        outline(o.x, o.z, o.w + 0.16, o.d + 0.16);
        for (const s of [-1, 1]) field(o.x, o.z + s * (o.d / 2 + 0.26), 26, 2, 0.115 * o.scale, 0.12, true);
        print("SOCKET " + o.part.slice(3), o.x - o.w / 2, o.z - o.d / 2 - 0.5, 0.15, 0, "left");
        if (!relief) {
          g.fillStyle = "#c9d3d6";
          g.beginPath();
          g.moveTo(X(o.x - o.w / 2 - 0.2), Y(o.z - o.d / 2 - 0.2));
          g.lineTo(X(o.x - o.w / 2 - 0.02), Y(o.z - o.d / 2 - 0.2));
          g.lineTo(X(o.x - o.w / 2 - 0.2), Y(o.z - o.d / 2 - 0.02));
          g.fill();
        }
      } else if (o.kind === "memory") {
        for (let k = 0; k < 6; k++) print("DIMM " + "ABCDEFGH"[bank % 8] + (k + 1), o.x + (k - 2.5) * 0.4 * o.scale, o.z + o.d / 2 + 0.36, 0.11, -Math.PI / 2);
        field(o.x, o.z - o.d / 2 - 0.12, 18, 1, 0.12 * o.scale, 0.1, true);
        bank++;
      } else if (o.kind === "gpu") {
        slot++;
        const beside = o.x + o.w / 2 + 0.3;
        outline(o.x, o.z - 0.3, 0.56, o.d * 0.72);
        print("PCIE " + slot + "  x16", beside + 0.2, o.z - o.d / 2 + 0.7, 0.15, -Math.PI / 2, "left");
        field(beside, o.z - 0.1, 1, 26, 0.1, 0.125, false);
        field(beside + 0.42, o.z + 1.5, 3, 8, 0.13, 0.12, false);
      }
    }
    print(name, x0 + 0.55, z1 - 0.42, 0.3, 0, "left");
    print("PCB REV 1.02", x0 + 0.55, z1 - 0.74, 0.13, 0, "left");
  }, !relief);
  return texture;
}

// Printed or engraved words; lines are [text, size, style].
function words(width, height, lines, color) {
  return paint(width, height, (g) => {
    g.textAlign = "center";
    g.textBaseline = "middle";
    g.fillStyle = color;
    let y = height / 2 - lines.reduce((sum, line) => sum + line[1] * 1.15, 0) / 2;
    for (const [text, size, style = "600"] of lines) {
      g.font = `${style} ${size}px Geist, "Segoe UI", sans-serif`;
      y += size * 0.575;
      g.fillText(text, width / 2, y, width * 0.94);
      y += size * 0.575;
    }
  });
}

function materials() {
  const brush = brushed(1, 1),
    metal = (color, roughness, more = {}) =>
      new THREE.MeshStandardMaterial({ color, metalness: 1, roughness, roughnessMap: brush, bumpMap: brush, bumpScale: 0.25, ...more }),
    plain = (color, roughness, metalness = 0) => new THREE.MeshStandardMaterial({ color, roughness, metalness });
  const holes = paint(64, 112, (g, w, h) => {
    g.fillStyle = "#fff";
    g.fillRect(0, 0, w, h);
    g.fillStyle = "#000";
    for (const [x, y] of [[32, 28], [0, 84], [64, 84]]) {
      g.beginPath();
      for (let i = 0; i < 6; i++) g.lineTo(x + 23 * Math.sin((i * Math.PI) / 3), y + 23 * Math.cos((i * Math.PI) / 3));
      g.fill();
    }
  }, false);
  holes.wrapS = holes.wrapT = THREE.RepeatWrapping;
  return {
    steel: metal(0x9aa6b5, 0.62),
    darkSteel: metal(0x4a5566, 0.7),
    nickel: metal(0xd9dde2, 0.42),
    aluminium: metal(0xb9c3cf, 0.55),
    holes,
    board: new THREE.MeshPhysicalMaterial({ bumpScale: 1.6, roughness: 0.62, metalness: 0.1, clearcoat: 0.3, clearcoatRoughness: 0.42 }),
    ferrite: plain(0x3b3f45, 0.62, 0.35),
    anodised: metal(0x23272e, 0.6),
    ivory: plain(0xd8d3c0, 0.6),
    blue: plain(0x1f4f8f, 0.5),
    gold: new THREE.MeshStandardMaterial({ color: 0xe2b25a, metalness: 1, roughness: 0.3 }),
    copper: plain(0xb4622c, 0.55),
    black: plain(0x14171c, 0.55),
    chip: new THREE.MeshPhysicalMaterial({ color: 0x15171b, roughness: 0.42, clearcoat: 0.3, clearcoatRoughness: 0.4 }),
    shroud: new THREE.MeshPhysicalMaterial({ color: 0x2a313d, roughness: 0.42, metalness: 0.45, clearcoat: 0.35, clearcoatRoughness: 0.45 }),
    hollow: plain(0x07090c, 0.9),
    blade: new THREE.MeshPhysicalMaterial({ color: 0x343b47, roughness: 0.35, metalness: 0.3, clearcoat: 0.5 }),
    green: plain(0x0f4a38, 0.5, 0.1),
    latch: plain(0xc9d2dc, 0.5),
    paper: plain(0xdfe4ea, 0.85),
  };
}

const FLOW = {
  vertexShader: "varying vec2 at; void main(){ at = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }",
  fragmentShader: `
    uniform float time, speed, known, size;
    uniform vec3 tint;
    varying vec2 at;
    void main() {
      float away = known > 1.5 ? 0. : abs(at.y * 2. - 1.);
      float core = smoothstep(.42, .2, away), glow = exp(-away * away * 5.) * (1. - away);
      if (known < .5) {
        float dash = step(.5, fract(at.x * size / .5));
        gl_FragColor = vec4(vec3(.42, .52, .68) * core * dash * .55, 1.);
        return;
      }
      float place = fract((at.x * size - time * speed) / 1.9);
      float comet = pow(place, 7.) * smoothstep(1., .96, place);
      vec3 light = tint * (core * .34 + glow * .16) + mix(tint, vec3(1.), .55) * comet * (core * 1.5 + glow * .7);
      gl_FragColor = vec4(light, 1.);
    }`,
};

export function createScene(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "low-power" });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.45;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.shadowMap.autoUpdate = false;

  const scene = new THREE.Scene(),
    camera = new THREE.PerspectiveCamera(24, 2, 1, 200),
    clock = { value: 0 },
    M = materials();
  const maker = new THREE.PMREMGenerator(renderer);
  scene.environment = maker.fromScene(new RoomEnvironment(), 0.03).texture;
  scene.environmentIntensity = 0.55;

  const sun = new THREE.DirectionalLight(0xfff1de, 2.6);
  sun.position.set(-11, 19, 9);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -17, right: 17, top: 13, bottom: -13, near: 4, far: 48 });
  sun.shadow.radius = 4;
  sun.shadow.normalBias = 0.03;
  const rim = new THREE.DirectionalLight(0x6fa6ff, 1.7);
  rim.position.set(12, 7, -14);
  const lamp = new THREE.SpotLight(0xdff4ff, 0, 14, 0.42, 0.8, 1);
  scene.add(sun, rim, lamp, lamp.target);

  const floor = new THREE.Mesh(new THREE.PlaneGeometry(120, 90), new THREE.ShadowMaterial({ opacity: 0.5 }));
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -0.55;
  floor.receiveShadow = true;
  scene.add(floor);

  const machine = new THREE.Group(),
    wires = new THREE.Group(),
    arcs = new THREE.Group(),
    zones = new THREE.Group();
  scene.add(machine, wires, arcs);
  let shape = "",
    cards = new Map(),
    fans = [],
    bounds = [],
    width = 1,
    height = 1;

  const box = (w, h, d, r = 0) => (r ? new RoundedBoxGeometry(w, h, d, 3, r) : new THREE.BoxGeometry(w, h, d));
  function put(group, geometry, material, x = 0, y = 0, z = 0) {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set(x, y, z);
    mesh.castShadow = mesh.receiveShadow = true;
    group.add(mesh);
    return mesh;
  }
  function many(group, geometry, material, places) {
    const mesh = new THREE.InstancedMesh(geometry, material, places.length),
      dummy = new THREE.Object3D();
    places.forEach(([x, y, z, rx = 0, ry = 0, rz = 0], i) => {
      dummy.position.set(x, y, z);
      dummy.rotation.set(rx, ry, rz);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    });
    mesh.castShadow = mesh.receiveShadow = true;
    group.add(mesh);
    return mesh;
  }
  function printed(group, texture, w, h) {
    const mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(w, h),
      new THREE.MeshStandardMaterial({ map: texture, transparent: true, roughness: 0.6, metalness: 0.2, polygonOffset: true, polygonOffsetFactor: -2 }),
    );
    mesh.receiveShadow = true;
    group.add(mesh);
    return mesh;
  }
  function frame(w, h, innerW, innerH, r) {
    const outline = (path, a, b) => {
      path.moveTo(-a / 2 + r, -b / 2);
      path.lineTo(a / 2 - r, -b / 2).quadraticCurveTo(a / 2, -b / 2, a / 2, -b / 2 + r);
      path.lineTo(a / 2, b / 2 - r).quadraticCurveTo(a / 2, b / 2, a / 2 - r, b / 2);
      path.lineTo(-a / 2 + r, b / 2).quadraticCurveTo(-a / 2, b / 2, -a / 2, b / 2 - r);
      path.lineTo(-a / 2, -b / 2 + r).quadraticCurveTo(-a / 2, -b / 2, -a / 2 + r, -b / 2);
      return path;
    };
    const outer = outline(new THREE.Shape(), w, h);
    if (innerW) outer.holes.push(outline(new THREE.Path(), innerW, innerH));
    return outer;
  }

  const halo = paint(128, 256, (g, w, h) => {
    g.translate(w / 2, h / 2);
    g.scale(1, 2);
    const fade = g.createRadialGradient(0, 0, 0, 0, 0, w / 2);
    fade.addColorStop(0, "#ffffff");
    fade.addColorStop(0.4, "#ffffff70");
    fade.addColorStop(1, "#ffffff00");
    g.fillStyle = fade;
    g.fillRect(-w / 2, -w / 2, w, w);
  });

  function gpu(item) {
    const group = new THREE.Group(),
      length = CARD.back - CARD.front,
      tall = CARD.height - 0.25,
      thick = Math.min(CARD.width, item.w),
      base = 0.22,
      middle = base + tall / 2,
      fanZ = length / 2 - 1.2,
      radius = 0.86;
    put(group, box(0.34, 0.2, length * 0.66, 0.03), M.black, 0, 0.1, -0.35);
    put(group, box(0.4, 0.07, length * 0.68), M.steel, 0, 0.035, -0.35);
    put(group, box(0.05, 0.2, length * 0.6), M.gold, 0, 0.25, -0.35);
    put(group, box(thick * 0.72, tall - 0.12, length - 0.1, 0.05), M.hollow, -0.06, middle, 0);

    // Shroud with a real opening for the blower.
    const side = frame(length, tall, 0, 0, 0.12);
    side.holes.push(new THREE.Path().absarc(-fanZ, 0, radius, 0, Math.PI * 2, true));
    const shell = new THREE.ExtrudeGeometry(side, { depth: thick * 0.42, bevelEnabled: true, bevelSize: 0.035, bevelThickness: 0.035, bevelSegments: 3, curveSegments: 40 });
    shell.rotateY(Math.PI / 2);
    put(group, shell, M.shroud, thick / 2 - thick * 0.42 - 0.035, middle, 0);
    const face = thick / 2;
    put(group, new THREE.TorusGeometry(radius, 0.035, 12, 56).rotateY(Math.PI / 2), M.aluminium, face, middle, fanZ);
    const fan = new THREE.Group();
    fan.position.set(face - 0.2, middle, fanZ);
    many(fan, box(0.24, 0.24, 0.022), M.blade, Array.from({ length: 37 }, (_, i) => {
      const a = (i / 37) * Math.PI * 2;
      return [0, Math.cos(a) * 0.69, Math.sin(a) * 0.69, a + 0.62];
    }));
    put(fan, new THREE.CylinderGeometry(0.55, 0.6, 0.2, 48).rotateZ(-Math.PI / 2), M.shroud, 0.02);
    put(fan, new THREE.CylinderGeometry(0.34, 0.36, 0.04, 48).rotateZ(-Math.PI / 2), M.aluminium, 0.13);
    put(fan, new THREE.TorusGeometry(0.46, 0.012, 8, 48).rotateY(Math.PI / 2), M.nickel, 0.13);
    group.add(fan);
    fans.push([fan, item]);

    // Metal inlay with the name, cooling slots below it.
    const plate = length - 2 * radius - 0.75,
      plateZ = fanZ - radius - 0.2 - plate / 2;
    put(group, box(0.03, 0.62, plate, 0.012), M.aluminium, face + 0.015, middle + 0.42, plateZ);
    if (item.text) {
      const name = printed(group, words(512, 128, [[item.text, 58]], "#12171f"), plate * 0.9, plate * 0.225);
      name.rotation.y = Math.PI / 2;
      name.position.set(face + 0.034, middle + 0.42, plateZ);
    }
    many(group, box(0.012, 0.05, plate), M.hollow, [0, 1, 2, 3, 4].map((k) => [face + 0.002, middle - 0.18 - k * 0.15, plateZ]));

    const top = base + tall + 0.035;
    put(group, box(thick * 0.86, 0.04, length - 0.3, 0.015), M.shroud, 0, top, 0);
    put(group, box(0.4, 0.13, 0.5, 0.02), M.black, -0.12, top + 0.06, length / 2 - 0.5);
    many(group, box(0.05, 0.02, 0.05), M.gold, Array.from({ length: 12 }, (_, i) => [-0.25 + (i % 3) * 0.13, top + 0.125, length / 2 - 0.68 + Math.floor(i / 3) * 0.12]));
    const glow = new THREE.MeshBasicMaterial({ toneMapped: false });
    put(group, box(0.085, 0.035, length - 1.5, 0.015), glow, 0.12, top + 0.02, -0.35).castShadow = false;
    put(group, box(0.02, 0.03, plate), glow, face + 0.02, middle + 0.06, plateZ).castShadow = false;

    put(group, box(0.045, tall - 0.08, length - 0.12, 0.015), M.darkSteel, -thick / 2 + 0.02, middle, 0);
    many(group, new THREE.CylinderGeometry(0.05, 0.05, 0.02, 12).rotateZ(Math.PI / 2), M.nickel,
      [[-1, -1], [-1, 1], [1, -1], [1, 1], [0, 1], [0, -1]].map(([a, b]) => [-thick / 2 - 0.005, middle + b * (tall / 2 - 0.22), a * (length / 2 - 0.3)]));
    put(group, box(thick + 0.12, tall + 0.45, 0.045), M.steel, 0, middle + 0.13, -length / 2 - 0.03);
    const shine = new THREE.Mesh(
      new THREE.PlaneGeometry(thick * 3.1, length * 1.35),
      new THREE.MeshBasicMaterial({ map: halo, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false }),
    );
    shine.rotation.x = -Math.PI / 2;
    shine.position.y = 0.012;
    group.add(shine);
    cards.set(item.part, { group, glow, shine });
    return group;
  }

  function cpu(item) {
    const group = new THREE.Group();
    put(group, box(3.35, 0.1, 2.95, 0.03), M.black, 0, 0.05);
    const steel = new THREE.ExtrudeGeometry(frame(3.2, 2.8, 2.52, 2.06, 0.12), { depth: 0.07, bevelEnabled: true, bevelSize: 0.02, bevelThickness: 0.02, bevelSegments: 2 }).rotateX(-Math.PI / 2);
    put(group, steel, M.steel, 0, 0.12);
    put(group, box(2.5, 0.1, 2.04, 0.02), M.copper, 0, 0.16);
    put(group, box(2.36, 0.14, 1.92, 0.04), M.nickel, 0, 0.24);
    put(group, box(2.02, 0.13, 1.6, 0.05), M.nickel, 0, 0.35);
    many(group, new THREE.CylinderGeometry(0.11, 0.13, 0.1, 6), M.nickel, [[-1.42, -1.2], [-1.42, 1.2], [1.42, -1.2], [1.42, 1.2], [-1.42, 0], [1.42, 0]].map(([x, z]) => [x, 0.24, z]));
    const mark = printed(group, words(640, 480, item.text, "#39414c"), 1.9, 1.42);
    mark.rotation.x = -Math.PI / 2;
    mark.position.y = 0.417;
    // Power stages along both free edges of the socket.
    many(group, box(0.26, 0.2, 0.26, 0.04), M.chip, Array.from({ length: 16 }, (_, i) => [-1.33 + (i % 8) * 0.38, 0.1, i < 8 ? -1.68 : 1.68]));
    group.scale.setScalar(item.scale);
    return group;
  }

  function memory(item) {
    const group = new THREE.Group(),
      count = 6,
      step = 0.4,
      xs = Array.from({ length: count }, (_, k) => (k - (count - 1) / 2) * step);
    many(group, box(0.2, 0.2, 3.15, 0.02), M.black, xs.map((x) => [x, 0.1, 0]));
    many(group, box(0.16, 0.42, 0.13, 0.03), M.latch, xs.flatMap((x) => [[x, 0.26, 1.6], [x, 0.26, -1.6]]));
    many(group, box(0.045, 1.02, 2.98), M.green, xs.map((x) => [x, 0.68, 0]));
    many(group, box(0.05, 0.07, 2.9), M.gold, xs.map((x) => [x, 0.215, 0]));
    const chips = [];
    for (const x of xs)
      for (const side of [-1, 1])
        for (let i = 0; i < 10; i++) if (i !== 4 && i !== 5) chips.push([x + side * 0.038, 0.78, -1.26 + i * 0.28]);
    many(group, box(0.035, 0.5, 0.21, 0.01), M.chip, chips);
    many(group, box(0.03, 0.3, 0.34, 0.01), M.chip, xs.flatMap((x) => [[x + 0.036, 0.62, 0], [x - 0.036, 0.62, 0]]));
    many(group, box(0.012, 0.16, 0.5), M.paper, xs.map((x) => [x + 0.03, 1.02, 0]));
    group.scale.setScalar(item.scale);
    return group;
  }

  function disk(item) {
    const group = new THREE.Group(),
      w = item.w;
    put(group, box(w, 0.42, 1.5, 0.05), M.aluminium, 0, 0.27);
    many(group, box(0.045, 0.05, 1.1), M.darkSteel, Array.from({ length: Math.floor(w / 0.14) - 3 }, (_, i) => [-w / 2 + 0.26 + i * 0.14, 0.485, -0.12]));
    put(group, box(w * 0.62, 0.02, 0.62, 0.008), M.paper, 0, 0.515, -0.1);
    const label = printed(group, words(512, 220, item.text, "#1a222d"), w * 0.6, w * 0.258);
    label.rotation.x = -Math.PI / 2;
    label.position.set(0, 0.528, -0.1);
    put(group, box(w * 0.94, 0.34, 0.1, 0.03), M.black, 0, 0.26, 0.78);
    put(group, box(w * 0.5, 0.1, 0.08, 0.03), M.darkSteel, -w * 0.12, 0.28, 0.85);
    put(group, box(0.09, 0.05, 0.02), new THREE.MeshBasicMaterial({ color: item.live ? TINT.chosen : 0x5b7396, toneMapped: false }), w * 0.36, 0.28, 0.84);
    return group;
  }

  // Network storage stands outside the chassis.
  function storage() {
    const group = new THREE.Group();
    group.position.y = -0.5;
    put(group, box(3.3, 1.15, 1.7, 0.09), M.shroud, 0, 0.58);
    many(group, box(0.68, 0.82, 0.06, 0.03), M.darkSteel, [0, 1, 2, 3].map((k) => [-1.14 + k * 0.76, 0.6, 0.86]));
    many(group, box(0.5, 0.06, 0.05, 0.02), M.steel, [0, 1, 2, 3].map((k) => [-1.14 + k * 0.76, 0.82, 0.9]));
    many(group, box(0.05, 0.05, 0.02), new THREE.MeshBasicMaterial({ color: TINT.chosen, toneMapped: false }), [0, 1, 2, 3].map((k) => [-1.4 + k * 0.76, 0.28, 0.9]));
    return group;
  }

  function chassis([x0, x1, z0, z1], items, links, art) {
    const group = new THREE.Group(),
      w = x1 - x0,
      d = z1 - z0,
      centre = -(z0 + z1) / 2,
      front = -z0,
      back = -z1,
      wall = 1.25;
    put(group, box(w + 0.5, 0.12, d + 0.5, 0.04), M.steel, 0, -0.32, centre);
    // The board ends before the drive bay, which is bare sheet metal.
    const pcb = [x0 + 0.05, x1 - 0.05, z0 + 1.95, z1 - 0.05],
      deep = pcb[3] - pcb[2],
      middle = -(pcb[2] + pcb[3]) / 2;
    M.board.map?.dispose();
    M.board.bumpMap?.dispose();
    M.board.map = boardArt(pcb, art, false);
    M.board.bumpMap = boardArt(pcb, art, true);
    M.board.needsUpdate = true;
    put(group, box(w - 0.1, 0.09, deep), M.board.edge ||= new THREE.MeshStandardMaterial({ color: 0x3f3a22, roughness: 0.7 }), 0, -0.047, middle);
    put(group, new THREE.PlaneGeometry(w - 0.1, deep).rotateX(-Math.PI / 2), M.board, 0, 0, middle).castShadow = false;
    put(group, box(w + 0.3, 0.04, 1.9), M.darkSteel, 0, -0.22, front - 0.95);
    const bays = 10,
      bay = (w - 0.3) / bays;
    many(group, box(0.05, 0.42, 1.8), M.steel, Array.from({ length: bays + 1 }, (_, k) => [x0 + 0.15 + k * bay, -0.01, front - 0.95]));
    // Empty drive carriers.
    const trays = Array.from({ length: bays }, (_, k) => x0 + 0.15 + (k + 0.5) * bay).filter((x) => items.every((o) => o.kind !== "disk" || Math.abs(o.x - x) > (o.w + bay) / 2 - 0.1));
    many(group, box(bay - 0.16, 0.05, 1.5, 0.01), M.anodised, trays.map((x) => [x, -0.13, front - 0.92]));
    many(group, box(0.07, 0.26, 1.5, 0.01), M.anodised, trays.flatMap((x) => [-1, 1].map((s) => [x + s * (bay / 2 - 0.12), -0.02, front - 0.92])));
    many(group, box(bay - 0.12, 0.4, 0.12, 0.03), M.shroud, trays.map((x) => [x, 0.02, front - 0.1]));
    many(group, box(bay * 0.5, 0.12, 0.07, 0.03), M.steel, trays.map((x) => [x - bay * 0.12, 0.05, front - 0.02]));
    many(group, box(0.05, 0.22, 0.02), M.hollow, trays.flatMap((x) => [0, 1, 2].map((k) => [x + bay * 0.24 + k * 0.1, 0.03, front - 0.036])));
    for (const side of [-1, 1]) {
      put(group, box(0.09, wall, d + 0.5), M.steel, side * (w / 2 + 0.2), wall / 2 - 0.36, centre);
      put(group, box(0.26, 0.05, d + 0.5, 0.02), M.steel, side * (w / 2 + 0.12), wall - 0.36, centre);
    }
    const grille = M.holes.clone();
    grille.repeat.set(w * 2.4, wall * 1.4);
    put(group, new THREE.PlaneGeometry(w + 0.4, wall),
      new THREE.MeshStandardMaterial({ color: 0x9aa6b5, metalness: 1, roughness: 0.5, alphaMap: grille, alphaTest: 0.5, side: THREE.DoubleSide }), 0, wall / 2 - 0.36, back - 0.18);
    put(group, box(w + 0.5, 0.07, 0.22, 0.02), M.steel, 0, wall - 0.36, back - 0.16);
    put(group, box(w + 0.5, 0.42, 0.09, 0.02), M.steel, 0, -0.17, front + 0.2);

    // Small parts only where neither a component nor a link is.
    const next = random(23);
    const free = (x, z, r) =>
      items.every((o) => Math.abs(x - o.x) > o.w / 2 + r + 0.22 || Math.abs(z + o.z) > o.d / 2 + r + 0.42) &&
      links.every(({ path }) => path.slice(1).every(([bx, bz], i) => {
        const [ax, az] = path[i];
        return x < Math.min(ax, bx) - r - 0.3 || x > Math.max(ax, bx) + r + 0.3 || -z < Math.min(az, bz) - r - 0.3 || -z > Math.max(az, bz) + r + 0.3;
      }));
    // Everything below is ordered in rows, as on a real board, and only decoration.
    const open = (places, r) => places.filter(([x, z]) => Math.abs(x) < w / 2 - r - 0.1 && -z > pcb[2] + r && -z < pcb[3] - r && free(x, z, r));
    const line = (x, z, dx, dz, count) => Array.from({ length: count }, (_, i) => [x + i * dx, z + i * dz]);
    const lay = (places, r, y, geometry, material, more = []) => {
      const spots = open(places, r);
      if (spots.length) many(group, geometry, material, spots.map(([x, z]) => [x, y, z, ...more]));
      return spots;
    };
    const chokes = [],
      stages = [],
      tins = [],
      fins = [];
    for (const o of items.filter((c) => c.kind === "cpu")) {
      const near = items.filter((c) => c.kind === "memory").sort((a, b) => Math.abs(a.x - o.x) - Math.abs(b.x - o.x))[0],
        inner = near ? -Math.sign(near.x - o.x) : 1,
        s = o.scale,
        x = o.x + inner * (o.w / 2 + 0.42 * s);
      chokes.push(...line(x, -o.z - 1.5 * s, 0, 0.42 * s, 8));
      stages.push(...line(x + inner * 0.37 * s, -o.z - 1.5 * s, 0, 0.42 * s, 8));
      fins.push([x + inner * 0.86 * s, -o.z - 1.02 * s], [x + inner * 0.86 * s, -o.z + 1.02 * s]);
      tins.push(...line(x + inner * 1.36 * s, -o.z - 1.5 * s, 0, 0.3 * s, 11));
      tins.push(...line(o.x - 1.45 * s, -o.z + o.d / 2 + 0.62, 0.29 * s, 0, 11));
    }
    const coil = lay(chokes, 0.16, 0.15, box(0.33, 0.28, 0.33, 0.04), M.ferrite);
    many(group, box(0.2, 0.01, 0.1), M.latch, coil.map(([x, z]) => [x, 0.292, z]));
    lay(stages, 0.1, 0.035, box(0.2, 0.05, 0.24, 0.01), M.chip);
    for (const [x, z] of open(fins, 0.3)) {
      put(group, box(0.5, 0.1, 1.36, 0.02), M.anodised, x, 0.09, z);
      many(group, box(0.028, 0.42, 1.34), M.anodised, line(x - 0.22, z, 0.0735, 0, 7).map(([a, b]) => [a, 0.33, b]));
    }
    // Polymer capacitors: aluminium can, printed half on top.
    const can = lay(tins, 0.12, 0.17, new THREE.CylinderGeometry(0.115, 0.115, 0.32, 24), M.nickel);
    many(group, new THREE.CylinderGeometry(0.119, 0.122, 0.045, 24), M.black, can.map(([x, z]) => [x, 0.028, z]));
    many(group, new THREE.CylinderGeometry(0.1, 0.1, 0.006, 24, 1, false, 0, Math.PI), M.blue, can.map(([x, z]) => [x, 0.333, z]));

    // Management controller with its memory, clock chip and flash.
    const chipset = lay([[0, 4.35], [0, 1.55]], 0.42, 0.06, box(0.82, 0.09, 0.82, 0.015), M.chip);
    many(group, box(0.6, 0.012, 0.6, 0.004), M.ferrite, chipset.map(([x, z]) => [x, 0.108, z]));
    lay([...line(-0.95, 4.15, 0, 0.42, 2), ...line(0.95, 4.15, 0, 0.42, 2), ...line(-0.9, 1.5, 1.8, 0, 2)], 0.2, 0.045, box(0.34, 0.07, 0.26, 0.01), M.chip);
    // A small driver chip beside every slot.
    lay(items.filter((o) => o.kind === "gpu").map((o) => [o.x + o.w / 2 + 0.62, -o.z + 1.35]), 0.16, 0.05, box(0.3, 0.07, 0.3, 0.01), M.chip);

    // Connectors along the front edge.
    const edge = -pcb[2] - 0.34;
    const plug = (x, columns, rows, material) => {
      const wide = columns * 0.145 + 0.08,
        long = rows * 0.145 + 0.08;
      if (!open([[x - wide / 2, edge], [x, edge], [x + wide / 2, edge]], 0.1)[2]) return;
      put(group, box(wide, 0.34, long, 0.02), material, x, 0.17, edge);
      many(group, box(0.095, 0.02, 0.095), M.hollow, Array.from({ length: columns * rows }, (_, i) => [x + ((i % columns) - (columns - 1) / 2) * 0.145, 0.338, edge + (Math.floor(i / columns) - (rows - 1) / 2) * 0.145]));
      put(group, box(0.22, 0.1, 0.05), material, x, 0.27, edge + long / 2 + 0.02);
    };
    plug(x1 - 1.35, 12, 2, M.ivory);
    for (const k of [0, 1, 2]) plug(x1 - 2.95 - k * 0.85, 4, 2, M.black);
    const shells = lay(line(x0 + 0.9, edge, 0.95, 0, 6), 0.36, 0.13, box(0.7, 0.26, 0.24, 0.02), M.nickel);
    many(group, box(0.6, 0.02, 0.09), M.hollow, shells.map(([x, z]) => [x, 0.262, z]));
    const pins = open(line(-1.1, edge + 0.05, 0.13, 0, 18), 0.04).flatMap(([x, z]) => [[x, z], [x, z - 0.13]]);
    many(group, box(0.125, 0.09, 0.125), M.black, pins.map(([x, z]) => [x, 0.045, z]));
    many(group, box(0.028, 0.26, 0.028), M.gold, pins.map(([x, z]) => [x, 0.17, z]));
    // Fan headers down both sides, coin cell at the back.
    const headers = lay([...line(x0 + 0.3, edge - 1, 0, -1.7, 6), ...line(x1 - 0.3, edge - 1, 0, -1.7, 6)], 0.13, 0.11, box(0.2, 0.22, 0.5, 0.015), M.ivory);
    many(group, box(0.03, 0.2, 0.03), M.gold, headers.flatMap(([x, z]) => line(x, z - 0.17, 0, 0.115, 4).map(([a, b]) => [a, 0.24, b])));
    for (const [x, z] of open([[0, 3.55], [0, edge - 0.9], [x1 - 0.95, edge - 1.2]], 0.36).slice(0, 1)) {
      put(group, new THREE.CylinderGeometry(0.42, 0.42, 0.1, 40), M.black, x, 0.05, z);
      put(group, new THREE.CylinderGeometry(0.36, 0.36, 0.09, 40), M.nickel, x, 0.1, z);
      put(group, box(0.16, 0.03, 0.3), M.gold, x, 0.155, z + 0.3);
    }
    // Screws in plated holes.
    const holes = open([-1, 0, 1].flatMap((a) => [pcb[2] + 0.3, (pcb[2] + pcb[3]) / 2, pcb[3] - 0.3].map((z) => [a * (w / 2 - 0.42), -z])), 0.1);
    many(group, new THREE.CylinderGeometry(0.2, 0.2, 0.01, 32), M.gold, holes.map(([x, z]) => [x, 0.006, z]));
    many(group, new THREE.CylinderGeometry(0.13, 0.15, 0.07, 24), M.nickel, holes.map(([x, z]) => [x, 0.04, z]));
    many(group, box(0.15, 0.02, 0.03), M.hollow, holes.flatMap(([x, z]) => [[x, 0.074, z], [x, 0.074, z, 0, Math.PI / 2]]));
    return group;
  }

  const MODELS = { gpu, cpu, memory, disk, storage };
  function rebuild(layout) {
    for (const group of [machine, zones]) {
      group.traverse((o) => o.geometry?.dispose());
      group.clear();
    }
    cards = new Map();
    fans = [];
    const inside = layout.items.filter((o) => o.kind !== "storage");
    machine.add(chassis(layout.board, inside, layout.links, { items: inside, links: layout.links.filter((l) => !l.id.startsWith("disk")), name: layout.name }));
    for (const item of layout.items) {
      const model = MODELS[item.kind](item);
      model.position.x = item.x;
      model.position.z = -item.z;
      model.userData = { rest: model.position.y, drop: item.kind === "gpu" };
      machine.add(model);
      const zone = new THREE.Mesh(box(item.w, item.h, item.d));
      zone.position.set(item.x, item.h / 2 + model.position.y, -item.z);
      zone.userData.part = item.part;
      zones.add(zone);
    }
    zones.updateMatrixWorld(true);
    const [x0, x1, z0, z1] = layout.board,
      outside = layout.items.filter((o) => o.kind === "storage").flatMap((o) => [-1, 1].map((s) => [o.x + (s * o.w) / 2, -0.5, o.z - o.d / 2]));
    bounds = [[x0, -0.4, z0], [x1, -0.4, z0], [x0, -0.4, z1], [x1, -0.4, z1], [x0, CARD.height, z1], [x1, CARD.height, z1], ...outside].map(([x, y, z]) => new THREE.Vector3(x, y, -z));
  }

  function flow(geometry, size, speed, tint, known) {
    const mesh = new THREE.Mesh(geometry, new THREE.ShaderMaterial({
      ...FLOW,
      uniforms: {
        time: clock,
        size: { value: size },
        // The picture moves 1 unit per second for every 28 GB/s.
        speed: { value: Math.min(260, Math.max(6, speed || 0)) / 28 },
        known: { value: known },
        tint: { value: new THREE.Color(tint) },
      },
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
      toneMapped: false,
    }));
    mesh.renderOrder = 2;
    return mesh;
  }
  function rounded(path) {
    const points = path.map(([x, z]) => new THREE.Vector2(x, -z)),
      out = [points[0]];
    for (let i = 1; i < points.length - 1; i++) {
      const [a, b, c] = [points[i - 1], points[i], points[i + 1]],
        r = Math.min(0.4, a.distanceTo(b) / 2, b.distanceTo(c) / 2);
      if (r < 0.02) continue;
      const from = b.clone().add(a.clone().sub(b).setLength(r)),
        to = b.clone().add(c.clone().sub(b).setLength(r));
      out.push(...new THREE.QuadraticBezierCurve(from, b, to).getPoints(8));
    }
    out.push(points[points.length - 1]);
    return out.filter((p, i) => !i || p.distanceTo(out[i - 1]) > 1e-4);
  }
  function ribbon(points, shift, wide) {
    const position = [],
      uv = [],
      index = [];
    let far = 0;
    points.forEach((p, i) => {
      const before = points[Math.max(0, i - 1)],
        after = points[Math.min(points.length - 1, i + 1)],
        along = after.clone().sub(before).normalize();
      if (i) far += p.distanceTo(before);
      for (const side of [-1, 1]) {
        const off = shift + (side * wide) / 2;
        position.push(p.x - along.y * off, 0.03, p.y + along.x * off);
        uv.push(far, (side + 1) / 2);
      }
      if (i) index.push(2 * i - 2, 2 * i - 1, 2 * i, 2 * i, 2 * i - 1, 2 * i + 1);
    });
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
    geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    geometry.setIndex(index);
    return geometry;
  }
  function empty(group) {
    for (const mesh of group.children) {
      mesh.geometry.dispose();
      mesh.material.dispose();
    }
    group.clear();
  }
  function connect(links) {
    empty(wires);
    for (const { path, speed, slow } of links) {
      const points = rounded(path),
        known = speed.filter(Number.isFinite),
        wide = 0.36;
      if (!known.length) wires.add(flow(ribbon(points, 0, wide), 1, 0, 0, 0));
      else if (speed.length < 2) wires.add(flow(ribbon(points, 0, wide), 1, known[0], slow ? TINT.slow : TINT.link, 1));
      else {
        wires.add(flow(ribbon(points, -0.12, wide), 1, speed[0] || known[0], slow ? TINT.slow : TINT.link, 1));
        wires.add(flow(ribbon([...points].reverse(), -0.12, wide), 1, speed[1] || known[0], slow ? TINT.slow : TINT.back, 1));
      }
    }
  }

  function set(layout) {
    const next = JSON.stringify([layout.board, layout.name, layout.links.map((l) => l.path), layout.items.map(({ state, work, ...rest }) => rest)]);
    if (next !== shape) {
      shape = next;
      rebuild(layout);
    }
    for (const item of layout.items) {
      const card = cards.get(item.part);
      if (!card) continue;
      card.glow.color.set(TINT[item.state]).multiplyScalar(item.state === "free" ? 0.28 : 1.25);
      card.shine.material.color.set(TINT[item.state]);
      card.shine.material.opacity = item.state === "free" ? 0.05 : 0.42;
    }
    for (const entry of fans) entry[1] = layout.items.find((o) => o.part === entry[1].part);
    connect(layout.links);
    renderer.shadowMap.needsUpdate = true;
  }

  // Cards slide into their slots, one after the other.
  function assemble(part) {
    const falling = machine.children.filter((o) => o.userData.drop);
    falling.forEach((o, i) => {
      const t = Math.min(1, Math.max(0, part * 1.5 - (i / Math.max(1, falling.length)) * 0.5));
      o.position.y = o.userData.rest + 4.5 * (1 - t) ** 3;
    });
    renderer.shadowMap.needsUpdate = true;
  }

  function size(w, h) {
    if (w === width && h === height) return;
    [width, height] = [w, h];
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }

  const target = new THREE.Vector3();
  let far = 50;
  // The whole machine and its labels always fit, whatever the angle.
  function look({ yaw, pitch }, [above, below, beside]) {
    const from = new THREE.Vector3(Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)),
      tan = Math.tan((camera.fov * Math.PI) / 360),
      right = new THREE.Vector3(),
      up = new THREE.Vector3();
    for (let i = 0; i < 7; i++) {
      camera.position.copy(target).addScaledVector(from, far);
      camera.lookAt(target);
      camera.updateMatrixWorld();
      const seen = bounds.map((p) => p.clone().project(camera)),
        xs = seen.map((p) => p.x),
        ys = seen.map((p) => p.y),
        [l, r, b, t] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
      right.setFromMatrixColumn(camera.matrixWorld, 0);
      up.setFromMatrixColumn(camera.matrixWorld, 1);
      target.addScaledVector(right, ((l + r) / 2) * far * tan * camera.aspect);
      target.addScaledVector(up, ((b + t) / 2 - (below - above) / height) * far * tan);
      far *= Math.max((r - l) / (2 - (4 * beside) / width), (t - b) / (2 - (2 * (above + below)) / height));
    }
    camera.position.copy(target).addScaledVector(from, far);
    camera.lookAt(target);
    camera.updateMatrixWorld();
  }

  const spot = new THREE.Vector3();
  function project([x, y, z]) {
    spot.set(x, y, -z).project(camera);
    return [((spot.x + 1) / 2) * width, ((1 - spot.y) / 2) * height];
  }
  const ray = new THREE.Raycaster();
  function pick(x, y) {
    ray.setFromCamera(new THREE.Vector2((x / width) * 2 - 1, 1 - (y / height) * 2), camera);
    return ray.intersectObjects(zones.children, false)[0]?.object.userData.part || "";
  }

  function light(part, peers) {
    empty(arcs);
    const zone = zones.children.find((o) => o.userData.part === part);
    lamp.intensity = zone ? 90 : 0;
    if (zone) {
      lamp.target.position.copy(zone.position);
      lamp.position.set(zone.position.x + 1.5, zone.position.y + 8, zone.position.z + 4);
    }
    for (const { from, to, speed } of peers) {
      const lift = 1.1 + Math.abs(to - from) * 0.16,
        z = -(CARD.front + 1.1),
        curve = new THREE.CubicBezierCurve3(
          new THREE.Vector3(from, CARD.height, z), new THREE.Vector3(from, CARD.height + lift, z),
          new THREE.Vector3(to, CARD.height + lift, z), new THREE.Vector3(to, CARD.height, z),
        );
      arcs.add(flow(new THREE.TubeGeometry(curve, 48, 0.045, 8), curve.getLength(), speed, TINT.peer, 2));
    }
  }

  let last = 0;
  function render(now = performance.now(), still = false) {
    const step = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (!still) {
      clock.value = (clock.value + step) % 3600;
      for (const [fan, item] of fans) fan.rotation.x += step * (item.work > 5 ? 16 : 1.1);
    }
    renderer.render(scene, camera);
  }
  return { set, assemble, size, look, project, pick, light, render };
}
