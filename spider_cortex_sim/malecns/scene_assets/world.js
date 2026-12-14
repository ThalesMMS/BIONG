/* Orbitable world geometry stays aligned with the simulator's actual cells. */
function createEcologyScene(canvas, map) {
  const W = map.width,
    H = map.height;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  renderer.outputEncoding = THREE.sRGBEncoding;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.95;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x14222b);
  scene.fog = new THREE.FogExp2(0x14222b, 0.012);
  const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 120);
  const controls = new THREE.OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI * 0.48;
  controls.minDistance = 2;
  controls.maxDistance = 35;
  camera.position.set(-8, 10, 12);
  controls.target.set(0, 0, 0);
  const hemi = new THREE.HemisphereLight(0xb3d9e0, 0x4a3623, 0.4);
  scene.add(hemi);
  const sun = new THREE.DirectionalLight(0xffd3a1, 1.1);
  sun.position.set(-7, 12, 6);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, {
    left: -10,
    right: 10,
    top: 10,
    bottom: -10,
    near: 1,
    far: 40,
  });
  sun.shadow.bias = -0.001;
  sun.shadow.normalBias = 0.025;
  scene.add(sun);
  const moon = new THREE.DirectionalLight(0x93badb, 0.3);
  moon.position.set(6, 7, -8);
  scene.add(moon);
  let rng = 14327;
  function random() {
    rng = (Math.imul(1664525, rng) + 1013904223) | 0;
    return (rng >>> 0) / 4294967296;
  }
  const mat = (color, roughness = 0.85) =>
    new THREE.MeshStandardMaterial({
      color: new THREE.Color(color).convertSRGBToLinear(),
      roughness,
    });
  const floorTexture = new THREE.TextureLoader().load(
    "data:image/png;base64,__FLOOR_TEXTURE__",
  );
  floorTexture.wrapS = floorTexture.wrapT = THREE.RepeatWrapping;
  floorTexture.repeat.set(1, 1);
  floorTexture.encoding = THREE.sRGBEncoding;
  floorTexture.anisotropy = Math.min(
    8,
    renderer.capabilities.getMaxAnisotropy(),
  );
  const soil = mat(0x59483a),
    rockMats = [mat(0x747b70), mat(0x565f56), mat(0x8b8b79)],
    mossMats = [mat(0x405b35), mat(0x647443), mat(0x7b8150)];
  const legMat = mat(0x382b24, 0.58),
    bodyMat = mat(0x302720, 0.43),
    copper = mat(0xa98857, 0.6);
  const sphere = new THREE.SphereGeometry(1, 20, 14),
    stone = new THREE.IcosahedronGeometry(1, 2);
  const vertices = stone.attributes.position;
  for (let i = 0; i < vertices.count; i++) {
    const x = vertices.getX(i),
      y = vertices.getY(i),
      z = vertices.getZ(i);
    const scale =
      1 + 0.09 * Math.sin(x * 13 + z * 9) + 0.06 * Math.cos(y * 17 + x * 5);
    vertices.setXYZ(i, x * scale, y * scale, z * scale);
  }
  stone.computeVertexNormals();
  rockMats.forEach((m) => {
    m.bumpMap = floorTexture;
    m.bumpScale = 0.012;
    m.roughness = 0.95;
  });
  function mesh(
    geometry,
    material,
    x,
    y,
    z,
    sx = 1,
    sy = sx,
    sz = sx,
    parent = scene,
  ) {
    const m = new THREE.Mesh(geometry, material);
    m.position.set(x, y, z);
    m.scale.set(sx, sy, sz);
    m.castShadow = true;
    m.receiveShadow = true;
    parent.add(m);
    return m;
  }
  function wp(x, y) {
    return new THREE.Vector3(x - (W - 1) / 2, 0, y - (H - 1) / 2);
  }
  function rod(a, b, r, material, parent) {
    const delta = b.clone().sub(a);
    const m = new THREE.Mesh(
      new THREE.CylinderGeometry(r * 0.65, r, 1, 7),
      material,
    );
    m.position.copy(a).add(b).multiplyScalar(0.5);
    m.scale.y = delta.length();
    m.quaternion.setFromUnitVectors(
      new THREE.Vector3(0, 1, 0),
      delta.normalize(),
    );
    m.castShadow = true;
    parent.add(m);
    return m;
  }
  mesh(new THREE.BoxGeometry(W + 0.65, 0.65, H + 0.65), soil, 0, -0.4, 0);
  mesh(
    new THREE.BoxGeometry(W + 0.85, 0.15, H + 0.85),
    mat(0x26332d),
    0,
    -0.77,
    0,
  );
  mesh(
    new THREE.PlaneGeometry(200, 200),
    mat(0x050b10),
    0,
    -0.87,
    0,
  ).rotation.x = -Math.PI / 2;
  const tileTop = {},
    roofs = new THREE.Group();
  scene.add(roofs);
  const groundColors = {
    open: 0x69714a,
    clutter: 0x4a6037,
    narrow: 0x9b8962,
    blocked: 0x5b6051,
    shelter_entrance: 0x80694a,
    shelter_interior: 0x6c573e,
    shelter_deep: 0x524433,
  };
  const terrainMats = {};
  Object.entries(groundColors).forEach(([k, v]) => {
    terrainMats[k] = mat(v);
    if (!k.startsWith("shelter")) {
      terrainMats[k].map = floorTexture;
      terrainMats[k].color.set(0xffffff);
    }
  });
  const grassGeometry = new THREE.BufferGeometry();
  const grassPositions = [],
    grassColors = [];
  const color = new THREE.Color();
  for (const cell of map.cells || []) {
    const p = wp(cell.x, cell.y),
      kind = cell.kind;
    const shelter = kind.startsWith("shelter");
    tileTop[cell.x + "," + cell.y] = 0.02;
    const tileGeometry = new THREE.BoxGeometry(1, 0.075, 1);
    const uv = tileGeometry.attributes.uv;
    for (let v = 0; v < uv.count; v++)
      uv.setXY(v, (uv.getX(v) + cell.x) / 4, (uv.getY(v) + cell.y) / 4);
    mesh(tileGeometry, terrainMats[kind] || terrainMats.open, p.x, -0.015, p.z);
    if (kind === "blocked") {
      for (let k = 0; k < 3; k++) {
        const m = mesh(
          stone,
          rockMats[k],
          p.x + (random() - 0.5) * 0.48,
          0.23 + random() * 0.2,
          p.z + (random() - 0.5) * 0.48,
          0.4 + random() * 0.15,
          0.35 + random() * 0.2,
          0.4,
        );
        m.rotation.set(random(), random() * 3, random());
      }
      continue;
    }
    if (shelter) {
      if (kind !== "shelter_entrance") {
        const m = mesh(
          stone,
          rockMats[1],
          p.x,
          0.72,
          p.z,
          0.7,
          0.28,
          0.7,
          roofs,
        );
        m.rotation.y = random();
        mesh(
          stone,
          mossMats[0],
          p.x + 0.15,
          0.94,
          p.z,
          0.4,
          0.035,
          0.35,
          roofs,
        );
      } else {
        for (const side of [-1, 1])
          mesh(
            stone,
            rockMats[0],
            p.x + side * 0.42,
            0.26,
            p.z,
            0.18,
            0.32,
            0.48,
          );
        mesh(stone, rockMats[1], p.x, 0.63, p.z, 0.64, 0.15, 0.45, roofs);
      }
      continue;
    }
    const grassCount = kind === "clutter" ? 36 : kind === "narrow" ? 3 : 14;
    for (let j = 0; j < grassCount; j++) {
      const gx = p.x + (random() - 0.5),
        gz = p.z + (random() - 0.5),
        height = 0.1 + random() * (kind === "clutter" ? 0.44 : 0.19),
        width = 0.018 + random() * 0.025;
      const lean = (random() - 0.5) * 0.13;
      grassPositions.push(
        gx - width,
        0.03,
        gz,
        gx + width,
        0.03,
        gz,
        gx + lean,
        height,
        gz + 0.04,
      );
      color.setHSL(
        0.19 + random() * 0.07,
        0.21 + random() * 0.18,
        0.18 + random() * 0.12,
      );
      for (let v = 0; v < 3; v++) grassColors.push(color.r, color.g, color.b);
    }
    if (random() < 0.3)
      mesh(
        stone,
        rockMats[2],
        p.x + random() * 0.6 - 0.3,
        0.03,
        p.z + random() * 0.6 - 0.3,
        0.04 + random() * 0.09,
        0.045,
        0.08,
      );
    if (random() < 0.32) {
      const leaf = mesh(
        sphere,
        random() < 0.5 ? copper : mossMats[2],
        p.x + random() - 0.5,
        0.045,
        p.z + random() - 0.5,
        0.13,
        0.007,
        0.045,
      );
      leaf.rotation.y = random() * Math.PI;
    }
    if (
      (kind === "clutter" ||
        cell.x === 0 ||
        cell.y === 0 ||
        cell.x === W - 1 ||
        cell.y === H - 1) &&
      random() < 0.6
    ) {
      const fern = new THREE.Group();
      fern.position.set(p.x, 0.04, p.z);
      scene.add(fern);
      for (let k = 0; k < 7; k++) {
        const angle = (k * Math.PI * 2) / 7;
        const stemEnd = new THREE.Vector3(
          Math.cos(angle) * 0.27,
          0.3,
          Math.sin(angle) * 0.27,
        );
        rod(new THREE.Vector3(), stemEnd, 0.008, mossMats[0], fern);
        for (let l = 1; l < 5; l++) {
          const t = l / 5;
          const pos = stemEnd.clone().multiplyScalar(t);
          const leaf = mesh(
            sphere,
            mossMats[l % 3],
            pos.x,
            pos.y,
            pos.z,
            0.045,
            0.015,
            0.12 * (1 - t * 0.6),
            fern,
          );
          leaf.rotation.y = -angle;
          leaf.rotation.z = 0.4;
        }
      }
    }
  }
  grassGeometry.setAttribute(
    "position",
    new THREE.Float32BufferAttribute(grassPositions, 3),
  );
  grassGeometry.setAttribute(
    "color",
    new THREE.Float32BufferAttribute(grassColors, 3),
  );
  grassGeometry.computeVertexNormals();
  const grass = new THREE.Mesh(
    grassGeometry,
    new THREE.MeshStandardMaterial({
      vertexColors: true,
      side: THREE.DoubleSide,
      roughness: 1,
    }),
  );
  grass.receiveShadow = true;
  scene.add(grass);
  const grid = new THREE.GridHelper(
    Math.max(W, H),
    Math.max(W, H),
    0x9cc9ad,
    0x9cc9ad,
  );
  grid.position.y = 0.047;
  grid.material.transparent = true;
  grid.material.opacity = 0.18;
  grid.visible = false;
  scene.add(grid);
  function spiderBody() {
    const g = new THREE.Group(),
      legs = [];
    mesh(sphere, bodyMat, 0, 0.26, 0.22, 0.22, 0.2, 0.33, g);
    mesh(sphere, bodyMat, 0, 0.28, -0.12, 0.16, 0.14, 0.2, g);
    for (let i = 0; i < 4; i++) {
      mesh(
        sphere,
        copper,
        0,
        0.438 - i * 0.012,
        0.17 + i * 0.085,
        0.055,
        0.011,
        0.036,
        g,
      );
    }
    for (const side of [-1, 1]) {
      for (let i = 0; i < 4; i++) {
        const root = new THREE.Group();
        root.position.set(side * 0.11, 0.29, -0.23 + i * 0.11);
        g.add(root);
        const joint = new THREE.Vector3(
          side * (0.39 + Math.sin(i) * 0.06),
          0.15,
          (i - 1.4) * 0.14,
        );
        const foot = new THREE.Vector3(
          side * (0.51 + Math.sin(i) * 0.12),
          -0.27,
          (i - 1.4) * 0.27,
        );
        rod(new THREE.Vector3(), joint, 0.022, legMat, root);
        rod(joint, foot, 0.018, legMat, root);
        mesh(
          sphere,
          copper,
          joint.x,
          joint.y,
          joint.z,
          0.029,
          0.026,
          0.03,
          root,
        );
        legs.push({ root, side, i });
      }
      mesh(
        sphere,
        new THREE.MeshStandardMaterial({ color: 0x111c1b, roughness: 0.12 }),
        side * 0.06,
        0.355,
        -0.292,
        0.047,
        0.046,
        0.037,
        g,
      );
      rod(
        new THREE.Vector3(side * 0.08, 0.24, -0.26),
        new THREE.Vector3(side * 0.12, 0.13, -0.39),
        0.025,
        legMat,
        g,
      );
    }
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.66, 0.681, 64),
      new THREE.MeshBasicMaterial({
        color: 0x8be1bc,
        transparent: true,
        opacity: 0.65,
        side: THREE.DoubleSide,
      }),
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.045;
    g.add(ring);
    const hairs = [];
    for (let i = 0; i < 180; i++) {
      const theta = random() * Math.PI * 2,
        phi = random() * Math.PI;
      const x = Math.sin(phi) * Math.cos(theta) * 0.22,
        y = 0.26 + Math.abs(Math.cos(phi)) * 0.2,
        z = 0.22 + Math.sin(phi) * Math.sin(theta) * 0.31;
      hairs.push(x, y, z, x * 1.08, y + 0.018, z + 0.009);
    }
    const hairGeo = new THREE.BufferGeometry();
    hairGeo.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(hairs, 3),
    );
    g.add(
      new THREE.LineSegments(
        hairGeo,
        new THREE.LineBasicMaterial({
          color: 0x8c744f,
          transparent: true,
          opacity: 0.48,
        }),
      ),
    );
    g.userData.legs = legs;
    return g;
  }
  function lizardBody() {
    const g = new THREE.Group(),
      skin = mat(0x546743, 0.65);
    mesh(sphere, skin, 0, 0.18, 0, 0.13, 0.12, 0.35, g);
    mesh(sphere, skin, 0, 0.21, -0.37, 0.13, 0.085, 0.18, g);
    rod(
      new THREE.Vector3(0, 0.18, 0.25),
      new THREE.Vector3(0.18, 0.055, 0.86),
      0.085,
      skin,
      g,
    );
    for (const side of [-1, 1]) {
      for (const z of [-0.2, 0.2]) {
        rod(
          new THREE.Vector3(side * 0.1, 0.18, z),
          new THREE.Vector3(side * 0.28, 0.08, z + 0.13),
          0.028,
          skin,
          g,
        );
        rod(
          new THREE.Vector3(side * 0.28, 0.08, z + 0.13),
          new THREE.Vector3(side * 0.35, 0.035, z - 0.04),
          0.019,
          skin,
          g,
        );
      }
      mesh(sphere, copper, side * 0.098, 0.265, -0.43, 0.034, 0.027, 0.025, g);
    }
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.53, 0.55, 48),
      new THREE.MeshBasicMaterial({
        color: 0xee9985,
        transparent: true,
        opacity: 0.45,
        side: THREE.DoubleSide,
      }),
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.04;
    g.add(ring);
    return g;
  }
  const spider = spiderBody();
  scene.add(spider);
  const target = new THREE.Vector3(),
    lizards = [],
    foodPool = [];
  const foodMat = mat(0xc78337, 0.4);
  function foodBody() {
    const g = new THREE.Group();
    mesh(sphere, foodMat, 0, 0.13, 0, 0.09, 0.065, 0.15, g);
    mesh(sphere, bodyMat, 0, 0.12, -0.14, 0.052, 0.044, 0.065, g);
    for (let i = 0; i < 3; i++)
      for (const side of [-1, 1])
        rod(
          new THREE.Vector3(side * 0.05, 0.12, (i - 1) * 0.07),
          new THREE.Vector3(side * 0.15, 0.03, (i - 1) * 0.1),
          0.009,
          legMat,
          g,
        );
    return g;
  }
  const trailGeometry = new THREE.BufferGeometry(),
    trail = new THREE.Line(
      trailGeometry,
      new THREE.LineBasicMaterial({
        color: 0x8be1bc,
        transparent: true,
        opacity: 0.4,
      }),
    );
  scene.add(trail);
  let points = [],
    lastTick = -1,
    lastEpisode = -1;
  const sensory = new THREE.Group();
  scene.add(sensory);
  const sensoryMeshes = [];
  const senseGeometry = new THREE.PlaneGeometry(0.92, 0.92);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const p = wp(x, y);
      const m = new THREE.Mesh(
        senseGeometry,
        new THREE.MeshBasicMaterial({
          color: 0x8be1bc,
          transparent: true,
          opacity: 0,
          depthWrite: false,
          side: THREE.DoubleSide,
        }),
      );
      m.rotation.x = -Math.PI / 2;
      m.position.set(p.x, 0.085, p.z);
      sensory.add(m);
      sensoryMeshes.push(m);
    }
  sensory.visible = false;
  let cameraMode = "follow",
    initialized = false,
    yaw = 0,
    night = false;
  function apply(frame, packet) {
    const sp = frame.spider || {};
    target.copy(wp(sp.x || 0, sp.y || 0));
    target.y = 0.04;
    if (
      !initialized ||
      frame.tick < lastTick ||
      (packet?.runtime?.episode ?? 0) !== lastEpisode
    ) {
      spider.position.copy(target);
      points = [];
      if (!initialized) {
        controls.target.copy(target);
        camera.position.copy(target).add(new THREE.Vector3(-3, 4.2, 5));
      }
      initialized = true;
    }
    roofs.children.forEach((m) => {
      m.visible =
        Math.hypot(m.position.x - target.x, m.position.z - target.z) > 1.1;
    });
    if (sp.heading_dx || sp.heading_dy)
      yaw = Math.atan2(sp.heading_dx, -sp.heading_dy);
    const nextEpisode = packet?.runtime?.episode ?? 0;
    if (frame.tick !== lastTick || nextEpisode !== lastEpisode) {
      points.push(target.clone().setY(0.08));
      points = points.slice(-160);
      trailGeometry.setFromPoints(points);
      lastTick = frame.tick;
      lastEpisode = nextEpisode;
    }
    (frame.predators || []).forEach((pred, i) => {
      if (!lizards[i]) {
        lizards[i] = lizardBody();
        scene.add(lizards[i]);
      }
      const liz = lizards[i];
      liz.visible = true;
      const dest = wp(pred.x, pred.y).setY(0.04);
      const delta = dest.clone().sub(liz.position);
      if (delta.length() > 0.1) liz.rotation.y = Math.atan2(delta.x, -delta.z);
      liz.userData.target = dest;
    });
    lizards.forEach((l, i) => {
      l.visible = i < (frame.predators || []).length;
    });
    (frame.food || []).forEach((pos, i) => {
      if (!foodPool[i]) {
        foodPool[i] = foodBody();
        scene.add(foodPool[i]);
      }
      foodPool[i].position.copy(wp(pos[0], pos[1]));
      foodPool[i].rotation.y = pos[0] * 1.17 + pos[1] * 0.7;
      foodPool[i].visible = true;
    });
    foodPool.forEach((f, i) => (f.visible = i < (frame.food || []).length));
    night = !!frame.night;
    hemi.intensity = night ? 0.25 : 0.4;
    sun.intensity = night ? 0.08 : 1.1;
    moon.intensity = night ? 0.7 : 0.3;
    scene.background.set(night ? 0x0c1724 : 0x14222b);
    scene.fog.color.copy(scene.background);
    const overlay = packet?.overlays;
    if (overlay) {
      const visible = new Set(
        (overlay.vision?.visible || []).map((p) => p.join(",")),
      );
      sensoryMeshes.forEach((m, i) => {
        const x = i % W,
          y = Math.floor(i / W),
          smell = overlay.food_smell?.[y]?.[x] || 0;
        m.material.color.set(visible.has(x + "," + y) ? 0x8be1bc : 0xe8c780);
        m.material.opacity = visible.has(x + "," + y)
          ? 0.13
          : Math.min(0.35, smell * 0.35);
      });
    }
  }
  function setCamera(mode) {
    cameraMode = mode;
    if (mode === "top") {
      camera.position.set(0, 19, 0.01);
      controls.target.set(0, 0, 0);
    } else if (mode === "orbit") {
      camera.position.set(-8, 10, 12);
      controls.target.set(0, 0, 0);
    } else {
      controls.target.copy(spider.position);
      camera.position.copy(spider.position).add(new THREE.Vector3(-3, 4.2, 5));
    }
  }
  function setOption(name, value) {
    if (name === "trail") trail.visible = value;
    if (name === "senses") sensory.visible = value;
    if (name === "grid") grid.visible = value;
    if (name === "roof") roofs.visible = value;
    if (name === "shadows") {
      renderer.shadowMap.enabled = value;
      scene.traverse((o) => {
        if (o.material) o.material.needsUpdate = true;
      });
    }
    if (name === "exposure") renderer.toneMappingExposure = Number(value);
  }
  const resize = () => {
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(1, h);
    camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(canvas);
  resize();
  let previous = performance.now(),
    time = 0;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  function draw(now) {
    const dt = Math.min(0.05, (now - previous) / 1000);
    previous = now;
    time += dt;
    const distance = spider.position.distanceTo(target);
    spider.position.lerp(target, reduced ? 1 : 1 - Math.exp(-dt * 10));
    let turn = yaw - spider.rotation.y;
    turn = Math.atan2(Math.sin(turn), Math.cos(turn));
    spider.rotation.y += turn * (1 - Math.exp(-dt * 12));
    spider.userData.legs.forEach(({ root, side, i }) => {
      root.rotation.y =
        distance > 0.025
          ? Math.sin(time * 18 + i * Math.PI * 0.8 + side) * 0.23
          : 0;
      root.rotation.z =
        distance > 0.025
          ? Math.max(0, Math.sin(time * 18 + i * Math.PI * 0.8 + side)) *
            0.16 *
            side
          : 0;
    });
    lizards.forEach((l) => {
      if (l.userData.target)
        l.position.lerp(l.userData.target, 1 - Math.exp(-dt * 8));
    });
    if (cameraMode === "follow") {
      const delta = spider.position.clone().sub(controls.target);
      controls.target.add(delta);
      camera.position.add(delta);
    }
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(draw);
  }
  requestAnimationFrame(draw);
  return { apply, setCamera, setOption };
}
