/* Three.js сцена: сфера и кольцо-осциллограф, живущее от тембра голоса.
 *
 * Как спектр превращается в движение
 * ---------------------------------
 * Каждый кадр AnalyserNode отдаёт 64 полосы частот. Они пишутся в
 * DataTexture 64x1, а шейдеры сэмплируют её по УГЛУ точки:
 *
 *     u = |atan2(y, x)| / PI      ->  0 справа, 1 слева
 *     radius = base + band(u) * amp
 *
 * Модуль угла даёт зеркальность: шов кольца сходится сам собой, и форма
 * читается как единый объект, а не как бегущая полоса.
 *
 * Почему без bloom и без Additive
 * -------------------------------
 * Раньше всё рисовалось аддитивно и прогонялось через UnrealBloomPass —
 * получалось свечение, в котором форма тонула: видно было «ярче/тусклее»,
 * а не «как двигается». Теперь обычное смешивание и никакой постобработки:
 * чёткая линия, по которой реально видно тембр. Побочно ушёл полноэкранный
 * проход постобработки — кадры дешевле.
 */

import * as THREE from 'three';

const BANDS = 64;
const DOTS = 3200;
const RING_SEGMENTS = 512;

const MODE_COLORS = {
  idle:      '#4d9fff',
  listening: '#3ddc97',
  thinking:  '#ffb347',
  speaking:  null,      // берётся из цвета персоны
};

export class CoachScene {
  constructor(canvas) {
    this.canvas = canvas;
    this.mode = 'idle';
    this.personaColor = new THREE.Color('#4d9fff');
    this.analyser = null;
    this.freq = new Uint8Array(BANDS);
    this.smooth = new Float32Array(BANDS);
    this.level = 0;
    this.react = 0;
    this.pointer = { x: 0, y: 0 };
    this.clock = new THREE.Clock();
    this.raf = null;

    this._initRenderer();
    this._initAudioTexture();
    this._buildCore();
    this._buildGlobe();
    this._buildWaveRings();
    this._buildHudRings();
    this._buildStars();

    this._onResize = this._onResize.bind(this);
    this._onPointer = this._onPointer.bind(this);
    window.addEventListener('resize', this._onResize);
    window.addEventListener('pointermove', this._onPointer);
  }

  // ---------------------------------------------------------------- setup

  _initRenderer() {
    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas, antialias: true, alpha: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(
      42, window.innerWidth / window.innerHeight, 0.1, 100
    );
    this.camera.position.set(0, 0, 4.35);

    // Сфера крутится и реагирует на курсор
    this.group = new THREE.Group();
    this.scene.add(this.group);

    // Кольца-осциллографы живут отдельно: они всегда смотрят в камеру,
    // иначе волна уходила бы в перспективу и переставала читаться
    this.flat = new THREE.Group();
    this.scene.add(this.flat);
  }

  _initAudioTexture() {
    this.bands = new Uint8Array(BANDS);
    this.audioTex = new THREE.DataTexture(
      this.bands, BANDS, 1, THREE.RedFormat, THREE.UnsignedByteType
    );
    this.audioTex.minFilter = THREE.LinearFilter;
    this.audioTex.magFilter = THREE.LinearFilter;
    this.audioTex.wrapS = THREE.ClampToEdgeWrapping;
    this.audioTex.needsUpdate = true;

    this.uniforms = {
      uAudio:      { value: this.audioTex },
      uTime:       { value: 0 },
      uReact:      { value: 0 },
      uLevel:      { value: 0 },
      uColor:      { value: new THREE.Color('#4d9fff') },
      uPixelRatio: { value: Math.min(window.devicePixelRatio, 2) },
    };
  }

  _buildCore() {
    // Тёмная матовая сфера: даёт силуэт, на фоне которого читается волна.
    // Никакого аддитивного свечения — только слабая кромка по краю.
    const mat = new THREE.ShaderMaterial({
      uniforms: this.uniforms,
      transparent: true,
      depthWrite: true,
      vertexShader: `
        varying vec3 vN, vP;
        void main() {
          vN = normalize(normalMatrix * normal);
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          vP = mv.xyz;
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: `
        uniform vec3 uColor;
        varying vec3 vN, vP;

        void main() {
          float rim = pow(1.0 - max(dot(vN, normalize(-vP)), 0.0), 3.2);
          vec3 body = vec3(0.035, 0.055, 0.10);         // тёмно-синий корпус
          vec3 col = mix(body, uColor * 0.55, rim);
          gl_FragColor = vec4(col, 0.92);
        }`,
    });

    this.core = new THREE.Mesh(new THREE.SphereGeometry(0.94, 64, 48), mat);
    this.group.add(this.core);
  }

  _buildGlobe() {
    // Точки по спирали Фибоначчи — равномерно, без полюсных сгущений.
    // Держим их спокойными: работу показывает волна, а не мерцание точек.
    const pos = new Float32Array(DOTS * 3);
    const seed = new Float32Array(DOTS);
    const golden = Math.PI * (3 - Math.sqrt(5));

    for (let i = 0; i < DOTS; i++) {
      const y = 1 - (i / (DOTS - 1)) * 2;
      const r = Math.sqrt(Math.max(0, 1 - y * y));
      const th = golden * i;
      pos[i * 3]     = Math.cos(th) * r;
      pos[i * 3 + 1] = y;
      pos[i * 3 + 2] = Math.sin(th) * r;
      seed[i] = Math.random();
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('aSeed', new THREE.BufferAttribute(seed, 1));

    const mat = new THREE.ShaderMaterial({
      uniforms: this.uniforms,
      transparent: true,
      depthWrite: false,
      vertexShader: `
        uniform sampler2D uAudio;
        uniform float uTime, uReact, uPixelRatio;
        attribute float aSeed;
        varying float vBand;

        void main() {
          vec3 n = normalize(position);
          float u = abs(atan(n.z, n.x)) / 3.14159265;
          float band = texture2D(uAudio, vec2(clamp(u, 0.0, 1.0), 0.5)).r;
          vBand = band;

          float idle = 0.010 * sin(uTime * 1.2 + aSeed * 6.2831);
          float push = idle + band * 0.10 * uReact;

          vec4 mv = modelViewMatrix * vec4(n * (1.0 + push), 1.0);
          gl_PointSize = 1.6 * uPixelRatio * (58.0 / -mv.z);
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: `
        uniform vec3 uColor;
        varying float vBand;

        void main() {
          vec2 c = gl_PointCoord - 0.5;
          if (dot(c, c) > 0.25) discard;
          gl_FragColor = vec4(uColor, 0.30 + vBand * 0.25);
        }`,
    });

    this.globe = new THREE.Points(geo, mat);
    this.group.add(this.globe);
  }

  /** Лента постоянной толщины вдоль окружности: две кромки на общем радиусе. */
  _ribbon(radius, amp, thickness, opacity) {
    const count = RING_SEGMENTS;
    const pos = new Float32Array(count * 2 * 3);
    const side = new Float32Array(count * 2);
    const index = [];

    for (let i = 0; i < count; i++) {
      const ang = (i / count) * Math.PI * 2;
      const x = Math.cos(ang), y = Math.sin(ang);
      for (let s = 0; s < 2; s++) {
        const v = i * 2 + s;
        pos[v * 3] = x;
        pos[v * 3 + 1] = y;
        pos[v * 3 + 2] = 0;
        side[v] = s === 0 ? -1 : 1;      // внутренняя / внешняя кромка
      }
      const a = i * 2, b = i * 2 + 1;
      const c = ((i + 1) % count) * 2, d = c + 1;
      index.push(a, b, c, b, d, c);
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('aSide', new THREE.BufferAttribute(side, 1));
    geo.setIndex(index);

    const mat = new THREE.ShaderMaterial({
      // Спред копирует ССЫЛКИ на общие uniform-объекты: uAudio, uTime,
      // uReact и uColor остаются теми же, что у сферы, и обновляются
      // в одном месте. Собственные у ленты только геометрические.
      uniforms: {
        ...this.uniforms,
        uRadius:  { value: radius },
        uAmp:     { value: amp },
        uThick:   { value: thickness },
        uOpacity: { value: opacity },
      },
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      vertexShader: `
        uniform sampler2D uAudio;
        uniform float uTime, uReact, uRadius, uAmp, uThick;
        attribute float aSide;
        varying float vBand;

        void main() {
          vec2 dir = normalize(position.xy);
          float ang = atan(position.y, position.x);
          // Модуль угла -> шов кольца сходится без разрыва
          float u = abs(ang) / 3.14159265;
          float band = texture2D(uAudio, vec2(clamp(u, 0.0, 1.0), 0.5)).r;
          vBand = band;

          float idle = 0.012 * sin(uTime * 1.1 + ang * 3.0);
          float r = uRadius + idle + band * uAmp * uReact;

          vec2 p = dir * (r + aSide * uThick);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 0.0, 1.0);
        }`,
      fragmentShader: `
        uniform vec3 uColor;
        uniform float uOpacity, uReact;
        varying float vBand;

        void main() {
          // Линия чуть плотнее там, где энергии больше — но именно плотнее,
          // а не ярче: свечения быть не должно
          gl_FragColor = vec4(uColor, uOpacity * (0.55 + vBand * 0.45 * uReact));
        }`,
    });

    return new THREE.Mesh(geo, mat);
  }

  _buildWaveRings() {
    // Главный индикатор тембра: чёткое кольцо, которое деформируется
    this.wave = this._ribbon(1.34, 0.46, 0.0065, 0.95);
    // Второе, шире и слабее — даёт объём движению
    this.waveEcho = this._ribbon(1.62, 0.62, 0.0035, 0.4);
    this.flat.add(this.wave, this.waveEcho);
  }

  _buildHudRings() {
    // Тонкие статичные кольца — читаются как разметка прибора
    this.rings = [];
    const specs = [
      { r: 1.95, tilt: [1.32, 0.0, 0.25], speed:  0.10, op: 0.16 },
      { r: 2.16, tilt: [1.46, 0.5, -0.3], speed: -0.07, op: 0.10 },
    ];

    for (const s of specs) {
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(s.r, 0.0026, 3, 220),
        new THREE.MeshBasicMaterial({
          color: this.uniforms.uColor.value,
          transparent: true,
          opacity: s.op,
          depthWrite: false,
        })
      );
      ring.rotation.set(...s.tilt);
      ring.userData.speed = s.speed;
      this.rings.push(ring);
      this.group.add(ring);
    }
  }

  _buildStars() {
    const N = 600;
    const pos = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) {
      const r = 14 + Math.random() * 16;
      const th = Math.random() * Math.PI * 2;
      const ph = Math.acos(2 * Math.random() - 1);
      pos[i * 3]     = r * Math.sin(ph) * Math.cos(th);
      pos[i * 3 + 1] = r * Math.sin(ph) * Math.sin(th);
      pos[i * 3 + 2] = r * Math.cos(ph);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    this.stars = new THREE.Points(geo, new THREE.PointsMaterial({
      color: 0x5f7fae, size: 0.04, transparent: true,
      opacity: 0.35, depthWrite: false,
    }));
    this.scene.add(this.stars);
  }

  // ---------------------------------------------------------------- API

  setPersonaColor(hex) {
    this.personaColor.set(hex || '#4d9fff');
    this._applyColor();
  }

  setMode(mode) {
    this.mode = mode;
    this._applyColor();
  }

  setAnalyser(analyser) {
    this.analyser = analyser;
    if (analyser) this.freq = new Uint8Array(analyser.frequencyBinCount);
  }

  _applyColor() {
    const named = MODE_COLORS[this.mode];
    const target = named ? new THREE.Color(named) : this.personaColor;

    // uColor общий для сферы и лент — одной записи достаточно
    this.uniforms.uColor.value.copy(target);
    for (const ring of this.rings) ring.material.color.copy(target);
  }

  start() {
    if (!this.raf) this._loop();
  }

  dispose() {
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = null;
    window.removeEventListener('resize', this._onResize);
    window.removeEventListener('pointermove', this._onPointer);
    this.renderer.dispose();
  }

  // ---------------------------------------------------------------- loop

  _onResize() {
    const w = window.innerWidth, h = window.innerHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  _onPointer(e) {
    this.pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
    this.pointer.y = (e.clientY / window.innerHeight) * 2 - 1;
  }

  _sampleAudio() {
    const reacting = this.mode === 'speaking' || this.mode === 'listening';

    if (this.analyser && reacting) {
      this.analyser.getByteFrequencyData(this.freq);

      // Голос живёт в нижней части спектра — растягиваем её на все полосы,
      // иначе половина кольца всегда мертва
      const span = Math.floor(this.freq.length * 0.45);
      let sum = 0;

      for (let i = 0; i < BANDS; i++) {
        const raw = this.freq[Math.floor((i / BANDS) * span)] / 255;
        // Приподнимаем края, чтобы форма не обрывалась на шве
        const shaped = raw * (0.55 + 0.45 * Math.sin((i / BANDS) * Math.PI));
        // Атака быстрая, спад плавный — так читается ритм речи
        this.smooth[i] += (shaped - this.smooth[i]) * (shaped > this.smooth[i] ? 0.6 : 0.13);
        this.bands[i] = Math.min(255, this.smooth[i] * 255);
        sum += this.smooth[i];
      }
      this.level += (sum / BANDS - this.level) * 0.2;
    } else {
      for (let i = 0; i < BANDS; i++) {
        this.smooth[i] *= 0.9;
        this.bands[i] = this.smooth[i] * 255;
      }
      this.level *= 0.9;
    }

    this.audioTex.needsUpdate = true;

    const target = reacting ? 1 : (this.mode === 'thinking' ? 0.3 : 0);
    this.react += (target - this.react) * 0.1;
  }

  _loop() {
    this.raf = requestAnimationFrame(() => this._loop());

    const dt = Math.min(this.clock.getDelta(), 0.1);
    const t = this.clock.elapsedTime;

    this._sampleAudio();

    // Ленты делят эти же объекты — отдельно обновлять не нужно
    this.uniforms.uTime.value = t;
    this.uniforms.uReact.value = this.react;
    this.uniforms.uLevel.value = this.level;

    // Пока думает — крутится заметно быстрее: видно, что работа идёт
    const spin = this.mode === 'thinking' ? 0.5 : 0.11;
    this.globe.rotation.y += dt * spin;
    this.core.rotation.y += dt * spin;

    for (const ring of this.rings) ring.rotation.z += dt * ring.userData.speed;
    this.stars.rotation.y += dt * 0.005;

    // Кольца волны чуть доворачиваются — движение живее, но плоскость
    // остаётся к камере, иначе волна ушла бы в перспективу
    this.flat.rotation.z += dt * 0.03;

    this.group.rotation.x += (this.pointer.y * 0.16 - this.group.rotation.x) * 0.04;
    this.group.rotation.z += (-this.pointer.x * 0.07 - this.group.rotation.z) * 0.04;

    this.renderer.render(this.scene, this.camera);
  }
}
