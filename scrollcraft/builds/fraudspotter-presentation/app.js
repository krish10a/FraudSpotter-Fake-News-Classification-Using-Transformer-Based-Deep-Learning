/**
 * FraudSpotter — 8-Slide Capstone Defense Presentation Controller
 * Includes lightweight GPU-composited WebGL2 After Hours shader (with 2D fallback)
 */

document.addEventListener('DOMContentLoaded', () => {
  const slides = Array.from(document.querySelectorAll('.slide'));
  const total = slides.length;
  const counterEl = document.getElementById('slideCounter');
  const progressBar = document.getElementById('progressBar');
  const dotsWrap = document.getElementById('slideDots');
  const btnPrev = document.getElementById('btnPrev');
  const btnNext = document.getElementById('btnNext');
  const btnFullscreen = document.getElementById('btnFullscreen');

  let current = 0;
  const shaderState = { slideNorm: 0, mx: 0.5, my: 0.5 };

  // Build slide dots
  const dots = slides.map((_, idx) => {
    const dot = document.createElement('button');
    dot.type = 'button';
    dot.className = 'slide-dot';
    dot.setAttribute('role', 'tab');
    dot.setAttribute('aria-label', `Go to slide ${idx + 1}`);
    dot.addEventListener('click', () => goTo(idx));
    dotsWrap.appendChild(dot);
    return dot;
  });

  function goTo(index) {
    const nextIdx = Math.max(0, Math.min(total - 1, index));
    current = nextIdx;
    shaderState.slideNorm = current / Math.max(1, total - 1);

    slides.forEach((slide, idx) => {
      const active = idx === current;
      slide.classList.toggle('is-active', active);
      if (active) slide.scrollTop = 0;
    });

    dots.forEach((dot, idx) => {
      dot.classList.toggle('is-active', idx === current);
      dot.setAttribute('aria-selected', idx === current ? 'true' : 'false');
    });

    const numStr = String(current + 1).padStart(2, '0');
    const totalStr = String(total).padStart(2, '0');
    if (counterEl) counterEl.textContent = `${numStr} / ${totalStr}`;
    if (progressBar) progressBar.style.width = `${((current + 1) / total) * 100}%`;

    if (btnPrev) btnPrev.disabled = current === 0;
    if (btnNext) btnNext.disabled = current === total - 1;

    history.replaceState(null, '', `#slide-${current + 1}`);
  }

  // Initial slide from hash
  const hashMatch = window.location.hash.match(/^#slide-(\d+)$/);
  if (hashMatch) {
    const parsed = parseInt(hashMatch[1], 10) - 1;
    if (parsed >= 0 && parsed < total) current = parsed;
  }
  goTo(current);

  if (btnPrev) btnPrev.addEventListener('click', () => goTo(current - 1));
  if (btnNext) btnNext.addEventListener('click', () => goTo(current + 1));

  // Keyboard navigation
  document.addEventListener('keydown', (e) => {
    const tag = (e.target && e.target.tagName) || '';
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

    if (e.key === 'ArrowRight' || e.key === ' ') {
      e.preventDefault();
      goTo(current + 1);
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      goTo(current - 1);
    } else if (e.key === 'f' || e.key === 'F') {
      toggleFullscreen();
    }
  });

  // Subtle pointer uniform tracking (passive, zero layout thrash)
  window.addEventListener('pointermove', (e) => {
    shaderState.mx = e.clientX / Math.max(1, window.innerWidth);
    shaderState.my = 1.0 - e.clientY / Math.max(1, window.innerHeight);
  }, { passive: true });

  // Fullscreen toggle
  function toggleFullscreen() {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen?.().catch(() => {});
    } else {
      document.exitFullscreen?.().catch(() => {});
    }
  }

  if (btnFullscreen) {
    btnFullscreen.addEventListener('click', toggleFullscreen);
  }

  initAmbientShader(shaderState);
});

function initAmbientShader(state) {
  const canvas = document.getElementById('ambientShader');
  if (!canvas) return;
  const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const gl = canvas.getContext('webgl2', { alpha: true, antialias: false, powerPreference: 'low-power' });
  if (gl) {
    const vsSrc = `#version 300 es
      in vec2 a_pos;
      out vec2 v_uv;
      void main() {
        v_uv = a_pos * 0.5 + 0.5;
        gl_Position = vec4(a_pos, 0.0, 1.0);
      }`;
    const fsSrc = `#version 300 es
      precision mediump float;
      in vec2 v_uv;
      uniform float u_time;
      uniform float u_slide;
      uniform vec2 u_mouse;
      out vec4 fragColor;
      void main() {
        vec2 uv = v_uv;
        float t = u_time * 0.25;
        float wave1 = sin(uv.x * 3.1 + t + u_slide * 2.2) * cos(uv.y * 2.6 - t * 0.8);
        float wave2 = sin((uv.x + uv.y) * 4.2 - t * 0.6);
        float d = length(uv - u_mouse);
        float glow = exp(-d * 3.4) * 0.22;
        float field = clamp((wave1 * 0.5 + wave2 * 0.5) * 0.5 + 0.5, 0.0, 1.0);
        vec3 charcoal = vec3(0.063, 0.075, 0.063);
        vec3 citron = vec3(0.773, 0.851, 0.427);
        vec3 col = mix(charcoal, citron, field * 0.14 + glow);
        fragColor = vec4(col, 1.0);
      }`;

    const compile = (type, src) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      return gl.getShaderParameter(sh, gl.COMPILE_STATUS) ? sh : null;
    };

    const vs = compile(gl.VERTEX_SHADER, vsSrc);
    const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
    if (vs && fs) {
      const prog = gl.createProgram();
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      if (gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        const buf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
        const loc = gl.getAttribLocation(prog, 'a_pos');
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
        gl.useProgram(prog);

        const uTime = gl.getUniformLocation(prog, 'u_time');
        const uSlide = gl.getUniformLocation(prog, 'u_slide');
        const uMouse = gl.getUniformLocation(prog, 'u_mouse');

        const resize = () => {
          const dpr = Math.min(window.devicePixelRatio || 1, 1.25);
          canvas.width = Math.floor(window.innerWidth * dpr * 0.5);
          canvas.height = Math.floor(window.innerHeight * dpr * 0.5);
          gl.viewport(0, 0, canvas.width, canvas.height);
        };
        resize();
        window.addEventListener('resize', resize);

        let lastDraw = 0;
        const render = (now) => {
          if (!prefersReduced) requestAnimationFrame(render);
          if (now - lastDraw < 33) return; // ~30fps cap for low CPU/GPU overhead
          lastDraw = now;
          gl.uniform1f(uTime, now * 0.001);
          gl.uniform1f(uSlide, state.slideNorm);
          gl.uniform2f(uMouse, state.mx, state.my);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        };
        requestAnimationFrame(render);
        return;
      }
    }
  }

  // Lightweight 2D Canvas fallback
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  let w = 0;
  let h = 0;
  const resize2d = () => {
    w = canvas.width = window.innerWidth;
    h = canvas.height = window.innerHeight;
  };
  resize2d();
  window.addEventListener('resize', resize2d);

  const particles = Array.from({ length: 36 }, () => ({
    x: Math.random() * (w || 1440),
    y: Math.random() * (h || 810),
    r: 1 + Math.random() * 1.5,
    vx: (Math.random() - 0.5) * 0.16,
    vy: (Math.random() - 0.5) * 0.16,
    a: 0.15 + Math.random() * 0.3
  }));

  const draw2d = () => {
    ctx.clearRect(0, 0, w, h);
    for (const p of particles) {
      p.x = (p.x + p.vx + w) % w;
      p.y = (p.y + p.vy + h) % h;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(197, 217, 109, ${p.a})`;
      ctx.fill();
    }
  };
  draw2d();
  if (!prefersReduced) setInterval(draw2d, 42);
}
