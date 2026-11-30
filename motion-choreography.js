/**
 * FraudSpotter — Motion Choreography Layer (motion@14.14.0)
 * Uses window.Motion (animate, stagger, spring, inView, hover, press)
 * without touching Scroll Craft's data-sc-* opacity/transform targets.
 */

const M = window.Motion;
const REDUCED = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

const SPRING_SNAPPY = { type: M?.spring, stiffness: 380, damping: 26, mass: 0.8 };
const SPRING_BOUNCY = { type: M?.spring, stiffness: 320, damping: 18, mass: 0.9 };
const SPRING_SMOOTH = { type: M?.spring, stiffness: 220, damping: 24, mass: 1 };

function safeAnimate(target, keyframes, options) {
  if (!M || REDUCED) return null;
  if (!target) return null;
  if (typeof target === 'string' && !document.querySelector(target)) return null;
  if (target instanceof NodeList && target.length === 0) return null;
  if (Array.isArray(target) && target.length === 0) return null;
  return M.animate(target, keyframes, options);
}

function initHeroMotion() {
  if (!M || REDUCED) return;

  // Staggered spring entrance on hero ledger cells
  safeAnimate(
    '.hero-ledger .ledger-cell',
    { y: [18, 0], scale: [0.94, 1], opacity: [0, 1] },
    { ...SPRING_BOUNCY, delay: M.stagger(0.07, { startDelay: 0.12 }) }
  );

  // Animate hero SVG topology nodes & flowing connectors
  const svgRects = document.querySelectorAll('.hero-svg-frame rect');
  if (svgRects.length) {
    safeAnimate(
      svgRects,
      { scale: [0.92, 1], opacity: [0, 1] },
      { ...SPRING_SNAPPY, delay: M.stagger(0.06, { startDelay: 0.2 }) }
    );
  }

  // Continuous traveling dash flow on SVG connectors
  const svgLines = document.querySelectorAll('.hero-svg-frame line, #archViewSvg line');
  svgLines.forEach((line, idx) => {
    line.setAttribute('stroke-dasharray', '6 5');
    M.animate(
      line,
      { strokeDashoffset: [22, 0] },
      { duration: 1.4 + (idx % 3) * 0.25, ease: 'linear', repeat: Infinity }
    );
  });

  // Subtle continuous float on inner text of hero foreground chip (parent has data-sc-parallax)
  const chipInner = document.querySelectorAll('.hero-foreground-chip > *');
  if (chipInner.length) {
    M.animate(
      chipInner,
      { y: [-2, 2] },
      { duration: 2.4, ease: 'easeInOut', repeat: Infinity, repeatType: 'mirror' }
    );
  }

  // Interactive 3D tilt on hero SVG frame
  const svgFrame = document.querySelector('.hero-svg-frame');
  if (svgFrame) {
    svgFrame.style.transformStyle = 'preserve-3d';
    svgFrame.addEventListener('pointermove', (e) => {
      const rect = svgFrame.getBoundingClientRect();
      const nx = (e.clientX - rect.left) / rect.width - 0.5;
      const ny = (e.clientY - rect.top) / rect.height - 0.5;
      M.animate(
        svgFrame,
        { rotateY: nx * 7, rotateX: -ny * 6, scale: 1.01 },
        { ...SPRING_SNAPPY }
      );
    });
    svgFrame.addEventListener('pointerleave', () => {
      M.animate(
        svgFrame,
        { rotateY: 0, rotateX: 0, scale: 1 },
        { ...SPRING_SMOOTH }
      );
    });
  }
}

function initTactileControls() {
  if (!M || REDUCED) return;

  // Buttons, tabs, presets, nav links
  const interactiveButtons = document.querySelectorAll(
    '.tab-btn, .preset-btn, .folio-link, .folio-util-btn'
  );
  interactiveButtons.forEach((el) => {
    M.hover(el, () => {
      M.animate(el, { y: -2, scale: 1.03 }, SPRING_SNAPPY);
      return () => M.animate(el, { y: 0, scale: 1 }, SPRING_SNAPPY);
    });
    M.press(el, () => {
      M.animate(el, { y: 0, scale: 0.96 }, SPRING_SNAPPY);
      return () => M.animate(el, { y: -2, scale: 1.03 }, SPRING_SNAPPY);
    });
  });

  // Ledger cells & rail panels
  const liftCards = document.querySelectorAll('.ledger-cell, .rail-panel');
  liftCards.forEach((card) => {
    M.hover(card, () => {
      M.animate(card, { y: -5, scale: 1.02 }, SPRING_BOUNCY);
      return () => M.animate(card, { y: 0, scale: 1 }, SPRING_SMOOTH);
    });
    M.press(card, () => {
      M.animate(card, { scale: 0.985 }, SPRING_SNAPPY);
      return () => M.animate(card, { scale: 1.02 }, SPRING_SNAPPY);
    });
  });

  // XAI token microscope pills
  const tokens = document.querySelectorAll('.ig-token');
  tokens.forEach((tok) => {
    M.hover(tok, () => {
      M.animate(tok, { y: -3, scale: 1.08 }, SPRING_BOUNCY);
      return () => M.animate(tok, { y: 0, scale: 1 }, SPRING_SNAPPY);
    });
    M.press(tok, () => {
      M.animate(tok, { scale: 0.94 }, SPRING_SNAPPY);
      return () => M.animate(tok, { scale: 1.08 }, SPRING_SNAPPY);
    });
  });

  // Colophon seal: continuous subtle pulse + tactile tilt on hover
  const seal = document.querySelector('.colophon-seal');
  if (seal) {
    M.animate(
      seal,
      { scale: [1, 1.035] },
      { duration: 2.2, ease: 'easeInOut', repeat: Infinity, repeatType: 'mirror' }
    );
    M.hover(seal, () => {
      M.animate(seal, { scale: 1.07, rotate: -2 }, SPRING_BOUNCY);
      return () => M.animate(seal, { scale: 1, rotate: 0 }, SPRING_SMOOTH);
    });
  }
}

function initScrollInViewChoreography() {
  if (!M || REDUCED) return;

  // Act II: Baseline comparison bars scaleX grow
  const barsContainer = document.querySelector('.baseline-bars');
  if (barsContainer) {
    const fills = barsContainer.querySelectorAll('.b-bar-fill');
    fills.forEach((f) => {
      f.style.transformOrigin = 'left center';
      f.style.transform = 'scaleX(0)';
    });
    M.inView(
      barsContainer,
      () => {
        M.animate(
          fills,
          { scaleX: [0, 1] },
          { ...SPRING_SMOOTH, delay: M.stagger(0.08) }
        );
      },
      { amount: 0.2 }
    );
  }

  // Act III: Funnel counts & architecture SVG nodes
  const funnelRows = document.querySelector('.funnel-rows');
  if (funnelRows) {
    M.inView(
      funnelRows,
      () => {
        safeAnimate(
          '.funnel-step .funnel-tag',
          { x: [-12, 0], opacity: [0, 1] },
          { ...SPRING_SNAPPY, delay: M.stagger(0.09) }
        );
      },
      { amount: 0.25 }
    );
  }

  const archSvg = document.getElementById('archViewSvg');
  if (archSvg) {
    M.inView(
      archSvg,
      () => {
        safeAnimate(
          archSvg.querySelectorAll('rect'),
          { scale: [0.9, 1], opacity: [0, 1] },
          { ...SPRING_BOUNCY, delay: M.stagger(0.06) }
        );
      },
      { amount: 0.25 }
    );
  }

  // Act IV: XAI Microscope tokens staggered pop + continuous pulse on highest-attribution fake token
  const microscope = document.querySelector('.xai-microscope');
  if (microscope) {
    M.inView(
      microscope,
      () => {
        safeAnimate(
          '.xai-microscope .ig-token',
          { scale: [0.82, 1], y: [10, 0] },
          { ...SPRING_BOUNCY, delay: M.stagger(0.03) }
        );
      },
      { amount: 0.2 }
    );

    const highTokens = microscope.querySelectorAll('.ig-token.ig-fake-strong');
    if (highTokens.length) {
      M.animate(
        highTokens,
        { scale: [1, 1.045] },
        { duration: 1.6, ease: 'easeInOut', repeat: Infinity, repeatType: 'mirror', delay: M.stagger(0.3) }
      );
    }
  }

  // Act V: Calibrator preset buttons staggered entrance
  const presetList = document.querySelector('.preset-list');
  if (presetList) {
    M.inView(
      presetList,
      () => {
        safeAnimate(
          '.preset-list .preset-btn',
          { x: [-16, 0], opacity: [0, 1] },
          { ...SPRING_SNAPPY, delay: M.stagger(0.05) }
        );
      },
      { amount: 0.2 }
    );
  }

  // Act VI: Rail panel big metrics pop
  const rail = document.querySelector('.benchmarks-rail');
  if (rail) {
    M.inView(
      rail,
      () => {
        safeAnimate(
          '.rail-panel .rail-metric-big',
          { scale: [0.86, 1], y: [12, 0] },
          { ...SPRING_BOUNCY, delay: M.stagger(0.09) }
        );
      },
      { amount: 0.15 }
    );
  }

  // Act VII: McNemar table rows & scope box
  const mcnemarTable = document.querySelector('.mcnemar-table');
  if (mcnemarTable) {
    M.inView(
      mcnemarTable,
      () => {
        safeAnimate(
          '.mcnemar-table tbody tr',
          { x: [-14, 0], opacity: [0, 1] },
          { ...SPRING_SNAPPY, delay: M.stagger(0.07) }
        );
      },
      { amount: 0.2 }
    );
  }
}

// Public imperative hooks called by app.js on user interactions
window.FraudSpotterMotion = {
  onCalibrate() {
    if (!M || REDUCED) return;
    const badge = document.getElementById('telemetryBadge');
    const probVal = document.getElementById('calibratedProbVal');
    const needle = document.getElementById('gaugeNeedle');
    if (badge) {
      M.animate(badge, { scale: [0.9, 1.07, 1] }, SPRING_BOUNCY);
    }
    if (probVal) {
      M.animate(probVal, { scale: [0.93, 1.06, 1] }, SPRING_SNAPPY);
    }
    if (needle) {
      M.animate(needle, { scaleY: [1, 1.22, 1] }, SPRING_BOUNCY);
    }
  },

  onPanelSwap(el) {
    if (!M || REDUCED || !el) return;
    M.animate(el, { opacity: [0.35, 1], scale: [0.97, 1], y: [8, 0] }, SPRING_SNAPPY);
  },

  onTokenInspect(tokenEl, readoutEl) {
    if (!M || REDUCED) return;
    if (tokenEl) {
      M.animate(tokenEl, { scale: [1, 1.14, 1.04] }, SPRING_BOUNCY);
    }
    if (readoutEl) {
      M.animate(readoutEl, { x: [-6, 0], opacity: [0.55, 1] }, SPRING_SNAPPY);
    }
  }
};

function bootMotion() {
  initHeroMotion();
  initTactileControls();
  initScrollInViewChoreography();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootMotion);
} else {
  bootMotion();
}
