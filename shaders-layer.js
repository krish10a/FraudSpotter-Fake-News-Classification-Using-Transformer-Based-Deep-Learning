/**
 * FRAUDSPOTTER — Free MIT WebGPU Shaders Layer (shaders@4.0.7/js)
 * Composes 5 interactive WebGPU canvases strictly from the 5-colour palette:
 *   Lavender Blush (#FFEAEE), Stormy Teal (#096B72), Ash Brown (#7F675B),
 *   Crayola Blue (#0075F2), Neon Ice (#00F2F2).
 */

import { createShader, createSharedDevice, getWebGPUSupport } from './shaders-bundle.js';

const PALETTE = {
  blush: '#FFEAEE',
  teal: '#096B72',
  brown: '#7F675B',
  blue: '#0075F2',
  ice: '#00F2F2'
};

const instances = {
  heroPaper: null,
  heroCard: null,
  peak: null,
  calibrator: null,
  rail: null
};

let peakUpdateQueued = null;

function setWebGPUStatusClass(active) {
  document.documentElement.classList.toggle('fs-webgpu-active', active);
}

async function mountShaders() {
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (reduced) {
    setWebGPUStatusClass(false);
    return;
  }

  const support = await getWebGPUSupport();
  if (!support || !support.supported) {
    setWebGPUStatusClass(false);
    return;
  }

  const gpu = await createSharedDevice({ powerPreference: 'high-performance' });
  const baseOpts = (canvas, onErr) => ({
    gpu: gpu || undefined,
    disableTelemetry: true,
    observeElement: true,
    toneMapping: 'aces',
    onReady: () => {
      canvas.classList.add('is-shader-ready');
      setWebGPUStatusClass(true);
    },
    onError: () => {
      canvas.classList.remove('is-shader-ready');
      onErr?.();
    }
  });

  // 1. Hero Blueprint Paper — Magnetic Dipole Filings & DotGrid on Lavender Blush
  const heroPaperEl = document.getElementById('heroPaperShader');
  if (heroPaperEl) {
    try {
      instances.heroPaper = await createShader(heroPaperEl, {
        components: [
          { type: 'SolidColor', props: { color: PALETTE.blush } },
          {
            type: 'DotGrid',
            props: {
              color: PALETTE.teal,
              density: 34,
              dotSize: 0.14,
              twinkle: 0.25,
              speed: 0.12,
              opacity: 0.16
            }
          },
          {
            type: 'MagneticFilings',
            props: {
              count: 2000,
              fieldType: 'dipole',
              strength: 1.4,
              response: 0.5,
              reach: 0.45,
              restOrientation: 'horizontal',
              shape: 'streak',
              size: 1.0,
              colorA: PALETTE.brown,
              colorB: PALETTE.blue,
              colorSpace: 'oklab',
              opacity: 0.18
            }
          }
        ]
      }, baseOpts(heroPaperEl));
    } catch { /* fallback to CSS grid */ }
  }

  // 2. Hero SVG Card — Flowing Gradient + Coordinate Grid + Vignette
  const heroCardEl = document.getElementById('heroCardShader');
  if (heroCardEl) {
    try {
      instances.heroCard = await createShader(heroCardEl, {
        components: [
          { type: 'SolidColor', props: { color: PALETTE.teal } },
          {
            type: 'FlowingGradient',
            props: {
              colorA: PALETTE.teal,
              colorB: PALETTE.blue,
              colorC: PALETTE.teal,
              colorD: PALETTE.ice,
              colorSpace: 'oklab',
              speed: 0.45,
              distortion: 0.35,
              opacity: 0.42
            }
          },
          {
            type: 'Grid',
            props: {
              color: PALETTE.ice,
              cellColor: 'transparent',
              cells: 16,
              thickness: 0.12,
              opacity: 0.14
            }
          },
          {
            type: 'Vignette',
            props: { color: PALETTE.teal, radius: 0.45, falloff: 0.55, intensity: 0.8 }
          }
        ]
      }, baseOpts(heroCardEl));
    } catch { /* fallback to solid teal frame */ }
  }

  // 3. Visual Peak (Act 4) — Aurora + FloatingParticles + ContourLines (scroll-coupled)
  const peakEl = document.getElementById('peakShader');
  if (peakEl) {
    try {
      instances.peak = await createShader(peakEl, {
        components: [
          { type: 'SolidColor', props: { color: PALETTE.teal } },
          {
            type: 'Aurora',
            id: 'peakAurora',
            props: {
              colorA: PALETTE.teal,
              colorB: PALETTE.ice,
              colorC: PALETTE.blue,
              colorSpace: 'oklab',
              intensity: 40,
              curtainCount: 3,
              speed: 1.8,
              waviness: 38,
              rayDensity: 18,
              opacity: 0.48
            }
          },
          {
            type: 'FloatingParticles',
            id: 'peakParticles',
            props: {
              count: 900,
              speed: 0.22,
              angle: 90,
              twinkle: 0.7,
              particleSize: 1.3,
              shape: 'dot',
              particleColor: PALETTE.ice,
              cursorStrength: 0.65,
              opacity: 0.44
            }
          },
          {
            type: 'ContourLines',
            props: {
              levels: 5,
              lineWidth: 1.1,
              colorMode: 'custom',
              lineColor: PALETTE.ice,
              backgroundColor: 'transparent',
              opacity: 0.12
            }
          },
          {
            type: 'Vignette',
            props: { color: PALETTE.teal, radius: 0.52, falloff: 0.55, intensity: 0.75 }
          }
        ]
      }, baseOpts(peakEl));
    } catch { /* fallback */ }
  }

  // 4. Bespoke Signature Calibrator (Act 5) — Live Waveform + Ripples driven by sliders
  const calEl = document.getElementById('calibratorShader');
  if (calEl) {
    try {
      instances.calibrator = await createShader(calEl, {
        components: [
          { type: 'SolidColor', props: { color: PALETTE.teal } },
          {
            type: 'Waveform',
            id: 'calWave',
            props: {
              style: 'wave',
              colorA: PALETTE.blush,
              colorB: PALETTE.brown,
              colorSpace: 'oklab',
              amplitude: 0.55,
              frequency: 2.2,
              height: 0.68,
              align: 'mirrored',
              opacity: 0.9
            }
          },
          {
            type: 'Ripples',
            id: 'calRipples',
            props: {
              colorA: PALETTE.ice,
              colorB: 'transparent',
              speed: 1.1,
              frequency: 10,
              softness: 0.4,
              thickness: 0.2,
              opacity: 0.14
            }
          }
        ]
      }, baseOpts(calEl));
    } catch { /* fallback SVG waveform */ }
  }

  // 5. Edge Hardware Pan Stage (Act 6) — HexGrid Silicon Lattice + CursorRipples
  const railEl = document.getElementById('railShader');
  if (railEl) {
    try {
      instances.rail = await createShader(railEl, {
        components: [
          { type: 'SolidColor', props: { color: PALETTE.teal } },
          {
            type: 'HexGrid',
            props: {
              colorA: PALETTE.teal,
              colorB: PALETTE.ice,
              cells: 20,
              thickness: 0.22,
              variation: 0.3,
              colorSpace: 'oklab',
              opacity: 0.20
            }
          },
          {
            type: 'LinearGradient',
            props: {
              colorA: PALETTE.teal,
              colorB: PALETTE.blue,
              angle: 135,
              colorSpace: 'oklab',
              opacity: 0.24
            }
          },
          {
            type: 'CursorRipples',
            props: {
              intensity: 4,
              decay: 12,
              radius: 0.35,
              chromaticSplit: 0.2,
              edges: 'stretch'
            }
          }
        ]
      }, baseOpts(railEl));
    } catch { /* fallback */ }
  }
}

// Public control surface called by app.js on scroll & slider changes
window.FraudSpotterShaders = {
  setPeakProgress(alpha) {
    if (!instances.peak) return;
    if (peakUpdateQueued) return;
    peakUpdateQueued = requestAnimationFrame(() => {
      peakUpdateQueued = null;
      try {
        instances.peak.update('peakAurora', {
          intensity: 34 + alpha * 30,
          waviness: 32 + alpha * 24
        });
        instances.peak.update('peakParticles', {
          speed: 0.16 + alpha * 0.28
        });
      } catch { /* noop */ }
    });
  },
  setCalibratorState({ T, calProb, verdict }) {
    if (!instances.calibrator) return;
    try {
      let cA = PALETTE.blush;
      let cB = PALETTE.brown;
      if (verdict === 'LIKELY_REAL') {
        cA = PALETTE.ice;
        cB = PALETTE.blush;
      } else if (verdict === 'LIKELY_FAKE') {
        cA = PALETTE.blue;
        cB = PALETTE.ice;
      }
      // Higher temperature T damps logit extremity -> calmer waveform frequency & amplitude
      const damping = Math.max(0.4, 2.2 - (T - 0.8) * 1.1);
      const confidenceMargin = Math.abs(calProb - 0.5) * 2; // 0 at center, 1 at extremes
      instances.calibrator.update('calWave', {
        colorA: cA,
        colorB: cB,
        amplitude: 0.35 + confidenceMargin * 0.55,
        frequency: 1.2 + damping * 1.1
      });
    } catch { /* noop */ }
  }
};

mountShaders();
