import { useEffect, useRef, useState } from 'react';
import {
  Aurora,
  CurlNoise,
  FloatingParticles,
  FlowingGradient,
  MeshGradient,
  Plasma,
  Shader,
  SineWave,
  Vignette,
  WaveletNoise,
} from 'shaders/react';
import { useReducedMotion, useWebGpuSupport } from '@/hooks/useReducedMotion';

interface ProceduralFallbackProps {
  accentHex?: string;
  secondaryHex?: string;
  density?: number;
  speed?: number;
  visible?: boolean;
}

/**
 * Throttled (~36fps) & offscreen-paused Canvas 2D liquid-strand fallback
 * when WebGPU adapter is unavailable. Zero per-frame gradient allocations.
 */
function ProceduralFieldCanvas({
  accentHex = '#C5D96D',
  secondaryHex = '#75B58E',
  density = 24,
  speed = 1,
  visible = true,
}: ProceduralFallbackProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !visible) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let raf = 0;
    let width = (canvas.width = Math.min(canvas.offsetWidth || 1000, 1280));
    let height = (canvas.height = Math.min(canvas.offsetHeight || 420, 560));
    const pointer = { x: width * 0.65, y: height * 0.35, active: false };

    const motes = Array.from({ length: density }, (_, i) => ({
      x: ((i * 97) % 100) / 100,
      y: ((i * 53) % 100) / 100,
      r: 0.9 + (i % 3) * 0.5,
      vx: ((i % 7) - 3) * 0.0002,
      vy: -0.00025 - (i % 4) * 0.00009,
      alpha: 0.18 + (i % 5) * 0.07,
    }));

    let cachedGrad: CanvasGradient | null = null;
    const buildGradient = () => {
      cachedGrad = ctx.createRadialGradient(
        width * 0.72,
        height * 0.3,
        12,
        width * 0.72,
        height * 0.3,
        Math.max(width, height) * 0.55,
      );
      cachedGrad.addColorStop(0, `${accentHex}28`);
      cachedGrad.addColorStop(0.5, `${secondaryHex}12`);
      cachedGrad.addColorStop(1, 'rgba(16, 19, 16, 0)');
    };
    buildGradient();

    const onResize = () => {
      if (!canvas) return;
      width = canvas.width = Math.min(canvas.offsetWidth || 1000, 1280);
      height = canvas.height = Math.min(canvas.offsetHeight || 420, 560);
      buildGradient();
    };

    const onPointerMove = (e: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      if (e.clientY < rect.top || e.clientY > rect.bottom) return;
      pointer.x = ((e.clientX - rect.left) / (rect.width || 1)) * width;
      pointer.y = ((e.clientY - rect.top) / (rect.height || 1)) * height;
      pointer.active = true;
    };

    window.addEventListener('resize', onResize, { passive: true });
    canvas.parentElement?.addEventListener('pointermove', onPointerMove, { passive: true });

    let t = 0;
    let lastTs = 0;
    const FRAME_MS = 1000 / 36;

    const draw = (ts: number) => {
      raf = window.requestAnimationFrame(draw);
      if (document.hidden || ts - lastTs < FRAME_MS) return;
      lastTs = ts;

      const mult = 1.85;
      t += 0.022 * speed * mult;
      ctx.clearRect(0, 0, width, height);

      if (cachedGrad) {
        ctx.fillStyle = cachedGrad;
        ctx.fillRect(0, 0, width, height);
      }

      for (let s = 0; s < 4; s++) {
        ctx.beginPath();
        const baseY = height * (0.25 + s * 0.16);
        ctx.strokeStyle = s % 2 === 0 ? `${accentHex}34` : `${secondaryHex}26`;
        ctx.lineWidth = s === 1 ? 1.5 : 1.0;

        for (let x = 0; x <= width; x += 36) {
          const distCursor = pointer.active
            ? Math.hypot(x - pointer.x, baseY - pointer.y)
            : 999;
          const cursorLift = distCursor < 220 ? (1 - distCursor / 220) * 20 : 0;
          const y =
            baseY +
            Math.sin(x * 0.005 + t + s * 0.85) * (20 + s * 4) -
            cursorLift;
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }

      for (const m of motes) {
        m.x = (m.x + m.vx + 1) % 1;
        m.y = (m.y + m.vy + 1) % 1;
        ctx.beginPath();
        ctx.arc(m.x * width, m.y * height, m.r, 0, Math.PI * 2);
        ctx.fillStyle = m.r > 1.7 ? accentHex : '#EEEFE7';
        ctx.globalAlpha = m.alpha;
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    };

    raf = window.requestAnimationFrame(draw);
    return () => {
      window.cancelAnimationFrame(raf);
      window.removeEventListener('resize', onResize);
      canvas.parentElement?.removeEventListener('pointermove', onPointerMove);
    };
  }, [accentHex, secondaryHex, density, speed, visible]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="h-full w-full block pointer-events-none"
    />
  );
}

export type HeroShaderKind = 'analyze' | 'explain' | 'insights' | 'experiments' | 'about';

interface HeroShaderStageProps {
  variant?: 'citron' | 'real' | 'amber' | 'coral';
  shaderKind?: HeroShaderKind;
}

const HERO_COLORS = {
  citron: { a: '#101310', b: '#232B1E', c: '#78884C', d: '#C5D96D' },
  real: { a: '#101310', b: '#1B2920', c: '#3A5A46', d: '#75B58E' },
  amber: { a: '#101310', b: '#292418', c: '#786234', d: '#D6B16B' },
  coral: { a: '#101310', b: '#2B1C1B', c: '#753933', d: '#E07D72' },
} as const;

export function HeroShaderStage({
  variant = 'citron',
  shaderKind = 'analyze',
}: HeroShaderStageProps) {
  const reducedMotion = useReducedMotion();
  const webGpuSupported = useWebGpuSupport();
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [inView, setInView] = useState(true);
  const palette = HERO_COLORS[variant];

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    const obs = new IntersectionObserver(
      (entries) => {
        for (const e of entries) setInView(e.isIntersecting);
      },
      { threshold: 0.01 },
    );
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  if (reducedMotion || webGpuSupported === null) {
    return (
      <div
        ref={hostRef}
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 rounded-md opacity-50"
        style={{
          background: `radial-gradient(ellipse 70% 65% at 75% 30%, ${palette.d}24, transparent 70%)`,
        }}
      />
    );
  }

  return (
    <div
      ref={hostRef}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 overflow-hidden rounded-md opacity-85"
    >
      {webGpuSupported && inView ? (
        <Shader className="h-full w-full">
          {shaderKind === 'explain' && (
            <>
              <Aurora
                colorA={palette.a}
                colorB={palette.d}
                colorC={palette.c}
                colorSpace="oklab"
                curtainCount={3}
                intensity={70}
                speed={1.35}
              />
              <WaveletNoise
                colorA={palette.a}
                colorB={palette.d}
                scale={1.7}
                speed={0.78}
                opacity={0.22}
                blendMode="screen"
              />
            </>
          )}
          {shaderKind === 'insights' && (
            <>
              <Plasma
                colorA={palette.d}
                colorB={palette.a}
                density={2.1}
                speed={1.25}
                intensity={1.35}
                warp={0.45}
              />
              <SineWave
                color={palette.d}
                speed={0.85}
                opacity={0.34}
                blendMode="screen"
              />
            </>
          )}
          {shaderKind === 'experiments' && (
            <>
              <WaveletNoise
                colorA={palette.a}
                colorB={palette.b}
                scale={1.55}
                speed={0.95}
              />
              <FloatingParticles
                count={260}
                speed={0.68}
                angle={82}
                speedVariance={0.42}
                angleVariance={34}
                twinkle={0.72}
                particleSize={1.45}
                particleColor={palette.d}
                cursorStrength={0.42}
                blendMode="screen"
                opacity={0.58}
              />
            </>
          )}
          {shaderKind === 'about' && (
            <>
              <MeshGradient
                colorA={palette.a}
                colorB={palette.c}
                colorSpace="oklab"
                speed={0.85}
              />
              <CurlNoise
                colorA={palette.a}
                colorB={palette.d}
                scale={2.15}
                speed={0.68}
                opacity={0.34}
                blendMode="screen"
              />
            </>
          )}
          {shaderKind === 'analyze' && (
            <>
              <FlowingGradient
                colorA={palette.a}
                colorB={palette.b}
                colorC={palette.c}
                colorD={palette.d}
                colorSpace="oklab"
                speed={0.95}
              />
              <CurlNoise
                colorA={palette.a}
                colorB={palette.d}
                scale={1.85}
                speed={0.55}
                opacity={0.28}
                blendMode="screen"
              />
            </>
          )}
          <Vignette intensity={0.7} radius={0.78} />
        </Shader>
      ) : (
        <ProceduralFieldCanvas
          accentHex={palette.d}
          secondaryHex={palette.c}
          density={28}
          speed={1.6}
          visible={inView}
        />
      )}
    </div>
  );
}

export default HeroShaderStage;
