import { useEffect, useRef } from 'react';
import {
  FloatingParticles,
  MeshGradient,
  Shader,
  Vignette,
} from 'shaders/react';
import { useReducedMotion, useWebGpuSupport } from '@/hooks/useReducedMotion';

/**
 * Throttled 24fps Canvas 2D particle + tonal field fallback
 * when WebGPU adapter is unavailable.
 */
function AmbientParticleFallbackCanvas({ intensity }: { intensity: 'calm' | 'active' }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let raf = 0;
    let w = (canvas.width = Math.min(window.innerWidth, 1280));
    let h = (canvas.height = Math.min(window.innerHeight, 800));

    const particles = Array.from({ length: 78 }, (_, i) => ({
      x: ((i * 137.5) % 100) / 100,
      y: ((i * 73.1) % 100) / 100,
      r: 0.9 + (i % 4) * 0.45,
      vx: (((i % 9) - 4) * 0.00018),
      vy: -0.00028 - (i % 5) * 0.00009,
      phase: i * 0.7,
      tint: i % 5 === 0 ? '#C5D96D' : i % 3 === 0 ? '#75B58E' : '#EEEFE7',
      alphaBase: i % 5 === 0 ? 0.45 : 0.24,
    }));

    const onResize = () => {
      if (!canvas) return;
      w = canvas.width = Math.min(window.innerWidth, 1280);
      h = canvas.height = Math.min(window.innerHeight, 800);
    };
    window.addEventListener('resize', onResize, { passive: true });

    let t = 0;
    let lastTs = 0;
    const FRAME_MS = 1000 / 24;

    const draw = (ts: number) => {
      raf = window.requestAnimationFrame(draw);
      if (document.hidden || ts - lastTs < FRAME_MS) return;
      lastTs = ts;

      const mult = intensity === 'active' ? 1.7 : 1.0;
      t += 0.024 * mult;
      ctx.clearRect(0, 0, w, h);

      const x1 = w * (0.76 + Math.sin(t * 0.6) * 0.06);
      const y1 = h * (0.16 + Math.cos(t * 0.5) * 0.05);
      const g1 = ctx.createRadialGradient(x1, y1, 20, x1, y1, w * 0.52);
      g1.addColorStop(0, 'rgba(197, 217, 109, 0.08)');
      g1.addColorStop(0.55, 'rgba(117, 181, 142, 0.035)');
      g1.addColorStop(1, 'rgba(16, 19, 16, 0)');
      ctx.fillStyle = g1;
      ctx.fillRect(0, 0, w, h);

      for (const p of particles) {
        p.x = (p.x + p.vx * mult + 1) % 1;
        p.y = (p.y + p.vy * mult + 1) % 1;
        const twinkle = 0.55 + 0.45 * Math.sin(t * 2.1 + p.phase);
        ctx.beginPath();
        ctx.arc(p.x * w, p.y * h, p.r, 0, Math.PI * 2);
        ctx.fillStyle = p.tint;
        ctx.globalAlpha = p.alphaBase * twinkle;
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    };

    raf = window.requestAnimationFrame(draw);
    return () => {
      window.cancelAnimationFrame(raf);
      window.removeEventListener('resize', onResize);
    };
  }, [intensity]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="h-full w-full block pointer-events-none"
    />
  );
}

/**
 * Lively particle-driven global background atmosphere (MeshGradient + FloatingParticles + Vignette)
 * lazy-loaded off the critical bundle and throttled for smooth GPU performance.
 */
export function AmbientAtmosphere({ intensity = 'calm' }: { intensity?: 'calm' | 'active' }) {
  const reducedMotion = useReducedMotion();
  const webGpuSupported = useWebGpuSupport();

  if (reducedMotion || webGpuSupported === null) {
    return (
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 z-0 opacity-65"
        style={{
          background:
            'radial-gradient(ellipse 75% 50% at 80% 10%, rgba(197, 217, 109, 0.08), transparent 65%), radial-gradient(ellipse 65% 45% at 15% 88%, rgba(117, 181, 142, 0.055), transparent 70%)',
        }}
      />
    );
  }

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-0 opacity-60 transition-opacity duration-700"
    >
      {webGpuSupported ? (
        <Shader className="h-full w-full">
          <MeshGradient
            colorA="#101310"
            colorB="#1D241B"
            colorSpace="oklab"
            speed={intensity === 'active' ? 0.55 : 0.28}
          />
          <FloatingParticles
            count={650}
            speed={intensity === 'active' ? 0.65 : 0.42}
            angle={78}
            speedVariance={0.45}
            angleVariance={38}
            randomness={0.35}
            twinkle={0.68}
            particleSize={1.35}
            softness={0.25}
            shape="dot"
            particleColor="#C5D96D"
            cursorStrength={0.35}
            blendMode="screen"
            opacity={0.55}
          />
          <Vignette intensity={0.72} radius={0.78} />
        </Shader>
      ) : (
        <AmbientParticleFallbackCanvas intensity={intensity} />
      )}
    </div>
  );
}

export default AmbientAtmosphere;
