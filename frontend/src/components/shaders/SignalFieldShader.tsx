import { useEffect, useRef } from 'react';
import { Glow, LinearGradient, Shader, SineWave } from 'shaders/react';
import { useReducedMotion, useWebGpuSupport } from '@/hooks/useReducedMotion';

interface SignalFieldShaderProps {
  active: boolean;
  tone?: 'neutral' | 'real' | 'review' | 'fake';
}

const TONE_HEX: Record<NonNullable<SignalFieldShaderProps['tone']>, string> = {
  neutral: '#C5D96D',
  real: '#75B58E',
  review: '#D6B16B',
  fake: '#E07D72',
};

function ProceduralSignalCanvas({ accent }: { accent: string }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let raf = 0;
    const w = (canvas.width = Math.min(canvas.offsetWidth || 480, 720));
    const h = (canvas.height = Math.min(canvas.offsetHeight || 420, 600));

    let phase = 0;
    let lastTs = 0;
    const FRAME_MS = 1000 / 36;

    const render = (ts: number) => {
      raf = window.requestAnimationFrame(render);
      if (document.hidden || ts - lastTs < FRAME_MS) return;
      lastTs = ts;

      phase += 0.1;
      ctx.clearRect(0, 0, w, h);

      for (let i = 0; i < 3; i++) {
        ctx.beginPath();
        ctx.strokeStyle = accent;
        ctx.globalAlpha = 0.36 - i * 0.08;
        ctx.lineWidth = 2.0 - i * 0.4;

        const base = h * (0.3 + i * 0.2);
        const amp = 22 - i * 4;
        const freq = 0.015 + i * 0.005;

        for (let x = 0; x <= w; x += 16) {
          const y = base + Math.sin(x * freq + phase + i * 1.1) * amp;
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    };

    raf = window.requestAnimationFrame(render);
    return () => window.cancelAnimationFrame(raf);
  }, [accent]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="h-full w-full block pointer-events-none"
    />
  );
}

/**
 * Heavy WebGPU / Canvas wave runs ONLY while `active` (during live inference).
 * Once settled on a result, switches cleanly to a static CSS tonal wash so the UI
 * stays crisp and consumes zero idle GPU.
 */
export function SignalFieldShader({ active, tone = 'neutral' }: SignalFieldShaderProps) {
  const reducedMotion = useReducedMotion();
  const webGpuSupported = useWebGpuSupport();
  const accent = TONE_HEX[tone];

  if (!active && tone === 'neutral') return null;

  if (!active || reducedMotion) {
    return (
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 overflow-hidden rounded-md opacity-30 transition-opacity duration-500"
        style={{
          background: `radial-gradient(ellipse 80% 60% at 80% 15%, ${accent}24, transparent 70%)`,
        }}
      />
    );
  }

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 overflow-hidden rounded-md opacity-65"
    >
      {webGpuSupported ? (
        <Shader className="h-full w-full">
          <LinearGradient
            colorA="#171A17"
            colorB="#202520"
            angle={135}
            colorSpace="oklab"
          />
          <SineWave
            color={accent}
            frequency={6.5}
            amplitude={0.2}
            speed={2.2}
            thickness={0.028}
            opacity={0.8}
          />
          <Glow intensity={0.45} />
        </Shader>
      ) : (
        <ProceduralSignalCanvas accent={accent} />
      )}
    </div>
  );
}

export default SignalFieldShader;
