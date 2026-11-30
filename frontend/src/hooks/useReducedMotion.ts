import { useEffect, useState } from 'react';

export function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState<boolean>(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return false;
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  });

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const handler = (e: MediaQueryListEvent) => setReduced(e.matches);
    mq.addEventListener('change', handler);
    return () => mq.removeEventListener('change', handler);
  }, []);

  return reduced;
}

// Module-level cached WebGPU availability probe to avoid mount flashes
let cachedWebGpuResult: boolean | null = null;
let cachedProbePromise: Promise<boolean> | null = null;

function probeWebGpu(): Promise<boolean> {
  if (cachedProbePromise) return cachedProbePromise;
  cachedProbePromise = (async () => {
    if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
      cachedWebGpuResult = false;
      return false;
    }
    try {
      const gpu = (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } }).gpu;
      const adapter = gpu ? await gpu.requestAdapter() : null;
      cachedWebGpuResult = Boolean(adapter);
      return cachedWebGpuResult;
    } catch {
      cachedWebGpuResult = false;
      return false;
    }
  })();
  return cachedProbePromise;
}

// Kick off probe once on module load
if (typeof window !== 'undefined') {
  void probeWebGpu();
}

export function useWebGpuSupport(): boolean | null {
  const [supported, setSupported] = useState<boolean | null>(cachedWebGpuResult);

  useEffect(() => {
    if (cachedWebGpuResult !== null) {
      setSupported(cachedWebGpuResult);
      return;
    }
    let mounted = true;
    void probeWebGpu().then((res) => {
      if (mounted) setSupported(res);
    });
    return () => {
      mounted = false;
    };
  }, []);

  return supported;
}
