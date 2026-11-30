import { useEffect, useState } from 'react';
import { motion, useMotionValue, useSpring } from 'motion/react';
import { useReducedMotion } from '@/hooks/useReducedMotion';

/**
 * Lightweight GPU-composited cursor follower for desktop fine pointers.
 * Uses MotionValues + springs (zero React re-renders per pointermove).
 */
export function CursorFollower() {
  const reducedMotion = useReducedMotion();
  const [enabled, setEnabled] = useState(false);
  const [visible, setVisible] = useState(false);
  const [interactive, setInteractive] = useState(false);

  const rawX = useMotionValue(-100);
  const rawY = useMotionValue(-100);
  const ringX = useSpring(rawX, { stiffness: 420, damping: 32, mass: 0.35 });
  const ringY = useSpring(rawY, { stiffness: 420, damping: 32, mass: 0.35 });

  useEffect(() => {
    if (reducedMotion || typeof window === 'undefined') return;
    const fine = window.matchMedia('(pointer: fine)').matches;
    if (!fine) return;
    setEnabled(true);

    const onMove = (e: PointerEvent) => {
      rawX.set(e.clientX);
      rawY.set(e.clientY);
      setVisible(true);

      const target = e.target as HTMLElement | null;
      const isHot = Boolean(
        target?.closest('a, button, select, input, textarea, [role="tab"], [data-sc-spotlight]'),
      );
      setInteractive((prev) => (prev === isHot ? prev : isHot));
    };

    const onLeave = () => setVisible(false);

    window.addEventListener('pointermove', onMove, { passive: true });
    document.addEventListener('mouseleave', onLeave);
    return () => {
      window.removeEventListener('pointermove', onMove);
      document.removeEventListener('mouseleave', onLeave);
    };
  }, [reducedMotion, rawX, rawY]);

  if (!enabled) return null;

  return (
    <div aria-hidden="true" className="pointer-events-none fixed inset-0 z-50 overflow-hidden">
      {/* Outer spring-damped reticle ring */}
      <motion.div
        style={{
          x: ringX,
          y: ringY,
          translateX: '-50%',
          translateY: '-50%',
        }}
        animate={{
          opacity: visible ? 1 : 0,
          scale: interactive ? 1.45 : 1,
        }}
        transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
        className="fixed top-0 left-0 w-7 h-7 rounded-full border border-[#C5D96D]/75 shadow-[0_0_16px_rgba(197,217,109,0.22)] bg-[#C5D96D]/[0.05]"
      />
      {/* Crisp center tracking dot */}
      <motion.div
        style={{
          x: rawX,
          y: rawY,
          translateX: '-50%',
          translateY: '-50%',
        }}
        animate={{
          opacity: visible ? 1 : 0,
          scale: interactive ? 0.65 : 1,
        }}
        transition={{ duration: 0.12 }}
        className="fixed top-0 left-0 w-1.5 h-1.5 rounded-full bg-[#C5D96D]"
      />
    </div>
  );
}
