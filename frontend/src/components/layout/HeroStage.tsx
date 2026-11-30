import { lazy, memo, Suspense, useRef, type ReactNode } from 'react';
import { motion, useScroll, useTransform } from 'motion/react';
import { ArrowDown } from 'lucide-react';
import {
  AFTER_HOURS_EASE,
  HeroKineticTitle,
  TactileButton,
} from '@/components/animation/MotionPrimitives';
import { useReducedMotion } from '@/hooks/useReducedMotion';
import type { HeroShaderKind } from '@/components/shaders/HeroShaderStage';

const HeroShaderStage = lazy(
  () => import('@/components/shaders/HeroShaderStage'),
);

interface HeroStageProps {
  eyebrow: string;
  title: string;
  subtitle: string;
  variant?: 'citron' | 'real' | 'amber' | 'coral';
  shaderKind?: HeroShaderKind;
  telemetry?: { label: string; value: string }[];
  actionLabel?: string;
  targetId?: string;
  rightSlot?: ReactNode;
}

export const HeroStage = memo(function HeroStage({
  eyebrow,
  title,
  subtitle,
  variant = 'citron',
  shaderKind = 'analyze',
  telemetry = [],
  actionLabel = 'Enter workbench',
  targetId,
  rightSlot,
}: HeroStageProps) {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const reducedMotion = useReducedMotion();

  const { scrollYProgress } = useScroll({
    target: stageRef,
    offset: ['start start', 'end start'],
  });

  const contentY = useTransform(
    scrollYProgress,
    [0, 1],
    reducedMotion ? [0, 0] : [0, -24],
  );

  const scrollToTarget = () => {
    if (!targetId) return;
    document.getElementById(targetId)?.scrollIntoView({ behavior: 'smooth' });
  };

  return (
    <section
      ref={stageRef}
      data-sc-spotlight=""
      className="relative overflow-hidden rounded-md border border-border-subtle bg-deep-charcoal/95 p-6 sm:p-8 lg:p-10"
    >
      <div className="absolute inset-0">
        <Suspense fallback={null}>
          <HeroShaderStage variant={variant} shaderKind={shaderKind} />
        </Suspense>
      </div>

      <motion.div
        style={{ y: contentY }}
        className="relative z-10 flex flex-col gap-6"
      >
        <div className="flex flex-wrap items-center justify-between gap-4">
          <motion.span
            initial={{ opacity: 0, x: -10 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.44, ease: AFTER_HOURS_EASE }}
            className="hero-text-legible inline-flex items-center gap-2 font-mono text-[11px] uppercase tracking-[0.22em] text-signal-citron"
          >
            <span className="w-2 h-2 rounded-full bg-signal-citron animate-pulse" />
            {eyebrow}
          </motion.span>
          {rightSlot}
        </div>

        <div className="max-w-4xl">
          <HeroKineticTitle text={title} className="hero-text-legible" />
          <motion.p
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.54, delay: 0.28, ease: AFTER_HOURS_EASE }}
            className="hero-text-legible font-hero text-[16px] sm:text-[20px] leading-[26px] sm:leading-[30px] tracking-[-0.2px] text-dust-grey mt-4 max-w-3xl"
          >
            {subtitle}
          </motion.p>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4 pt-3 border-t border-border-subtle/70">
          <div className="flex flex-wrap items-center gap-6">
            {telemetry.map((t, idx) => (
              <motion.div
                key={t.label}
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{
                  duration: 0.44,
                  delay: 0.36 + idx * 0.09,
                  ease: AFTER_HOURS_EASE,
                }}
                className="hero-text-legible flex flex-col"
              >
                <span className="font-mono text-[10px] uppercase tracking-wider text-muted-grey">
                  {t.label}
                </span>
                <span className="font-mono text-[14px] text-warm-white tabular-nums">
                  {t.value}
                </span>
              </motion.div>
            ))}
          </div>

          {targetId && (
            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.44, delay: 0.56, ease: AFTER_HOURS_EASE }}
            >
              <TactileButton
                type="button"
                onClick={scrollToTarget}
                style={{ color: '#171A17' }}
                className="inline-flex items-center gap-2 h-9 px-4 rounded bg-signal-citron text-on-signal-citron font-label text-[12px] font-medium hover:opacity-90"
              >
                <span>{actionLabel}</span>
                <ArrowDown className="w-3.5 h-3.5" strokeWidth={1.75} />
              </TactileButton>
            </motion.div>
          )}
        </div>
      </motion.div>
    </section>
  );
});
