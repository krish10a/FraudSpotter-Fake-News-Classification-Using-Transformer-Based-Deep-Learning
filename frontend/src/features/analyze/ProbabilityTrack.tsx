import { motion } from 'motion/react';
import { AFTER_HOURS_EASE } from '@/components/animation/MotionPrimitives';
import type { DecisionCategory } from '@/types/api';

interface ProbabilityTrackProps {
  fakeProbability: number;
  decision: DecisionCategory;
}

export function ProbabilityTrack({ fakeProbability, decision }: ProbabilityTrackProps) {
  const clamped = Math.max(0, Math.min(1, fakeProbability));
  const pct = clamped * 100;

  const markerTone =
    decision === 'LIKELY_REAL'
      ? 'bg-likely-real text-likely-real'
      : decision === 'LIKELY_FAKE'
        ? 'bg-likely-fake text-likely-fake'
        : 'bg-needs-review text-needs-review';

  return (
    <div className="flex flex-col gap-2 pt-2">
      {/* Three-Zone Track: 45% REAL | 10% REVIEW | 45% FAKE */}
      <div
        className="relative h-3 w-full rounded-sm overflow-hidden flex bg-carbon-ink border border-border-subtle"
        role="img"
        aria-label={`Fake probability ${(pct).toFixed(1)}%, classified as ${decision}`}
      >
        <div
          className="h-full bg-likely-real/30 border-r border-border-subtle"
          style={{ width: '45%' }}
        />
        <div
          className="h-full bg-needs-review/35 border-r border-border-subtle"
          style={{ width: '10%' }}
        />
        <div className="h-full bg-likely-fake/30" style={{ width: '45%' }} />
      </div>

      {/* Animated Position Marker */}
      <div className="relative h-6 w-full">
        <motion.div
          initial={{ left: '50%', opacity: 0 }}
          animate={{ left: `${pct}%`, opacity: 1 }}
          transition={{ duration: 0.68, ease: AFTER_HOURS_EASE }}
          className="absolute top-0 -translate-x-1/2 flex flex-col items-center"
        >
          <span className={`w-1 h-2.5 ${markerTone.split(' ')[0]}`} />
          <span className="font-mono text-[11px] text-warm-white tabular-nums mt-0.5">
            {clamped.toFixed(3)}
          </span>
        </motion.div>
      </div>

      <div className="flex items-center justify-between font-mono text-[11px] text-dust-grey tabular-nums">
        <span>0.00 · LIKELY_REAL</span>
        <span>0.45–0.55</span>
        <span>LIKELY_FAKE · 1.00</span>
      </div>
    </div>
  );
}
