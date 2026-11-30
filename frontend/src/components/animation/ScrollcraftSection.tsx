import type { ReactNode } from 'react';
import { motion } from 'motion/react';
import { useScrollcraftSection } from '@/hooks/useScrollcraft';
import { AFTER_HOURS_EASE } from '@/components/animation/MotionPrimitives';

interface ScrollcraftSectionProps {
  children: ReactNode;
  className?: string;
  id?: string;
  delay?: number;
}

/**
 * GPU-composited Scrollcraft reveal section (opacity + transform only)
 * with zero per-frame React state updates or container scaling thrash.
 */
export function ScrollcraftSection({
  children,
  className = '',
  id,
  delay = 0,
}: ScrollcraftSectionProps) {
  const { ref, visible } = useScrollcraftSection();

  return (
    <motion.section
      ref={ref}
      id={id}
      data-sc-section=""
      initial={{ opacity: 0, y: 20 }}
      animate={visible ? { opacity: 1, y: 0 } : { opacity: 0, y: 20 }}
      transition={{ duration: 0.44, delay, ease: AFTER_HOURS_EASE }}
      className={className}
    >
      {children}
    </motion.section>
  );
}
