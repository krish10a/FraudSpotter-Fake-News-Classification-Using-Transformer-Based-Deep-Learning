import { useEffect, useRef, useState, type ReactNode } from 'react';
import {
  animate,
  motion,
  useScroll,
  useSpring,
  useTransform,
  type HTMLMotionProps,
} from 'motion/react';
import { useReducedMotion } from '@/hooks/useReducedMotion';

export const AFTER_HOURS_EASE = [0.22, 1, 0.36, 1] as const;

/** Top workspace scroll progress bar driven by Motion useScroll + smooth damped spring */
export function ScrollProgressScrubber() {
  const { scrollYProgress } = useScroll();
  const scaleX = useSpring(scrollYProgress, {
    stiffness: 130,
    damping: 26,
    mass: 0.65,
    restDelta: 0.001,
  });

  return (
    <motion.div
      aria-hidden="true"
      style={{ scaleX }}
      className="fixed top-0 left-0 right-0 h-[2px] bg-signal-citron origin-left z-50 pointer-events-none"
    />
  );
}

/** Route transition wrapper with measured editorial timing */
export function WorkbenchPage({
  children,
  className = '',
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -10 }}
      transition={{ duration: 0.42, ease: AFTER_HOURS_EASE }}
      className={className}
    >
      {children}
    </motion.div>
  );
}

/** Word-by-word masked 72px Instrument Serif hero headline reveal */
export function HeroKineticTitle({
  text,
  className = '',
}: {
  text: string;
  className?: string;
}) {
  const reducedMotion = useReducedMotion();
  const words = text.split(' ');

  if (reducedMotion) {
    return (
      <h1
        className={`font-display text-[36px] sm:text-[54px] lg:text-[72px] leading-[1.05] lg:leading-[74px] tracking-[-0.5px] lg:tracking-[-1.5px] text-warm-white font-normal ${className}`}
      >
        {text}
      </h1>
    );
  }

  return (
    <h1
      className={`font-display text-[36px] sm:text-[54px] lg:text-[72px] leading-[1.05] lg:leading-[74px] tracking-[-0.5px] lg:tracking-[-1.5px] text-warm-white font-normal flex flex-wrap gap-x-[0.22em] gap-y-1 ${className}`}
    >
      {words.map((word, i) => (
        <span key={`${word}-${i}`} className="inline-block overflow-hidden pb-1">
          <motion.span
            className="inline-block"
            initial={{ y: '100%', opacity: 0 }}
            animate={{ y: '0%', opacity: 1 }}
            transition={{
              duration: 0.58,
              delay: i * 0.06,
              ease: AFTER_HOURS_EASE,
            }}
          >
            {word}
          </motion.span>
        </span>
      ))}
    </h1>
  );
}

/** Scroll-scrubbed 42px Section Hero Heading with subtle horizontal drift */
export function ParallaxSectionHeading({
  eyebrow,
  title,
  subtitle,
}: {
  eyebrow: string;
  title: string;
  subtitle?: string;
}) {
  const ref = useRef<HTMLDivElement | null>(null);
  const reducedMotion = useReducedMotion();
  const { scrollYProgress } = useScroll({
    target: ref,
    offset: ['start end', 'end start'],
  });
  const x = useTransform(scrollYProgress, [0, 1], reducedMotion ? [0, 0] : [-12, 12]);
  const opacity = useTransform(scrollYProgress, [0, 0.2, 0.9, 1], [0.35, 1, 1, 0.65]);

  return (
    <motion.div
      ref={ref}
      style={{ opacity }}
      className="flex flex-col gap-2 border-b border-border-subtle pb-5"
    >
      <span className="hero-text-legible font-mono text-[11px] uppercase tracking-[0.2em] text-signal-citron">
        {eyebrow}
      </span>
      <motion.h2
        style={{ x }}
        className="hero-text-legible font-display text-[28px] lg:text-[42px] leading-[32px] lg:leading-[46px] tracking-[-0.3px] lg:tracking-[-0.75px] text-warm-white font-normal"
      >
        {title}
      </motion.h2>
      {subtitle && (
        <p className="hero-text-legible font-body text-[15px] lg:text-[16px] text-dust-grey max-w-2xl">
          {subtitle}
        </p>
      )}
    </motion.div>
  );
}

export function StaggerGroup({
  children,
  className = '',
  delay = 0.06,
  inView = false,
}: {
  children: ReactNode;
  className?: string;
  delay?: number;
  inView?: boolean;
}) {
  return (
    <motion.div
      initial="hidden"
      animate={inView ? undefined : 'visible'}
      whileInView={inView ? 'visible' : undefined}
      viewport={inView ? { once: true, amount: 0.08 } : undefined}
      variants={{
        hidden: {},
        visible: {
          transition: {
            staggerChildren: 0.075,
            delayChildren: delay,
          },
        },
      }}
      className={className}
    >
      {children}
    </motion.div>
  );
}

export function StaggerItem({
  children,
  className = '',
  ...rest
}: HTMLMotionProps<'div'>) {
  return (
    <motion.div
      variants={{
        hidden: { opacity: 0, y: 16 },
        visible: {
          opacity: 1,
          y: 0,
          transition: { duration: 0.42, ease: AFTER_HOURS_EASE },
        },
      }}
      className={className}
      {...rest}
    >
      {children}
    </motion.div>
  );
}

export function TactileButton({
  children,
  className = '',
  disabled,
  ...rest
}: HTMLMotionProps<'button'>) {
  return (
    <motion.button
      whileHover={disabled ? undefined : { y: -1.5 }}
      whileTap={disabled ? undefined : { scale: 0.975 }}
      transition={{ duration: 0.26, ease: AFTER_HOURS_EASE }}
      disabled={disabled}
      className={className}
      {...rest}
    >
      {children}
    </motion.button>
  );
}

export function AnimatedNumber({
  value,
  decimals = 1,
  suffix = '',
  prefix = '',
  className = '',
}: {
  value: number;
  decimals?: number;
  suffix?: string;
  prefix?: string;
  className?: string;
}) {
  const reducedMotion = useReducedMotion();
  const [display, setDisplay] = useState(value);
  const prevRef = useRef(0);

  useEffect(() => {
    if (reducedMotion) {
      setDisplay(value);
      prevRef.current = value;
      return;
    }

    const controls = animate(prevRef.current, value, {
      duration: 0.68,
      ease: AFTER_HOURS_EASE,
      onUpdate: (latest) => setDisplay(latest),
      onComplete: () => {
        prevRef.current = value;
      },
    });

    return () => controls.stop();
  }, [value, reducedMotion]);

  return (
    <span className={`tabular-nums ${className}`}>
      {prefix}
      {display.toFixed(decimals)}
      {suffix}
    </span>
  );
}
