import { useEffect, useRef, useState, type RefObject } from 'react';
import '@/lib/scrollcraft/scrollcraft.js';
import { useReducedMotion } from '@/hooks/useReducedMotion';

interface ScrollCraftInstance {
  layout: () => void;
  read: () => void;
  destroy: () => void;
}

declare global {
  interface Window {
    ScrollCraft?: {
      mount: (root?: HTMLElement | Document) => ScrollCraftInstance;
      reduce: boolean;
      instances: ScrollCraftInstance[];
    };
  }
}

/**
 * Mounts the canonical unmodified ScrollCraft runtime onto the active route root
 * so [data-sc-spotlight], [data-sc-in], and [data-sc-parallax] behave natively
 * and clean up cleanly on route transitions.
 */
export function useScrollcraftEngine(rootRef: RefObject<HTMLElement | null>, routeKey: string) {
  useEffect(() => {
    const el = rootRef.current;
    if (!el || !window.ScrollCraft) return;
    const instance = window.ScrollCraft.mount(el);
    return () => {
      instance.destroy();
    };
  }, [rootRef, routeKey]);
}

/**
 * Lightweight IntersectionObserver hook for Scrollcraft sections.
 * Triggers once without per-frame scroll setState calls.
 */
export function useScrollcraftSection() {
  const ref = useRef<HTMLDivElement | null>(null);
  const reducedMotion = useReducedMotion();
  const [visible, setVisible] = useState<boolean>(reducedMotion);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;

    if (reducedMotion) {
      setVisible(true);
      el.setAttribute('data-sc-visible', 'true');
      return;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            setVisible(true);
            el.setAttribute('data-sc-visible', 'true');
            observer.disconnect();
            break;
          }
        }
      },
      { threshold: 0.05, rootMargin: '0px 0px -16px 0px' },
    );

    observer.observe(el);
    return () => observer.disconnect();
  }, [reducedMotion]);

  return { ref, visible };
}
