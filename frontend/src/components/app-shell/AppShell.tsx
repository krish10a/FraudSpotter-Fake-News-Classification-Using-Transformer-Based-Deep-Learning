import { lazy, Suspense, useRef, useState, type ReactNode } from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { motion, AnimatePresence } from 'motion/react';
import {
  BarChart2,
  FlaskConical,
  Layers,
  Menu,
  PenLine,
  ScanText,
  X,
} from 'lucide-react';
import { fraudSpotterApi } from '@/services/api/client';
import { useWorkspace } from '@/app/ArticleContext';
import { useScrollcraftEngine } from '@/hooks/useScrollcraft';
import { AFTER_HOURS_EASE, ScrollProgressScrubber } from '@/components/animation/MotionPrimitives';
import { CursorFollower } from '@/components/animation/CursorFollower';

const AmbientAtmosphere = lazy(
  () => import('@/components/shaders/AmbientAtmosphere'),
);

const NAV_ITEMS = [
  { to: '/', label: 'Analyze', icon: PenLine, end: true },
  { to: '/explain', label: 'Explain', icon: ScanText, end: false },
  { to: '/insights', label: 'Insights', icon: BarChart2, end: false },
  { to: '/experiments', label: 'Experiments', icon: FlaskConical, end: false },
  { to: '/about', label: 'About', icon: Layers, end: false },
] as const;

const MODEL_LABELS: Record<string, string> = {
  onnx_int8: 'DistilBERT-256 · ONNX INT8',
  onnx_fp32: 'DistilBERT-256 · ONNX FP32',
  pytorch_fp32: 'DistilBERT-256 · PyTorch FP32',
  linear_svm: 'Linear SVM · Word+Char',
  logistic_word_char: 'Logistic Regression · Word+Char',
  naive_bayes: 'Multinomial NB · TF-IDF',
};

export function AppShell({ children }: { children: ReactNode }) {
  const location = useLocation();
  const { modelId } = useWorkspace();
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const mainRef = useRef<HTMLElement | null>(null);
  useScrollcraftEngine(mainRef, location.pathname);

  const healthQuery = useQuery({
    queryKey: ['api-health'],
    queryFn: ({ signal }) => fraudSpotterApi.getHealth(signal),
    retry: 1,
    staleTime: 30_000,
  });

  const modelInfoQuery = useQuery({
    queryKey: ['model-info'],
    queryFn: ({ signal }) => fraudSpotterApi.getModelInfo(signal),
    retry: 1,
    staleTime: 60_000,
  });

  const currentNav =
    NAV_ITEMS.find((item) =>
      item.end ? location.pathname === item.to : location.pathname.startsWith(item.to),
    ) ?? NAV_ITEMS[0];

  const isHealthy = healthQuery.data?.status === 'healthy';
  const isError = healthQuery.isError;
  const backendRuntimeKey = modelInfoQuery.data
    ? modelInfoQuery.data.runtime_backend === 'onnxruntime'
      ? modelInfoQuery.data.runtime_precision === 'int8'
        ? 'onnx_int8'
        : 'onnx_fp32'
      : 'pytorch_fp32'
    : modelId;
  const resolvedKey = modelId === 'onnx_int8' ? backendRuntimeKey : modelId;
  const activeModelText = MODEL_LABELS[resolvedKey] ?? 'DistilBERT-256 · ONNX INT8';

  return (
    <div className="relative min-h-screen bg-carbon-ink text-on-carbon-ink font-body flex flex-col md:flex-row">
      <ScrollProgressScrubber />
      <CursorFollower />
      {/* Lazy-loaded background shader atmosphere */}
      <Suspense fallback={null}>
        <AmbientAtmosphere intensity="calm" />
      </Suspense>

      {/* Desktop Left 72px Fixed Full-Height Navigation Rail */}
      <aside className="hidden md:flex fixed inset-y-0 left-0 w-[72px] shrink-0 bg-deep-charcoal border-r border-border-subtle flex-col items-center justify-between py-5 z-30">
        <div className="flex flex-col items-center gap-8">
          <NavLink
            to="/"
            className="flex flex-col items-center gap-1 group focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-signal-citron rounded px-1"
            aria-label="FraudSpotter After Hours"
          >
            <span className="font-display text-[20px] leading-none text-warm-white tracking-tight">
              FS
            </span>
            <span className="w-3 h-1 bg-signal-citron transition-transform duration-150 group-hover:scale-x-125" />
          </NavLink>

          <nav aria-label="Primary navigation" className="flex flex-col items-center gap-2">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.end}
                  title={item.label}
                  aria-label={item.label}
                  className={({ isActive }) =>
                    `relative w-11 h-11 rounded flex items-center justify-center transition-colors duration-150 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-signal-citron ${
                      isActive
                        ? 'bg-elevated-graphite text-signal-citron border border-border-subtle'
                        : 'text-dust-grey hover:text-warm-white hover:bg-graphite-surface'
                    }`
                  }
                >
                  {({ isActive }) => (
                    <>
                      {isActive && (
                        <motion.span
                          layoutId="rail-active-indicator"
                          transition={{ duration: 0.22, ease: AFTER_HOURS_EASE }}
                          className="absolute -left-3.5 top-2.5 bottom-2.5 w-1 bg-signal-citron"
                        />
                      )}
                      <Icon className="w-4 h-4" strokeWidth={1.5} aria-hidden="true" />
                    </>
                  )}
                </NavLink>
              );
            })}
          </nav>
        </div>

        <div className="flex flex-col items-center gap-3">
          <span className="font-mono text-[11px] text-dust-grey tracking-widest uppercase [writing-mode:vertical-rl] rotate-180 select-none">
            After Hours
          </span>
        </div>
      </aside>

      {/* Mobile Top Bar & Compact Drawer */}
      <div className="md:hidden sticky top-0 z-30 bg-deep-charcoal border-b border-border-subtle px-4 h-[52px] flex items-center justify-between">
        <NavLink to="/" className="flex items-center gap-2">
          <span className="font-display text-[20px] text-warm-white leading-none">FS</span>
          <span className="w-2 h-2 bg-signal-citron" />
          <span className="font-mono text-[11px] uppercase tracking-wider text-dust-grey">
            {currentNav.label}
          </span>
        </NavLink>
        <button
          type="button"
          onClick={() => setMobileNavOpen((prev) => !prev)}
          aria-label="Toggle navigation menu"
          aria-expanded={mobileNavOpen}
          className="w-9 h-9 rounded bg-graphite-surface border border-border-subtle flex items-center justify-center text-warm-white"
        >
          {mobileNavOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
        </button>
      </div>

      <AnimatePresence>
        {mobileNavOpen && (
          <motion.nav
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
            transition={{ duration: 0.2, ease: AFTER_HOURS_EASE }}
            aria-label="Mobile navigation"
            className="md:hidden bg-deep-charcoal border-b border-border-subtle px-4 py-3 flex flex-col gap-1 z-20 overflow-hidden"
          >
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.end}
                  onClick={() => setMobileNavOpen(false)}
                  className={({ isActive }) =>
                    `flex items-center gap-3 px-3 py-2.5 rounded text-[13px] font-medium ${
                      isActive
                        ? 'bg-elevated-graphite text-signal-citron border border-border-subtle'
                        : 'text-dust-grey hover:text-warm-white'
                    }`
                  }
                >
                  <Icon className="w-4 h-4" strokeWidth={1.5} />
                  <span>{item.label}</span>
                </NavLink>
              );
            })}
          </motion.nav>
        )}
      </AnimatePresence>

      {/* Main Workspace Column */}
      <div className="relative z-10 flex-1 min-w-0 flex flex-col min-h-screen md:pl-[72px]">
        {/* Desktop 52px Minimal Workspace Header */}
        <header className="hidden md:flex h-[52px] shrink-0 border-b border-border-subtle px-[36px] items-center justify-between bg-carbon-ink/90">
          <div className="flex items-center gap-3">
            <span className="font-label text-[11px] font-medium uppercase tracking-wider text-dust-grey">
              FraudSpotter
            </span>
            <span className="text-border-subtle">/</span>
            <span className="font-label text-[12px] font-medium text-warm-white">
              {currentNav.label}
            </span>
          </div>

          <div className="flex items-center gap-4">
            <span className="font-mono text-[11px] text-dust-grey">
              Active: <span className="text-warm-white">{activeModelText}</span>
            </span>
            <span className="text-border-subtle">|</span>
            <span
              className="inline-flex items-center gap-1.5 font-mono text-[11px]"
              title={
                isError
                  ? 'FastAPI backend offline'
                  : 'FastAPI inference server status'
              }
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  isHealthy
                    ? 'bg-likely-real'
                    : isError
                      ? 'bg-likely-fake'
                      : 'bg-needs-review'
                }`}
              />
              <span className={isError ? 'text-likely-fake' : 'text-dust-grey'}>
                {isHealthy ? 'API Online' : isError ? 'API Offline' : 'Connecting'}
              </span>
            </span>
          </div>
        </header>

        {/* Main Content Canvas */}
        <main ref={mainRef} className="flex-1 px-4 sm:px-6 lg:px-[36px] py-6 lg:py-[32px] flex flex-col">
          {children}
        </main>
      </div>
    </div>
  );
}
