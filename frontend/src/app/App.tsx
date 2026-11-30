import { lazy, Suspense, useEffect } from 'react';
import { BrowserRouter, Navigate, Route, Routes, useLocation } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MotionConfig } from 'motion/react';
import { WorkspaceProvider } from '@/app/ArticleContext';
import { AppShell } from '@/components/app-shell/AppShell';
import { AnalyzePage } from '@/features/analyze/AnalyzePage';
import { ExplainPage } from '@/features/explainability/ExplainPage';

const InsightsPage = lazy(() =>
  import('@/features/insights/InsightsPage').then((m) => ({
    default: m.InsightsPage,
  })),
);
const ExperimentsPage = lazy(() =>
  import('@/features/experiments/ExperimentsPage').then((m) => ({
    default: m.ExperimentsPage,
  })),
);
const AboutPage = lazy(() =>
  import('@/features/about/AboutPage').then((m) => ({
    default: m.AboutPage,
  })),
);

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      retry: 1,
    },
  },
});

function RouteFallback() {
  return (
    <div className="flex-1 flex items-center justify-center py-16">
      <span className="font-mono text-[12px] text-dust-grey">Loading workspace...</span>
    </div>
  );
}

function AnimatedRoutes() {
  const location = useLocation();

  useEffect(() => {
    if ('scrollRestoration' in window.history) {
      window.history.scrollRestoration = 'manual';
    }
    window.scrollTo({ top: 0, left: 0, behavior: 'auto' });
  }, [location.pathname]);

  return (
    <Suspense fallback={<RouteFallback />}>
      <Routes location={location} key={location.pathname}>
        <Route path="/" element={<AnalyzePage />} />
        <Route path="/explain" element={<ExplainPage />} />
        <Route path="/insights" element={<InsightsPage />} />
        <Route path="/experiments" element={<ExperimentsPage />} />
        <Route path="/about" element={<AboutPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Suspense>
  );
}

export function App() {
  return (
    <MotionConfig reducedMotion="user">
      <QueryClientProvider client={queryClient}>
        <WorkspaceProvider>
          <BrowserRouter>
            <AppShell>
              <AnimatedRoutes />
            </AppShell>
          </BrowserRouter>
        </WorkspaceProvider>
      </QueryClientProvider>
    </MotionConfig>
  );
}

export default App;
