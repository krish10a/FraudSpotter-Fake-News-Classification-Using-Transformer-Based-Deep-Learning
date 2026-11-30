import { lazy, Suspense, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useMutation } from '@tanstack/react-query';
import { motion, AnimatePresence } from 'motion/react';
import {
  AlertTriangle,
  ArrowRight,
  Cpu,
  FileText,
  GitCompare,
  Loader2,
  ScanText,
  Table2,
} from 'lucide-react';
import { fraudSpotterApi, ApiError } from '@/services/api/client';
import { SAMPLE_ARTICLES } from '@/data/authoritative-metrics';
import { useWorkspace } from '@/app/ArticleContext';
import {
  AFTER_HOURS_EASE,
  AnimatedNumber,
  ParallaxSectionHeading,
  StaggerGroup,
  StaggerItem,
  TactileButton,
  WorkbenchPage,
} from '@/components/animation/MotionPrimitives';
import { ScrollcraftSection } from '@/components/animation/ScrollcraftSection';
import { HeroStage } from '@/components/layout/HeroStage';
import { ProbabilityTrack } from './ProbabilityTrack';
import { BatchCsvPanel } from './BatchCsvPanel';
import type { ModelKey } from '@/types/api';

const SignalFieldShader = lazy(
  () => import('@/components/shaders/SignalFieldShader'),
);

const MODEL_OPTIONS: { value: ModelKey; label: string }[] = [
  { value: 'onnx_int8', label: 'DistilBERT-256 (ONNX INT8)' },
  { value: 'linear_svm', label: 'Linear SVM (Word+Char)' },
  { value: 'logistic_word_char', label: 'Logistic Regression (Word+Char)' },
  { value: 'naive_bayes', label: 'Multinomial Naive Bayes' },
];

const ANALYZE_TELEMETRY = [
  { label: 'Val Accuracy', value: '99.25%' },
  { label: 'Calibrated ECE', value: '0.0048' },
  { label: 'ONNX INT8 Mean', value: '52.65 ms' },
  { label: 'Review Margin', value: '0.45 – 0.55' },
];

export function AnalyzePage() {
  const navigate = useNavigate();
  const {
    title,
    body,
    modelId,
    prediction,
    comparison,
    setTitle,
    setBody,
    setModelId,
    setPrediction,
    setComparison,
    setExplanation,
    resetArticle,
  } = useWorkspace();

  const [mode, setMode] = useState<'single' | 'batch'>('single');
  const [sampleIndex, setSampleIndex] = useState(0);
  const [validationMsg, setValidationMsg] = useState<string | null>(null);

  const trimmed = `${title} ${body}`.trim();
  const wordCount = trimmed ? trimmed.split(/\s+/).length : 0;
  const charCount = (title + body).length;

  const predictMutation = useMutation({
    mutationFn: async () => {
      const [result] = await Promise.all([
        fraudSpotterApi.predict({
          title: title.trim(),
          body: body.trim(),
          model_id: modelId,
        }),
        new Promise((resolve) => setTimeout(resolve, 560)),
      ]);
      return result;
    },
    onSuccess: (data) => {
      setPrediction(data);
      setExplanation(null);
      setValidationMsg(null);
    },
  });

  const compareMutation = useMutation({
    mutationFn: async () => {
      const [result] = await Promise.all([
        fraudSpotterApi.predictCompare({
          title: title.trim(),
          body: body.trim(),
          model_id: modelId,
        }),
        new Promise((resolve) => setTimeout(resolve, 480)),
      ]);
      return result;
    },
    onSuccess: (data) => {
      setComparison(data);
    },
  });

  const handleAnalyze = () => {
    if (!title.trim() && !body.trim()) {
      setValidationMsg('Enter a headline or article body before running analysis.');
      return;
    }
    setValidationMsg(null);
    predictMutation.mutate();
  };

  const handleLoadSample = () => {
    const sample = SAMPLE_ARTICLES[sampleIndex % SAMPLE_ARTICLES.length];
    setSampleIndex((i) => (i + 1) % SAMPLE_ARTICLES.length);
    setTitle(sample.title);
    setBody(sample.body);
    setValidationMsg(null);
    setPrediction(null);
    setComparison(null);
  };

  const shaderTone = !prediction
    ? 'neutral'
    : prediction.decision === 'LIKELY_REAL'
      ? 'real'
      : prediction.decision === 'LIKELY_FAKE'
        ? 'fake'
        : 'review';

  const heroVariant =
    shaderTone === 'real'
      ? 'real'
      : shaderTone === 'fake'
        ? 'coral'
        : shaderTone === 'review'
          ? 'amber'
          : 'citron';

  const heroRightSlot = useMemo(
    () => (
      <div
        role="tablist"
        aria-label="Analysis mode"
        className="inline-flex items-center p-1 rounded bg-graphite-surface/90 border border-border-subtle gap-1"
      >
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'single'}
          onClick={() => setMode('single')}
          className={`relative inline-flex items-center gap-2 px-3 py-1.5 rounded-sm font-label text-[12px] font-medium transition-colors ${
            mode === 'single' ? 'text-warm-white' : 'text-dust-grey hover:text-warm-white'
          }`}
        >
          {mode === 'single' && (
            <motion.span
              layoutId="analyze-mode-tab"
              transition={{ duration: 0.24, ease: AFTER_HOURS_EASE }}
              className="absolute inset-0 rounded-sm bg-elevated-graphite border border-border-subtle"
            />
          )}
          <FileText
            className={`relative z-10 w-3.5 h-3.5 ${mode === 'single' ? 'text-signal-citron' : ''}`}
            strokeWidth={1.5}
          />
          <span className="relative z-10">Single article</span>
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={mode === 'batch'}
          onClick={() => setMode('batch')}
          className={`relative inline-flex items-center gap-2 px-3 py-1.5 rounded-sm font-label text-[12px] font-medium transition-colors ${
            mode === 'batch' ? 'text-warm-white' : 'text-dust-grey hover:text-warm-white'
          }`}
        >
          {mode === 'batch' && (
            <motion.span
              layoutId="analyze-mode-tab"
              transition={{ duration: 0.24, ease: AFTER_HOURS_EASE }}
              className="absolute inset-0 rounded-sm bg-elevated-graphite border border-border-subtle"
            />
          )}
          <Table2
            className={`relative z-10 w-3.5 h-3.5 ${mode === 'batch' ? 'text-signal-citron' : ''}`}
            strokeWidth={1.5}
          />
          <span className="relative z-10">Batch CSV</span>
        </button>
      </div>
    ),
    [mode],
  );

  return (
    <WorkbenchPage className="flex-1 flex flex-col gap-10 pb-12">
      {/* ACT 1: Monumental 72px Shader-Backed Hero Stage (memoized against typing) */}
      <HeroStage
        eyebrow="After Hours · Live Classification Stage"
        title={
          mode === 'single'
            ? 'Dissect Every Headline & Linguistic Signal'
            : 'Process Editorial Queues at Scale'
        }
        subtitle={
          mode === 'single'
            ? 'Submit any article to evaluate calibrated fake-news probability via ONNX INT8 DistilBERT-256, temperature scaling (T = 1.2715), and four-model consensus.'
            : 'Upload multi-record CSV feeds for bounded fast-path CPU batch inference with instant one-click transition into token-level explainability.'
        }
        variant={heroVariant}
        shaderKind="analyze"
        targetId="analyze-workbench"
        actionLabel={mode === 'single' ? 'Open manuscript editor' : 'Open batch queue'}
        telemetry={ANALYZE_TELEMETRY}
        rightSlot={heroRightSlot}
      />

      {/* ACT 2: Interactive Workbench */}
      <ScrollcraftSection id="analyze-workbench" className="flex flex-col gap-6">
        <AnimatePresence mode="wait">
          {mode === 'batch' ? (
            <motion.div
              key="batch-panel"
              initial={{ opacity: 0, y: 14, scale: 0.99 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.28, ease: AFTER_HOURS_EASE }}
              className="flex-1 flex flex-col"
            >
              <BatchCsvPanel />
            </motion.div>
          ) : (
            <motion.div
              key="single-panel"
              initial={{ opacity: 0, y: 14, scale: 0.99 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.28, ease: AFTER_HOURS_EASE }}
              className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch"
            >
              {/* Left (~60%): Dark After Hours Manuscript Editor */}
              <section className="lg:col-span-7 flex flex-col gap-4">
                <div className="relative flex-1 bg-graphite-surface/95 text-warm-white border border-border-subtle rounded-md flex flex-col overflow-hidden focus-within:ring-1 focus-within:ring-signal-citron">
                  {predictMutation.isPending && (
                    <motion.div
                      aria-hidden="true"
                      initial={{ top: '0%' }}
                      animate={{ top: ['0%', '100%', '0%'] }}
                      transition={{ duration: 1.8, repeat: Infinity, ease: 'easeInOut' }}
                      className="pointer-events-none absolute left-0 right-0 h-[2px] bg-[#C5D96D] z-20"
                    />
                  )}

                  {/* Manuscript Top Metadata Strip */}
                  <div className="px-6 lg:px-8 py-3 border-b border-border-subtle bg-elevated-graphite flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono text-[11px] uppercase tracking-wider text-dust-grey">
                      Editorial Manuscript
                    </span>
                    <div className="flex items-center gap-3">
                      <button
                        type="button"
                        onClick={handleLoadSample}
                        className="font-label text-[12px] font-medium text-signal-citron hover:underline focus-visible:outline-none"
                      >
                        Load sample article
                      </button>
                      <span className="text-border-subtle">|</span>
                      <button
                        type="button"
                        onClick={resetArticle}
                        className="font-label text-[12px] font-medium text-dust-grey hover:text-warm-white focus-visible:outline-none"
                      >
                        Clear
                      </button>
                    </div>
                  </div>

                  {/* Manuscript Inputs */}
                  <div className="p-6 lg:p-8 flex-1 flex flex-col gap-4">
                    <div>
                      <label htmlFor="article-headline" className="sr-only">
                        Article headline
                      </label>
                      <input
                        id="article-headline"
                        type="text"
                        value={title}
                        onChange={(e) => {
                          setTitle(e.target.value);
                          if (validationMsg) setValidationMsg(null);
                        }}
                        placeholder="Enter article headline..."
                        className="w-full bg-transparent border-0 border-b border-border-subtle pb-3 px-0 font-display text-[30px] leading-[38px] tracking-[-0.3px] text-warm-white placeholder:text-muted-grey focus:outline-none focus:border-signal-citron"
                      />
                    </div>
                    <div className="flex-1 flex flex-col">
                      <label htmlFor="article-body" className="sr-only">
                        Article body
                      </label>
                      <textarea
                        id="article-body"
                        value={body}
                        onChange={(e) => {
                          setBody(e.target.value);
                          if (validationMsg) setValidationMsg(null);
                        }}
                        placeholder="Paste or type the full news article body here. Long-form text is truncated at 256 tokens during DistilBERT inference..."
                        className="w-full flex-1 min-h-[340px] lg:min-h-[420px] resize-none bg-transparent border-0 p-0 font-body text-[15px] leading-[24px] text-warm-white placeholder:text-muted-grey focus:outline-none"
                      />
                    </div>
                  </div>

                  {/* Manuscript Footer */}
                  <div className="px-6 lg:px-8 py-3 border-t border-border-subtle bg-elevated-graphite flex items-center justify-between">
                    <span className="font-mono text-[11px] text-dust-grey tabular-nums">
                      {wordCount} words · {charCount} chars
                    </span>
                    <span className="font-mono text-[11px] text-dust-grey">
                      Max sequence: 256 tokens
                    </span>
                  </div>
                </div>

                {validationMsg && (
                  <div className="px-4 py-2.5 rounded bg-needs-review-bg border border-needs-review/40 text-needs-review font-body text-[13px]">
                    {validationMsg}
                  </div>
                )}

                {/* Primary Action Row */}
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-2.5">
                    <Cpu className="w-4 h-4 text-dust-grey shrink-0" strokeWidth={1.5} />
                    <label htmlFor="model-select" className="sr-only">
                      Select model
                    </label>
                    <select
                      id="model-select"
                      value={modelId}
                      onChange={(e) => setModelId(e.target.value as ModelKey)}
                      className="h-9 rounded bg-graphite-surface border border-border-subtle px-3 font-mono text-[12px] text-warm-white focus:outline-none focus:ring-1 focus:ring-signal-citron"
                    >
                      {MODEL_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="flex items-center gap-2.5">
                    <TactileButton
                      type="button"
                      disabled={compareMutation.isPending || (!title.trim() && !body.trim())}
                      onClick={() => compareMutation.mutate()}
                      className="inline-flex items-center justify-center gap-2 h-10 px-4 rounded bg-elevated-graphite text-warm-white border border-border-subtle font-label text-[12px] font-medium hover:bg-graphite-surface disabled:opacity-45 disabled:cursor-not-allowed"
                    >
                      {compareMutation.isPending ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <GitCompare className="w-3.5 h-3.5" strokeWidth={1.5} />
                      )}
                      <span>Compare 4 models</span>
                    </TactileButton>

                    <TactileButton
                      type="button"
                      disabled={predictMutation.isPending}
                      onClick={handleAnalyze}
                      style={{ color: '#171A17' }}
                      className="inline-flex items-center justify-center gap-2 h-10 px-5 rounded bg-signal-citron text-on-signal-citron font-label text-[12px] font-medium hover:opacity-90 disabled:bg-elevated-graphite disabled:text-dust-grey disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-signal-citron"
                    >
                      {predictMutation.isPending ? (
                        <Loader2 className="w-4 h-4 animate-spin" />
                      ) : (
                        <ArrowRight className="w-4 h-4" strokeWidth={1.5} />
                      )}
                      <span>{predictMutation.isPending ? 'Analyzing...' : 'Analyze article'}</span>
                    </TactileButton>
                  </div>
                </div>
              </section>

              {/* Right (~40%): Analysis Context / Result Panel */}
              <aside className="relative lg:col-span-5 bg-graphite-surface border border-border-subtle rounded-md p-6 lg:p-8 flex flex-col justify-between overflow-hidden">
                <Suspense fallback={null}>
                  <SignalFieldShader
                    active={predictMutation.isPending}
                    tone={shaderTone}
                  />
                </Suspense>

                <div className="relative z-10 flex flex-col gap-6 flex-1">
                  {predictMutation.isPending ? (
                    <div className="flex flex-col gap-5 my-auto py-8">
                      <div className="flex items-center gap-3">
                        <span className="w-2.5 h-2.5 rounded-full bg-signal-citron animate-pulse" />
                        <span className="font-mono text-[11px] uppercase tracking-wider text-signal-citron">
                          Signal Processing · {modelId}
                        </span>
                      </div>
                      <h2 className="font-title text-[20px] font-medium text-warm-white">
                        Running calibrated inference
                      </h2>
                      <p className="font-body text-[14px] text-dust-grey">
                        Tokenizing manuscript, computing logits, and applying temperature scaling (T = 1.2715)...
                      </p>
                      <div className="h-1.5 w-full bg-carbon-ink rounded-full overflow-hidden">
                        <motion.div
                          className="h-full w-1/3 bg-signal-citron"
                          animate={{ x: ['-100%', '300%'] }}
                          transition={{ duration: 1.0, repeat: Infinity, ease: 'easeInOut' }}
                        />
                      </div>
                    </div>
                  ) : predictMutation.isError ? (
                    <div className="flex flex-col gap-4">
                      <div className="border-b border-border-subtle pb-4">
                        <span className="font-mono text-[11px] uppercase tracking-wider text-likely-fake">
                          Connection Error
                        </span>
                        <h2 className="font-title text-[20px] font-medium text-warm-white mt-1">
                          Inference request failed
                        </h2>
                      </div>
                      <div className="p-4 rounded bg-likely-fake-bg border border-likely-fake/40 text-likely-fake font-body text-[13px]">
                        {predictMutation.error instanceof ApiError
                          ? predictMutation.error.message
                          : 'Unable to reach FraudSpotter FastAPI backend.'}
                      </div>
                      <TactileButton
                        type="button"
                        onClick={handleAnalyze}
                        className="self-start h-9 px-4 rounded bg-elevated-graphite border border-border-subtle text-warm-white font-label text-[12px]"
                      >
                        Retry request
                      </TactileButton>
                    </div>
                  ) : prediction ? (
                    <motion.div
                      key={`${prediction.model_key}-${prediction.fake_probability}`}
                      initial={{ opacity: 0, y: 14, scale: 0.98 }}
                      animate={{ opacity: 1, y: 0, scale: 1 }}
                      transition={{ duration: 0.36, ease: AFTER_HOURS_EASE }}
                      className="flex flex-col gap-6"
                    >
                      <div className="flex items-center justify-between border-b border-border-subtle pb-4">
                        <span className="font-mono text-[11px] uppercase tracking-wider text-dust-grey">
                          Classification Finding
                        </span>
                        <span className="px-2 py-0.5 rounded-sm bg-elevated-graphite border border-border-subtle font-mono text-[11px] text-dust-grey tabular-nums">
                          {prediction.inference_latency_ms.toFixed(1)} ms
                        </span>
                      </div>

                      <div className="flex items-baseline justify-between gap-4">
                        <div>
                          <div
                            className={`inline-flex items-center gap-2 px-2.5 py-1 rounded border ${
                              prediction.decision === 'LIKELY_REAL'
                                ? 'bg-likely-real-bg border-likely-real/30 text-likely-real'
                                : prediction.decision === 'LIKELY_FAKE'
                                  ? 'bg-likely-fake-bg border-likely-fake/30 text-likely-fake'
                                  : 'bg-needs-review-bg border-needs-review/30 text-needs-review'
                            }`}
                          >
                            <span
                              className={`w-2 h-2 rounded-full ${
                                prediction.decision === 'LIKELY_REAL'
                                  ? 'bg-likely-real'
                                  : prediction.decision === 'LIKELY_FAKE'
                                    ? 'bg-likely-fake'
                                    : 'bg-needs-review'
                              }`}
                            />
                            <span className="font-mono text-[14px] font-medium tracking-wide">
                              {prediction.decision}
                            </span>
                          </div>
                          <p className="font-body text-[13px] text-dust-grey mt-2">
                            {prediction.decision === 'NEEDS_REVIEW'
                              ? 'Falls within the uncertain editorial review band'
                              : prediction.decision === 'LIKELY_REAL'
                                ? 'Consistent with grounded reporting patterns'
                                : 'Exhibits linguistic markers correlated with synthetic or deceptive copy'}
                          </p>
                        </div>

                        <div className="text-right shrink-0">
                          <span className="block font-label text-[11px] text-dust-grey uppercase tracking-wider">
                            P(FAKE)
                          </span>
                          <AnimatedNumber
                            value={prediction.fake_probability * 100}
                            decimals={1}
                            suffix="%"
                            className={`font-mono text-[32px] leading-[36px] tracking-[-0.5px] font-medium ${
                              prediction.decision === 'LIKELY_REAL'
                                ? 'text-likely-real'
                                : prediction.decision === 'LIKELY_FAKE'
                                  ? 'text-likely-fake'
                                  : 'text-needs-review'
                            }`}
                          />
                        </div>
                      </div>

                      <ProbabilityTrack
                        fakeProbability={prediction.fake_probability}
                        decision={prediction.decision}
                      />

                      {prediction.checkpoint_warning && (
                        <div className="flex items-start gap-2.5 p-3 rounded bg-needs-review-bg border border-needs-review/30 text-needs-review text-[12px]">
                          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                          <span>{prediction.checkpoint_warning}</span>
                        </div>
                      )}

                      <div className="divide-y divide-border-subtle border-y border-border-subtle">
                        <div className="py-3 flex items-center justify-between">
                          <span className="font-body text-[13px] text-dust-grey">
                            Calibrated fake probability
                          </span>
                          <span className="font-mono text-[12px] text-warm-white tabular-nums">
                            {prediction.fake_probability.toFixed(4)}
                          </span>
                        </div>
                        <div className="py-3 flex items-center justify-between">
                          <span className="font-body text-[13px] text-dust-grey">
                            Decision boundary / review band
                          </span>
                          <span className="font-mono text-[12px] text-warm-white tabular-nums">
                            0.50 (0.45 – 0.55)
                          </span>
                        </div>
                        <div className="py-3 flex items-center justify-between">
                          <span className="font-body text-[13px] text-dust-grey">
                            Model &amp; runtime
                          </span>
                          <span className="font-mono text-[12px] text-dust-grey tabular-nums">
                            {prediction.model_name} · {prediction.runtime}
                          </span>
                        </div>
                      </div>

                      <div className="flex items-center gap-3 pt-1">
                        <TactileButton
                          type="button"
                          onClick={() => navigate('/explain')}
                          style={{ color: '#171A17' }}
                          className="flex-1 inline-flex items-center justify-center gap-2 h-10 px-4 rounded bg-signal-citron text-on-signal-citron font-label text-[12px] font-medium hover:opacity-90"
                        >
                          <ScanText className="w-4 h-4" strokeWidth={1.5} />
                          <span>Explore explanation</span>
                        </TactileButton>

                        <TactileButton
                          type="button"
                          onClick={resetArticle}
                          className="inline-flex items-center justify-center gap-2 h-10 px-4 rounded bg-elevated-graphite text-warm-white border border-border-subtle font-label text-[12px] font-medium hover:bg-carbon-ink"
                        >
                          New analysis
                        </TactileButton>
                      </div>
                    </motion.div>
                  ) : (
                    <div className="flex flex-col gap-6">
                      <div className="border-b border-border-subtle pb-4">
                        <span className="font-mono text-[11px] uppercase tracking-wider text-dust-grey">
                          Classification Output
                        </span>
                        <h2 className="font-title text-[20px] font-medium text-warm-white mt-1">
                          Awaiting article input
                        </h2>
                      </div>

                      <p className="font-body text-[14px] text-dust-grey">
                        Submit a headline and body to compute a calibrated fake-news probability,
                        inspect its decision-band placement, and explore token-level attributions.
                      </p>

                      <div className="flex flex-col gap-3 pt-2">
                        <span className="font-label text-[11px] uppercase tracking-wider text-dust-grey">
                          Decision Policy
                        </span>
                        <div className="divide-y divide-border-subtle border border-border-subtle rounded bg-carbon-ink">
                          <div className="px-4 py-3 flex items-center justify-between">
                            <div className="flex items-center gap-2.5">
                              <span className="w-2 h-2 rounded-full bg-likely-real" />
                              <span className="font-mono text-[12px] text-likely-real">
                                LIKELY_REAL
                              </span>
                            </div>
                            <span className="font-mono text-[11px] text-dust-grey tabular-nums">
                              P(FAKE) ≤ 0.45
                            </span>
                          </div>

                          <div className="px-4 py-3 flex items-center justify-between">
                            <div className="flex items-center gap-2.5">
                              <span className="w-2 h-2 rounded-full bg-needs-review" />
                              <span className="font-mono text-[12px] text-needs-review">
                                NEEDS_REVIEW
                              </span>
                            </div>
                            <span className="font-mono text-[11px] text-dust-grey tabular-nums">
                              0.45 &lt; P(FAKE) &lt; 0.55
                            </span>
                          </div>

                          <div className="px-4 py-3 flex items-center justify-between">
                            <div className="flex items-center gap-2.5">
                              <span className="w-2 h-2 rounded-full bg-likely-fake" />
                              <span className="font-mono text-[12px] text-likely-fake">
                                LIKELY_FAKE
                              </span>
                            </div>
                            <span className="font-mono text-[11px] text-dust-grey tabular-nums">
                              P(FAKE) ≥ 0.55
                            </span>
                          </div>
                        </div>
                      </div>
                    </div>
                  )}

                  {comparison && (
                    <StaggerGroup className="mt-4 pt-4 border-t border-border-subtle flex flex-col gap-2">
                      <div className="flex items-center justify-between">
                        <span className="font-mono text-[11px] uppercase tracking-wider text-dust-grey">
                          4-Model Consensus
                        </span>
                        <span className="font-mono text-[11px] text-signal-citron">
                          {comparison.trained_consensus_class} ({comparison.fake_votes}F /{' '}
                          {comparison.real_votes}R)
                        </span>
                      </div>
                      <div className="grid grid-cols-2 gap-2">
                        {comparison.models.map((m) => (
                          <StaggerItem
                            key={m.model_key}
                            className="p-2.5 rounded bg-carbon-ink border border-border-subtle flex items-center justify-between"
                          >
                            <span className="font-body text-[11px] text-dust-grey truncate pr-2">
                              {m.display_name}
                            </span>
                            <span
                              className={`font-mono text-[11px] tabular-nums ${
                                m.predicted_class === 'FAKE'
                                  ? 'text-likely-fake'
                                  : 'text-likely-real'
                              }`}
                            >
                              {(m.fake_probability * 100).toFixed(0)}%
                            </span>
                          </StaggerItem>
                        ))}
                      </div>
                    </StaggerGroup>
                  )}
                </div>

                <div className="relative z-10 pt-4 border-t border-border-subtle mt-6">
                  <p className="font-body text-[12px] text-dust-grey">
                    Classification reflects learned text patterns. It is not independent factual
                    verification.
                  </p>
                </div>
              </aside>
            </motion.div>
          )}
        </AnimatePresence>
      </ScrollcraftSection>

      {/* ACT 3: Scroll-Driven Calibration & Cross-Workspace Hero Band */}
      <ScrollcraftSection className="flex flex-col gap-6 pt-4">
        <ParallaxSectionHeading
          eyebrow="Three-Tier Calibration Policy"
          title="Decision Routing Beyond Raw Softmax"
          subtitle="Borderline outputs between 0.45 and 0.55 route automatically to editorial review rather than forcing brittle binary calls."
        />

        <StaggerGroup inView className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <StaggerItem>
            <motion.div
              data-sc-spotlight=""
              whileHover={{ y: -3 }}
              transition={{ duration: 0.26, ease: AFTER_HOURS_EASE }}
              className="h-full bg-graphite-surface border border-border-subtle rounded-md p-6 flex flex-col gap-3"
            >
              <span className="font-mono text-[11px] text-likely-real uppercase tracking-wider">
                Zone 01 · P(FAKE) ≤ 0.45
              </span>
              <h3 className="font-display text-[28px] leading-[32px] text-warm-white">
                Likely Real
              </h3>
              <p className="font-body text-[13px] text-dust-grey">
                Stylistic structure and lexical distributions match verified reporting corpus
                characteristics with calibrated confidence.
              </p>
            </motion.div>
          </StaggerItem>

          <StaggerItem>
            <motion.div
              data-sc-spotlight=""
              whileHover={{ y: -3 }}
              transition={{ duration: 0.26, ease: AFTER_HOURS_EASE }}
              className="h-full bg-graphite-surface border border-needs-review/40 rounded-md p-6 flex flex-col gap-3"
            >
              <span className="font-mono text-[11px] text-needs-review uppercase tracking-wider">
                Zone 02 · 0.45 &lt; P(FAKE) &lt; 0.55
              </span>
              <h3 className="font-display text-[28px] leading-[32px] text-warm-white">
                Needs Review
              </h3>
              <p className="font-body text-[13px] text-dust-grey">
                Ambiguous or mixed-register articles inside the 10% uncertainty band require
                human verification before escalation.
              </p>
            </motion.div>
          </StaggerItem>

          <StaggerItem>
            <motion.div
              data-sc-spotlight=""
              whileHover={{ y: -3 }}
              transition={{ duration: 0.26, ease: AFTER_HOURS_EASE }}
              className="h-full bg-graphite-surface border border-border-subtle rounded-md p-6 flex flex-col gap-3"
            >
              <span className="font-mono text-[11px] text-likely-fake uppercase tracking-wider">
                Zone 03 · P(FAKE) ≥ 0.55
              </span>
              <h3 className="font-display text-[28px] leading-[32px] text-warm-white">
                Likely Fake
              </h3>
              <p className="font-body text-[13px] text-dust-grey">
                High calibrated probability triggers immediate downstream token-level attribution
                inspection in the Explainability studio.
              </p>
            </motion.div>
          </StaggerItem>
        </StaggerGroup>
      </ScrollcraftSection>
    </WorkbenchPage>
  );
}
