import { useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useMutation } from '@tanstack/react-query';
import { motion, AnimatePresence } from 'motion/react';
import { AlertCircle, ArrowLeft, Loader2, Sparkles } from 'lucide-react';
import { fraudSpotterApi, ApiError } from '@/services/api/client';
import { SAMPLE_ARTICLES } from '@/data/authoritative-metrics';
import { useWorkspace } from '@/app/ArticleContext';
import {
  AFTER_HOURS_EASE,
  ParallaxSectionHeading,
  TactileButton,
  WorkbenchPage,
} from '@/components/animation/MotionPrimitives';
import { ScrollcraftSection } from '@/components/animation/ScrollcraftSection';
import { HeroStage } from '@/components/layout/HeroStage';
import type { ExplanationMethod, TokenAttribution } from '@/types/api';

const METHOD_META: Record<
  'integrated_gradients' | 'lime' | 'classical_weights',
  { label: string; desc: string }
> = {
  integrated_gradients: {
    label: 'Integrated Gradients',
    desc: 'Attributes the prediction score to input tokens by integrating gradients along a straight path from a neutral baseline.',
  },
  lime: {
    label: 'LIME',
    desc: 'Estimates local token importance by fitting a sparse linear surrogate around perturbed variations of this article.',
  },
  classical_weights: {
    label: 'Classical Weights',
    desc: 'Inspects exact TF-IDF feature weights for the selected classical linear or Naive Bayes model.',
  },
};

export function ExplainPage() {
  const navigate = useNavigate();
  const {
    title,
    body,
    modelId,
    explanation,
    explainMethod,
    nSteps,
    setTitle,
    setBody,
    setExplanation,
    setExplainMethod,
    setNSteps,
  } = useWorkspace();

  const isClassical =
    modelId === 'linear_svm' ||
    modelId === 'logistic_word_char' ||
    modelId === 'naive_bayes';

  const activeMethod: 'integrated_gradients' | 'lime' | 'classical_weights' =
    isClassical
      ? 'classical_weights'
      : explainMethod === 'lime'
        ? 'lime'
        : 'integrated_gradients';

  const [selectedToken, setSelectedToken] = useState<TokenAttribution | null>(null);
  const [hoveredToken, setHoveredToken] = useState<TokenAttribution | null>(null);

  const explainMutation = useMutation({
    mutationFn: (vars: {
      method: ExplanationMethod;
      t: string;
      b: string;
      steps: number;
    }) =>
      fraudSpotterApi.explain(vars.method, {
        title: vars.t,
        body: vars.b,
        top_k: 12,
        model_id: modelId,
        n_steps: vars.steps,
      }),
    onSuccess: (data) => {
      setExplanation(data);
      const first =
        data.top_fake_pushing_tokens[0] ?? data.top_real_pushing_tokens[0] ?? null;
      setSelectedToken(first);
    },
  });

  const hasArticle = Boolean(title.trim() || body.trim());

  useEffect(() => {
    if (hasArticle && !explanation && !explainMutation.isPending && !explainMutation.isError) {
      explainMutation.mutate({
        method: activeMethod,
        t: title.trim(),
        b: body.trim(),
        steps: nSteps,
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleMethodSwitch = (
    next: 'integrated_gradients' | 'lime' | 'classical_weights',
  ) => {
    setExplainMethod(next);
    if (hasArticle) {
      explainMutation.mutate({
        method: next,
        t: title.trim(),
        b: body.trim(),
        steps: nSteps,
      });
    }
  };

  const handleLoadDemoAndExplain = () => {
    const sample = SAMPLE_ARTICLES[0];
    setTitle(sample.title);
    setBody(sample.body);
    explainMutation.mutate({
      method: activeMethod,
      t: sample.title,
      b: sample.body,
      steps: nSteps,
    });
  };

  const topTokens = useMemo(() => {
    if (!explanation) return [];
    const combined = [
      ...explanation.top_fake_pushing_tokens,
      ...explanation.top_real_pushing_tokens,
    ];
    return combined
      .sort((a, b) => Math.abs(b.attribution) - Math.abs(a.attribution))
      .slice(0, 8);
  }, [explanation]);

  const maxAbsAttr = useMemo(() => {
    if (topTokens.length === 0) return 1;
    return Math.max(...topTokens.map((t) => Math.abs(t.attribution)), 1e-6);
  }, [topTokens]);

  const inspected = hoveredToken ?? selectedToken;

  const badgeTone = !explanation
    ? 'bg-elevated-graphite border-border-subtle text-dust-grey'
    : explanation.decision === 'LIKELY_REAL'
      ? 'bg-likely-real-bg border-likely-real/30 text-likely-real'
      : explanation.decision === 'LIKELY_FAKE'
        ? 'bg-likely-fake-bg border-likely-fake/30 text-likely-fake'
        : 'bg-needs-review-bg border-needs-review/30 text-needs-review';

  return (
    <WorkbenchPage className="flex-1 flex flex-col gap-10 pb-12">
      {/* ACT 1: 72px Explainability Hero Stage */}
      <HeroStage
        eyebrow="Token-Level Attribution Studio"
        title="Trace Inside the Decision Boundary"
        subtitle="Audit exactly which headline phrases and body tokens shift calibrated probability via Captum Integrated Gradients or sparse LIME surrogates."
        variant={
          explanation?.decision === 'LIKELY_REAL'
            ? 'real'
            : explanation?.decision === 'LIKELY_FAKE'
              ? 'coral'
              : 'amber'
        }
        shaderKind="explain"
        targetId="explain-workbench"
        actionLabel="Inspect attribution canvas"
        telemetry={[
          { label: 'Active Engine', value: METHOD_META[activeMethod].label },
          {
            label: 'Quadrature Steps',
            value: activeMethod === 'integrated_gradients' ? String(nSteps) : 'Surrogate',
          },
          {
            label: 'Compute Latency',
            value: explanation ? `${explanation.explanation_latency_ms.toFixed(0)} ms` : 'Pending',
          },
        ]}
        rightSlot={
          <div className="flex flex-wrap items-center gap-3">
            {explanation && (
              <div className={`inline-flex items-center gap-2 px-3 py-1.5 rounded border ${badgeTone}`}>
                <span className="w-2 h-2 rounded-full bg-current" />
                <span className="font-mono text-[12px] tabular-nums">
                  {explanation.decision} · {(explanation.fake_probability * 100).toFixed(1)}%
                </span>
              </div>
            )}

            <button
              type="button"
              onClick={() => navigate('/')}
              className="inline-flex items-center gap-1.5 h-9 px-3 rounded bg-graphite-surface border border-border-subtle font-label text-[12px] text-dust-grey hover:text-warm-white transition-colors"
            >
              <ArrowLeft className="w-3.5 h-3.5" strokeWidth={1.5} />
              <span>Back to Analyze</span>
            </button>
          </div>
        }
      />

      {/* ACT 2: Three-Zone Reading + Attribution Studio */}
      <ScrollcraftSection id="explain-workbench" className="flex flex-col gap-6">
        {!hasArticle ? (
          <div className="bg-graphite-surface border border-border-subtle rounded-md p-10 flex flex-col items-center justify-center text-center gap-4">
            <h2 className="font-title text-[20px] font-medium text-warm-white">
              No article loaded for explanation
            </h2>
            <p className="font-body text-[14px] text-dust-grey max-w-md">
              Submit an article in Analyze first, or load a real sample manuscript here to run live
              token-level attribution via FastAPI.
            </p>
            <div className="flex items-center gap-3 pt-2">
              <TactileButton
                type="button"
                onClick={handleLoadDemoAndExplain}
                style={{ color: '#171A17' }}
                className="inline-flex items-center gap-2 h-10 px-5 rounded bg-signal-citron text-on-signal-citron font-label text-[12px] font-medium"
              >
                <Sparkles className="w-4 h-4" />
                <span>Load sample &amp; explain</span>
              </TactileButton>
              <button
                type="button"
                onClick={() => navigate('/')}
                className="h-10 px-4 rounded bg-elevated-graphite border border-border-subtle text-warm-white font-label text-[12px]"
              >
                Go to Analyze
              </button>
            </div>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch flex-1">
            {/* Zone A: Article Reading Surface (58%) */}
            <section className="lg:col-span-7 bg-graphite-surface/95 text-warm-white border border-border-subtle rounded-md flex flex-col overflow-hidden">
              <div className="px-6 lg:px-8 py-3 border-b border-border-subtle bg-elevated-graphite flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono text-[11px] uppercase tracking-wider text-dust-grey">
                  Annotated Reading Surface
                </span>
                <div className="flex items-center gap-4 font-mono text-[11px] text-dust-grey">
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-sm bg-attr-fake-tint border border-likely-fake/50" />
                    Towards FAKE
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-sm bg-attr-real-tint border border-likely-real/50" />
                    Towards REAL
                  </span>
                </div>
              </div>

              <article className="p-6 lg:p-8 flex-1 flex flex-col gap-4">
                {explainMutation.isPending ? (
                  <div className="flex-1 flex flex-col items-center justify-center py-16 gap-3 text-dust-grey">
                    <Loader2 className="w-5 h-5 animate-spin text-signal-citron" />
                    <p className="font-body text-[14px]">
                      Computing {METHOD_META[activeMethod].label} token attributions...
                    </p>
                  </div>
                ) : explainMutation.isError ? (
                  <div className="p-4 rounded bg-likely-fake-bg border border-likely-fake/40 text-likely-fake flex items-center gap-2.5 text-[13px]">
                    <AlertCircle className="w-4 h-4 shrink-0" />
                    <span>
                      {explainMutation.error instanceof ApiError
                        ? explainMutation.error.message
                        : 'Failed to generate token explanation.'}
                    </span>
                  </div>
                ) : (
                  <>
                    {title && (
                      <h2 className="font-display text-[30px] leading-[38px] tracking-[-0.3px] text-warm-white border-b border-border-subtle pb-3 flex flex-wrap gap-x-1.5 gap-y-1">
                        {explanation && explanation.headline_attributions.length > 0
                          ? explanation.headline_attributions.map((tok, i) => (
                              <TokenSpan
                                key={`h-${i}-${tok.token}`}
                                token={tok}
                                maxAbs={maxAbsAttr}
                                isSelected={selectedToken?.token === tok.token}
                                onHover={setHoveredToken}
                                onSelect={setSelectedToken}
                              />
                            ))
                          : title}
                      </h2>
                    )}

                    <div className="font-body text-[15px] leading-[26px] text-warm-white max-w-prose flex flex-wrap gap-x-1.5 gap-y-1.5 items-baseline">
                      {explanation && explanation.body_attributions.length > 0 ? (
                        explanation.body_attributions.map((tok, i) => (
                          <TokenSpan
                            key={`b-${i}-${tok.token}`}
                            token={tok}
                            maxAbs={maxAbsAttr}
                            isSelected={selectedToken?.token === tok.token}
                            onHover={setHoveredToken}
                            onSelect={setSelectedToken}
                          />
                        ))
                      ) : (
                        <p className="whitespace-pre-wrap">{body}</p>
                      )}
                    </div>
                  </>
                )}
              </article>
            </section>

            {/* Zone B: Attribution Analysis (27%) */}
            <section className="lg:col-span-3 bg-graphite-surface border border-border-subtle rounded-md p-6 flex flex-col justify-between">
              <div className="flex flex-col gap-4">
                <div className="border-b border-border-subtle pb-3">
                  <span className="font-mono text-[11px] uppercase tracking-wider text-dust-grey">
                    Attribution Analysis
                  </span>
                  <h2 className="font-title text-[16px] font-medium text-warm-white mt-1">
                    {METHOD_META[activeMethod].label}
                  </h2>
                </div>

                <div className="flex flex-col gap-1">
                  <span className="font-label text-[11px] uppercase tracking-wider text-dust-grey mb-1">
                    Top Influencing Tokens
                  </span>

                  <AnimatePresence mode="wait">
                    <motion.div
                      key={`${activeMethod}-${explanation?.explanation_latency_ms ?? 0}`}
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      exit={{ opacity: 0 }}
                      transition={{ duration: 0.2 }}
                      className="flex flex-col divide-y divide-border-subtle/60"
                    >
                      {topTokens.map((t, idx) => {
                        const isFake = t.attribution >= 0;
                        const pct = Math.min(100, (Math.abs(t.attribution) / maxAbsAttr) * 100);
                        const isActive = inspected?.token === t.token;
                        return (
                          <motion.button
                            key={`${t.token}-${idx}`}
                            type="button"
                            initial={{ opacity: 0, x: -10 }}
                            animate={{ opacity: 1, x: 0 }}
                            whileHover={{ x: 3 }}
                            transition={{
                              duration: 0.24,
                              delay: idx * 0.04,
                              ease: AFTER_HOURS_EASE,
                            }}
                            onMouseEnter={() => setHoveredToken(t)}
                            onMouseLeave={() => setHoveredToken(null)}
                            onClick={() => setSelectedToken(t)}
                            className={`w-full text-left py-2.5 px-2 rounded transition-colors duration-150 ${
                              isActive ? 'bg-elevated-graphite' : 'hover:bg-elevated-graphite/60'
                            }`}
                          >
                            <div className="flex items-center justify-between mb-1.5">
                              <span className="font-body text-[14px] text-warm-white truncate pr-2">
                                {t.token}
                              </span>
                              <span
                                className={`font-mono text-[11px] tabular-nums shrink-0 ${
                                  isFake ? 'text-likely-fake' : 'text-dust-grey'
                                }`}
                              >
                                {isFake ? '+' : ''}
                                {t.attribution.toFixed(3)} · {isFake ? 'FAKE' : 'REAL'}
                              </span>
                            </div>
                            <div className="h-1.5 w-full bg-carbon-ink rounded-full overflow-hidden">
                              <motion.div
                                initial={{ width: 0 }}
                                animate={{ width: `${pct}%` }}
                                transition={{
                                  duration: 0.45,
                                  delay: idx * 0.04,
                                  ease: AFTER_HOURS_EASE,
                                }}
                                className={`h-full ${
                                  isFake ? 'bg-likely-fake' : 'bg-attr-real-tint'
                                }`}
                              />
                            </div>
                          </motion.button>
                        );
                      })}
                    </motion.div>
                  </AnimatePresence>
                </div>
              </div>

              {/* Selected Token Inspector */}
              <motion.div
                layout
                className="mt-4 p-3 rounded bg-carbon-ink border border-border-subtle"
              >
                <span className="font-label text-[11px] uppercase tracking-wider text-dust-grey block">
                  {hoveredToken ? 'Hovered Token' : 'Selected Token'}
                </span>
                {inspected ? (
                  <>
                    <div className="flex items-baseline justify-between mt-1.5 gap-2">
                      <span className="font-display text-[22px] text-warm-white truncate">
                        {inspected.token}
                      </span>
                      <span
                        className={`font-mono text-[14px] tabular-nums shrink-0 ${
                          inspected.attribution >= 0 ? 'text-likely-fake' : 'text-likely-real'
                        }`}
                      >
                        {inspected.attribution >= 0 ? '+' : ''}
                        {inspected.attribution.toFixed(4)}
                      </span>
                    </div>
                    <span className="font-mono text-[11px] text-dust-grey block mt-0.5">
                      {inspected.attribution >= 0 ? 'Towards FAKE' : 'Towards REAL'}
                    </span>
                  </>
                ) : (
                  <span className="font-body text-[13px] text-dust-grey block mt-1">
                    Hover or click any highlighted token
                  </span>
                )}
              </motion.div>
            </section>

            {/* Zone C: Context Controls (15%) */}
            <aside className="lg:col-span-2 bg-graphite-surface border border-border-subtle rounded-md p-4 flex flex-col justify-between gap-6">
              <div className="flex flex-col gap-4">
                <div>
                  <span className="font-label text-[11px] uppercase tracking-wider text-dust-grey block mb-2.5">
                    Method
                  </span>
                  <div className="flex flex-col gap-2">
                    {isClassical ? (
                      <button
                        type="button"
                        onClick={() => handleMethodSwitch('classical_weights')}
                        className="w-full text-left px-2.5 py-2 rounded bg-elevated-graphite border border-signal-citron text-warm-white font-label text-[11px]"
                      >
                        Classical Weights
                      </button>
                    ) : (
                      <>
                        <TactileButton
                          type="button"
                          onClick={() => handleMethodSwitch('integrated_gradients')}
                          className={`w-full text-left px-2.5 py-2 rounded border font-label text-[11px] transition-colors ${
                            activeMethod === 'integrated_gradients'
                              ? 'bg-elevated-graphite border-signal-citron text-warm-white'
                              : 'bg-carbon-ink border-border-subtle text-dust-grey hover:text-warm-white'
                          }`}
                        >
                          Integrated Gradients
                        </TactileButton>
                        <TactileButton
                          type="button"
                          onClick={() => handleMethodSwitch('lime')}
                          className={`w-full text-left px-2.5 py-2 rounded border font-label text-[11px] transition-colors ${
                            activeMethod === 'lime'
                              ? 'bg-elevated-graphite border-signal-citron text-warm-white'
                              : 'bg-carbon-ink border-border-subtle text-dust-grey hover:text-warm-white'
                          }`}
                        >
                          LIME
                        </TactileButton>
                      </>
                    )}
                  </div>
                </div>

                {activeMethod === 'integrated_gradients' && (
                  <div className="border-t border-border-subtle pt-3">
                    <div className="flex items-center justify-between mb-1.5">
                      <span className="font-label text-[11px] uppercase tracking-wider text-dust-grey">
                        IG Steps
                      </span>
                      <span className="font-mono text-[11px] text-warm-white tabular-nums">
                        {nSteps}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={8}
                      max={48}
                      step={8}
                      value={nSteps}
                      onChange={(e) => setNSteps(Number(e.target.value))}
                      className="w-full accent-[#C5D96D]"
                    />
                    <TactileButton
                      type="button"
                      disabled={explainMutation.isPending}
                      onClick={() =>
                        explainMutation.mutate({
                          method: activeMethod,
                          t: title.trim(),
                          b: body.trim(),
                          steps: nSteps,
                        })
                      }
                      className="mt-2 w-full h-8 rounded bg-elevated-graphite border border-border-subtle font-label text-[11px] text-warm-white hover:border-signal-citron transition-colors"
                    >
                      Recompute
                    </TactileButton>
                  </div>
                )}

                <div className="border-t border-border-subtle pt-3">
                  <span className="font-label text-[11px] uppercase tracking-wider text-dust-grey block mb-1.5">
                    Method Summary
                  </span>
                  <p className="font-body text-[12px] leading-[18px] text-dust-grey">
                    {METHOD_META[activeMethod].desc}
                  </p>
                </div>
              </div>

              <div className="border-t border-border-subtle pt-3">
                <span className="font-label text-[11px] uppercase tracking-wider text-dust-grey block mb-1">
                  Interpretation
                </span>
                <p className="font-body text-[12px] leading-[18px] text-dust-grey">
                  Token attributions describe model behavior, not factual correctness or causality.
                </p>
              </div>
            </aside>
          </div>
        )}
      </ScrollcraftSection>

      {/* ACT 3: Scroll-Driven Attribution Faithfulness Stage */}
      <ScrollcraftSection className="flex flex-col gap-6 pt-4">
        <ParallaxSectionHeading
          eyebrow="Explainability Mechanics"
          title="Axiomatic Gradients & Perturbation Surrogates"
          subtitle="Dual attribution tracks cross-verify which linguistic spans govern model log-odds."
        />
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <motion.div
            whileHover={{ y: -4 }}
            transition={{ type: 'spring', stiffness: 360, damping: 26 }}
            className="bg-graphite-surface border border-border-subtle rounded-md p-6 flex flex-col gap-2"
          >
            <span className="font-mono text-[11px] text-signal-citron uppercase tracking-wider">
              Method 01 · Captum Integrated Gradients
            </span>
            <h3 className="font-display text-[28px] leading-[32px] text-warm-white">
              Riemann Path Integral
            </h3>
            <p className="font-body text-[13px] text-dust-grey">
              Integrates embedding gradients along a straight baseline-to-article trajectory across
              configurable steps (8–48) to satisfy completeness &amp; sensitivity axioms.
            </p>
          </motion.div>

          <motion.div
            whileHover={{ y: -4 }}
            transition={{ type: 'spring', stiffness: 360, damping: 26 }}
            className="bg-graphite-surface border border-border-subtle rounded-md p-6 flex flex-col gap-2"
          >
            <span className="font-mono text-[11px] text-likely-real uppercase tracking-wider">
              Method 02 · LIME Surrogate
            </span>
            <h3 className="font-display text-[28px] leading-[32px] text-warm-white">
              Neighborhood Perturbation
            </h3>
            <p className="font-body text-[13px] text-dust-grey">
              Fits a local sparse linear model over perturbed variations of the headline and body,
              independent of internal neural weight access.
            </p>
          </motion.div>
        </div>
      </ScrollcraftSection>
    </WorkbenchPage>
  );
}

function TokenSpan({
  token,
  maxAbs,
  isSelected,
  onHover,
  onSelect,
}: {
  token: TokenAttribution;
  maxAbs: number;
  isSelected: boolean;
  onHover: (t: TokenAttribution | null) => void;
  onSelect: (t: TokenAttribution) => void;
}) {
  const abs = Math.abs(token.attribution);
  const isSignificant = abs >= Math.max(0.002, maxAbs * 0.25);
  const isFake = token.attribution >= 0;

  if (!isSignificant) {
    return <span>{token.token}</span>;
  }

  return (
    <motion.button
      type="button"
      whileHover={{ scale: 1.07, y: -1 }}
      whileTap={{ scale: 0.96 }}
      transition={{ duration: 0.14, ease: AFTER_HOURS_EASE }}
      onMouseEnter={() => onHover(token)}
      onMouseLeave={() => onHover(null)}
      onClick={() => onSelect(token)}
      className={`px-1 rounded-sm transition-colors duration-150 cursor-pointer ${
        isFake
          ? 'bg-attr-fake-tint text-attr-fake-ink hover:ring-1 hover:ring-attr-fake-ink'
          : 'bg-attr-real-tint text-attr-real-ink hover:ring-1 hover:ring-attr-real-ink'
      } ${isSelected ? 'ring-1 ring-warm-white font-medium' : ''}`}
    >
      {token.token}
    </motion.button>
  );
}
