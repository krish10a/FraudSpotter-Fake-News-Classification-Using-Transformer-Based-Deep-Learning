import { useState } from 'react';
import { motion } from 'motion/react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  ARTIFACT_SLICE_DATA,
  MODEL_COMPARISON_DATA,
  ROBUSTNESS_EXPERIMENTS_DATA,
  SEQUENCE_LENGTH_DATA,
} from '@/data/authoritative-metrics';
import {
  ParallaxSectionHeading,
  StaggerGroup,
  StaggerItem,
  WorkbenchPage,
} from '@/components/animation/MotionPrimitives';
import { ScrollcraftSection } from '@/components/animation/ScrollcraftSection';
import { HeroStage } from '@/components/layout/HeroStage';

type ExperimentTab = 'comparison' | 'sequence' | 'robustness';

export function ExperimentsPage() {
  const [tab, setTab] = useState<ExperimentTab>('comparison');

  const jumpTo = (id: ExperimentTab) => {
    setTab(id);
    document.getElementById(`exp-${id}`)?.scrollIntoView({ behavior: 'smooth' });
  };

  return (
    <WorkbenchPage className="flex-1 flex flex-col gap-10 pb-14">
      {/* ACT 1: 72px Experiments Hero Stage */}
      <HeroStage
        eyebrow="Baselines · Context Window · Stress Tests"
        title="Model Ablations & Shortcut Robustness"
        subtitle="Systematic validation across classical TF-IDF baselines, DistilBERT token truncation limits, and aggressive source-masking interventions."
        variant="citron"
        shaderKind="experiments"
        targetId="exp-comparison"
        actionLabel="Inspect model race"
        telemetry={[
          { label: 'Models Benchmarked', value: '6 Architectures' },
          { label: 'Selected Model', value: 'DistilBERT-256' },
          { label: 'Masked Val F1', value: '0.9782 – 0.9876' },
        ]}
        rightSlot={
          <div
            role="tablist"
            aria-label="Experiment sections"
            className="inline-flex items-center p-1 rounded bg-graphite-surface/90 border border-border-subtle gap-1"
          >
            {(
              [
                { id: 'comparison', label: 'Model comparison' },
                { id: 'sequence', label: 'Sequence-length analysis' },
                { id: 'robustness', label: 'Robustness' },
              ] as const
            ).map((item) => (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={tab === item.id}
                onClick={() => jumpTo(item.id)}
                className={`relative px-3 py-1.5 rounded-sm font-label text-[12px] font-medium transition-colors ${
                  tab === item.id
                    ? 'text-warm-white'
                    : 'text-dust-grey hover:text-warm-white'
                }`}
              >
                {tab === item.id && (
                  <motion.span
                    layoutId="experiments-active-tab"
                    transition={{ duration: 0.26, ease: [0.22, 1, 0.36, 1] }}
                    className="absolute inset-0 rounded-sm bg-elevated-graphite border border-border-subtle"
                  />
                )}
                <span className="relative z-10">{item.label}</span>
              </button>
            ))}
          </div>
        }
      />

      {/* ACT 2: Model Comparison */}
      <ScrollcraftSection id="exp-comparison" className="flex flex-col gap-6">
        <ParallaxSectionHeading
          eyebrow="Act 01 · Architecture Benchmark"
          title="Classical Baselines vs DistilBERT-256"
          subtitle="Measured on the frozen 6,373-record WELFake validation partition."
        />

        <StaggerGroup inView className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <StaggerItem className="lg:col-span-5 border border-border-subtle rounded-md bg-graphite-surface overflow-hidden">
            <div className="px-5 py-3.5 border-b border-border-subtle flex items-center justify-between">
              <span className="font-title text-[16px] font-medium text-warm-white">
                WELFake Validation Benchmark
              </span>
              <span className="font-mono text-[11px] text-dust-grey">n = 6,373</span>
            </div>
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-border-subtle">
                  <th className="py-3 px-5 font-label text-[11px] uppercase tracking-wider text-dust-grey">
                    Model
                  </th>
                  <th className="py-3 px-5 font-label text-[11px] uppercase tracking-wider text-dust-grey text-right">
                    Macro-F1
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-subtle">
                {MODEL_COMPARISON_DATA.map((row) => (
                  <tr
                    key={row.model}
                    className={row.selected ? 'bg-elevated-graphite/70' : ''}
                  >
                    <td className="py-3.5 px-5 font-body text-[14px] text-warm-white">
                      {row.model}
                      {row.selected && (
                        <span className="ml-2 px-1.5 py-0.5 rounded-sm bg-signal-citron/15 text-signal-citron font-mono text-[10px] uppercase">
                          Selected
                        </span>
                      )}
                    </td>
                    <td
                      className={`py-3.5 px-5 font-mono text-[14px] text-right tabular-nums ${
                        row.selected ? 'text-signal-citron font-medium' : 'text-warm-white'
                      }`}
                    >
                      {row.macroF1.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </StaggerItem>

          <StaggerItem className="lg:col-span-7 bg-graphite-surface border border-border-subtle rounded-md p-6 lg:p-8 flex flex-col gap-4">
            <div className="flex items-baseline justify-between border-b border-border-subtle pb-4">
              <div>
                <h3 className="font-title text-[16px] font-medium text-warm-white">
                  Validation Macro-F1 Across Model Families
                </h3>
                <p className="font-body text-[13px] text-dust-grey mt-0.5">
                  DistilBERT-256 outperforms classical TF-IDF baselines and majority floor.
                </p>
              </div>
              <span className="font-mono text-[11px] text-dust-grey">Scale: 0.00 – 1.00</span>
            </div>

            <div className="h-[310px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={[...MODEL_COMPARISON_DATA]}
                  layout="vertical"
                  margin={{ top: 8, right: 24, left: 24, bottom: 8 }}
                >
                  <CartesianGrid stroke="#353D35" strokeDasharray="3 3" horizontal={false} />
                  <XAxis
                    type="number"
                    domain={[0, 1]}
                    stroke="#A5ADA2"
                    tick={{ fill: '#A5ADA2', fontSize: 11, fontFamily: 'IBM Plex Mono' }}
                  />
                  <YAxis
                    type="category"
                    dataKey="model"
                    width={195}
                    stroke="#A5ADA2"
                    tick={{ fill: '#EEEFE7', fontSize: 11, fontFamily: 'Geist' }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#101310',
                      borderColor: '#353D35',
                      color: '#EEEFE7',
                      fontSize: 12,
                      fontFamily: 'IBM Plex Mono',
                    }}
                  />
                  <Bar
                    dataKey="macroF1"
                    name="Validation Macro-F1"
                    radius={[0, 4, 4, 0]}
                    animationDuration={850}
                  >
                    {MODEL_COMPARISON_DATA.map((entry) => (
                      <Cell
                        key={entry.model}
                        fill={entry.selected ? '#C5D96D' : '#778176'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </StaggerItem>
        </StaggerGroup>
      </ScrollcraftSection>

      {/* ACT 3: Sequence Length Analysis */}
      <ScrollcraftSection id="exp-sequence" className="flex flex-col gap-6 pt-4">
        <ParallaxSectionHeading
          eyebrow="Act 02 · Token Window"
          title="Sequence-Length Pareto Selection"
          subtitle="Balancing classification accuracy against self-attention CPU compute across 128, 256, and 384 tokens."
        />

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-6 border border-border-subtle rounded-md bg-graphite-surface overflow-hidden">
            <div className="px-5 py-3.5 border-b border-border-subtle flex items-center justify-between">
              <span className="font-title text-[16px] font-medium text-warm-white">
                Sequence-Length Tradeoff
              </span>
              <span className="font-mono text-[11px] text-signal-citron">
                Production: 256 tokens
              </span>
            </div>
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-border-subtle">
                  <th className="py-3 px-5 font-label text-[11px] uppercase tracking-wider text-dust-grey">
                    Sequence Length
                  </th>
                  <th className="py-3 px-5 font-label text-[11px] uppercase tracking-wider text-dust-grey text-right">
                    Macro-F1
                  </th>
                  <th className="py-3 px-5 font-label text-[11px] uppercase tracking-wider text-dust-grey text-right">
                    Accuracy
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-subtle">
                {SEQUENCE_LENGTH_DATA.map((row) => (
                  <tr
                    key={row.sequence}
                    className={row.selected ? 'bg-elevated-graphite/70' : ''}
                  >
                    <td className="py-3.5 px-5 font-mono text-[13px] text-warm-white">
                      {row.label}
                      {row.selected && (
                        <span className="ml-2 px-1.5 py-0.5 rounded-sm bg-signal-citron/15 text-signal-citron font-mono text-[10px] uppercase">
                          Selected Production Model
                        </span>
                      )}
                    </td>
                    <td
                      className={`py-3.5 px-5 font-mono text-[14px] text-right tabular-nums ${
                        row.selected ? 'text-signal-citron font-medium' : 'text-warm-white'
                      }`}
                    >
                      {row.macroF1.toFixed(4)}
                    </td>
                    <td className="py-3.5 px-5 font-mono text-[14px] text-warm-white text-right tabular-nums">
                      {row.accuracy.toFixed(2)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="lg:col-span-6 bg-graphite-surface border border-border-subtle rounded-md p-6 flex flex-col gap-3">
            <h3 className="font-title text-[16px] font-medium text-warm-white border-b border-border-subtle pb-3">
              Why DistilBERT-256 Was Selected
            </h3>
            <p className="font-body text-[14px] text-dust-grey leading-relaxed">
              Extending from 128 to 256 tokens yields +0.0016 Macro-F1 while preserving low-latency
              CPU inference (52.65 ms mean on ONNX INT8). Extending further to 384 tokens adds
              only +0.0008 Macro-F1 at substantially higher self-attention compute cost.
            </p>
          </div>
        </div>
      </ScrollcraftSection>

      {/* ACT 4: Robustness */}
      <ScrollcraftSection id="exp-robustness" className="flex flex-col gap-6 pt-4">
        <ParallaxSectionHeading
          eyebrow="Act 03 · Source & Artifact Masking"
          title="Shortcut Resistance Under Perturbation"
          subtitle="Evaluating whether predictions persist when wire-service headers and publisher artifacts are stripped."
        />

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-7 border border-border-subtle rounded-md bg-graphite-surface overflow-hidden">
            <div className="px-5 py-3.5 border-b border-border-subtle flex items-center justify-between">
              <span className="font-title text-[16px] font-medium text-warm-white">
                Shortcut &amp; Artifact Masking Experiments
              </span>
              <span className="font-mono text-[11px] text-dust-grey">Validation Macro-F1</span>
            </div>
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-border-subtle">
                  <th className="py-3 px-5 font-label text-[11px] uppercase tracking-wider text-dust-grey">
                    Experiment
                  </th>
                  <th className="py-3 px-5 font-label text-[11px] uppercase tracking-wider text-dust-grey text-right">
                    Macro-F1
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-subtle">
                {ROBUSTNESS_EXPERIMENTS_DATA.map((row) => (
                  <tr key={row.experiment}>
                    <td className="py-3.5 px-5 font-body text-[14px] text-warm-white">
                      {row.experiment}
                    </td>
                    <td className="py-3.5 px-5 font-mono text-[14px] text-warm-white text-right tabular-nums">
                      {row.macroF1.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="lg:col-span-5 border border-border-subtle rounded-md bg-graphite-surface overflow-hidden">
            <div className="px-5 py-3.5 border-b border-border-subtle">
              <span className="font-title text-[16px] font-medium text-warm-white">
                Artifact Slice Audit
              </span>
            </div>
            <table className="w-full text-left border-collapse">
              <tbody className="divide-y divide-border-subtle">
                {ARTIFACT_SLICE_DATA.map((row) => (
                  <tr key={row.slice}>
                    <td className="py-3.5 px-5 font-body text-[14px] text-warm-white">
                      {row.slice}
                    </td>
                    <td className="py-3.5 px-5 font-mono text-[14px] text-signal-citron text-right tabular-nums">
                      {row.macroF1.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="px-5 py-4 border-t border-border-subtle bg-carbon-ink">
              <p className="font-body text-[13px] text-dust-grey">
                Performance remains above 0.978 Macro-F1 even under aggressive publisher/byline
                masking, confirming reliance on broader linguistic structure rather than pure
                header shortcuts.
              </p>
            </div>
          </div>
        </div>
      </ScrollcraftSection>
    </WorkbenchPage>
  );
}
