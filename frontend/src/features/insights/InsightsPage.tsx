import { useState } from 'react';
import { motion } from 'motion/react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  CALIBRATION_METRICS,
  EFFICIENCY_METRICS,
  PERFORMANCE_METRICS,
} from '@/data/authoritative-metrics';
import {
  ParallaxSectionHeading,
  StaggerGroup,
  StaggerItem,
  WorkbenchPage,
} from '@/components/animation/MotionPrimitives';
import { ScrollcraftSection } from '@/components/animation/ScrollcraftSection';
import { HeroStage } from '@/components/layout/HeroStage';

type InsightsTab = 'performance' | 'calibration' | 'efficiency';

export function InsightsPage() {
  const [tab, setTab] = useState<InsightsTab>('performance');

  const jumpTo = (id: InsightsTab) => {
    setTab(id);
    document.getElementById(`insights-${id}`)?.scrollIntoView({ behavior: 'smooth' });
  };

  return (
    <WorkbenchPage className="flex-1 flex flex-col gap-10 pb-14">
      {/* ACT 1: 72px Insights Hero Stage */}
      <HeroStage
        eyebrow="Validation · Calibration · Serving Speed"
        title="Empirical Precision at INT8 Speed"
        subtitle="Audit DistilBERT-256 across 6,373 frozen validation articles, PyTorch FP32 temperature calibration (T = 1.2715), and AMD Ryzen CPU quantization benchmarks."
        variant="real"
        shaderKind="insights"
        targetId="insights-performance"
        actionLabel="Explore metrics"
        telemetry={[
          { label: 'Val Accuracy', value: '99.25%' },
          { label: 'Macro-F1 / ROC-AUC', value: '0.9924 / 0.9995' },
          { label: 'Calibrated ECE (FP32)', value: '0.0048' },
          { label: 'ONNX INT8 Speedup', value: '2.21×' },
        ]}
        rightSlot={
          <div
            role="tablist"
            aria-label="Model insights sections"
            className="inline-flex items-center p-1 rounded bg-graphite-surface/90 border border-border-subtle gap-1"
          >
            {(
              [
                { id: 'performance', label: 'Performance' },
                { id: 'calibration', label: 'Calibration' },
                { id: 'efficiency', label: 'Efficiency' },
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
                    layoutId="insights-active-tab"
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

      {/* ACT 2: Performance & Confusion Matrix */}
      <ScrollcraftSection id="insights-performance" className="flex flex-col gap-6">
        <ParallaxSectionHeading
          eyebrow="Act 01 · Classification Quality"
          title="Validation Summary & Confusion Matrix"
          subtitle="Evaluated across 6,373 WELFake validation records at threshold 0.50 (independent 6,358-record test split remains untouched)."
        />

        <StaggerGroup inView className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <StaggerItem className="lg:col-span-5 flex flex-col gap-4">
            <div className="border border-border-subtle rounded-md bg-graphite-surface overflow-hidden">
              <div className="px-5 py-3.5 border-b border-border-subtle flex items-center justify-between">
                <span className="font-title text-[16px] font-medium text-warm-white">
                  Validation Summary
                </span>
                <span className="font-mono text-[11px] text-dust-grey tabular-nums">
                  n = {PERFORMANCE_METRICS.validationSampleCount.toLocaleString()}
                </span>
              </div>
              <table className="w-full text-left border-collapse">
                <tbody className="divide-y divide-border-subtle">
                  <tr>
                    <td className="py-3.5 px-5 font-body text-[14px] text-warm-white">
                      Validation accuracy
                    </td>
                    <td className="py-3.5 px-5 font-mono text-[14px] text-signal-citron text-right tabular-nums">
                      {PERFORMANCE_METRICS.accuracy.toFixed(2)}%
                    </td>
                  </tr>
                  <tr>
                    <td className="py-3.5 px-5 font-body text-[14px] text-warm-white">
                      Macro-F1
                    </td>
                    <td className="py-3.5 px-5 font-mono text-[14px] text-warm-white text-right tabular-nums">
                      {PERFORMANCE_METRICS.macroF1.toFixed(4)}
                    </td>
                  </tr>
                  <tr>
                    <td className="py-3.5 px-5 font-body text-[14px] text-warm-white">
                      ROC-AUC
                    </td>
                    <td className="py-3.5 px-5 font-mono text-[14px] text-warm-white text-right tabular-nums">
                      {PERFORMANCE_METRICS.rocAuc.toFixed(4)}
                    </td>
                  </tr>
                  <tr>
                    <td className="py-3.5 px-5 font-body text-[14px] text-warm-white">MCC</td>
                    <td className="py-3.5 px-5 font-mono text-[14px] text-warm-white text-right tabular-nums">
                      {PERFORMANCE_METRICS.mcc.toFixed(4)}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>

            <div className="px-4 py-3 rounded bg-graphite-surface border border-border-subtle flex flex-wrap items-center justify-between gap-2">
              <span className="font-body text-[13px] text-dust-grey">
                Validation sample size:{' '}
                <span className="font-mono text-[12px] text-warm-white tabular-nums">6,373</span>
              </span>
              <span className="font-mono text-[11px] text-dust-grey">
                Independent test (6,358): not evaluated
              </span>
            </div>
          </StaggerItem>

          <StaggerItem className="lg:col-span-7 bg-graphite-surface border border-border-subtle rounded-md p-6 lg:p-8 flex flex-col gap-6">
            <div className="flex items-baseline justify-between border-b border-border-subtle pb-4">
              <div>
                <h3 className="font-title text-[16px] font-medium text-warm-white">
                  Validation Confusion Matrix
                </h3>
                <p className="font-body text-[13px] text-dust-grey mt-0.5">
                  Binary classification at decision threshold 0.50 across 6,373 validation records.
                </p>
              </div>
              <span className="font-mono text-[11px] text-dust-grey tabular-nums">
                Threshold: 0.50
              </span>
            </div>

            <div className="grid grid-cols-12 gap-3 items-center">
              <div className="col-span-2" />
              <div className="col-span-5 text-center font-mono text-[11px] uppercase tracking-wider text-dust-grey pb-1">
                Predicted REAL
              </div>
              <div className="col-span-5 text-center font-mono text-[11px] uppercase tracking-wider text-dust-grey pb-1">
                Predicted FAKE
              </div>

              <div className="col-span-2 text-right pr-3 font-mono text-[11px] uppercase tracking-wider text-dust-grey">
                Actual REAL
              </div>
              <motion.div
                whileHover={{ scale: 1.02 }}
                className="col-span-5 bg-likely-real-bg border border-likely-real/30 rounded p-5 flex flex-col justify-between min-h-[126px]"
              >
                <span className="font-mono text-[11px] text-likely-real uppercase tracking-wider">
                  True Negative
                </span>
                <span className="font-mono text-[32px] leading-[36px] text-warm-white tabular-nums mt-2">
                  3,164
                </span>
                <span className="font-mono text-[11px] text-dust-grey tabular-nums mt-1">
                  99.28% of actual real
                </span>
              </motion.div>
              <motion.div
                whileHover={{ scale: 1.02 }}
                className="col-span-5 bg-carbon-ink border border-border-subtle rounded p-5 flex flex-col justify-between min-h-[126px]"
              >
                <span className="font-mono text-[11px] text-dust-grey uppercase tracking-wider">
                  False Positive
                </span>
                <span className="font-mono text-[32px] leading-[36px] text-dust-grey tabular-nums mt-2">
                  23
                </span>
                <span className="font-mono text-[11px] text-dust-grey tabular-nums mt-1">
                  0.72% of actual real
                </span>
              </motion.div>

              <div className="col-span-2 text-right pr-3 font-mono text-[11px] uppercase tracking-wider text-dust-grey">
                Actual FAKE
              </div>
              <motion.div
                whileHover={{ scale: 1.02 }}
                className="col-span-5 bg-carbon-ink border border-border-subtle rounded p-5 flex flex-col justify-between min-h-[126px]"
              >
                <span className="font-mono text-[11px] text-dust-grey uppercase tracking-wider">
                  False Negative
                </span>
                <span className="font-mono text-[32px] leading-[36px] text-dust-grey tabular-nums mt-2">
                  25
                </span>
                <span className="font-mono text-[11px] text-dust-grey tabular-nums mt-1">
                  0.78% of actual fake
                </span>
              </motion.div>
              <motion.div
                whileHover={{ scale: 1.02 }}
                className="col-span-5 bg-likely-fake-bg border border-likely-fake/30 rounded p-5 flex flex-col justify-between min-h-[126px]"
              >
                <span className="font-mono text-[11px] text-likely-fake uppercase tracking-wider">
                  True Positive
                </span>
                <span className="font-mono text-[32px] leading-[36px] text-warm-white tabular-nums mt-2">
                  3,161
                </span>
                <span className="font-mono text-[11px] text-dust-grey tabular-nums mt-1">
                  99.22% of actual fake
                </span>
              </motion.div>
            </div>
          </StaggerItem>
        </StaggerGroup>
      </ScrollcraftSection>

      {/* ACT 3: Calibration */}
      <ScrollcraftSection id="insights-calibration" className="flex flex-col gap-6 pt-4">
        <ParallaxSectionHeading
          eyebrow="Act 02 · Probability Calibration"
          title="Post-Hoc Temperature Scaling"
          subtitle="Aligning predicted confidence with empirical accuracy while preserving strict audit separation between PyTorch FP32 and ONNX INT8."
        />

        <StaggerGroup inView className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <StaggerItem className="lg:col-span-5 flex flex-col gap-4">
            <div className="border border-border-subtle rounded-md bg-graphite-surface overflow-hidden">
              <div className="px-5 py-3.5 border-b border-border-subtle flex items-center justify-between">
                <span className="font-title text-[16px] font-medium text-warm-white">
                  Temperature Scaling (FP32 Full Validation)
                </span>
                <span className="font-mono text-[11px] text-signal-citron tabular-nums">
                  T = {CALIBRATION_METRICS.temperature}
                </span>
              </div>
              <table className="w-full text-left border-collapse">
                <tbody className="divide-y divide-border-subtle">
                  <tr>
                    <td className="py-3.5 px-5 font-body text-[14px] text-warm-white">
                      Original FP32 ECE (n = 6,373)
                    </td>
                    <td className="py-3.5 px-5 font-mono text-[14px] text-dust-grey text-right tabular-nums">
                      {CALIBRATION_METRICS.originalFp32Ece.toFixed(4)}
                    </td>
                  </tr>
                  <tr>
                    <td className="py-3.5 px-5 font-body text-[14px] text-warm-white">
                      Calibrated FP32 ECE (n = 6,373)
                    </td>
                    <td className="py-3.5 px-5 font-mono text-[14px] text-signal-citron text-right tabular-nums">
                      {CALIBRATION_METRICS.calibratedFp32Ece.toFixed(4)}
                    </td>
                  </tr>
                  <tr>
                    <td className="py-3.5 px-5 font-body text-[14px] text-warm-white">
                      Calibrated Brier score
                    </td>
                    <td className="py-3.5 px-5 font-mono text-[14px] text-warm-white text-right tabular-nums">
                      {CALIBRATION_METRICS.calibratedBrier.toFixed(4)}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>

            <div className="p-4 rounded bg-graphite-surface border border-border-subtle flex flex-col gap-1.5">
              <div className="flex items-center justify-between">
                <span className="font-label text-[11px] uppercase tracking-wider text-needs-review">
                  Separate INT8 Parity Audit
                </span>
                <span className="font-mono text-[12px] text-warm-white tabular-nums">
                  ECE = {CALIBRATION_METRICS.int8ParityAuditEce.toFixed(4)}
                </span>
              </div>
              <p className="font-body text-[12px] text-dust-grey">
                Measured on a separate {CALIBRATION_METRICS.int8ParitySampleCount.toLocaleString()}-record ONNX INT8 parity audit (not merged with the 6,373-record FP32 validation scope).
              </p>
            </div>
          </StaggerItem>

          <StaggerItem className="lg:col-span-7 bg-graphite-surface border border-border-subtle rounded-md p-6 lg:p-8 flex flex-col gap-4">
            <div className="flex items-baseline justify-between border-b border-border-subtle pb-4">
              <div>
                <h3 className="font-title text-[16px] font-medium text-warm-white">
                  Reliability Curve (Calibrated FP32)
                </h3>
                <p className="font-body text-[13px] text-dust-grey mt-0.5">
                  Predicted probability vs empirical accuracy across 10 confidence bins.
                </p>
              </div>
              <span className="font-mono text-[11px] text-dust-grey">Ideal: y = x</span>
            </div>

            <div className="h-[300px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart
                  data={[...CALIBRATION_METRICS.reliabilityBins]}
                  margin={{ top: 12, right: 16, left: 0, bottom: 8 }}
                >
                  <CartesianGrid stroke="#353D35" strokeDasharray="3 3" />
                  <XAxis
                    dataKey="bin"
                    stroke="#A5ADA2"
                    tick={{ fill: '#A5ADA2', fontSize: 11, fontFamily: 'IBM Plex Mono' }}
                  />
                  <YAxis
                    domain={[0, 1]}
                    stroke="#A5ADA2"
                    tick={{ fill: '#A5ADA2', fontSize: 11, fontFamily: 'IBM Plex Mono' }}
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
                  <ReferenceLine
                    segment={[
                      { x: '0.0–0.1', y: 0.05 },
                      { x: '0.9–1.0', y: 0.95 },
                    ]}
                    stroke="#778176"
                    strokeDasharray="4 4"
                  />
                  <Line
                    type="monotone"
                    dataKey="accuracy"
                    name="Empirical Accuracy"
                    stroke="#C5D96D"
                    strokeWidth={2.5}
                    dot={{ r: 4, fill: '#C5D96D' }}
                    animationDuration={900}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </StaggerItem>
        </StaggerGroup>
      </ScrollcraftSection>

      {/* ACT 4: Efficiency */}
      <ScrollcraftSection id="insights-efficiency" className="flex flex-col gap-6 pt-4">
        <ParallaxSectionHeading
          eyebrow="Act 03 · Quantization & Latency"
          title="ONNX INT8 Dynamic Quantization"
          subtitle={EFFICIENCY_METRICS.hardware}
        />

        <StaggerGroup inView className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <StaggerItem className="lg:col-span-5 flex flex-col gap-4">
            <div className="border border-border-subtle rounded-md bg-graphite-surface overflow-hidden">
              <div className="px-5 py-3.5 border-b border-border-subtle flex items-center justify-between">
                <span className="font-title text-[16px] font-medium text-warm-white">
                  CPU Serving Benchmarks
                </span>
                <span className="font-mono text-[11px] text-signal-citron tabular-nums">
                  {EFFICIENCY_METRICS.meanSpeedup}× mean speedup
                </span>
              </div>
              <table className="w-full text-left border-collapse">
                <tbody className="divide-y divide-border-subtle">
                  <tr>
                    <td className="py-3.5 px-5 font-body text-[14px] text-warm-white">
                      ONNX FP32 model size
                    </td>
                    <td className="py-3.5 px-5 font-mono text-[14px] text-dust-grey text-right tabular-nums">
                      {EFFICIENCY_METRICS.fp32SizeMb} MB
                    </td>
                  </tr>
                  <tr>
                    <td className="py-3.5 px-5 font-body text-[14px] text-warm-white">
                      ONNX INT8 model size
                    </td>
                    <td className="py-3.5 px-5 font-mono text-[14px] text-signal-citron text-right tabular-nums">
                      {EFFICIENCY_METRICS.int8SizeMb} MB (-{EFFICIENCY_METRICS.storageReductionPct}%)
                    </td>
                  </tr>
                  <tr>
                    <td className="py-3.5 px-5 font-body text-[14px] text-warm-white">
                      PyTorch FP32 mean latency
                    </td>
                    <td className="py-3.5 px-5 font-mono text-[14px] text-dust-grey text-right tabular-nums">
                      {EFFICIENCY_METRICS.pytorchFp32MeanMs} ms
                    </td>
                  </tr>
                  <tr>
                    <td className="py-3.5 px-5 font-body text-[14px] text-warm-white">
                      ONNX INT8 mean / median latency
                    </td>
                    <td className="py-3.5 px-5 font-mono text-[14px] text-warm-white text-right tabular-nums">
                      {EFFICIENCY_METRICS.onnxInt8MeanMs} / {EFFICIENCY_METRICS.onnxInt8MedianMs} ms
                    </td>
                  </tr>
                  <tr>
                    <td className="py-3.5 px-5 font-body text-[14px] text-warm-white">
                      Median speedup
                    </td>
                    <td className="py-3.5 px-5 font-mono text-[14px] text-likely-real text-right tabular-nums">
                      {EFFICIENCY_METRICS.medianSpeedup}×
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </StaggerItem>

          <StaggerItem className="lg:col-span-7 bg-graphite-surface border border-border-subtle rounded-md p-6 lg:p-8 flex flex-col gap-4">
            <div className="flex items-baseline justify-between border-b border-border-subtle pb-4">
              <div>
                <h3 className="font-title text-[16px] font-medium text-warm-white">
                  Mean CPU Latency Comparison (ms)
                </h3>
                <p className="font-body text-[13px] text-dust-grey mt-0.5">
                  Lower is faster at batch size 1 across 4 intra-op threads.
                </p>
              </div>
              <span className="font-mono text-[11px] text-dust-grey">Unit: milliseconds</span>
            </div>

            <div className="h-[260px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={[...EFFICIENCY_METRICS.runtimeChartData]}
                  layout="vertical"
                  margin={{ top: 12, right: 24, left: 24, bottom: 8 }}
                >
                  <CartesianGrid stroke="#353D35" strokeDasharray="3 3" horizontal={false} />
                  <XAxis
                    type="number"
                    domain={[0, 140]}
                    stroke="#A5ADA2"
                    tick={{ fill: '#A5ADA2', fontSize: 11, fontFamily: 'IBM Plex Mono' }}
                    unit=" ms"
                  />
                  <YAxis
                    type="category"
                    dataKey="runtime"
                    stroke="#A5ADA2"
                    width={110}
                    tick={{ fill: '#EEEFE7', fontSize: 12, fontFamily: 'Geist' }}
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
                    dataKey="meanMs"
                    name="Mean Latency (ms)"
                    radius={[0, 4, 4, 0]}
                    animationDuration={800}
                  >
                    <Cell fill="#778176" />
                    <Cell fill="#C5D96D" />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </StaggerItem>
        </StaggerGroup>
      </ScrollcraftSection>
    </WorkbenchPage>
  );
}
