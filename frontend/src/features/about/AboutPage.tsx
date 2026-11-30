import { motion } from 'motion/react';
import { ArrowRight } from 'lucide-react';
import {
  AFTER_HOURS_EASE,
  ParallaxSectionHeading,
  StaggerGroup,
  StaggerItem,
  WorkbenchPage,
} from '@/components/animation/MotionPrimitives';
import { ScrollcraftSection } from '@/components/animation/ScrollcraftSection';
import { HeroStage } from '@/components/layout/HeroStage';

const PIPELINE_STEPS = [
  { label: 'Article Input', tone: 'paper' },
  { label: 'Text Processing', tone: 'dark' },
  { label: 'DistilBERT Classification', tone: 'citron' },
  { label: 'Temperature Scaling', tone: 'dark' },
  { label: 'Three-Tier Decision Routing', tone: 'dark' },
] as const;

export function AboutPage() {
  return (
    <WorkbenchPage className="flex-1 flex flex-col gap-10 pb-14">
      {/* ACT 1: 72px About & Architecture Hero Stage */}
      <HeroStage
        eyebrow="Architecture · Ethics · Provenance"
        title="Engineered for Newsrooms, Bounded by Ethics"
        subtitle="End-to-end architecture combining 256-token DistilBERT classification, post-hoc temperature scaling, and axiomatic explainability."
        variant="amber"
        shaderKind="about"
        targetId="about-pipeline"
        actionLabel="Inspect architecture"
        telemetry={[
          { label: 'Primary Dataset', value: 'WELFake (72k+)' },
          { label: 'Serving Precision', value: 'ONNX INT8 (64.27 MB)' },
          { label: 'Calibration Temp', value: 'T = 1.2715' },
        ]}
      />

      {/* ACT 2: Animated System Architecture Pipeline */}
      <ScrollcraftSection
        id="about-pipeline"
        className="bg-graphite-surface border border-border-subtle rounded-md p-6 lg:p-8 flex flex-col gap-6"
      >
        <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-border-subtle pb-4">
          <h2 className="font-title text-[16px] font-medium text-warm-white">
            Inference &amp; Explanation Pipeline
          </h2>
          <span className="font-mono text-[11px] text-dust-grey">
            ONNX INT8 · Temperature T=1.2715
          </span>
        </div>

        <div className="flex flex-col gap-6 py-2">
          <div className="flex flex-col lg:flex-row items-stretch lg:items-center gap-2">
            {PIPELINE_STEPS.map((step, idx) => (
              <div key={step.label} className="flex flex-col lg:flex-row items-center gap-2 flex-1">
                <motion.div
                  initial={{ opacity: 0, y: 12 }}
                  animate={{ opacity: 1, y: 0 }}
                  whileHover={{ y: -3, scale: 1.02 }}
                  transition={{
                    duration: 0.3,
                    delay: idx * 0.08,
                    ease: AFTER_HOURS_EASE,
                  }}
                  className={`w-full rounded px-3 py-3.5 text-center border ${
                    step.tone === 'paper'
                      ? 'bg-elevated-graphite text-warm-white border-border-subtle'
                      : step.tone === 'citron'
                        ? 'bg-elevated-graphite border-signal-citron text-signal-citron'
                        : 'bg-carbon-ink border-border-subtle text-warm-white'
                  }`}
                >
                  <span className="block font-label text-[12px] font-medium">
                    {step.label}
                  </span>
                </motion.div>
                {idx < PIPELINE_STEPS.length - 1 && (
                  <motion.div
                    animate={{ opacity: [0.45, 1, 0.45], x: [0, 3, 0] }}
                    transition={{
                      duration: 1.6,
                      delay: idx * 0.25,
                      repeat: Infinity,
                      ease: 'easeInOut',
                    }}
                  >
                    <ArrowRight
                      className="w-4 h-4 text-signal-citron shrink-0 rotate-90 lg:rotate-0"
                      strokeWidth={1.5}
                    />
                  </motion.div>
                )}
              </div>
            ))}
          </div>

          {/* Result & Optional Explainability Branch */}
          <div className="grid grid-cols-1 lg:grid-cols-11 gap-4 items-start">
            <div className="hidden lg:block lg:col-span-4" />
            <motion.div
              whileHover={{ y: -3 }}
              transition={{ type: 'spring', stiffness: 360, damping: 24 }}
              className="lg:col-span-3 flex flex-col items-center"
            >
              <div className="hidden lg:block w-0 h-5 border-l border-signal-citron/50" />
              <div className="w-full bg-carbon-ink border border-border-subtle rounded px-3 py-2.5 text-center">
                <span className="block font-mono text-[11px] text-dust-grey uppercase tracking-wider">
                  Optional Branch
                </span>
                <span className="block font-label text-[12px] font-medium text-warm-white mt-0.5">
                  Explainability
                </span>
                <span className="block font-mono text-[11px] text-dust-grey mt-0.5">
                  Integrated Gradients · LIME
                </span>
              </div>
            </motion.div>
            <div className="hidden lg:block lg:col-span-2" />
            <motion.div
              whileHover={{ y: -3 }}
              transition={{ type: 'spring', stiffness: 360, damping: 24 }}
              className="lg:col-span-2 flex flex-col items-center"
            >
              <div className="hidden lg:block w-0 h-5 border-l border-signal-citron/50" />
              <div className="w-full bg-elevated-graphite border border-border-subtle rounded px-3 py-2.5 text-center">
                <span className="block font-label text-[12px] font-medium text-warm-white">
                  Prediction
                </span>
                <span className="block font-mono text-[11px] text-dust-grey mt-0.5">
                  REAL · REVIEW · FAKE
                </span>
              </div>
            </motion.div>
          </div>
        </div>
      </ScrollcraftSection>

      {/* ACT 3: Stack & Ethical Limitations */}
      <ScrollcraftSection className="flex flex-col gap-6 pt-2">
        <ParallaxSectionHeading
          eyebrow="Stack & Responsible Use"
          title="Human-in-the-Loop Governance"
          subtitle="Clear system boundaries separating statistical pattern recognition from editorial fact-checking."
        />

        <StaggerGroup inView className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <StaggerItem
            data-sc-spotlight=""
            className="lg:col-span-5 bg-graphite-surface border border-border-subtle rounded-md p-6 lg:p-8 flex flex-col gap-4"
          >
            <h3 className="font-title text-[16px] font-medium text-warm-white border-b border-border-subtle pb-3">
              Technology Stack
            </h3>
            <p className="font-mono text-[14px] text-dust-grey leading-relaxed">
              Python · DistilBERT · PyTorch · ONNX Runtime · FastAPI · React 19 · TypeScript ·
              Tailwind CSS · Motion · Scrollcraft · Shaders · Captum · LIME
            </p>
          </StaggerItem>

          <StaggerItem
            data-sc-spotlight=""
            className="lg:col-span-7 bg-graphite-surface border border-border-subtle rounded-md p-6 lg:p-8 flex flex-col gap-4"
          >
            <h3 className="font-title text-[16px] font-medium text-warm-white border-b border-border-subtle pb-3">
              Ethical Scope &amp; Limitations
            </h3>
            <ol className="divide-y divide-border-subtle">
              <li className="py-3 flex items-baseline gap-4">
                <span className="font-mono text-[11px] text-signal-citron tabular-nums">01</span>
                <span className="font-body text-[14px] text-warm-white">
                  The model learns patterns correlated with WELFake labels.
                </span>
              </li>
              <li className="py-3 flex items-baseline gap-4">
                <span className="font-mono text-[11px] text-signal-citron tabular-nums">02</span>
                <span className="font-body text-[14px] text-warm-white">
                  It does not independently establish factual truth.
                </span>
              </li>
              <li className="py-3 flex items-baseline gap-4">
                <span className="font-mono text-[11px] text-signal-citron tabular-nums">03</span>
                <span className="font-body text-[14px] text-warm-white">
                  Borderline predictions (0.45 – 0.55) require human editorial review.
                </span>
              </li>
              <li className="py-3 flex items-baseline gap-4">
                <span className="font-mono text-[11px] text-signal-citron tabular-nums">04</span>
                <span className="font-body text-[14px] text-warm-white">
                  It is not designed for autonomous censorship or deplatforming.
                </span>
              </li>
            </ol>
          </StaggerItem>
        </StaggerGroup>
      </ScrollcraftSection>
    </WorkbenchPage>
  );
}
