export const SAMPLE_ARTICLES = [
  {
    id: 'grid-briefing',
    label: 'Grid Reserve Briefing (Neutral / Mixed)',
    title: 'Regional Grid Operators Dispute Emergency Reserve Claims After Overnight Briefing',
    body: `Independent transmission monitors pushed back Thursday against circulated claims that regional reserve margins fell below critical operating thresholds during Tuesday evening’s cold snap.

In a joint technical note, system engineers stated that while peak demand rose 11 percent above seasonal averages, scheduled hydroelectric dispatch and cross-border interconnects maintained frequency stability without invoking emergency load-shedding protocols.

Several viral posts had cited unnamed internal memos alleging imminent blackouts across three metropolitan corridors. Utility spokespersons confirmed no such directives were issued, though they noted that localized substation maintenance delayed restoration for roughly 4,200 customers.`,
  },
  {
    id: 'central-bank',
    label: 'Central Bank Minutes (Wire-style Real)',
    title: 'Central Bank Minutes Signal Steady Rate Path Amid Cooling Services Inflation',
    body: `WASHINGTON (Reuters) - Federal Reserve policymakers agreed at their latest policy meeting that gradual moderation in core services inflation allows the central bank to maintain benchmark interest rates at current levels while monitoring labor market resilience.

According to official minutes released Wednesday, board officials emphasized that incoming quarterly productivity data and anchored inflation expectations support a measured, data-dependent approach before adjusting monetary policy.`,
  },
  {
    id: 'sensational-leak',
    label: 'Sensational Unverified Leak (Synthetic Fake)',
    title: 'SHOCKING LEAKED MEMO: Secret Federal Plan to Freeze All Municipal Transit Accounts Tonight!',
    body: `BREAKING BOMBSHELL: Unnamed insiders just exposed a massive covert government plot to freeze EVERY municipal transit account before midnight! Mainstream media refuses to report this explosive cover-up while bureaucrats scramble to hide the truth.

Share this immediately before it gets deleted! Sources say emergency confiscation orders are already signed and citizens will be locked out of public transit starting tomorrow morning unless massive public outrage stops them NOW!`,
  },
] as const;

export const PERFORMANCE_METRICS = {
  validationSampleCount: 6373,
  independentTestCount: 6358,
  accuracy: 99.25,
  macroF1: 0.9924,
  rocAuc: 0.9995,
  mcc: 0.9848,
  confusionMatrix: {
    tn: 3164,
    fp: 23,
    fn: 25,
    tp: 3161,
    tnRate: 99.28,
    fpRate: 0.72,
    fnRate: 0.78,
    tpRate: 99.22,
  },
} as const;

export const CALIBRATION_METRICS = {
  temperature: 1.2715,
  originalFp32Ece: 0.006,
  calibratedFp32Ece: 0.0048,
  calibratedBrier: 0.0063,
  int8ParityAuditEce: 0.013,
  int8ParitySampleCount: 1000,
  reliabilityBins: [
    { bin: '0.0–0.1', confidence: 0.03, accuracy: 0.028 },
    { bin: '0.1–0.2', confidence: 0.14, accuracy: 0.15 },
    { bin: '0.2–0.3', confidence: 0.25, accuracy: 0.24 },
    { bin: '0.3–0.4', confidence: 0.35, accuracy: 0.36 },
    { bin: '0.4–0.5', confidence: 0.46, accuracy: 0.47 },
    { bin: '0.5–0.6', confidence: 0.54, accuracy: 0.53 },
    { bin: '0.6–0.7', confidence: 0.65, accuracy: 0.66 },
    { bin: '0.7–0.8', confidence: 0.75, accuracy: 0.74 },
    { bin: '0.8–0.9', confidence: 0.86, accuracy: 0.87 },
    { bin: '0.9–1.0', confidence: 0.97, accuracy: 0.974 },
  ],
} as const;

export const EFFICIENCY_METRICS = {
  hardware: 'AMD Ryzen 7 5800HS · Windows 11 · Four threads · Batch size one',
  fp32SizeMb: 255.6,
  int8SizeMb: 64.27,
  storageReductionPct: 74.9,
  pytorchFp32MeanMs: 116.11,
  onnxInt8MeanMs: 52.65,
  onnxInt8MedianMs: 52.57,
  meanSpeedup: 2.21,
  medianSpeedup: 2.24,
  runtimeChartData: [
    { runtime: 'PyTorch FP32', meanMs: 116.11, sizeMb: 255.6 },
    { runtime: 'ONNX INT8', meanMs: 52.65, sizeMb: 64.27 },
  ],
} as const;

export const MODEL_COMPARISON_DATA = [
  { model: 'Majority Baseline', family: 'Baseline', macroF1: 0.3573, selected: false },
  { model: 'Multinomial Naive Bayes', family: 'Classical', macroF1: 0.8926, selected: false },
  { model: 'Logistic Regression — Word', family: 'Classical', macroF1: 0.9708, selected: false },
  { model: 'Logistic Regression — Word + Char', family: 'Classical', macroF1: 0.9847, selected: false },
  { model: 'Linear SVM — Word + Char', family: 'Classical', macroF1: 0.9881, selected: false },
  { model: 'DistilBERT-256', family: 'Transformer', macroF1: 0.9924, selected: true },
] as const;

export const SEQUENCE_LENGTH_DATA = [
  { sequence: 128, label: '128 tokens', macroF1: 0.9908, accuracy: 99.09, selected: false },
  { sequence: 256, label: '256 tokens', macroF1: 0.9924, accuracy: 99.25, selected: true },
  { sequence: 384, label: '384 tokens', macroF1: 0.9932, accuracy: 99.33, selected: false },
] as const;

export const ROBUSTNESS_EXPERIMENTS_DATA = [
  { experiment: 'Original validation', macroF1: 0.9924, delta: 0.0 },
  { experiment: 'Conservative masking', macroF1: 0.9815, delta: -0.0109 },
  { experiment: 'Aggressive masking', macroF1: 0.9782, delta: -0.0142 },
  { experiment: 'Masked-trained on original validation', macroF1: 0.9876, delta: -0.0048 },
  { experiment: 'Masked-trained on masked validation', macroF1: 0.9871, delta: -0.0053 },
] as const;

export const ARTIFACT_SLICE_DATA = [
  { slice: 'Identified artifacts', macroF1: 0.9914 },
  { slice: 'No detected artifacts', macroF1: 0.9934 },
] as const;

export const DEMO_BATCH_SAMPLE_CSV = `id,title,text
01,Regional Grid Operators Dispute Emergency Reserve Claims After Overnight Briefing,"Independent transmission monitors pushed back Thursday against circulated claims that regional reserve margins fell below critical operating thresholds during Tuesday evening’s cold snap."
02,Central Bank Minutes Signal Steady Rate Path Amid Cooling Services Inflation,"WASHINGTON (Reuters) - Federal Reserve policymakers agreed at their latest policy meeting that gradual moderation in core services inflation allows the central bank to maintain benchmark interest rates at current levels."
03,Leaked Memo Reveals Secret Federal Plan to Freeze All Municipal Transit Accounts,"BREAKING BOMBSHELL: Unnamed insiders just exposed a massive covert government plot to freeze EVERY municipal transit account before midnight! Share before deleted!"`;
