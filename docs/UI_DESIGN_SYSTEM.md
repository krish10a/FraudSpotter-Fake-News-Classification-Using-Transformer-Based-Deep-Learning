# FraudSpotter — After Hours UI Design System

## 1. Visual Identity
**After Hours** pairs a dark carbon/graphite analytical workspace with warm paper editorial reading surfaces and muted signal-citron accents. Depth is expressed via tonal surface shifts and `1px` hairline borders (`#353D35` on dark, `#D9D6CA` on paper), without drop shadows, neon glows, or glassmorphism.

## 2. Color Tokens (`frontend/src/styles/tokens.css`)
- **Application Environment:**
  - Carbon Ink: `#171A17`
  - Deep Charcoal (72px rail): `#101310`
  - Graphite Surface: `#202520`
  - Elevated Graphite: `#282F28`
  - Border Subtle: `#353D35`
  - Warm White: `#EEEFE7`
  - Dust Grey: `#A5ADA2`
  - Muted Grey: `#778176`
  - Signal Citron: `#C5D96D`
- **Editorial Paper Surface:**
  - Paper: `#EDEAE0`
  - Paper White: `#F5F3EB`
  - Paper Text: `#24271F`
  - Paper Secondary: `#65695F`
  - Paper Border: `#D9D6CA`
- **Classification Semantics:**
  - `LIKELY_REAL` (`P(FAKE) <= 0.45`): `#75B58E` on `#1B2920`
  - `NEEDS_REVIEW` (`0.45 < P(FAKE) < 0.55`): `#D6B16B` on `#292418`
  - `LIKELY_FAKE` (`P(FAKE) >= 0.55`): `#E07D72` on `#2B1C1B`
- **Token Attribution Tints:**
  - Towards FAKE: `#F0C4BE` background / `#6E2620` ink
  - Towards REAL: `#C2D4E6` background / `#1D3B56` ink

## 3. Typography
- **Display / Editorial Headlines:** `Instrument Serif`
- **UI / Controls / Body:** `Geist`
- **Telemetry / Probabilities / Metrics:** `IBM Plex Mono` (`tabular-nums`)

## 4. Shell Proportions
- Desktop rail width: `72px` (`#101310`)
- Top utility header height: `52px` (`#171A17`)
- Content horizontal padding: `36px` (`px-[36px]` on `lg+`)
- Responsive adaptation: collapses left rail into a sticky `52px` mobile top bar + animated drawer below `768px`.
