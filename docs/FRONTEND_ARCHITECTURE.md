# FraudSpotter Frontend Architecture (After Hours)

## 1. Stack Overview
- **Framework:** React 19 + TypeScript (`strict: true`)
- **Build Tool:** Vite + `@tailwindcss/vite` (Tailwind CSS v4)
- **Routing:** `react-router-dom` v7 (`BrowserRouter` + lazy-loaded analytical routes)
- **Server State:** `@tanstack/react-query` v5
- **Tables & Charts:** `@tanstack/react-table` v8 + `recharts`
- **Motion & Scroll:** `motion/react` (`MotionConfig reducedMotion="user"`) + Scrollcraft (`useScrollcraftSection`)
- **Shaders:** `shaders/react` (`Shader`, `MeshGradient`, `SimplexNoise`, `SineWave`, `Glow`, `Vignette`)
- **Icons:** `lucide-react` (`strokeWidth={1.5}`)

## 2. Directory Structure
```text
frontend/
├── src/
│   ├── app/
│   │   ├── App.tsx                # Root providers, MotionConfig, lazy routes
│   │   └── ArticleContext.tsx     # Shared article/prediction/explanation state
│   ├── components/
│   │   ├── animation/             # MotionPrimitives & ScrollcraftSection
│   │   ├── app-shell/             # 72px Deep Charcoal rail + 52px header + mobile drawer
│   │   └── shaders/               # AmbientAtmosphere & SignalFieldShader
│   ├── data/
│   │   └── authoritative-metrics.ts
│   ├── features/
│   │   ├── analyze/               # AnalyzePage, ProbabilityTrack, BatchCsvPanel
│   │   ├── explainability/        # ExplainPage (3-zone IG/LIME/Classical workspace)
│   │   ├── insights/              # InsightsPage (Performance, Calibration, Efficiency)
│   │   ├── experiments/           # ExperimentsPage (Comparison, Sequence, Robustness)
│   │   └── about/                 # AboutPage (Pipeline diagram, stack, ethical scope)
│   ├── hooks/
│   │   ├── useReducedMotion.ts
│   │   └── useScrollcraft.ts
│   ├── lib/scrollcraft/           # Canonical Scrollcraft engine CSS/JS
│   ├── services/api/
│   │   └── client.ts              # Typed FastAPI client (VITE_API_BASE_URL)
│   ├── styles/
│   │   ├── tokens.css
│   │   └── globals.css
│   ├── types/
│   │   └── api.ts                 # Pydantic-aligned request/response types
│   └── main.tsx
├── .env.example
├── index.html
├── package.json
└── vite.config.ts
```

## 3. FastAPI Integration
All API requests go through `src/services/api/client.ts` targeting `VITE_API_BASE_URL` (default `http://127.0.0.1:8000`):
- `GET /health` — API health & DistilBERT checkpoint status in the workspace header.
- `GET /model/info` — Calibration & serving metadata.
- `POST /predict` & `POST /predict/compare` — Single-article classification and 4-model consensus.
- `POST /predict/batch` — Bounded CSV batch classification (up to 50 records).
- `POST /explain/{method}` — Live Integrated Gradients, LIME, or classical feature weights.

## 4. Development & Build Commands
```bash
cd frontend
npm install
npm run dev       # http://127.0.0.1:5173
npm run build     # TypeScript check + Vite production bundle
npm run lint      # ESLint check
```
