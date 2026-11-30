# UI Motion, Scrollcraft & Shader Implementation

## 1. Motion (`motion/react`)
- **Root Config:** `MotionConfig reducedMotion="user"` in `frontend/src/app/App.tsx` disables transform/layout motion when OS reduced-motion is active.
- **Global Scroll Scrubber:** `ScrollProgressScrubber` in `AppShell.tsx` binds `useScroll()` + `useSpring()` to a fixed top citron progress indicator.
- **Core Primitives (`frontend/src/components/animation/MotionPrimitives.tsx`):**
  - `HeroKineticTitle`: word-by-word masked `72px` `Instrument Serif` headline reveal (`[0.2, 0, 0, 1]` easing).
  - `ParallaxSectionHeading`: scroll-scrubbed `42px` section headers using `useScroll()` + `useTransform()` horizontal parallax drift.
  - `WorkbenchPage`: energetic route entrance/exit transitions (`y`, `opacity`, `scale`).
  - `TactileButton`: spring physics press/hover micro-interactions (`stiffness: 450, damping: 26`).
  - `AnimatedNumber`: smooth numeric count-up for calibrated `P(FAKE)` percentages.
  - Shared-element `layoutId` indicators on rail nav (`rail-active-indicator`), Analyze mode tabs (`analyze-mode-tab`), Insights tabs (`insights-active-tab`), and Experiments tabs (`experiments-active-tab`).
  - `ProbabilityTrack.tsx`: animated horizontal marker sliding to the calibrated probability boundary.

## 2. Scrollcraft (`frontend/src/lib/scrollcraft/` + `ScrollcraftSection.tsx`)
- Canonical `scrollcraft.js` and `scrollcraft.css` engine files are preserved unmodified under `frontend/src/lib/scrollcraft/` and scoped via CSS `@import ... layer(base)` so Tailwind v4 tokens retain full precedence.
- `useScrollcraftEngine()` mounts `window.ScrollCraft.mount(mainRef)` on each route and calls `destroy()` on unmount for native `[data-sc-spotlight]` pointer sheen and `[data-sc-in]` / `--sc-p` tracking.
- `ScrollcraftSection` (`frontend/src/components/animation/ScrollcraftSection.tsx`) uses GPU-only `opacity` + `translateY` reveals triggered once via `IntersectionObserver`, eliminating scroll-event React re-renders.

## 3. Shaders (`shaders/react` + Procedural Canvas Fallback)
- **WebGPU Primary Pipeline (`shaders/react`):**
  - `HeroShaderStage` (`AmbientAtmosphere.tsx`): fast single-pass WebGPU fragment generators (`FlowingGradient`, `CurlNoise`, `CursorTrail`, `Vignette`) per `shaders/SKILL.md` ("Build backgrounds from generators; keep effects as siblings in a flat stack"), avoiding heavy compute-kernel particle passes and pausing offscreen.
  - `AmbientAtmosphere`: pure GPU-composited radial gradient wash behind routes (zero idle compute overhead).
  - `SignalFieldShader.tsx`: active `<Shader>` (`LinearGradient`, `SineWave`, `Glow`) inside the Analyze classification panel during live `/predict` requests, settling cleanly to static tonal wash once idle.
- **Runtime Verification & Fallbacks:**
  - `useWebGpuSupport()` checks `await navigator.gpu.requestAdapter()`. When WebGPU is unavailable, `ProceduralFieldCanvas` and `ProceduralSignalCanvas` render interactive Canvas 2D flowing harmonic strands, drifting signal motes, and cursor-reactive radial light fields.
  - `useReducedMotion()` automatically replaces active canvases with static CSS gradients.
