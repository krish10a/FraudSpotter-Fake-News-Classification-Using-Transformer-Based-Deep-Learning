# FraudSpotter Interactive Academic Presentation

Built with the **Scroll Craft** motion engine (`scrollcraft.js` & `scrollcraft.css`, unmodified), **Motion** (`motion@14.14.0` via `motion-bundle.js` & `motion-choreography.js`), and the free MIT-licensed **Shaders** WebGPU component library (`shaders@4.0.7` via `shaders-bundle.js`) in **Chaptered Editorial + Live Diagnostic Instrumentation**.

## Local Execution

Start the static HTTP server:

```powershell
node "C:\Users\ASUS\.gemini\config\skills\scroll-craft\scripts\serve.mjs" --root "C:\Users\ASUS\Desktop\nlp\scrollcraft\builds\fraudspotter-presentation" --port 4500
```

Then open:
- **URL**: `http://localhost:4500`

*(Best experienced in Chrome/Edge on Windows 11 or macOS with WebGPU enabled; gracefully falls back to architectural CSS/SVG telemetry when WebGPU or motion is disabled.)*

## Free MIT WebGPU Components Used (`shaders-layer.js`)

1. **Hero Paper Layer (`#heroPaperShader`)**: `SolidColor` + `DotGrid` + interactive cursor-reactive `MagneticFilings`.
2. **Hero Topology Card (`#heroCardShader`)**: `SolidColor` + `FlowingGradient` + `Grid` + `Vignette`.
3. **Visual Peak (`#peakShader`)**: `SolidColor` + scroll-coupled `Aurora` + cursor-reactive `FloatingParticles` + `ContourLines` + `Vignette`.
4. **Live Calibrator (`#calibratorShader`)**: `SolidColor` + live slider-bound `Waveform` + `Ripples` oscilloscope.
5. **Edge Pan Rail (`#railShader`)**: `SolidColor` + `HexGrid` + `LinearGradient` + `CursorRipples`.

All layers derive strictly from the 5 canonical palette hexes (`#FFEAEE`, `#096B72`, `#7F675B`, `#0075F2`, `#00F2F2`).

## Motion Spring Choreography (`motion-choreography.js`)

Powered by `motion@14.14.0` (`animate`, `stagger`, `spring`, `inView`, `hover`, `press`) without conflicting with Scroll Craft's `data-sc-*` properties:
- **Hero Kinetics**: Staggered spring entrance on `.ledger-cell` metrics, animated SVG connector dash flow, continuous chip float, and 3D pointer tilt on `.hero-svg-frame`.
- **Tactile Controls**: Spring hover/press physics on `.tab-btn`, `.preset-btn`, `.folio-link`, `.ig-token`, `.rail-panel`, and `.colophon-seal`.
- **Scroll-Triggered Sequences**: `inView` spring bar-growth on `.b-bar-fill`, funnel tag slides, XAI token pop-ins with rhythmic high-attribution pulse, and McNemar row staggers.
- **Imperative Hooks (`window.FraudSpotterMotion`)**: Spring pops on live temperature calibration (`onCalibrate`), panel/figure swaps (`onPanelSwap`), and token inspection (`onTokenInspect`).
- **Reduced Motion**: Automatically bypassed when `prefers-reduced-motion: reduce` is active.

## Verification Suite

```powershell
cd C:\Users\ASUS\Desktop\nlp\scrollcraft\builds\fraudspotter-presentation
node "C:\Users\ASUS\.gemini\config\skills\scroll-craft\scripts\shoot.mjs" --url http://localhost:4500 --out lab/shots
node "C:\Users\ASUS\.gemini\config\skills\scroll-craft\scripts\shoot.mjs" --url http://localhost:4500 --out lab/mobile --width 390 --height 844
node "C:\Users\ASUS\.gemini\config\skills\scroll-craft\scripts\shoot.mjs" --url http://localhost:4500 --out lab/reduced --reduced-motion
```
