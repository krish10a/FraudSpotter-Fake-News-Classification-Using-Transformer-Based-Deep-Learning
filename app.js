/**
 * FRAUDSPOTTER — Presentation Controller
 * Drives bespoke signature interactions, scroll-keyed Riemann path progress,
 * evidence switchers, token attribution inspector, folio navigation, and
 * real-time WebGPU shader uniform updates.
 */

document.addEventListener('DOMContentLoaded', () => {
  initFolioObserver();
  initCalibrationSimulator();
  initRiemannScrollObserver();
  initXaiTokens();
  initFigureTabs();
  initArchitectureTabs();
  initXaiPeakTabs();
  initFullscreen();
  initPanRailOverflow();
});

const SCENARIO_ARTICLES = [
  {
    title: 'SHOCKING BOMBSHELL: Secret Deep-State Wire Leaks Unbelievable Proof!',
    source: 'Representative Sensational Hyperbole Case',
    logit: 3.82
  },
  {
    title: 'Reuters: Federal Reserve Signals Measured Rate Adjustment Following Labour Data',
    source: 'Representative Institutional Reporting Case',
    logit: -4.18
  },
  {
    title: 'Breaking: Local Officials Confront Unexpected Pipeline Spills Amid Bitter Disputes',
    source: 'Representative Borderline Emotional Case',
    logit: 0.12
  },
  {
    title: 'Satirical Dispatch: Congress Unanimously Passes Resolution Banning Mondays',
    source: 'Representative Deadpan Satire Edge Case',
    logit: -0.10
  },
  {
    title: 'Brief Bulletin: Agency Releases Updated Nutritional Reference Summary for 2027',
    source: 'Representative Minimal Format Edge Case',
    logit: 0.05
  }
];

function initCalibrationSimulator() {
  const tempSlider = document.getElementById('tempSlider');
  const marginSlider = document.getElementById('marginSlider');
  const tempReadout = document.getElementById('tempReadout');
  const marginReadout = document.getElementById('marginReadout');
  const presetBtns = document.querySelectorAll('.preset-btn');
  const fallbackWave = document.getElementById('calFallbackWave');

  if (!tempSlider || !marginSlider) return;

  let activeIdx = 2;

  function render() {
    const T = parseFloat(tempSlider.value);
    const m = parseFloat(marginSlider.value);
    const sample = SCENARIO_ARTICLES[activeIdx];

    const rawProb = 1.0 / (1.0 + Math.exp(-sample.logit));
    const calProb = 1.0 / (1.0 + Math.exp(-sample.logit / T));
    const lower = 0.50 - m;
    const upper = 0.50 + m;

    if (tempReadout) tempReadout.textContent = `T = ${T.toFixed(2)}`;
    if (marginReadout) {
      marginReadout.textContent = `±${m.toFixed(2)} (${(lower * 100).toFixed(0)}%–${(upper * 100).toFixed(0)}%)`;
    }

    let badgeCls = 'tier-review';
    let badgeText = 'NEEDS_REVIEW';
    let policyText = 'Route to Human Fact-Check Desk';
    let waveColor = '#FFEAEE';

    if (calProb <= lower) {
      badgeCls = 'tier-real';
      badgeText = 'LIKELY_REAL';
      policyText = 'Auto-Cleared (High Confidence Real)';
      waveColor = '#00F2F2';
    } else if (calProb >= upper) {
      badgeCls = 'tier-fake';
      badgeText = 'LIKELY_FAKE';
      policyText = 'Flagged Manipulation (Auto-Gated)';
      waveColor = '#0075F2';
    }

    const badgeEl = document.getElementById('telemetryBadge');
    const actionEl = document.getElementById('routingActionText');
    if (badgeEl) {
      badgeEl.className = `tier-badge ${badgeCls}`;
      badgeEl.textContent = badgeText;
    }
    if (actionEl) actionEl.textContent = policyText;

    const rawEl = document.getElementById('rawProbVal');
    const calEl = document.getElementById('calibratedProbVal');
    const logitEl = document.getElementById('logitVal');
    if (rawEl) rawEl.textContent = `${(rawProb * 100).toFixed(1)}%`;
    if (calEl) calEl.textContent = `${(calProb * 100).toFixed(1)}%`;
    if (logitEl) logitEl.textContent = sample.logit >= 0 ? `+${sample.logit.toFixed(2)}` : sample.logit.toFixed(2);

    const titleEl = document.getElementById('activeArticleTitle');
    const sourceEl = document.getElementById('activeArticleSource');
    if (titleEl) titleEl.textContent = sample.title;
    if (sourceEl) sourceEl.textContent = `${sample.source} • Logit z = ${sample.logit >= 0 ? '+' : ''}${sample.logit.toFixed(2)}`;

    const bandEl = document.getElementById('gaugeUncertaintyBand');
    const needleEl = document.getElementById('gaugeNeedle');
    const ghostEl = document.getElementById('gaugeRawGhost');
    if (bandEl) {
      bandEl.style.left = `${Math.max(lower * 100, 0)}%`;
      bandEl.style.width = `${Math.min((upper - lower) * 100, 100)}%`;
    }
    if (needleEl) {
      needleEl.style.left = `calc(${Math.min(Math.max(calProb * 100, 1), 99)}% - 2px)`;
    }
    if (ghostEl) {
      ghostEl.style.left = `calc(${Math.min(Math.max(rawProb * 100, 1), 99)}% - 1px)`;
    }

    // Update SVG fallback wave & WebGPU Waveform shader uniforms
    if (fallbackWave) {
      const amp = 6 + Math.abs(calProb - 0.5) * 32;
      const mid = 26;
      fallbackWave.setAttribute('stroke', waveColor);
      fallbackWave.setAttribute(
        'd',
        `M 0 ${mid} Q 35 ${mid - amp} 70 ${mid} T 140 ${mid} T 210 ${mid} T 280 ${mid} T 350 ${mid} T 420 ${mid}`
      );
    }

    window.FraudSpotterShaders?.setCalibratorState({ T, calProb, verdict: badgeText });
    window.FraudSpotterMotion?.onCalibrate({ T, m, calProb, verdict: badgeText });
  }

  tempSlider.addEventListener('input', render);
  marginSlider.addEventListener('input', render);

  presetBtns.forEach((btn, idx) => {
    btn.addEventListener('click', () => {
      presetBtns.forEach((b) => b.classList.remove('is-active'));
      btn.classList.add('is-active');
      activeIdx = idx;
      render();
    });
  });

  render();
}

function initRiemannScrollObserver() {
  const peakSection = document.getElementById('act-peak');
  const barFill = document.getElementById('riemannBarFill');
  const stepReadout = document.getElementById('riemannStepReadout');
  if (!peakSection || !barFill || !stepReadout) return;

  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (reduced) {
    barFill.style.transform = 'scaleX(1)';
    stepReadout.textContent = 'α = 1.00 → Step 24 / 24 (Converged)';
    return;
  }

  let lastAlpha = -1;
  function updateRiemann() {
    const rawP = parseFloat(getComputedStyle(peakSection).getPropertyValue('--sc-p')) || 0;
    const alpha = Math.min(Math.max((rawP - 0.05) / 0.85, 0), 1);
    const step = Math.round(alpha * 24);

    if (Math.abs(alpha - lastAlpha) > 0.005) {
      lastAlpha = alpha;
      barFill.style.transform = `scaleX(${Math.max(alpha, 0.04).toFixed(3)})`;
      stepReadout.textContent = `α = ${alpha.toFixed(2)} → Step ${step} / 24`;
      window.FraudSpotterShaders?.setPeakProgress(alpha);
    }
    requestAnimationFrame(updateRiemann);
  }
  requestAnimationFrame(updateRiemann);
}

function initXaiTokens() {
  const tokens = document.querySelectorAll('.ig-token');
  const readout = document.getElementById('xaiTokenReadout');
  if (!tokens.length || !readout) return;

  function showToken(t) {
    const name = t.getAttribute('data-token');
    const score = t.getAttribute('data-score');
    const dir = t.getAttribute('data-dir');
    readout.innerHTML = `Token <strong>"${name}"</strong> &bull; Integrated Gradients Score: <strong>${score}</strong> (${dir})`;
    window.FraudSpotterMotion?.onTokenInspect(t, readout);
  }

  tokens.forEach((t) => {
    t.addEventListener('mouseenter', () => showToken(t));
    t.addEventListener('focus', () => showToken(t));
    t.addEventListener('click', () => showToken(t));
  });
}

function initFigureTabs() {
  const buttons = document.querySelectorAll('[data-fig-target]');
  buttons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const targetId = btn.getAttribute('data-fig-target');
      const imgEl = document.getElementById(targetId);
      const capEl = document.getElementById(`${targetId}Cap`);
      if (!imgEl) return;

      const group = btn.parentElement.querySelectorAll('[data-fig-target]');
      group.forEach((b) => b.classList.remove('is-active'));
      btn.classList.add('is-active');

      imgEl.src = btn.getAttribute('data-fig-src');
      if (capEl) capEl.textContent = btn.getAttribute('data-fig-cap') || '';
      window.FraudSpotterMotion?.onPanelSwap(imgEl);
    });
  });
}

function initArchitectureTabs() {
  const buttons = document.querySelectorAll('[data-arch-view]');
  const views = {
    svg: document.getElementById('archViewSvg'),
    ui: document.getElementById('archViewUi'),
    coef: document.getElementById('archViewCoef')
  };

  buttons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const key = btn.getAttribute('data-arch-view');
      buttons.forEach((b) => b.classList.remove('is-active'));
      btn.classList.add('is-active');
      Object.entries(views).forEach(([k, el]) => {
        if (el) {
          el.hidden = (k !== key);
          if (k === key) window.FraudSpotterMotion?.onPanelSwap(el);
        }
      });
    });
  });
}

function initXaiPeakTabs() {
  const buttons = document.querySelectorAll('[data-xai-tab]');
  const tabs = {
    microscope: document.getElementById('xaiTabMicroscope'),
    faithfulness: document.getElementById('xaiTabFaithfulness'),
    studio: document.getElementById('xaiTabStudio')
  };

  buttons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const key = btn.getAttribute('data-xai-tab');
      buttons.forEach((b) => b.classList.remove('is-active'));
      btn.classList.add('is-active');
      Object.entries(tabs).forEach(([k, el]) => {
        if (el) {
          el.hidden = (k !== key);
          if (k === key) window.FraudSpotterMotion?.onPanelSwap(el);
        }
      });
    });
  });
}

function initFolioObserver() {
  const label = document.getElementById('folioChapterLabel');
  const links = document.querySelectorAll('.folio-link');
  const sections = document.querySelectorAll('section[data-chapter]');
  if (!sections.length) return;

  const observer = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      const chapter = entry.target.getAttribute('data-chapter');
      const id = entry.target.getAttribute('id');
      if (label && chapter) label.textContent = chapter;
      links.forEach((lnk) => {
        lnk.classList.toggle('is-active', lnk.getAttribute('href') === `#${id}`);
      });
    });
  }, { rootMargin: '-25% 0px -55% 0px' });

  sections.forEach((s) => observer.observe(s));
}

function initFullscreen() {
  const btn = document.getElementById('btnFullscreen');
  if (!btn) return;
  btn.addEventListener('click', () => {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen().catch(() => {});
      btn.textContent = 'Exit Fullscreen';
    } else if (document.exitFullscreen) {
      document.exitFullscreen();
      btn.textContent = 'Fullscreen';
    }
  });
}

function initPanRailOverflow() {
  const rail = document.querySelector('.benchmarks-rail');
  if (!rail) return;
  const ensure = () => {
    if (rail.scrollWidth - window.innerWidth <= 0) {
      rail.style.minWidth = `${window.innerWidth * 1.45}px`;
    }
  };
  window.addEventListener('resize', ensure);
  ensure();
}
