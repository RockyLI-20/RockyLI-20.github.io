import {math} from './math.mjs?v=07ed9183e98f';
import {
  DIFFUSION_DEFAULTS,
  buildDiffusionTrajectory,
  buildMask,
  computeMeanImputation,
  parseFashionBundle
} from './diffusion-math.mjs?v=07ed9183e98f';

const details = document.getElementById('diffusion-inpainting');

if (details) {
  const styles = getComputedStyle(document.documentElement);
  const accentColor = styles.getPropertyValue('--accent').trim() || '#245d5b';
  const evidenceColor = styles.getPropertyValue('--evidence').trim() || '#5e5379';
  const mutedColor = styles.getPropertyValue('--muted').trim() || '#5f6764';
  const ruleColor = styles.getPropertyValue('--rule').trim() || '#d8d8c8';

  const itemRadios = [...details.querySelectorAll('input[name="diff-item"]')];
  const maskRadios = [...details.querySelectorAll('input[name="diff-mask"]')];
  const stepsInput = document.getElementById('diff-steps');
  const stepsOutput = document.getElementById('diff-steps-value');
  const truthToggle = document.getElementById('diff-reveal-truth');
  const liveBtn = document.getElementById('diff-live');
  const stepBtn = document.getElementById('diff-step');
  const resetBtn = document.getElementById('diff-reset');
  const countOutput = document.getElementById('diff-step-count');

  const obsCanvas = document.getElementById('diff-obs-canvas');
  const fwdCanvas = document.getElementById('diff-fwd-canvas');
  const revCanvas = document.getElementById('diff-rev-canvas');
  const baseCanvas = document.getElementById('diff-base-canvas');
  const sampleCanvases = [
    document.getElementById('diff-sample-0'),
    document.getElementById('diff-sample-1'),
    document.getElementById('diff-sample-2')
  ];
  const filmstripHost = document.getElementById('diff-filmstrip');
  const rmseCanvas = document.getElementById('diff-rmse-canvas');

  const obsCaption = document.getElementById('diff-obs-caption');
  const fwdBadge = document.getElementById('diff-fwd-badge');
  const fwdCaption = document.getElementById('diff-fwd-caption');
  const revBadge = document.getElementById('diff-rev-badge');
  const revCaption = document.getElementById('diff-rev-caption');
  const baseTitle = document.getElementById('diff-base-title');
  const baseBadge = document.getElementById('diff-base-badge');
  const baseSubtitle = document.getElementById('diff-base-subtitle');
  const baseCaption = document.getElementById('diff-base-caption');
  const filmstripCaption = document.getElementById('diff-filmstrip-caption');
  const rmseCaption = document.getElementById('diff-rmse-caption');

  const assetQuery = new URL(import.meta.url).search;
  const bundleUrl = new URL(`./fashion-diffusion-v1.bin${assetQuery}`, import.meta.url).href;

  let bundle = null;
  let loadPromise = null;
  let mask = null;
  let meanResult = null;
  let trajectory = null;
  let filmSlots = [];
  let activeSampleIdx = 0;

  let currentFrame = 0;
  let playing = false;
  let rafId = 0;
  let frameStartMs = 0;

  // Reusable offscreen 28x28 canvas for crisp smooth upscaling
  const smallCanvas = document.createElement('canvas');
  smallCanvas.width = 28;
  smallCanvas.height = 28;
  const smallCtx = smallCanvas.getContext('2d');
  let smallImgData = smallCtx.createImageData(28, 28);

  function getSelectedItemIdx() {
    const id = itemRadios.find(r => r.checked)?.value || DIFFUSION_DEFAULTS.itemId;
    if (!bundle) return 0;
    const idx = bundle.testMeta.findIndex(m => m.id === id);
    return idx >= 0 ? idx : 0;
  }

  function getSelectedMaskMode() {
    return maskRadios.find(r => r.checked)?.value || DIFFUSION_DEFAULTS.maskMode;
  }

  function getSelectedSteps() {
    const val = Number(stepsInput?.value);
    return Number.isFinite(val) ? val : DIFFUSION_DEFAULTS.T;
  }

  function stopPlayback() {
    playing = false;
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    if (liveBtn) liveBtn.textContent = 'Run live';
  }

  function prepareCanvas(canvas, aspectW = 1, aspectH = 1) {
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(48, Math.round(rect.width || canvas.clientWidth || 140));
    const h = Math.max(48, Math.round(rect.height || (w * aspectH) / aspectW));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const tw = Math.round(w * dpr);
    const th = Math.round(h * dpr);
    if (canvas.width !== tw || canvas.height !== th) {
      canvas.width = tw;
      canvas.height = th;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return {ctx, w, h};
  }

  function drawItemPixels(canvas, pixelsU8, {maskOverlay = null, hideMissing = false, blendNext = null, blendFrac = 0} = {}) {
    if (!canvas || !pixelsU8 || !bundle) return;
    const size = bundle.size;
    if (smallCanvas.width !== size || smallCanvas.height !== size) {
      smallCanvas.width = size;
      smallCanvas.height = size;
      smallImgData = smallCtx.createImageData(size, size);
    }
    const {ctx, w, h} = prepareCanvas(canvas, 1, 1);
    const data = smallImgData.data;
    const n = pixelsU8.length;

    for (let i = 0; i < n; i += 1) {
      const off = i * 4;
      if (hideMissing && maskOverlay && maskOverlay[i] < 0.5) {
        const r = Math.floor(i / size);
        const c = i % size;
        const stripe = ((r + c) & 3) === 0;
        data[off] = stripe ? 218 : 234;
        data[off + 1] = stripe ? 209 : 227;
        data[off + 2] = stripe ? 193 : 211;
        data[off + 3] = 255;
      } else {
        let g = pixelsU8[i];
        if (blendNext && blendFrac > 0) {
          g = Math.round(g + (blendNext[i] - g) * blendFrac);
        }
        const inv = 255 - g;
        data[off] = Math.max(24, Math.min(255, Math.round(inv * 0.96 + 9)));
        data[off + 1] = Math.max(26, Math.min(254, Math.round(inv * 0.95 + 9)));
        data[off + 2] = Math.max(25, Math.min(248, Math.round(inv * 0.91 + 10)));
        data[off + 3] = 255;
      }
    }

    smallCtx.putImageData(smallImgData, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(smallCanvas, 0, 0, w, h);

    if (maskOverlay && !hideMissing && getSelectedMaskMode() !== 'random_60') {
      const mode = getSelectedMaskMode();
      ctx.save();
      ctx.strokeStyle = 'rgba(163, 71, 57, 0.58)';
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 3]);
      if (mode === 'left_half') {
        ctx.beginPath();
        ctx.moveTo(w * 0.5, 0);
        ctx.lineTo(w * 0.5, h);
        ctx.stroke();
      } else if (mode === 'top_half') {
        ctx.beginPath();
        ctx.moveTo(0, h * 0.5);
        ctx.lineTo(w, h * 0.5);
        ctx.stroke();
      } else if (mode === 'center_box') {
        ctx.strokeRect(w * 0.25, h * 0.25, w * 0.5, h * 0.5);
      }
      ctx.restore();
    }
  }

  function buildFilmstrip() {
    if (!filmstripHost || !trajectory) return;
    const {frames, forwardEndIndex, schedule} = trajectory;
    const total = frames.length - 1;
    const revSpan = Math.max(1, total - forwardEndIndex);
    const T = schedule.T;

    const specs = [
      {idx: 0, phase: 'forward', phaseLabel: 'Encode', tag: 't = 0', useForwardObs: true},
      {idx: Math.round(forwardEndIndex * 0.5), phase: 'forward', phaseLabel: 'Encode', tag: `t = ${Math.round(T * 0.5)}`, useForwardObs: true},
      {idx: forwardEndIndex, phase: 'forward', phaseLabel: 'Noise', tag: `t = ${T}`, useForwardObs: false},
      {idx: forwardEndIndex + Math.round(revSpan * 0.35), phase: 'reverse', phaseLabel: 'Decode', tag: `t ≈ ${Math.round(T * 0.65)}`, useForwardObs: false},
      {idx: forwardEndIndex + Math.round(revSpan * 0.72), phase: 'reverse', phaseLabel: 'Decode', tag: `t ≈ ${Math.round(T * 0.25)}`, useForwardObs: false},
      {idx: total, phase: 'reverse', phaseLabel: 'Restored', tag: 't = 0', useForwardObs: false}
    ];

    filmstripHost.replaceChildren();
    filmSlots = specs.map(spec => {
      const slot = document.createElement('div');
      slot.className = 'diff-film-slot';
      slot.dataset.phase = spec.phase;
      const cv = document.createElement('canvas');
      const phaseEl = document.createElement('span');
      phaseEl.className = 'diff-film-phase';
      phaseEl.textContent = spec.phaseLabel;
      const tagEl = document.createElement('span');
      tagEl.className = 'diff-film-tag';
      tagEl.textContent = spec.tag;
      slot.append(phaseEl, cv, tagEl);
      filmstripHost.append(slot);
      return {...spec, el: slot, canvas: cv};
    });
  }

  function updateFilmstrip(frameIdx) {
    if (!trajectory || !filmSlots.length) return;
    let activeSlotIdx = 0;
    for (let i = 0; i < filmSlots.length; i += 1) {
      if (frameIdx >= filmSlots[i].idx) activeSlotIdx = i;
    }

    filmSlots.forEach((slot, i) => {
      const f = trajectory.frames[slot.idx];
      const pixels = slot.useForwardObs ? f.forwardObsU8 : f.samplesU8[activeSampleIdx];
      drawItemPixels(slot.canvas, pixels, {
        maskOverlay: slot.useForwardObs ? mask : null,
        hideMissing: slot.useForwardObs
      });
      slot.el.classList.toggle('is-reached', frameIdx >= slot.idx);
      slot.el.classList.toggle('is-active', i === activeSlotIdx);
    });
  }

  function drawRmseChart(frameIdx, blendFrac = 0) {
    if (!rmseCanvas || !trajectory || !meanResult) return;
    const {ctx, w, h} = prepareCanvas(rmseCanvas, 1.38, 1);
    const {frames, forwardEndIndex, schedule} = trajectory;
    const total = frames.length - 1;
    const revCount = Math.max(1, total - forwardEndIndex);
    const T = schedule.T;

    ctx.clearRect(0, 0, w, h);

    const padL = 44;
    const padR = 16;
    const padT = 30;
    const padB = 28;
    const innerW = w - padL - padR;
    const innerH = h - padT - padB;

    // Collect reverse RMSE series
    let maxRmse = Math.max(0.45, meanResult.rmse * 1.25);
    for (let i = forwardEndIndex + 1; i <= total; i += 1) {
      if (frames[i].rmse > maxRmse) maxRmse = frames[i].rmse;
    }
    const yMax = Math.ceil(maxRmse * 10) / 10;

    const xOfRev = revIdx => padL + (revIdx / revCount) * innerW;
    const yOfVal = v => padT + innerH * (1 - Math.max(0, Math.min(yMax, v)) / yMax);

    // Header row strictly above plot box (zero overlap)
    ctx.font = '600 10.5px "Source Sans 3", sans-serif';
    ctx.fillStyle = mutedColor;
    ctx.textAlign = 'left';
    ctx.fillText('↑ RMSE', padL, 14);

    // Right-aligned inline legend
    const legR = padL + innerW;
    ctx.textAlign = 'right';
    ctx.fillStyle = evidenceColor;
    const meanTxt = `Mean (${meanResult.rmse.toFixed(3)})`;
    ctx.fillText(meanTxt, legR, 14);
    const meanW = ctx.measureText(meanTxt).width;

    ctx.fillStyle = accentColor;
    ctx.fillText('Diffusion', legR - meanW - 18, 14);

    // Horizontal gridlines
    ctx.strokeStyle = ruleColor;
    ctx.lineWidth = 1;
    const ticks = [0, yMax * 0.5, yMax];
    ctx.fillStyle = mutedColor;
    ctx.font = '500 10px "Source Sans 3", sans-serif';
    ctx.textAlign = 'right';
    for (const tv of ticks) {
      const y = yOfVal(tv);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + innerW, y);
      ctx.stroke();
      ctx.fillText(tv.toFixed(2), padL - 6, y + 3.5);
    }

    // Dashed purple Mean Imputation baseline line
    const yBase = yOfVal(meanResult.rmse);
    ctx.save();
    ctx.strokeStyle = evidenceColor;
    ctx.lineWidth = 1.6;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, yBase);
    ctx.lineTo(padL + innerW, yBase);
    ctx.stroke();
    ctx.restore();

    // Live Diffusion RMSE trajectory during Reverse decoding (t = T -> 0)
    const revProgress = Math.max(0, frameIdx - forwardEndIndex);
    if (revProgress > 0) {
      ctx.strokeStyle = accentColor;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      let started = false;
      for (let i = forwardEndIndex + 1; i <= frameIdx; i += 1) {
        const x = xOfRev(i - forwardEndIndex);
        const y = yOfVal(frames[i].rmse);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      let curX = xOfRev(revProgress);
      let curY = yOfVal(frames[frameIdx].rmse);
      if (blendFrac > 0 && frameIdx < total && frames[frameIdx + 1].rmse !== null) {
        const nextR = frames[frameIdx + 1].rmse;
        const curR = frames[frameIdx].rmse;
        curX = xOfRev(revProgress + blendFrac);
        curY = yOfVal(curR + (nextR - curR) * blendFrac);
        ctx.lineTo(curX, curY);
      }
      ctx.stroke();

      // Current marker dot
      ctx.fillStyle = '#fffefa';
      ctx.strokeStyle = accentColor;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(curX, curY, 4.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    } else {
      ctx.fillStyle = mutedColor;
      ctx.font = '500 11px "Source Sans 3", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Curve draws during reverse decoding (T → 0)', padL + innerW / 2, padT + innerH * 0.58);
    }

    // Bottom axis labels
    ctx.fillStyle = mutedColor;
    ctx.font = '500 10px "Source Sans 3", sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(`t = ${T}`, padL, h - 8);
    ctx.textAlign = 'right';
    ctx.fillText('t = 0 (restored) →', padL + innerW, h - 8);
  }

  function renderFrame(frameIdx, blendFrac = 0) {
    if (!bundle || !trajectory || !mask || !meanResult) return;
    const total = trajectory.frames.length - 1;
    const idx = Math.max(0, Math.min(total, frameIdx));
    const fCur = trajectory.frames[idx];
    const fNext = trajectory.frames[Math.min(total, idx + 1)];
    const T = trajectory.schedule.T;

    // 1. Observed input
    drawItemPixels(obsCanvas, trajectory.truthU8, {maskOverlay: mask, hideMissing: true});

    // 2. Forward noised observed state
    drawItemPixels(fwdCanvas, fCur.forwardObsU8, {
      maskOverlay: mask,
      hideMissing: true,
      blendNext: fNext.forwardObsU8,
      blendFrac
    });

    // 3. Diffusion Model restoration + 3 parallel posterior thumbnails
    const showNext = fCur.phase === fNext.phase;
    drawItemPixels(revCanvas, fCur.samplesU8[activeSampleIdx], {
      maskOverlay: mask,
      blendNext: showNext ? fNext.samplesU8[activeSampleIdx] : null,
      blendFrac: showNext ? blendFrac : 0
    });

    sampleCanvases.forEach((sc, sIdx) => {
      drawItemPixels(sc, fCur.samplesU8[sIdx], {
        blendNext: showNext ? fNext.samplesU8[sIdx] : null,
        blendFrac: showNext ? blendFrac : 0
      });
      sc?.closest('.diff-thumb-btn')?.classList.toggle('is-active', sIdx === activeSampleIdx);
    });

    // 4. Mean Imputation vs Ground Truth
    const showTruth = Boolean(truthToggle?.checked);
    if (showTruth) {
      baseTitle.textContent = '4. Ground Truth';
      if (baseBadge) baseBadge.textContent = 'Truth';
      baseSubtitle.textContent = 'Held-out test image';
      drawItemPixels(baseCanvas, trajectory.truthU8);
      baseCaption.textContent = `Mean RMSE ${meanResult.rmse.toFixed(3)}`;
    } else {
      baseTitle.textContent = '4. Mean Imputation';
      if (baseBadge) baseBadge.textContent = 'Baseline';
      baseSubtitle.innerHTML = `Pixel mean ${math('\\bar x_{\\mathrm{mis}}')}`;
      drawItemPixels(baseCanvas, meanResult.pixelsU8, {maskOverlay: mask});
      baseCaption.textContent = `RMSE ${meanResult.rmse.toFixed(3)}`;
    }

    const missingPct = Math.round((mask.reduce((a, v) => a + (v < 0.5 ? 1 : 0), 0) / mask.length) * 100);
    obsCaption.textContent = `${missingPct}% missing`;

    if (fCur.phase === 'forward') {
      fwdBadge.textContent = `t = ${fCur.t}`;
      fwdBadge.dataset.phase = 'forward';
      revBadge.textContent = `Encode · t = ${fCur.t}`;
      revBadge.dataset.phase = 'forward';
      fwdCaption.innerHTML = `Forward noise ${math(`t=${fCur.t}`)}`;
      revCaption.innerHTML = `Diffusing to ${math('\\mathcal N(0,I)')}`;
    } else if (fCur.phase === 'resample') {
      fwdBadge.textContent = `t = ${fCur.t}`;
      fwdBadge.dataset.phase = 'resample';
      revBadge.textContent = `RePaint · t = ${fCur.t}`;
      revBadge.dataset.phase = 'resample';
      fwdCaption.innerHTML = `Synced at ${math(`t=${fCur.t}`)}`;
      revCaption.textContent = `RePaint jump · RMSE ${fCur.rmse.toFixed(3)}`;
    } else {
      fwdBadge.textContent = `t = ${fCur.t}`;
      fwdBadge.dataset.phase = 'reverse';
      revBadge.textContent = fCur.t === 0 ? 'Done · t = 0' : `Decode · t = ${fCur.t}`;
      revBadge.dataset.phase = 'reverse';
      fwdCaption.innerHTML = fCur.t === 0 ? `Exact ${math('x_{\\mathrm{obs}}')}` : `Synced at ${math(`t=${fCur.t}`)}`;
      revCaption.textContent =
        idx === total
          ? `Sample ${activeSampleIdx + 1} · RMSE ${trajectory.finalRmses[activeSampleIdx].toFixed(3)}`
          : `RMSE ${fCur.rmse.toFixed(3)}`;
    }

    countOutput.textContent =
      idx === 0
        ? `Ready · t = 0 / ${T}`
        : idx === total
          ? `Done · t = 0 / ${T}`
          : fCur.phase === 'forward'
            ? `Encode · t = ${fCur.t} / ${T}`
            : fCur.phase === 'resample'
              ? `RePaint · t = ${fCur.t} / ${T}`
              : `Decode · t = ${fCur.t} / ${T}`;

    filmstripCaption.textContent = 'Top row: forward encoding (0 → T). Bottom row: reverse decoding (T → 0).';
    const rmseReduction = Math.max(0, Math.round((1 - trajectory.meanFinalRmse / meanResult.rmse) * 100));
    rmseCaption.textContent =
      idx === total
        ? `Final RMSE ${trajectory.meanFinalRmse.toFixed(3)} vs Mean ${meanResult.rmse.toFixed(3)} (−${rmseReduction}%).`
        : `Target baseline: Mean Imputation RMSE ${meanResult.rmse.toFixed(3)}.`;

    updateFilmstrip(idx);
    drawRmseChart(idx, blendFrac);
  }

  function rebuildExperiment({keepFrame = false} = {}) {
    if (!bundle) return;
    stopPlayback();
    const itemIdx = getSelectedItemIdx();
    const maskMode = getSelectedMaskMode();
    const T = getSelectedSteps();
    if (stepsOutput) stepsOutput.textContent = String(T);
    mask = buildMask(maskMode, bundle.size);
    meanResult = computeMeanImputation(bundle, itemIdx, mask);
    trajectory = buildDiffusionTrajectory(bundle, itemIdx, mask, {
      T,
      sampler: 'repaint',
      nSamples: DIFFUSION_DEFAULTS.nSamples,
      seed: 202605 + itemIdx * 17
    });
    buildFilmstrip();
    if (!keepFrame) currentFrame = 0;
    renderFrame(currentFrame, 0);
  }

  function stepAnimation(now) {
    if (!playing || !trajectory) return;
    const total = trajectory.frames.length - 1;
    if (currentFrame >= total) {
      stopPlayback();
      renderFrame(total, 0);
      return;
    }
    const fCur = trajectory.frames[currentFrame];
    const stepMs = fCur.phase === 'forward' ? 165 : fCur.phase === 'resample' ? 145 : 115;
    if (!frameStartMs) frameStartMs = now;
    const elapsed = now - frameStartMs;
    if (elapsed >= stepMs) {
      currentFrame += 1;
      frameStartMs = now;
      if (currentFrame >= total) {
        stopPlayback();
        renderFrame(total, 0);
        return;
      }
      renderFrame(currentFrame, 0);
    } else {
      renderFrame(currentFrame, elapsed / stepMs);
    }
    rafId = requestAnimationFrame(stepAnimation);
  }

  function startPlayback() {
    if (!trajectory) return;
    const total = trajectory.frames.length - 1;
    if (currentFrame >= total) currentFrame = 0;
    playing = true;
    frameStartMs = 0;
    liveBtn.textContent = 'Pause';
    rafId = requestAnimationFrame(stepAnimation);
  }

  async function ensureLoaded() {
    if (bundle) return;
    if (!loadPromise) {
      if (countOutput) countOutput.textContent = 'Loading…';
      loadPromise = fetch(bundleUrl)
        .then(r => {
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          return r.arrayBuffer();
        })
        .then(ab => {
          bundle = parseFashionBundle(ab);
          liveBtn.disabled = false;
          stepBtn.disabled = false;
          resetBtn.disabled = false;
          rebuildExperiment();
        })
        .catch(err => {
          if (countOutput) countOutput.textContent = `Load error (${err.message})`;
        });
    }
    return loadPromise;
  }

  details.addEventListener('toggle', () => {
    if (details.open) {
      ensureLoaded().then(() => {
        if (trajectory) renderFrame(currentFrame, 0);
      });
    } else {
      stopPlayback();
    }
  });

  for (const r of [...itemRadios, ...maskRadios]) {
    r.addEventListener('change', () => rebuildExperiment());
  }

  stepsInput?.addEventListener('input', () => rebuildExperiment());

  truthToggle?.addEventListener('change', () => renderFrame(currentFrame, 0));

  liveBtn?.addEventListener('click', () => {
    if (!trajectory) return;
    if (playing) stopPlayback();
    else startPlayback();
  });

  stepBtn?.addEventListener('click', () => {
    if (!trajectory) return;
    stopPlayback();
    const total = trajectory.frames.length - 1;
    currentFrame = currentFrame >= total ? 0 : currentFrame + 1;
    renderFrame(currentFrame, 0);
  });

  resetBtn?.addEventListener('click', () => {
    stopPlayback();
    for (const r of itemRadios) r.checked = r.value === DIFFUSION_DEFAULTS.itemId;
    for (const r of maskRadios) r.checked = r.value === DIFFUSION_DEFAULTS.maskMode;
    if (stepsInput) stepsInput.value = String(DIFFUSION_DEFAULTS.T);
    if (stepsOutput) stepsOutput.textContent = String(DIFFUSION_DEFAULTS.T);
    if (truthToggle) truthToggle.checked = false;
    activeSampleIdx = 0;
    rebuildExperiment();
  });

  sampleCanvases.forEach((sc, idx) => {
    sc?.closest('.diff-thumb-btn')?.addEventListener('click', () => {
      activeSampleIdx = idx;
      renderFrame(currentFrame, 0);
    });
  });

  window.addEventListener('resize', () => {
    if (details.open && trajectory) renderFrame(currentFrame, 0);
  });

  if (details.open) ensureLoaded();
}
