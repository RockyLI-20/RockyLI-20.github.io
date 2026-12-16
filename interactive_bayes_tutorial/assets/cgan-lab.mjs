import {
  CGAN_DEFAULTS,
  generateComparisonAtEpoch,
  interpolateHistory,
  parseCganBundle,
  sampleNoiseBatch,
  summarizeDMatrix
} from './cgan-math.mjs?v=394abbcf88fe';
import {math, tex} from './math.mjs?v=394abbcf88fe';

const PALETTE = {
  cgan: '#244d4f',
  cganBright: '#1f6c70',
  vanilla: '#b24c38',
  truth: '#53406d',
  ink: '#1d2426',
  muted: '#596162',
  gridLine: 'rgba(26, 36, 39, 0.08)'
};

function setupCanvas(canvas, logicalW, logicalH) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const pxW = Math.round(logicalW * dpr);
  const pxH = Math.round(logicalH * dpr);
  if (canvas.width !== pxW || canvas.height !== pxH) {
    canvas.width = pxW;
    canvas.height = pxH;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, logicalW, logicalH);
  return ctx;
}

const digitOffscreen = document.createElement('canvas');

function drawDigitTile(ctx, pixels, side, x, y, size) {
  if (digitOffscreen.width !== side || digitOffscreen.height !== side) {
    digitOffscreen.width = side;
    digitOffscreen.height = side;
  }
  const octx = digitOffscreen.getContext('2d');
  const img = octx.createImageData(side, side);
  for (let i = 0; i < pixels.length; i += 1) {
    const v = pixels[i];
    const idx = i * 4;
    img.data[idx] = Math.round(251 - v * 223);
    img.data[idx + 1] = Math.round(250 - v * 215);
    img.data[idx + 2] = Math.round(246 - v * 208);
    img.data[idx + 3] = 255;
  }
  octx.putImageData(img, 0, 0);

  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(digitOffscreen, x, y, size, size);
  ctx.restore();
}

function drawDigitGrid(canvas, items, imgSide, isConditional) {
  const W = 360;
  const H = 276;
  const ctx = setupCanvas(canvas, W, H);

  const cols = 3;
  const rows = 3;
  const tile = 78;
  const gap = 11;
  const gridW = cols * tile + (cols - 1) * gap;
  const gridH = rows * tile + (rows - 1) * gap;
  const startX = Math.round((W - gridW) / 2);
  const startY = Math.round((H - gridH) / 2);

  for (let i = 0; i < items.length; i += 1) {
    const col = i % cols;
    const row = Math.floor(i / cols);
    const tx = startX + col * (tile + gap);
    const ty = startY + row * (tile + gap);
    const item = items[i];

    ctx.save();
    ctx.beginPath();
    ctx.roundRect(tx, ty, tile, tile, 6);
    ctx.clip();
    drawDigitTile(ctx, item.pixels, imgSide, tx + 3, ty + 3, tile - 6);
    ctx.restore();

    ctx.strokeStyle = item.matches
      ? (isConditional ? 'rgba(31, 108, 112, 0.58)' : 'rgba(31, 108, 112, 0.48)')
      : 'rgba(26, 36, 39, 0.16)';
    ctx.lineWidth = item.matches ? 1.5 : 1;
    ctx.beginPath();
    ctx.roundRect(tx, ty, tile, tile, 6);
    ctx.stroke();

    ctx.fillStyle = 'rgba(89, 97, 98, 0.78)';
    ctx.font = '600 9.5px "Source Sans 3", sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(`z${i + 1}`, tx + 5, ty + tile - 5);

    const pillW = 16;
    const pillH = 15;
    const px = tx + tile - pillW - 4;
    const py = ty + 4;
    ctx.fillStyle = item.matches ? 'rgba(31, 108, 112, 0.90)' : 'rgba(178, 76, 56, 0.16)';
    ctx.beginPath();
    ctx.roundRect(px, py, pillW, pillH, 4);
    ctx.fill();

    ctx.fillStyle = item.matches ? '#ffffff' : PALETTE.vanilla;
    ctx.font = '700 10px "Source Sans 3", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(String(item.pred), px + pillW / 2, py + 11);
  }
}

function drawConvergenceChart(canvas, bundle, currentEpoch) {
  const W = 360;
  const H = 204;
  const ctx = setupCanvas(canvas, W, H);
  const pad = {left: 42, right: 16, top: 20, bottom: 34};
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const maxEp = bundle.maxEpoch;
  const xPos = ep => pad.left + (ep / maxEp) * pw;
  const yPos = v => pad.top + (1 - v) * ph;

  ctx.strokeStyle = PALETTE.gridLine;
  ctx.lineWidth = 1;
  for (const yv of [0, 0.2, 0.4, 0.6, 0.8, 1.0]) {
    const y = yPos(yv);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
  }

  ctx.save();
  ctx.strokeStyle = 'rgba(26, 36, 39, 0.40)';
  ctx.lineWidth = 1.2;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(pad.left, yPos(0.2));
  ctx.lineTo(W - pad.right, yPos(0.2));
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = PALETTE.muted;
  ctx.font = '600 9.5px "Source Sans 3", sans-serif';
  ctx.textAlign = 'right';
  ctx.fillText('Chance 20%', W - pad.right - 2, yPos(0.2) - 5);

  ctx.save();
  ctx.strokeStyle = 'rgba(36, 77, 79, 0.38)';
  ctx.lineWidth = 1.25;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(xPos(currentEpoch), pad.top);
  ctx.lineTo(xPos(currentEpoch), pad.top + ph);
  ctx.stroke();
  ctx.restore();

  const drawSeries = (hist, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.05;
    ctx.beginPath();
    for (let i = 0; i < hist.length; i += 1) {
      const px = xPos(hist[i].epoch);
      const py = yPos(hist[i].match);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    const cur = interpolateHistory(hist, currentEpoch);
    ctx.fillStyle = color;
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(xPos(cur.epoch), yPos(cur.match), 4.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    return cur;
  };

  const vanCur = drawSeries(bundle.vanillaHistory, PALETTE.vanilla);
  const cganCur = drawSeries(bundle.cganHistory, PALETTE.cganBright);

  ctx.strokeStyle = 'rgba(26, 36, 39, 0.24)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, pad.top + ph);
  ctx.lineTo(W - pad.right, pad.top + ph);
  ctx.stroke();

  ctx.fillStyle = PALETTE.muted;
  ctx.font = '400 10px "Source Sans 3", sans-serif';
  ctx.textAlign = 'right';
  for (const yv of [0, 0.5, 1]) {
    ctx.fillText(`${Math.round(yv * 100)}%`, pad.left - 6, yPos(yv) + 3.5);
  }
  ctx.textAlign = 'center';
  const tickStep = maxEp <= 200 ? 50 : 100;
  for (let ep = 0; ep <= maxEp; ep += tickStep) {
    ctx.fillText(String(ep), xPos(ep), pad.top + ph + 14);
  }
  ctx.fillText('Training epoch', pad.left + pw / 2, H - 5);

  ctx.font = '600 10px "Source Sans 3", sans-serif';
  ctx.textAlign = 'left';
  ctx.fillStyle = PALETTE.cganBright;
  ctx.fillText(`— CGAN (${Math.round(cganCur.match * 100)}%)`, pad.left + 8, pad.top + 11);
  ctx.fillStyle = PALETTE.vanilla;
  ctx.fillText(`— Conventional (${Math.round(vanCur.match * 100)}%)`, pad.left + 106, pad.top + 11);
}

function drawDMatrix(canvas, dMatrix, activeTarget) {
  const W = 360;
  const H = 204;
  const ctx = setupCanvas(canvas, W, H);
  const K = dMatrix.length;

  const cellW = 42;
  const cellH = 26;
  const gridW = K * cellW;
  const gridH = K * cellH;
  const startX = Math.round((W - gridW) / 2) + 14;
  const startY = 34;

  ctx.fillStyle = PALETTE.muted;
  ctx.font = '600 10px "Source Sans 3", sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('Condition label y fed to D(x | y)', startX + gridW / 2, 12);

  for (let j = 0; j < K; j += 1) {
    const cx = startX + j * cellW + cellW / 2;
    ctx.fillStyle = j === activeTarget ? PALETTE.cganBright : PALETTE.muted;
    ctx.font = j === activeTarget ? '700 11px "Source Sans 3", sans-serif' : '600 10.5px "Source Sans 3", sans-serif';
    ctx.fillText(String(j), cx, startY - 7);
  }

  ctx.save();
  ctx.translate(startX - 38, startY + gridH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillStyle = PALETTE.muted;
  ctx.font = '600 10px "Source Sans 3", sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('Real digit x', 0, 0);
  ctx.restore();

  for (let i = 0; i < K; i += 1) {
    const ry = startY + i * cellH;
    ctx.fillStyle = i === activeTarget ? PALETTE.cganBright : PALETTE.muted;
    ctx.font = i === activeTarget ? '700 11px "Source Sans 3", sans-serif' : '600 10.5px "Source Sans 3", sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText(String(i), startX - 9, ry + cellH / 2 + 4);

    for (let j = 0; j < K; j += 1) {
      const rx = startX + j * cellW;
      const v = dMatrix[i][j];
      const t = Math.min(1, v / 0.56);
      const r = Math.round(250 - t * 214);
      const g = Math.round(248 - t * 140);
      const b = Math.round(242 - t * 130);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(rx + 1, ry + 1, cellW - 2, cellH - 2);

      ctx.fillStyle = t > 0.55 ? '#ffffff' : PALETTE.ink;
      ctx.font = i === j ? '700 10.5px "Source Sans 3", sans-serif' : '400 10px "Source Sans 3", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(v.toFixed(2), rx + cellW / 2, ry + cellH / 2 + 3.5);
    }
  }

  ctx.strokeStyle = PALETTE.cganBright;
  ctx.lineWidth = 2;
  ctx.strokeRect(startX + activeTarget * cellW + 0.5, startY + 0.5, cellW - 1, gridH - 1);

  ctx.strokeStyle = 'rgba(26, 36, 39, 0.22)';
  ctx.lineWidth = 1;
  ctx.strokeRect(startX, startY, gridW, gridH);

  ctx.fillStyle = PALETTE.muted;
  ctx.font = '400 9.5px "Source Sans 3", sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('Diagonal (x = y) ≈ 0.51 · Wrong label (x ≠ y) rejected ≈ 0.02', startX + gridW / 2, startY + gridH + 17);
}

// Smooth variable pacing: gentle through early digit formation (0..40), steady glide through 40..500
function epochSpeedPerSec(epoch) {
  if (epoch < 25) return 11;
  if (epoch < 60) return 28;
  if (epoch < 160) return 68;
  return 125;
}

async function initCganLab() {
  const root = document.getElementById('cgan-lab');
  if (!root) return;

  const digitBtns = [...root.querySelectorAll('.cgan-digit-btn')];
  const resampleBtn = document.getElementById('cgan-resample');
  const epochInput = document.getElementById('cgan-epoch');
  const epochValue = document.getElementById('cgan-epoch-value');
  const liveBtn = document.getElementById('cgan-live');
  const stepBtn = document.getElementById('cgan-step');
  const resetBtn = document.getElementById('cgan-reset');
  const countEl = document.getElementById('cgan-count');
  const statusEl = document.getElementById('cgan-status');

  const vanSub = document.getElementById('cgan-van-subtitle');
  const condSub = document.getElementById('cgan-cond-subtitle');
  const vanCanvas = document.getElementById('cgan-van-canvas');
  const condCanvas = document.getElementById('cgan-cond-canvas');
  const convCanvas = document.getElementById('cgan-conv-canvas');
  const matCanvas = document.getElementById('cgan-mat-canvas');

  const vanCap = document.getElementById('cgan-van-caption');
  const condCap = document.getElementById('cgan-cond-caption');
  const convCap = document.getElementById('cgan-conv-caption');
  const matCap = document.getElementById('cgan-mat-caption');

  statusEl.textContent = 'Loading 500-epoch MNIST CGAN weights…';

  let bundle = null;
  try {
    const query = new URL(import.meta.url).search || '?v=2';
    const assetUrl = new URL(`./cgan-mnist-v1.bin${query}`, import.meta.url);
    const resp = await fetch(assetUrl);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    bundle = parseCganBundle(await resp.arrayBuffer());
  } catch (err) {
    statusEl.textContent = `Could not load CGAN model weights (${err.message}).`;
    return;
  }

  const dSummary = summarizeDMatrix(bundle.dMatrix);
  const maxEp = bundle.maxEpoch;
  epochInput.min = '0';
  epochInput.max = String(maxEp);
  epochInput.step = '1';

  let state = {
    targetDigit: CGAN_DEFAULTS.targetDigit,
    seed: CGAN_DEFAULTS.defaultSeed,
    epoch: Math.min(CGAN_DEFAULTS.defaultEpoch, maxEp)
  };
  let zBatch = sampleNoiseBatch(state.seed, CGAN_DEFAULTS.batchSize, bundle.zDim);
  let rafId = null;
  let lastTs = 0;

  function stopReplay() {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    liveBtn.textContent = 'Run live';
  }

  function renderAll() {
    const epFloat = state.epoch;
    const epDisp = Math.round(epFloat);
    epochInput.value = String(epDisp);
    epochValue.textContent = String(epDisp);
    countEl.textContent = `Epoch ${epDisp}/${maxEp}`;

    digitBtns.forEach(btn => {
      const active = Number(btn.dataset.digit) === state.targetDigit;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });

    vanSub.innerHTML = `Ignores target label ${math(tex`y=${state.targetDigit}`)}`;
    condSub.innerHTML = `Conditioned on target label ${math(tex`y=${state.targetDigit}`)}`;

    const res = generateComparisonAtEpoch(bundle, epFloat, state.targetDigit, zBatch);

    drawDigitGrid(vanCanvas, res.vanilla, bundle.imgSide, false);
    drawDigitGrid(condCanvas, res.cgan, bundle.imgSide, true);
    drawConvergenceChart(convCanvas, bundle, epFloat);
    drawDMatrix(matCanvas, bundle.dMatrix, state.targetDigit);

    const n = zBatch.length;
    vanCap.innerHTML = `Target match <strong>${res.vanillaMatches}/${n}</strong> (${Math.round(res.vanillaMatchRate * 100)}%) · Uncontrollable mixture`;
    const okCls = res.cganMatchRate >= 0.78 ? 'med-bias-ok' : 'med-bias-warn';
    condCap.innerHTML = `Target match <span class="${okCls}">${res.cganMatches}/${n}</span> (${Math.round(res.cganMatchRate * 100)}%) · Style from ${math(tex`z`)}, class from ${math(tex`y`)}`;

    const vanH = interpolateHistory(bundle.vanillaHistory, epFloat);
    const cganH = interpolateHistory(bundle.cganHistory, epFloat);
    convCap.innerHTML = `Epoch ${epDisp}: CGAN <strong>${Math.round(cganH.match * 100)}%</strong> vs Conventional <strong>${Math.round(vanH.match * 100)}%</strong> (500 draws)`;
    matCap.innerHTML = `Matched (${math(tex`x=y`)}) mean ${math(tex`D`)} <strong>${dSummary.diagMean.toFixed(2)}</strong> · Mismatched (${math(tex`x\neq y`)}) <strong>${dSummary.offDiagMean.toFixed(2)}</strong>`;

    if (epDisp === 0) {
      statusEl.textContent = 'Epoch 0: Both generators output unformed noise before adversarial training.';
    } else if (epDisp < maxEp) {
      statusEl.textContent = `Epoch ${epDisp}/${maxEp}: Watch CGAN crystallize class y = ${state.targetDigit} while Conventional GAN mixes all 5 digits.`;
    } else {
      statusEl.textContent = `Epoch ${maxEp}: Click digits 0–4 to morph the same noise z₁…z₉ in CGAN while Conventional GAN stays frozen.`;
    }
  }

  function tick(ts) {
    if (!lastTs) lastTs = ts;
    const dt = Math.min(0.05, (ts - lastTs) / 1000);
    lastTs = ts;
    state.epoch = Math.min(maxEp, state.epoch + epochSpeedPerSec(state.epoch) * dt);
    renderAll();
    if (state.epoch >= maxEp) {
      stopReplay();
      return;
    }
    rafId = requestAnimationFrame(tick);
  }

  digitBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      state.targetDigit = Number(btn.dataset.digit);
      renderAll();
    });
  });

  resampleBtn.addEventListener('click', () => {
    state.seed += 137;
    zBatch = sampleNoiseBatch(state.seed, CGAN_DEFAULTS.batchSize, bundle.zDim);
    renderAll();
  });

  epochInput.addEventListener('input', () => {
    stopReplay();
    state.epoch = Number(epochInput.value);
    renderAll();
  });

  liveBtn.addEventListener('click', () => {
    if (rafId !== null) {
      stopReplay();
      return;
    }
    if (state.epoch >= maxEp - 0.5) {
      state.epoch = 0;
      renderAll();
    }
    liveBtn.textContent = 'Stop';
    lastTs = 0;
    rafId = requestAnimationFrame(tick);
  });

  stepBtn.addEventListener('click', () => {
    stopReplay();
    state.epoch = state.epoch >= maxEp ? 0 : Math.min(maxEp, Math.round(state.epoch) + CGAN_DEFAULTS.stepChunk);
    renderAll();
  });

  resetBtn.addEventListener('click', () => {
    stopReplay();
    state = {
      targetDigit: CGAN_DEFAULTS.targetDigit,
      seed: CGAN_DEFAULTS.defaultSeed,
      epoch: Math.min(CGAN_DEFAULTS.defaultEpoch, maxEp)
    };
    zBatch = sampleNoiseBatch(state.seed, CGAN_DEFAULTS.batchSize, bundle.zDim);
    renderAll();
  });

  renderAll();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initCganLab);
} else {
  initCganLab();
}
