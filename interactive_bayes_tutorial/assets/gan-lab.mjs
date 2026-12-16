import {
  GAN_DEFAULTS,
  GAN_TARGETS,
  GanSession
} from './gan-math.mjs?v=394abbcf88fe';
import {math, tex} from './math.mjs?v=394abbcf88fe';

const PALETTE = {
  real: '#53406d',
  realSoft: 'rgba(83, 64, 109, 0.30)',
  fake: '#244d4f',
  fakeBright: '#1f6c70',
  fakeSoft: 'rgba(36, 77, 79, 0.72)',
  dHigh: [36, 108, 112],   // teal (real, D -> 1)
  dMid: [250, 249, 244],   // warm ivory (Nash, D = 0.5)
  dLow: [194, 86, 62],     // terracotta (fake, D -> 0)
  push: '#b87614',
  gridH: 'rgba(36, 77, 79, 0.42)',
  gridV: 'rgba(130, 104, 72, 0.34)',
  axis: 'rgba(26, 36, 39, 0.22)',
  gridLine: 'rgba(26, 36, 39, 0.08)',
  text: '#596162',
  ink: '#1d2426',
  warn: '#b24c38',
  tracked: ['#c94c38', '#d48a1c', '#2b7a78', '#5e4b8b', '#2f6da8', '#8c4f6b']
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

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function discColor(p) {
  const clamped = Math.max(0, Math.min(1, p));
  let r;
  let g;
  let b;
  if (clamped >= 0.5) {
    const t = Math.pow((clamped - 0.5) * 2, 0.85);
    r = lerp(PALETTE.dMid[0], PALETTE.dHigh[0], t * 0.72);
    g = lerp(PALETTE.dMid[1], PALETTE.dHigh[1], t * 0.72);
    b = lerp(PALETTE.dMid[2], PALETTE.dHigh[2], t * 0.72);
  } else {
    const t = Math.pow((0.5 - clamped) * 2, 0.85);
    r = lerp(PALETTE.dMid[0], PALETTE.dLow[0], t * 0.72);
    g = lerp(PALETTE.dMid[1], PALETTE.dLow[1], t * 0.72);
    b = lerp(PALETTE.dMid[2], PALETTE.dLow[2], t * 0.72);
  }
  return [Math.round(r), Math.round(g), Math.round(b)];
}

// Reusable offscreen canvas for smooth bilinear upscaling of D(x) heatmap
const heatOffscreen = document.createElement('canvas');

// 1. Top-Left: Generation — Latent Space z -> Warped Grid G(z) + Tracked Trails
function drawGenerationPanel(canvas, snap) {
  const W = 380;
  const H = 276;
  const ctx = setupCanvas(canvas, W, H);
  const [domLo, domHi] = GAN_DEFAULTS.domain;

  // Left inset: Latent z-space [-2.3, 2.3]^2
  const zBox = {x: 14, y: 58, w: 94, h: 94};
  const zx = v => zBox.x + ((v + 2.3) / 4.6) * zBox.w;
  const zy = v => zBox.y + ((2.3 - v) / 4.6) * zBox.h;

  // Right main arena: Warped data space [-3.2, 3.2]^2
  const xBox = {x: 138, y: 18, w: 228, h: 228};
  const xx = v => xBox.x + ((v - domLo) / (domHi - domLo)) * xBox.w;
  const xy = v => xBox.y + ((domHi - v) / (domHi - domLo)) * xBox.h;

  // --- Draw latent z box ---
  ctx.fillStyle = '#faf9f5';
  ctx.strokeStyle = 'rgba(26, 36, 39, 0.16)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(zBox.x, zBox.y, zBox.w, zBox.h, 5);
  ctx.fill();
  ctx.stroke();

  ctx.save();
  ctx.beginPath();
  ctx.rect(zBox.x, zBox.y, zBox.w, zBox.h);
  ctx.clip();

  ctx.lineWidth = 0.9;
  ctx.strokeStyle = PALETTE.gridH;
  for (const line of snap.latentGridH) {
    ctx.beginPath();
    for (let i = 0; i < line.length; i += 1) {
      const px = zx(line[i][0]);
      const py = zy(line[i][1]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }
  ctx.strokeStyle = PALETTE.gridV;
  for (const line of snap.latentGridV) {
    ctx.beginPath();
    for (let i = 0; i < line.length; i += 1) {
      const px = zx(line[i][0]);
      const py = zy(line[i][1]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }

  for (let i = 0; i < snap.tracked.length; i += 1) {
    const [u, v] = snap.tracked[i].z;
    ctx.fillStyle = PALETTE.tracked[i % PALETTE.tracked.length];
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.arc(zx(u), zy(v), 3.7, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();

  // Latent box caption
  ctx.fillStyle = PALETTE.text;
  ctx.font = '600 10.5px "Source Sans 3", sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('Noise z ~ N(0, I)', zBox.x + zBox.w / 2, zBox.y - 8);
  ctx.font = '400 10px "Source Sans 3", sans-serif';
  ctx.fillText('Regular 9×9 grid', zBox.x + zBox.w / 2, zBox.y + zBox.h + 15);
  ctx.fillText('6 tracked points', zBox.x + zBox.w / 2, zBox.y + zBox.h + 29);

  // Connecting arrow G(z)
  const arrY = zBox.y + zBox.h / 2;
  ctx.strokeStyle = PALETTE.fake;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(zBox.x + zBox.w + 5, arrY);
  ctx.lineTo(xBox.x - 8, arrY);
  ctx.stroke();
  ctx.fillStyle = PALETTE.fake;
  ctx.beginPath();
  ctx.moveTo(xBox.x - 4, arrY);
  ctx.lineTo(xBox.x - 11, arrY - 3.6);
  ctx.lineTo(xBox.x - 11, arrY + 3.6);
  ctx.closePath();
  ctx.fill();

  ctx.font = '700 11px "Source Sans 3", sans-serif';
  ctx.fillStyle = PALETTE.fake;
  ctx.fillText('G(z)', (zBox.x + zBox.w + xBox.x) / 2 - 1, arrY - 8);

  // --- Draw warped output data space ---
  ctx.fillStyle = '#faf9f5';
  ctx.strokeStyle = 'rgba(26, 36, 39, 0.16)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(xBox.x, xBox.y, xBox.w, xBox.h, 5);
  ctx.fill();
  ctx.stroke();

  ctx.save();
  ctx.beginPath();
  ctx.rect(xBox.x, xBox.y, xBox.w, xBox.h);
  ctx.clip();

  // Axes at 0
  ctx.strokeStyle = PALETTE.gridLine;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(xx(0), xBox.y);
  ctx.lineTo(xx(0), xBox.y + xBox.h);
  ctx.moveTo(xBox.x, xy(0));
  ctx.lineTo(xBox.x + xBox.w, xy(0));
  ctx.stroke();

  // Real data backdrop (soft plum dots)
  ctx.fillStyle = PALETTE.realSoft;
  for (let i = 0; i < snap.realPoints.length; i += 1) {
    const [rx, ry] = snap.realPoints[i];
    ctx.beginPath();
    ctx.arc(xx(rx), xy(ry), 2.3, 0, Math.PI * 2);
    ctx.fill();
  }

  // Warped grid lines (horizontal teal, vertical warm slate)
  ctx.lineWidth = 1.1;
  ctx.strokeStyle = PALETTE.gridH;
  for (const line of snap.warpedGridH) {
    ctx.beginPath();
    for (let i = 0; i < line.length; i += 1) {
      const px = xx(line[i][0]);
      const py = xy(line[i][1]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }
  ctx.strokeStyle = PALETTE.gridV;
  for (const line of snap.warpedGridV) {
    ctx.beginPath();
    for (let i = 0; i < line.length; i += 1) {
      const px = xx(line[i][0]);
      const py = xy(line[i][1]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }

  // Tracked particle trails + current dots
  for (let i = 0; i < snap.tracked.length; i += 1) {
    const color = PALETTE.tracked[i % PALETTE.tracked.length];
    const trail = snap.tracked[i].trail;
    if (trail && trail.length > 1) {
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.55;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let k = 0; k < trail.length; k += 1) {
        const px = xx(trail[k][0]);
        const py = xy(trail[k][1]);
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
    const [tx, ty] = snap.tracked[i].x;
    ctx.fillStyle = color;
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(xx(tx), xy(ty), 4.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  ctx.restore();

  // Axis ticks for output box
  ctx.fillStyle = PALETTE.text;
  ctx.font = '400 10px "Source Sans 3", sans-serif';
  ctx.textAlign = 'center';
  for (const t of [-2, 0, 2]) {
    ctx.fillText(String(t), xx(t), xBox.y + xBox.h + 13);
  }
  ctx.textAlign = 'right';
  for (const t of [-2, 0, 2]) {
    ctx.fillText(String(t), xBox.x - 5, xy(t) + 3.5);
  }
  ctx.textAlign = 'center';
  ctx.fillText('x₁', xBox.x + xBox.w / 2, xBox.y + xBox.h + 25);
}

// 2. Top-Right: Adversarial Arena — D(x) Heatmap + Real/Fake Points + Gradient Push Arrows
function drawAdversarialPanel(canvas, snap) {
  const W = 380;
  const H = 276;
  const ctx = setupCanvas(canvas, W, H);
  const [domLo, domHi] = GAN_DEFAULTS.domain;

  const box = {x: 34, y: 18, w: 288, h: 228};
  const xx = v => box.x + ((v - domLo) / (domHi - domLo)) * box.w;
  const xy = v => box.y + ((domHi - v) / (domHi - domLo)) * box.h;

  // Render smooth upscaled heatmap
  const res = snap.heatmapRes;
  if (heatOffscreen.width !== res || heatOffscreen.height !== res) {
    heatOffscreen.width = res;
    heatOffscreen.height = res;
  }
  const hctx = heatOffscreen.getContext('2d');
  const img = hctx.createImageData(res, res);
  for (let i = 0; i < snap.heatmap.length; i += 1) {
    const [r, g, b] = discColor(snap.heatmap[i]);
    const idx = i * 4;
    img.data[idx] = r;
    img.data[idx + 1] = g;
    img.data[idx + 2] = b;
    img.data[idx + 3] = 255;
  }
  hctx.putImageData(img, 0, 0);

  ctx.save();
  ctx.beginPath();
  ctx.roundRect(box.x, box.y, box.w, box.h, 5);
  ctx.clip();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(heatOffscreen, box.x, box.y, box.w, box.h);

  // Subtle D(x) = 0.5 contour via marching-squares segment approximation
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)';
  ctx.lineWidth = 1.3;
  ctx.setLineDash([4, 3]);
  const cellW = box.w / res;
  const cellH = box.h / res;
  ctx.beginPath();
  for (let gy = 0; gy < res - 1; gy += 1) {
    for (let gx = 0; gx < res - 1; gx += 1) {
      const v00 = snap.heatmap[gy * res + gx] - 0.5;
      const v10 = snap.heatmap[gy * res + gx + 1] - 0.5;
      const v01 = snap.heatmap[(gy + 1) * res + gx] - 0.5;
      const v11 = snap.heatmap[(gy + 1) * res + gx + 1] - 0.5;
      const pts = [];
      const x0 = box.x + (gx + 0.5) * cellW;
      const y0 = box.y + (gy + 0.5) * cellH;
      if ((v00 > 0) !== (v10 > 0)) pts.push([x0 + (v00 / (v00 - v10)) * cellW, y0]);
      if ((v10 > 0) !== (v11 > 0)) pts.push([x0 + cellW, y0 + (v10 / (v10 - v11)) * cellH]);
      if ((v01 > 0) !== (v11 > 0)) pts.push([x0 + (v01 / (v01 - v11)) * cellW, y0 + cellH]);
      if ((v00 > 0) !== (v01 > 0)) pts.push([x0, y0 + (v00 / (v00 - v01)) * cellH]);
      if (pts.length === 2) {
        ctx.moveTo(pts[0][0], pts[0][1]);
        ctx.lineTo(pts[1][0], pts[1][1]);
      }
    }
  }
  ctx.stroke();
  ctx.setLineDash([]);

  // Real data points (plum with crisp halo)
  for (let i = 0; i < snap.realPoints.length; i += 1) {
    const [rx, ry] = snap.realPoints[i];
    ctx.fillStyle = PALETTE.real;
    ctx.strokeStyle = 'rgba(255,255,255,0.65)';
    ctx.lineWidth = 0.8;
    ctx.beginPath();
    ctx.arc(xx(rx), xy(ry), 2.7, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  // Generated fake points (teal)
  for (let i = 0; i < snap.fakePoints.length; i += 1) {
    const [fx, fy] = snap.fakePoints[i];
    ctx.fillStyle = PALETTE.fakeBright;
    ctx.strokeStyle = 'rgba(255,255,255,0.75)';
    ctx.lineWidth = 0.9;
    ctx.beginPath();
    ctx.arc(xx(fx), xy(fy), 2.8, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  // Adversarial gradient push arrows grad_x ln D(G(z))
  ctx.strokeStyle = PALETTE.push;
  ctx.fillStyle = PALETTE.push;
  ctx.lineWidth = 1.45;
  for (let i = 0; i < snap.pushVectors.length; i += 1) {
    const pv = snap.pushVectors[i];
    const mag = Math.hypot(pv.vx, pv.vy);
    if (mag < 0.04) continue;
    // Soft saturating arrow length in pixels
    const len = Math.min(26, 20 * Math.tanh(mag * 0.9));
    const ux = pv.vx / mag;
    const uy = pv.vy / mag;
    const x1 = xx(pv.x);
    const y1 = xy(pv.y);
    const x2 = x1 + ux * len;
    const y2 = y1 - uy * len; // invert y for canvas

    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();

    // Small arrowhead
    const ang = Math.atan2(y2 - y1, x2 - x1);
    const ah = 4.6;
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - ah * Math.cos(ang - 0.5), y2 - ah * Math.sin(ang - 0.5));
    ctx.lineTo(x2 - ah * Math.cos(ang + 0.5), y2 - ah * Math.sin(ang + 0.5));
    ctx.closePath();
    ctx.fill();
  }
  ctx.restore();

  // Frame border
  ctx.strokeStyle = 'rgba(26, 36, 39, 0.18)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(box.x, box.y, box.w, box.h, 5);
  ctx.stroke();

  // Axis ticks
  ctx.fillStyle = PALETTE.text;
  ctx.font = '400 10px "Source Sans 3", sans-serif';
  ctx.textAlign = 'center';
  for (const t of [-2, 0, 2]) {
    ctx.fillText(String(t), xx(t), box.y + box.h + 13);
  }
  ctx.textAlign = 'right';
  for (const t of [-2, 0, 2]) {
    ctx.fillText(String(t), box.x - 5, xy(t) + 3.5);
  }
  ctx.textAlign = 'center';
  ctx.fillText('x₁', box.x + box.w / 2, box.y + box.h + 25);

  // Vertical color scale bar on right
  const barX = box.x + box.w + 11;
  const barW = 10;
  const barY = box.y + 12;
  const barH = box.h - 24;
  for (let py = 0; py < barH; py += 1) {
    const p = 1 - py / Math.max(1, barH - 1);
    const [r, g, b] = discColor(p);
    ctx.fillStyle = `rgb(${r},${g},${b})`;
    ctx.fillRect(barX, barY + py, barW, 1.5);
  }
  ctx.strokeStyle = 'rgba(26, 36, 39, 0.2)';
  ctx.strokeRect(barX, barY, barW, barH);

  ctx.fillStyle = PALETTE.text;
  ctx.font = '600 9.5px "Source Sans 3", sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText('1.0', barX + barW + 4, barY + 6);
  ctx.fillText('0.5', barX + barW + 4, barY + barH / 2 + 3);
  ctx.fillText('0.0', barX + barW + 4, barY + barH);
  ctx.font = '600 10px "Source Sans 3", sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('D(x)', barX + barW / 2 + 6, box.y + 7);
}

// 3. Bottom-Left: Adversarial Minimax Game Trace (E[D(x)] & E[D(G(z))] -> 0.5)
function drawTracePanel(canvas, snap) {
  const W = 380;
  const H = 196;
  const ctx = setupCanvas(canvas, W, H);
  const pad = {left: 40, right: 16, top: 18, bottom: 34};
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const maxStep = snap.totalSteps;
  const xPos = s => pad.left + (s / maxStep) * pw;
  const yPos = v => pad.top + (1 - v) * ph;

  // Grid & axes
  ctx.strokeStyle = PALETTE.gridLine;
  ctx.lineWidth = 1;
  for (const yv of [0, 0.25, 0.5, 0.75, 1]) {
    const y = yPos(yv);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
  }

  // Nash equilibrium dashed line at 0.5
  ctx.save();
  ctx.strokeStyle = 'rgba(26, 36, 39, 0.45)';
  ctx.lineWidth = 1.25;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(pad.left, yPos(0.5));
  ctx.lineTo(W - pad.right, yPos(0.5));
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = PALETTE.text;
  ctx.font = '600 9.5px "Source Sans 3", sans-serif';
  ctx.textAlign = 'right';
  ctx.fillText('Nash 0.5', W - pad.right - 2, yPos(0.5) - 5);

  const hist = snap.history;
  if (hist.length > 0) {
    // E[D(x)] (plum)
    ctx.strokeStyle = PALETTE.real;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < hist.length; i += 1) {
      const px = xPos(hist[i].step);
      const py = yPos(hist[i].dReal);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // E[D(G(z))] (teal)
    ctx.strokeStyle = PALETTE.fakeBright;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < hist.length; i += 1) {
      const px = xPos(hist[i].step);
      const py = yPos(hist[i].dFake);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // Latest markers
    const last = hist[hist.length - 1];
    for (const [val, col] of [[last.dReal, PALETTE.real], [last.dFake, PALETTE.fakeBright]]) {
      ctx.fillStyle = col;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(xPos(last.step), yPos(val), 3.6, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  // Axis frame
  ctx.strokeStyle = PALETTE.axis;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, pad.top + ph);
  ctx.lineTo(W - pad.right, pad.top + ph);
  ctx.stroke();

  // Ticks
  ctx.fillStyle = PALETTE.text;
  ctx.font = '400 10px "Source Sans 3", sans-serif';
  ctx.textAlign = 'right';
  for (const yv of [0, 0.5, 1]) {
    ctx.fillText(yv.toFixed(1), pad.left - 6, yPos(yv) + 3.5);
  }
  ctx.textAlign = 'center';
  const tickStep = maxStep <= 600 ? 100 : maxStep <= 1200 ? 200 : 400;
  for (let s = 0; s <= maxStep; s += tickStep) {
    ctx.fillText(String(s), xPos(s), pad.top + ph + 14);
  }
  ctx.fillText('Training step', pad.left + pw / 2, H - 5);

  // Inline mini legend top-left
  ctx.font = '600 10px "Source Sans 3", sans-serif';
  ctx.textAlign = 'left';
  ctx.fillStyle = PALETTE.real;
  ctx.fillText('— E[D(x)]', pad.left + 8, pad.top + 11);
  ctx.fillStyle = PALETTE.fakeBright;
  ctx.fillText('— E[D(G(z))]', pad.left + 68, pad.top + 11);
}

// 4. Bottom-Right: Mode Coverage Bar Chart
function drawModeCoveragePanel(canvas, snap) {
  const W = 380;
  const H = 196;
  const ctx = setupCanvas(canvas, W, H);
  const pad = {left: 44, right: 16, top: 20, bottom: 36};
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const m = snap.metrics;
  const shares = m.modeShares;
  const K = shares.length;
  const targetShare = 1 / K;
  const maxY = 1.0;
  const yPos = v => pad.top + (1 - v / maxY) * ph;

  // Grid
  ctx.strokeStyle = PALETTE.gridLine;
  ctx.lineWidth = 1;
  for (const yv of [0, 0.25, 0.5, 0.75, 1]) {
    const y = yPos(yv);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
  }

  // Target equal share dashed line
  ctx.save();
  ctx.strokeStyle = PALETTE.real;
  ctx.lineWidth = 1.3;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(pad.left, yPos(targetShare));
  ctx.lineTo(W - pad.right, yPos(targetShare));
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = PALETTE.real;
  ctx.font = '600 9.5px "Source Sans 3", sans-serif';
  ctx.textAlign = 'right';
  ctx.fillText(`Target ${Math.round(targetShare * 100)}%`, W - pad.right - 2, yPos(targetShare) - 5);

  // Bars
  const slotW = pw / K;
  const barW = Math.min(54, slotW * 0.54);
  for (let i = 0; i < K; i += 1) {
    const sh = shares[i];
    const cx = pad.left + (i + 0.5) * slotW;
    const x = cx - barW / 2;
    const y = yPos(sh);
    const bh = pad.top + ph - y;

    const isDropped = sh < 0.08 && snap.step >= 30;
    const isOver = sh > targetShare * 1.65 && snap.step >= 30;
    ctx.fillStyle = isOver ? PALETTE.warn : isDropped ? 'rgba(178, 76, 56, 0.28)' : PALETTE.fakeBright;
    ctx.beginPath();
    ctx.roundRect(x, y, barW, Math.max(2, bh), [4, 4, 0, 0]);
    ctx.fill();

    // Percentage value above bar
    ctx.fillStyle = isOver ? PALETTE.warn : PALETTE.ink;
    ctx.font = '600 10.5px "Source Sans 3", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(`${Math.round(sh * 100)}%`, cx, Math.max(pad.top + 10, y - 5));

    // Mode label
    ctx.fillStyle = PALETTE.text;
    ctx.font = '500 10.5px "Source Sans 3", sans-serif';
    const label = snap.target === 'two-moons'
      ? (i === 0 ? 'Upper moon' : 'Lower moon')
      : `Mode ${i + 1}`;
    ctx.fillText(label, cx, pad.top + ph + 15);
  }

  // Axis frame
  ctx.strokeStyle = PALETTE.axis;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, pad.top + ph);
  ctx.lineTo(W - pad.right, pad.top + ph);
  ctx.stroke();

  // Y ticks
  ctx.fillStyle = PALETTE.text;
  ctx.font = '400 10px "Source Sans 3", sans-serif';
  ctx.textAlign = 'right';
  for (const yv of [0, 0.5, 1]) {
    ctx.fillText(`${Math.round(yv * 100)}%`, pad.left - 6, yPos(yv) + 3.5);
  }
}

function initGanLab() {
  const root = document.getElementById('gan-game');
  if (!root) return;

  const targetRadios = [...root.querySelectorAll('input[name="gan-target"]')];
  const regimeRadios = [...root.querySelectorAll('input[name="gan-regime"]')];
  const dStepsInput = document.getElementById('gan-dsteps');
  const dStepsValue = document.getElementById('gan-dsteps-value');
  const dStepsWrap = document.getElementById('gan-dsteps-wrap');
  const stepsInput = document.getElementById('gan-steps');
  const stepsValue = document.getElementById('gan-steps-value');
  const liveBtn = document.getElementById('gan-live');
  const stepBtn = document.getElementById('gan-step');
  const resetBtn = document.getElementById('gan-reset');
  const countEl = document.getElementById('gan-count');
  const statusEl = document.getElementById('gan-status');

  const genCanvas = document.getElementById('gan-gen-canvas');
  const advCanvas = document.getElementById('gan-adv-canvas');
  const traceCanvas = document.getElementById('gan-trace-canvas');
  const modeCanvas = document.getElementById('gan-mode-canvas');

  const genCap = document.getElementById('gan-gen-caption');
  const advCap = document.getElementById('gan-adv-caption');
  const traceCap = document.getElementById('gan-trace-caption');
  const modeCap = document.getElementById('gan-mode-caption');

  let state = {
    target: GAN_DEFAULTS.target,
    regime: GAN_DEFAULTS.regime,
    dSteps: GAN_DEFAULTS.dSteps,
    totalSteps: GAN_DEFAULTS.totalSteps
  };
  let session = null;
  let rafId = null;
  let lastFrameMs = 0;

  function stopLive() {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    liveBtn.textContent = 'Run live';
  }

  function renderAll() {
    const snap = session.getSnapshot();
    const m = snap.metrics;

    drawGenerationPanel(genCanvas, snap);
    drawAdversarialPanel(advCanvas, snap);
    drawTracePanel(traceCanvas, snap);
    drawModeCoveragePanel(modeCanvas, snap);

    countEl.textContent = `${snap.step}/${snap.totalSteps} steps`;

    const avgPush = snap.pushVectors.length
      ? snap.pushVectors.reduce((s, p) => s + Math.hypot(p.vx, p.vy), 0) / snap.pushVectors.length
      : 0;

    genCap.innerHTML = `2D distance <strong>${m.distScore.toFixed(2)}</strong> · On-target <strong>${Math.round(m.onManifold * 100)}%</strong>`;
    advCap.innerHTML = `Mean push ${math(tex`\|\nabla_x\ln D\|`)} <strong>${avgPush.toFixed(2)}</strong> · Nash boundary ${math(tex`D=0.5`)}`;
    traceCap.innerHTML = `${math(tex`\mathbb{E}[D(x)]`)} <strong>${m.dReal.toFixed(2)}</strong> · ${math(tex`\mathbb{E}[D(G(z))]`)} <strong>${m.dFake.toFixed(2)}</strong> · ${math(tex`L(G,D)`)} <strong>${m.minimaxLoss.toFixed(2)}</strong>`;

    const collapsed = m.activeModes < m.totalModes && snap.step >= 60;
    const modeClass = collapsed ? 'med-bias-warn' : 'med-bias-ok';
    modeCap.innerHTML = `Modes covered <span class="${modeClass}">${m.activeModes}/${m.totalModes}</span> · ${snap.regime === 'collapse' ? 'Over-updated G collapses onto one mode' : 'Balanced updates cover all modes'}`;

    if (snap.step === 0) {
      statusEl.textContent = 'Step 0: D separates real modes (teal) from initial fake blob (red). Click Run live to watch G warp along the push arrows.';
    } else if (snap.step < snap.totalSteps) {
      statusEl.textContent = snap.regime === 'collapse'
        ? `Step ${snap.step}: G over-updates against weak D — watch the noise grid collapse toward a single mode.`
        : `Step ${snap.step}: G stretches the noise grid toward high-D regions while D redraws its boundary.`;
    } else if (collapsed) {
      statusEl.textContent = `Done (${snap.step} steps): Mode collapse — G covers only ${m.activeModes}/${m.totalModes} modes despite fooling D locally.`;
    } else {
      statusEl.textContent = `Done (${snap.step} steps): Near Nash equilibrium — G covers all ${m.totalModes}/${m.totalModes} modes and D(x) ≈ 0.5.`;
    }
  }

  function rebuildSession() {
    stopLive();
    const isCollapse = state.regime === 'collapse';
    dStepsInput.disabled = isCollapse;
    dStepsWrap.classList.toggle('is-disabled', isCollapse);
    dStepsValue.textContent = isCollapse ? '1 (fixed)' : String(state.dSteps);
    stepsValue.textContent = String(state.totalSteps);

    session = new GanSession({
      target: state.target,
      regime: state.regime,
      dSteps: state.dSteps,
      totalSteps: state.totalSteps
    });
    renderAll();
  }

  function tick(now) {
    if (now - lastFrameMs >= 32) {
      lastFrameMs = now;
      const batch = Math.max(5, Math.round(state.totalSteps / 110));
      session.trainSteps(batch);
      renderAll();
      if (session.step >= session.totalSteps) {
        stopLive();
        return;
      }
    }
    rafId = requestAnimationFrame(tick);
  }

  liveBtn.addEventListener('click', () => {
    if (rafId !== null) {
      stopLive();
      return;
    }
    if (session.step >= session.totalSteps) {
      rebuildSession();
    }
    liveBtn.textContent = 'Stop';
    lastFrameMs = 0;
    rafId = requestAnimationFrame(tick);
  });

  stepBtn.addEventListener('click', () => {
    stopLive();
    if (session.step >= session.totalSteps) {
      rebuildSession();
    }
    session.trainSteps(GAN_DEFAULTS.stepChunk);
    renderAll();
  });

  resetBtn.addEventListener('click', () => {
    state = {
      target: GAN_DEFAULTS.target,
      regime: GAN_DEFAULTS.regime,
      dSteps: GAN_DEFAULTS.dSteps,
      totalSteps: GAN_DEFAULTS.totalSteps
    };
    targetRadios.forEach(r => { r.checked = r.value === state.target; });
    regimeRadios.forEach(r => { r.checked = r.value === state.regime; });
    dStepsInput.value = String(state.dSteps);
    stepsInput.value = String(state.totalSteps);
    rebuildSession();
  });

  targetRadios.forEach(radio => {
    radio.addEventListener('change', () => {
      if (!radio.checked) return;
      state.target = radio.value;
      rebuildSession();
    });
  });

  regimeRadios.forEach(radio => {
    radio.addEventListener('change', () => {
      if (!radio.checked) return;
      state.regime = radio.value;
      rebuildSession();
    });
  });

  dStepsInput.addEventListener('input', () => {
    state.dSteps = Number(dStepsInput.value);
    rebuildSession();
  });

  stepsInput.addEventListener('input', () => {
    state.totalSteps = Number(stepsInput.value);
    rebuildSession();
  });

  rebuildSession();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initGanLab);
} else {
  initGanLab();
}
