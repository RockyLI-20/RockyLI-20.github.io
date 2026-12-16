import {
  CMAN_DEFAULTS,
  GamnSession,
  kde1D
} from './cman-math.mjs?v=caf2cd47c3e8';
import {math, tex} from './math.mjs?v=caf2cd47c3e8';

const PALETTE = {
  gamn: '#1f6c70',
  gamnSoft: 'rgba(31, 108, 112, 0.16)',
  sem: '#b24c38',
  truth: '#53406d',
  y00: '#53406d',
  y10: '#c4831b',
  y11: '#1f6c70',
  ink: '#1d2426',
  muted: '#596162',
  gridLine: 'rgba(26, 36, 39, 0.08)',
  axis: 'rgba(26, 36, 39, 0.24)'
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

// 1. Planar SVG Two-Block GAMN Architecture Diagram (Slide p. 23) with interactive pathway highlight
function renderArchitectureSvg(svg, activePath) {
  const mActive = activePath === 'all' || activePath === 'indirect' || activePath === 'total';
  const yActive = activePath === 'all' || activePath === 'direct' || activePath === 'indirect' || activePath === 'total';
  const directHighlight = activePath === 'direct';
  const indirectHighlight = activePath === 'indirect';

  const tmLabel = directHighlight ? 'T = 0' : indirectHighlight ? 'T: 0→1' : activePath === 'total' ? 'T: 0→1' : 'T';
  const tyLabel = directHighlight ? 'T: 0→1' : indirectHighlight ? 'T = 1' : activePath === 'total' ? 'T: 0→1' : 'T';

  const mOpacity = mActive ? '1' : '0.42';
  const yOpacity = yActive ? '1' : '0.42';
  const mStroke = indirectHighlight ? '#1f6c70' : '#4a6062';
  const yStroke = directHighlight ? '#c4831b' : '#1f6c70';
  const bridgeStroke = indirectHighlight ? '#1f6c70' : '#6c7678';
  const bridgeW = indirectHighlight ? '2.4' : '1.5';

  svg.innerHTML = `
    <defs>
      <marker id="cman-arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M0,1 L7,4 L0,7 z" fill="#4a6062"/>
      </marker>
      <marker id="cman-arr-teal" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M0,1 L7,4 L0,7 z" fill="#1f6c70"/>
      </marker>
      <marker id="cman-arr-red" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
        <path d="M0,1 L7,4 L0,7 z" fill="#b24c38"/>
      </marker>
    </defs>

    <!-- Mediator Block -->
    <g opacity="${mOpacity}">
      <rect x="12" y="14" width="282" height="162" rx="8" fill="#fbfaf6" stroke="${mStroke}" stroke-width="${indirectHighlight ? 1.8 : 1.1}" stroke-dasharray="4 3"/>
      <text x="24" y="32" font-size="11" font-weight="700" fill="${mStroke}">Mediator Block (CGAN 1)</text>

      <!-- Inputs X, T_M, Z_M -->
      <rect x="30" y="44" width="44" height="24" rx="5" fill="#f1f0ea" stroke="#9ea6a8"/>
      <text x="52" y="60" text-anchor="middle" font-size="11" font-weight="600" fill="#1d2426">X</text>

      <rect x="86" y="44" width="60" height="24" rx="5" fill="${indirectHighlight ? '#e2f1ef' : '#f1f0ea'}" stroke="${indirectHighlight ? '#1f6c70' : '#9ea6a8'}"/>
      <text x="116" y="60" text-anchor="middle" font-size="10.5" font-weight="700" fill="${indirectHighlight ? '#1f6c70' : '#1d2426'}">${tmLabel}</text>

      <rect x="158" y="44" width="48" height="24" rx="5" fill="#f6efe2" stroke="#c49a52"/>
      <text x="182" y="60" text-anchor="middle" font-size="11" font-weight="600" fill="#7c5616">Z<tspan dy="3" font-size="8.5">M</tspan></text>

      <!-- Arrows to G_M -->
      <line x1="52" y1="68" x2="92" y2="90" stroke="#4a6062" stroke-width="1.2" marker-end="url(#cman-arr)"/>
      <line x1="116" y1="68" x2="116" y2="90" stroke="#4a6062" stroke-width="1.2" marker-end="url(#cman-arr)"/>
      <line x1="182" y1="68" x2="142" y2="90" stroke="#4a6062" stroke-width="1.2" marker-end="url(#cman-arr)"/>

      <!-- Generator G_M -->
      <rect x="46" y="93" width="142" height="30" rx="6" fill="#244d4f"/>
      <text x="117" y="112" text-anchor="middle" font-size="11.5" font-weight="600" fill="#ffffff">Generator G<tspan dy="3" font-size="8.5">M</tspan></text>

      <!-- M_hat pill -->
      <line x1="117" y1="123" x2="117" y2="138" stroke="#1f6c70" stroke-width="1.4" marker-end="url(#cman-arr-teal)"/>
      <rect x="81" y="141" width="72" height="24" rx="12" fill="#e6f2f1" stroke="#1f6c70" stroke-width="1.3"/>
      <text x="117" y="157" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1f6c70">M̂(t*)</text>

      <!-- Discriminator D_M -->
      <rect x="218" y="93" width="62" height="30" rx="6" fill="#efe9f4" stroke="#6f5a8c" stroke-width="1.2"/>
      <text x="249" y="112" text-anchor="middle" font-size="11" font-weight="700" fill="#53406d">D<tspan dy="3" font-size="8.5">M</tspan></text>
      <path d="M 153 153 Q 249 153 249 126" fill="none" stroke="#6f5a8c" stroke-width="1.15" marker-end="url(#cman-arr)"/>
      <path d="M 249 93 Q 249 77 192 99" fill="none" stroke="#b24c38" stroke-width="1.1" stroke-dasharray="3 2" marker-end="url(#cman-arr-red)"/>
    </g>

    <!-- Clean center bridge from M_hat to Outcome Block with horizontal pill (zero overlap) -->
    <path d="M 153 153 L 325 153 L 325 56 L 368 56" fill="none" stroke="${bridgeStroke}" stroke-width="${bridgeW}" marker-end="url(#cman-arr-teal)"/>
    <rect x="307" y="94" width="36" height="22" rx="11" fill="#ffffff" stroke="${bridgeStroke}" stroke-width="1.2"/>
    <text x="325" y="109" text-anchor="middle" font-size="11" font-weight="700" fill="${bridgeStroke}">M̂</text>

    <!-- Outcome Block -->
    <g opacity="${yOpacity}">
      <rect x="356" y="14" width="332" height="162" rx="8" fill="#fbfaf6" stroke="${yStroke}" stroke-width="${directHighlight ? 1.8 : 1.1}" stroke-dasharray="4 3"/>
      <text x="368" y="32" font-size="11" font-weight="700" fill="${yStroke}">Outcome Block (CGAN 2)</text>

      <!-- Inputs M_hat, X, T_Y, Z_Y -->
      <rect x="372" y="44" width="44" height="24" rx="5" fill="#e6f2f1" stroke="#1f6c70"/>
      <text x="394" y="60" text-anchor="middle" font-size="11" font-weight="700" fill="#1f6c70">M̂</text>

      <rect x="424" y="44" width="38" height="24" rx="5" fill="#f1f0ea" stroke="#9ea6a8"/>
      <text x="443" y="60" text-anchor="middle" font-size="11" font-weight="600" fill="#1d2426">X</text>

      <rect x="470" y="44" width="60" height="24" rx="5" fill="${directHighlight ? '#fdf3df' : '#f1f0ea'}" stroke="${directHighlight ? '#c4831b' : '#9ea6a8'}"/>
      <text x="500" y="60" text-anchor="middle" font-size="10.5" font-weight="700" fill="${directHighlight ? '#9c640c' : '#1d2426'}">${tyLabel}</text>

      <rect x="538" y="44" width="46" height="24" rx="5" fill="#f6efe2" stroke="#c49a52"/>
      <text x="561" y="60" text-anchor="middle" font-size="11" font-weight="600" fill="#7c5616">Z<tspan dy="3" font-size="8.5">Y</tspan></text>

      <!-- Arrows to G_Y -->
      <line x1="394" y1="68" x2="438" y2="90" stroke="#4a6062" stroke-width="1.2" marker-end="url(#cman-arr)"/>
      <line x1="443" y1="68" x2="460" y2="90" stroke="#4a6062" stroke-width="1.2" marker-end="url(#cman-arr)"/>
      <line x1="500" y1="68" x2="490" y2="90" stroke="#4a6062" stroke-width="1.2" marker-end="url(#cman-arr)"/>
      <line x1="561" y1="68" x2="518" y2="90" stroke="#4a6062" stroke-width="1.2" marker-end="url(#cman-arr)"/>

      <!-- Generator G_Y -->
      <rect x="404" y="93" width="148" height="30" rx="6" fill="#244d4f"/>
      <text x="478" y="112" text-anchor="middle" font-size="11.5" font-weight="600" fill="#ffffff">Generator G<tspan dy="3" font-size="8.5">Y</tspan></text>

      <!-- Y_hat pill -->
      <line x1="478" y1="123" x2="478" y2="138" stroke="#1f6c70" stroke-width="1.4" marker-end="url(#cman-arr-teal)"/>
      <rect x="430" y="141" width="96" height="24" rx="12" fill="#e6f2f1" stroke="#1f6c70" stroke-width="1.3"/>
      <text x="478" y="157" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1f6c70">Ŷ(t, M̂(t*))</text>

      <!-- Discriminator D_Y -->
      <rect x="602" y="93" width="68" height="30" rx="6" fill="#efe9f4" stroke="#6f5a8c" stroke-width="1.2"/>
      <text x="636" y="112" text-anchor="middle" font-size="11" font-weight="700" fill="#53406d">D<tspan dy="3" font-size="8.5">Y</tspan></text>
      <path d="M 526 153 Q 636 153 636 126" fill="none" stroke="#6f5a8c" stroke-width="1.15" marker-end="url(#cman-arr)"/>
      <path d="M 636 93 Q 636 77 556 99" fill="none" stroke="#b24c38" stroke-width="1.1" stroke-dasharray="3 2" marker-end="url(#cman-arr-red)"/>
    </g>
  `;
}

// 2. Upper-Left: Testing MSE Convergence — BOTH GAMN and Linear SEM animate live together!
function drawMseChart(canvas, snap) {
  const W = 360;
  const H = 204;
  const ctx = setupCanvas(canvas, W, H);
  const pad = {left: 44, right: 16, top: 22, bottom: 34};
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const hist = snap.history;
  const semFloor = snap.sem.testMse;
  const maxStep = snap.totalSteps;

  // Focus y-axis around the convergence zone (like Slide p. 33) so SEM vs GAMN gap is crystal clear
  const yMax = Math.max(1.2, Math.ceil(semFloor * 2.5 * 2) / 2);

  const xPos = s => pad.left + (s / maxStep) * pw;
  const yPos = v => pad.top + (1 - Math.max(0, Math.min(yMax, v)) / yMax) * ph;

  // Grid
  ctx.strokeStyle = PALETTE.gridLine;
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i += 1) {
    const yv = (yMax * i) / 4;
    const y = yPos(yv);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
  }

  // Clip plot area so high Step 0 values enter cleanly from top edge
  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.left, pad.top, pw, ph);
  ctx.clip();

  if (hist.length > 0) {
    // 1. Live Linear SEM curve (dashed terracotta) growing together with GAMN
    ctx.save();
    ctx.strokeStyle = PALETTE.sem;
    ctx.lineWidth = 1.9;
    ctx.setLineDash([5, 3]);
    ctx.beginPath();
    for (let i = 0; i < hist.length; i += 1) {
      const px = xPos(hist[i].step);
      const py = pad.top + (1 - (hist[i].semMse ?? semFloor) / yMax) * ph;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();

    // 2. Live GAMN curve (solid teal) growing together with Linear SEM
    ctx.strokeStyle = PALETTE.gamn;
    ctx.lineWidth = 2.15;
    ctx.beginPath();
    for (let i = 0; i < hist.length; i += 1) {
      const px = xPos(hist[i].step);
      const py = pad.top + (1 - hist[i].testMse / yMax) * ph;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // Moving tip dots on both curves (when within plot yMax)
    const last = hist[hist.length - 1];
    const lastSem = last.semMse ?? semFloor;
    for (const [val, col] of [[lastSem, PALETTE.sem], [last.testMse, PALETTE.gamn]]) {
      if (val <= yMax * 1.02) {
        ctx.fillStyle = col;
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(xPos(last.step), yPos(val), 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }
  }
  ctx.restore();

  // Axis frame
  ctx.strokeStyle = PALETTE.axis;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, pad.top + ph);
  ctx.lineTo(W - pad.right, pad.top + ph);
  ctx.stroke();

  // Ticks
  ctx.fillStyle = PALETTE.muted;
  ctx.font = '400 10px "Source Sans 3", sans-serif';
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i += 2) {
    const yv = (yMax * i) / 4;
    ctx.fillText(yv.toFixed(1), pad.left - 6, yPos(yv) + 3.5);
  }
  ctx.textAlign = 'center';
  const tickStep = maxStep <= 300 ? 50 : maxStep <= 600 ? 100 : 200;
  for (let s = 0; s <= maxStep; s += tickStep) {
    ctx.fillText(String(s), xPos(s), pad.top + ph + 14);
  }
  ctx.fillText('Training step', pad.left + pw / 2, H - 5);

  // Top legend showing both live values
  const last = hist[hist.length - 1];
  const curGamn = last ? last.testMse : snap.testMse;
  const curSem = last && last.semMse !== undefined ? last.semMse : semFloor;
  ctx.font = '600 9.5px "Source Sans 3", sans-serif';
  ctx.textAlign = 'left';
  ctx.fillStyle = PALETTE.gamn;
  ctx.fillText(`— GAMN (${curGamn.toFixed(2)})`, pad.left + 4, 13);
  ctx.fillStyle = PALETTE.sem;
  ctx.fillText(`- - Linear SEM (${curSem.toFixed(2)})`, pad.left + 108, 13);
}

// 3. Upper-Right: Counterfactual Outcome Distributions Y(0, M(0)), Y(1, M(0)), Y(1, M(1))
function drawCounterfactualDensities(canvas, snap, activePath) {
  const W = 360;
  const H = 204;
  const ctx = setupCanvas(canvas, W, H);
  const pad = {left: 38, right: 16, top: 24, bottom: 34};
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  // Determine x domain from true counterfactuals
  const allTrue = [snap.trueCounterfactuals.y00, snap.trueCounterfactuals.y10, snap.trueCounterfactuals.y11];
  let xMin = Infinity;
  let xMax = -Infinity;
  for (const arr of allTrue) {
    for (let i = 0; i < arr.length; i += 8) {
      if (arr[i] < xMin) xMin = arr[i];
      if (arr[i] > xMax) xMax = arr[i];
    }
  }
  xMin = Math.max(-7, Math.floor(xMin) - 0.5);
  xMax = Math.min(11, Math.ceil(xMax) + 0.5);

  const nGrid = 72;
  const grid = new Float64Array(nGrid);
  for (let i = 0; i < nGrid; i += 1) {
    grid[i] = xMin + ((xMax - xMin) * i) / (nGrid - 1);
  }

  const curves = [
    {
      key: 'y00',
      label: 'Y(0, M(0))',
      color: PALETTE.y00,
      gen: kde1D(snap.counterfactuals.y00, grid),
      truth: kde1D(snap.trueCounterfactuals.y00, grid),
      active: activePath === 'all' || activePath === 'direct' || activePath === 'total'
    },
    {
      key: 'y10',
      label: 'Y(1, M(0))',
      color: PALETTE.y10,
      gen: kde1D(snap.counterfactuals.y10, grid),
      truth: kde1D(snap.trueCounterfactuals.y10, grid),
      active: activePath === 'all' || activePath === 'direct' || activePath === 'indirect'
    },
    {
      key: 'y11',
      label: 'Y(1, M(1))',
      color: PALETTE.y11,
      gen: kde1D(snap.counterfactuals.y11, grid),
      truth: kde1D(snap.trueCounterfactuals.y11, grid),
      active: activePath === 'all' || activePath === 'indirect' || activePath === 'total'
    }
  ];

  let yMax = 0.25;
  for (const c of curves) {
    for (let i = 0; i < nGrid; i += 1) {
      if (c.gen[i] > yMax) yMax = c.gen[i];
      if (c.truth[i] > yMax) yMax = c.truth[i];
    }
  }
  yMax *= 1.15;

  const xPos = v => pad.left + ((v - xMin) / (xMax - xMin)) * pw;
  const yPos = v => pad.top + (1 - v / yMax) * ph;

  // Grid
  ctx.strokeStyle = PALETTE.gridLine;
  ctx.lineWidth = 1;
  for (let i = 1; i <= 3; i += 1) {
    const y = pad.top + (ph * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
  }

  // Draw dashed true densities first, then solid GAMN densities
  for (const c of curves) {
    ctx.save();
    ctx.globalAlpha = c.active ? 0.50 : 0.14;
    ctx.strokeStyle = c.color;
    ctx.lineWidth = 1.3;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    for (let i = 0; i < nGrid; i += 1) {
      const px = xPos(grid[i]);
      const py = yPos(c.truth[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  }

  for (const c of curves) {
    ctx.save();
    ctx.globalAlpha = c.active ? 1.0 : 0.22;
    ctx.strokeStyle = c.color;
    ctx.lineWidth = c.active ? 2.1 : 1.3;
    ctx.beginPath();
    for (let i = 0; i < nGrid; i += 1) {
      const px = xPos(grid[i]);
      const py = yPos(c.gen[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  }

  // Axis frame
  ctx.strokeStyle = PALETTE.axis;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, pad.top + ph);
  ctx.lineTo(W - pad.right, pad.top + ph);
  ctx.stroke();

  // X ticks
  ctx.fillStyle = PALETTE.muted;
  ctx.font = '400 10px "Source Sans 3", sans-serif';
  ctx.textAlign = 'center';
  const stepX = xMax - xMin > 10 ? 3 : 2;
  const firstTick = Math.ceil(xMin / stepX) * stepX;
  for (let v = firstTick; v <= xMax; v += stepX) {
    ctx.fillText(String(v), xPos(v), pad.top + ph + 14);
  }
  ctx.fillText('Counterfactual outcome Y', pad.left + pw / 2, H - 5);

  // Compact top legend with drawn dashed gray line swatch instead of word "dashed"
  ctx.font = '600 9.5px "Source Sans 3", sans-serif';
  ctx.textAlign = 'left';
  ctx.fillStyle = PALETTE.y00;
  ctx.fillText('— Y(0,M(0))', pad.left + 2, 14);
  ctx.fillStyle = PALETTE.y10;
  ctx.fillText('— Y(1,M(0))', pad.left + 82, 14);
  ctx.fillStyle = PALETTE.y11;
  ctx.fillText('— Y(1,M(1))', pad.left + 162, 14);

  // Drawn gray dashed line + "Truth"
  const sx = pad.left + 246;
  ctx.save();
  ctx.strokeStyle = '#6f777a';
  ctx.lineWidth = 1.6;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(sx, 11);
  ctx.lineTo(sx + 20, 11);
  ctx.stroke();
  ctx.restore();
  ctx.fillStyle = PALETTE.muted;
  ctx.font = '600 9.5px "Source Sans 3", sans-serif';
  ctx.fillText('Truth', sx + 24, 14);
}

// 4. Bottom Full-Width Forest Plot: True vs Running Cumulative Mean of Linear SEM & GAMN
function drawEffectsForest(canvas, snap, activePath) {
  const W = 700;
  const H = 176;
  const ctx = setupCanvas(canvas, W, H);
  const pad = {left: 118, right: 174, top: 20, bottom: 30};
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const run = snap.running;
  const rows = [
    {
      key: 'direct',
      label: 'Direct Δ(T→Y)',
      truth: snap.truth.direct,
      sem: run.sem.direct,
      semCI: run.sem.directCI,
      gamn: run.gamn.direct,
      gamnCI: run.gamn.directCI
    },
    {
      key: 'indirect',
      label: 'Indirect Δ(T→M→Y)',
      truth: snap.truth.indirect,
      sem: run.sem.indirect,
      semCI: run.sem.indirectCI,
      gamn: run.gamn.indirect,
      gamnCI: run.gamn.indirectCI
    },
    {
      key: 'total',
      label: 'Total Effect',
      truth: snap.truth.total,
      sem: run.sem.total,
      semCI: run.sem.totalCI,
      gamn: run.gamn.total,
      gamnCI: run.gamn.totalCI
    }
  ];

  // Stable x-axis domain so both SEM and GAMN glide smoothly without axis jumping
  const xMin = -0.5;
  const xMax = 2.6;
  const xPos = v => pad.left + ((Math.max(xMin, Math.min(xMax, v)) - xMin) / (xMax - xMin)) * pw;

  // Vertical grid lines
  ctx.strokeStyle = PALETTE.gridLine;
  ctx.lineWidth = 1;
  for (let v = -0.5; v <= 2.51; v += 0.5) {
    const x = xPos(v);
    ctx.beginPath();
    ctx.moveTo(x, pad.top);
    ctx.lineTo(x, pad.top + ph);
    ctx.stroke();
  }

  const rowH = ph / rows.length;
  rows.forEach((r, idx) => {
    const cy = pad.top + (idx + 0.5) * rowH;
    const isHi = activePath === 'all' || activePath === r.key;

    if (idx > 0) {
      ctx.strokeStyle = PALETTE.gridLine;
      ctx.beginPath();
      ctx.moveTo(pad.left, pad.top + idx * rowH);
      ctx.lineTo(W - pad.right, pad.top + idx * rowH);
      ctx.stroke();
    }

    ctx.save();
    ctx.globalAlpha = isHi ? 1 : 0.35;

    // Row label
    ctx.fillStyle = PALETTE.ink;
    ctx.font = '600 11px "Source Sans 3", sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText(r.label, pad.left - 10, cy + 4);

    // Truth marker (dashed vertical tick inside row)
    const tx = xPos(r.truth);
    ctx.save();
    ctx.strokeStyle = PALETTE.truth;
    ctx.lineWidth = 1.8;
    ctx.setLineDash([3, 2]);
    ctx.beginPath();
    ctx.moveTo(tx, cy - rowH * 0.38);
    ctx.lineTo(tx, cy + rowH * 0.38);
    ctx.stroke();
    ctx.restore();

    if (run.count > 0) {
      // Linear SEM (upper track — running mean across completed steps)
      const ySem = cy - 7;
      ctx.strokeStyle = PALETTE.sem;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(xPos(r.semCI[0]), ySem);
      ctx.lineTo(xPos(r.semCI[1]), ySem);
      ctx.stroke();
      ctx.fillStyle = PALETTE.sem;
      ctx.beginPath();
      ctx.arc(xPos(r.sem), ySem, 4.2, 0, Math.PI * 2);
      ctx.fill();

      // GAMN (lower track — running mean across completed steps)
      const yGamn = cy + 8;
      ctx.strokeStyle = PALETTE.gamn;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.moveTo(xPos(r.gamnCI[0]), yGamn);
      ctx.lineTo(xPos(r.gamnCI[1]), yGamn);
      ctx.stroke();
      ctx.fillStyle = PALETTE.gamn;
      ctx.beginPath();
      ctx.arc(xPos(r.gamn), yGamn, 4.5, 0, Math.PI * 2);
      ctx.fill();

      // Right-hand numeric readout
      ctx.textAlign = 'left';
      ctx.font = '600 10px "Source Sans 3", sans-serif';
      ctx.fillStyle = PALETTE.sem;
      ctx.fillText(`SEM ${r.sem.toFixed(2)}`, W - pad.right + 10, ySem + 3.5);
      ctx.fillStyle = PALETTE.gamn;
      ctx.fillText(`GAMN ${r.gamn.toFixed(2)}`, W - pad.right + 10, yGamn + 3.5);
      ctx.fillStyle = PALETTE.truth;
      ctx.font = '400 10px "Source Sans 3", sans-serif';
      ctx.fillText(`True ${r.truth.toFixed(2)}`, W - pad.right + 96, cy + 3.5);
    } else {
      ctx.textAlign = 'left';
      ctx.fillStyle = PALETTE.truth;
      ctx.font = '400 10px "Source Sans 3", sans-serif';
      ctx.fillText(`True ${r.truth.toFixed(2)}`, W - pad.right + 10, cy + 3.5);
    }

    ctx.restore();
  });

  // Bottom axis
  ctx.strokeStyle = PALETTE.axis;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top + ph);
  ctx.lineTo(W - pad.right, pad.top + ph);
  ctx.stroke();

  ctx.fillStyle = PALETTE.muted;
  ctx.font = '400 10px "Source Sans 3", sans-serif';
  ctx.textAlign = 'center';
  for (let v = -0.5; v <= 2.51; v += 0.5) {
    ctx.fillText(v.toFixed(1), xPos(v), pad.top + ph + 14);
  }
  ctx.fillText(
    run.count > 0 ? `Running mean effect across ${run.count} steps` : 'Click Run live to track running mean effects',
    pad.left + pw / 2,
    H - 4
  );
}

function initCmanLab() {
  const details = document.getElementById('cman-lab');
  if (!details) return;

  const compInput = document.getElementById('cman-kappa');
  const compValue = document.getElementById('cman-kappa-value');
  const drawsInput = document.getElementById('cman-draws');
  const drawsValue = document.getElementById('cman-draws-value');
  const stepsInput = document.getElementById('cman-steps');
  const stepsValue = document.getElementById('cman-steps-value');
  const liveBtn = document.getElementById('cman-live');
  const stepBtn = document.getElementById('cman-step');
  const resetBtn = document.getElementById('cman-reset');
  const countEl = document.getElementById('cman-count');
  const statusEl = document.getElementById('cman-status');

  const pathRadios = [...details.querySelectorAll('input[name="cman-path"]')];
  const archSvg = document.getElementById('cman-arch-svg');
  const archFormula = document.getElementById('cman-arch-formula');

  const mseCanvas = document.getElementById('cman-mse-canvas');
  const densCanvas = document.getElementById('cman-dens-canvas');
  const forestCanvas = document.getElementById('cman-forest-canvas');

  const mseCap = document.getElementById('cman-mse-caption');
  const densCap = document.getElementById('cman-dens-caption');
  const forestCap = document.getElementById('cman-forest-caption');

  let state = {
    complexity: CMAN_DEFAULTS.complexity,
    nNoiseDraws: CMAN_DEFAULTS.nNoiseDraws,
    totalSteps: CMAN_DEFAULTS.totalSteps,
    activePath: 'all'
  };
  let session = null;
  let initialized = false;
  let rafId = null;
  let lastFrameMs = 0;

  function stopLive() {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    liveBtn.textContent = 'Run live';
  }

  function updateArchFormula(snap) {
    const p = state.activePath;
    const run = snap.running;
    if (p === 'direct') {
      archFormula.innerHTML = run.count > 0
        ? `<strong>Direct</strong> ${math(tex`\Delta_{T\to Y}=\mathbb E[\hat Y(1,\hat M(0))-\hat Y(0,\hat M(0))]`)} · GAMN <strong>${run.gamn.direct.toFixed(2)}</strong> vs SEM ${run.sem.direct.toFixed(2)} (True ${snap.truth.direct.toFixed(2)})`
        : `<strong>Direct</strong> ${math(tex`\Delta_{T\to Y}=\mathbb E[\hat Y(1,\hat M(0))-\hat Y(0,\hat M(0))]`)} · True ${snap.truth.direct.toFixed(2)}`;
    } else if (p === 'indirect') {
      archFormula.innerHTML = run.count > 0
        ? `<strong>Indirect</strong> ${math(tex`\Delta_{T\to M\to Y}=\mathbb E[\hat Y(1,\hat M(1))-\hat Y(1,\hat M(0))]`)} · GAMN <strong>${run.gamn.indirect.toFixed(2)}</strong> vs SEM ${run.sem.indirect.toFixed(2)} (True ${snap.truth.indirect.toFixed(2)})`
        : `<strong>Indirect</strong> ${math(tex`\Delta_{T\to M\to Y}=\mathbb E[\hat Y(1,\hat M(1))-\hat Y(1,\hat M(0))]`)} · True ${snap.truth.indirect.toFixed(2)}`;
    } else if (p === 'total') {
      archFormula.innerHTML = run.count > 0
        ? `<strong>Total</strong> ${math(tex`\Delta_{\mathrm{TE}}=\Delta_{T\to Y}+\Delta_{T\to M\to Y}`)} · GAMN <strong>${run.gamn.total.toFixed(2)}</strong> vs SEM ${run.sem.total.toFixed(2)} (True ${snap.truth.total.toFixed(2)})`
        : `<strong>Total</strong> ${math(tex`\Delta_{\mathrm{TE}}=\Delta_{T\to Y}+\Delta_{T\to M\to Y}`)} · True ${snap.truth.total.toFixed(2)}`;
    } else {
      archFormula.innerHTML = `${math(tex`\hat M=G_M(Z_M,T,X),\ \hat Y=G_Y(Z_Y,T,X,\hat M)`)} · ${math(tex`N_g=${state.nNoiseDraws}`)} noise draws`;
    }
  }

  function renderAll(isLiveFrame = false) {
    if (!session) return;
    const snap = isLiveFrame
      ? session.evaluateLiveFrame(state.nNoiseDraws)
      : session.evaluateCounterfactuals(state.nNoiseDraws);
    renderArchitectureSvg(archSvg, state.activePath);
    updateArchFormula(snap);
    drawMseChart(mseCanvas, snap);
    drawCounterfactualDensities(densCanvas, snap, state.activePath);
    drawEffectsForest(forestCanvas, snap, state.activePath);

    countEl.textContent = `${snap.step}/${snap.totalSteps} steps`;

    const mseImproved = snap.testMse < snap.sem.testMse;
    const mseCls = mseImproved ? 'med-bias-ok' : 'med-bias-warn';
    mseCap.innerHTML = `GAMN MSE <span class="${mseCls}">${snap.testMse.toFixed(2)}</span> vs Linear SEM <strong>${snap.sem.testMse.toFixed(2)}</strong>`;
    densCap.innerHTML = `GAMN generates skewed counterfactual densities (${math(tex`n_{\mathrm{testing}}=200`)})`;

    const run = snap.running;
    if (run.count === 0) {
      forestCap.innerHTML = `Running cumulative mean starts once training begins · 95% CI from ${math(tex`N_g=${state.nNoiseDraws}`)} draws`;
    } else {
      const gamnErr = Math.abs(run.gamn.direct - snap.truth.direct) + Math.abs(run.gamn.indirect - snap.truth.indirect);
      const semErr = Math.abs(run.sem.direct - snap.truth.direct) + Math.abs(run.sem.indirect - snap.truth.indirect);
      forestCap.innerHTML = `Running mean (${run.count} steps) |bias|: GAMN <strong>${gamnErr.toFixed(2)}</strong> vs Linear SEM <strong>${semErr.toFixed(2)}</strong>`;
    }

    if (snap.step === 0) {
      statusEl.innerHTML = `Step 0: Untrained ${math(tex`G_M`)} and ${math(tex`G_Y`)}. Click Run live to train both CGAN blocks.`;
    } else if (snap.step < snap.totalSteps) {
      statusEl.innerHTML = `Step ${snap.step}/${snap.totalSteps}: Training Mediator CGAN (${math(tex`G_M, D_M`)}) and Outcome CGAN (${math(tex`G_Y, D_Y`)})…`;
    } else if (state.complexity === 0) {
      statusEl.innerHTML = `Done (${math(tex`\kappa = 0`)}): Pure linear Gaussian DGP — Linear SEM and GAMN agree closely.`;
    } else {
      statusEl.innerHTML = `Done (${math(tex`\kappa = ${state.complexity.toFixed(1)}`)}): GAMN lowers testing MSE and reduces Linear SEM’s nonlinearity bias.`;
    }
  }

  function rebuildSession() {
    stopLive();
    compValue.textContent = state.complexity.toFixed(1);
    drawsValue.textContent = String(state.nNoiseDraws);
    stepsValue.textContent = String(state.totalSteps);
    session = new GamnSession({
      complexity: state.complexity,
      nNoiseDraws: state.nNoiseDraws,
      totalSteps: state.totalSteps
    });
    renderAll(false);
  }

  function tick(now) {
    if (now - lastFrameMs >= 18) {
      lastFrameMs = now;
      const stride = state.totalSteps >= 500 ? 2 : 1;
      for (let k = 0; k < stride && session.step < session.totalSteps; k += 1) {
        session.trainOneStep();
      }
      const finished = session.step >= session.totalSteps;
      if (finished) {
        session.refreshNoiseOffsets();
        renderAll(false);
        stopLive();
        return;
      }
      renderAll(true);
    }
    rafId = requestAnimationFrame(tick);
  }

  function ensureInit() {
    if (initialized) return;
    initialized = true;
    rebuildSession();
  }

  details.addEventListener('toggle', () => {
    if (details.open) ensureInit();
    else stopLive();
  });

  if (details.open) ensureInit();

  compInput.addEventListener('input', () => {
    state.complexity = Number(compInput.value);
    ensureInit();
    rebuildSession();
  });

  drawsInput.addEventListener('input', () => {
    state.nNoiseDraws = Number(drawsInput.value);
    drawsValue.textContent = String(state.nNoiseDraws);
    ensureInit();
    renderAll();
  });

  stepsInput.addEventListener('input', () => {
    state.totalSteps = Number(stepsInput.value);
    ensureInit();
    rebuildSession();
  });

  pathRadios.forEach(radio => {
    radio.addEventListener('change', () => {
      if (!radio.checked) return;
      state.activePath = radio.value;
      ensureInit();
      renderAll();
    });
  });

  liveBtn.addEventListener('click', () => {
    ensureInit();
    if (rafId !== null) {
      stopLive();
      session.refreshNoiseOffsets();
      renderAll(false);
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
    ensureInit();
    stopLive();
    if (session.step >= session.totalSteps) {
      rebuildSession();
    }
    session.trainSteps(CMAN_DEFAULTS.stepChunk);
    renderAll();
  });

  resetBtn.addEventListener('click', () => {
    state = {
      complexity: CMAN_DEFAULTS.complexity,
      nNoiseDraws: CMAN_DEFAULTS.nNoiseDraws,
      totalSteps: CMAN_DEFAULTS.totalSteps,
      activePath: 'all'
    };
    compInput.value = String(state.complexity);
    drawsInput.value = String(state.nNoiseDraws);
    stepsInput.value = String(state.totalSteps);
    pathRadios.forEach(r => { r.checked = r.value === 'all'; });
    ensureInit();
    rebuildSession();
  });
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initCmanLab);
} else {
  initCmanLab();
}
