import {math, tex} from './math.mjs?v=394abbcf88fe';
import {observeResize, playRounds, replicationStepMs} from './tutorial-ui.mjs?v=394abbcf88fe';
import {
  BART_DEFAULTS,
  computeBartRmseCurve,
  fitBartReplication,
  generateBartPool
} from './bart-math.mjs?v=394abbcf88fe';

const section = document.getElementById('bart-sum-trees');

if (section) {
  const styles = getComputedStyle(document.documentElement);
  const bartColor = styles.getPropertyValue('--posterior').trim() || '#245d5b';
  const cartColor = styles.getPropertyValue('--prior').trim() || '#a34739';
  const truthColor = styles.getPropertyValue('--evidence').trim() || '#5e5379';
  const inkColor = styles.getPropertyValue('--ink').trim() || '#1f2326';
  const mutedColor = styles.getPropertyValue('--muted').trim() || '#5a6065';
  const ruleColor = styles.getPropertyValue('--rule').trim() || '#d8d8c8';
  const labColor = styles.getPropertyValue('--lab').trim() || '#fffefa';
  const tintColor = styles.getPropertyValue('--tint').trim() || '#ebf0ea';

  const treesInput = document.getElementById('bart-trees');
  const treesOutput = document.getElementById('bart-trees-value');
  const treesHelp = document.getElementById('bart-trees-help');
  const kInput = document.getElementById('bart-k');
  const kOutput = document.getElementById('bart-k-value');
  const repsInput = document.getElementById('bart-reps');
  const repsOutput = document.getElementById('bart-reps-value');
  const liveBtn = document.getElementById('bart-live');
  const stepBtn = document.getElementById('bart-step');
  const countOutput = document.getElementById('bart-count');
  const statusEl = document.getElementById('bart-status');
  const resetBtn = document.getElementById('bart-reset');

  const cartCanvas = document.getElementById('bart-cart-canvas');
  const bartCanvas = document.getElementById('bart-fit-canvas');
  const bartSubtitle = document.getElementById('bart-fit-subtitle');
  const cartCaption = document.getElementById('bart-cart-caption');
  const bartCaption = document.getElementById('bart-fit-caption');

  const cartTreeSvg = document.getElementById('bart-cart-tree-svg');
  const bartTreeSvg = document.getElementById('bart-ensemble-tree-svg');
  const cartTreeCaption = document.getElementById('bart-cart-tree-caption');
  const bartTreeCaption = document.getElementById('bart-ensemble-tree-caption');

  const rmseCanvas = document.getElementById('bart-rmse-canvas');
  const rmseCaption = document.getElementById('bart-rmse-caption');
  const traceCanvas = document.getElementById('bart-trace-canvas');
  const traceCaption = document.getElementById('bart-trace-caption');

  const pool = generateBartPool();
  const rmseCurveCache = new Map();

  let state = {
    numTrees: BART_DEFAULTS.numTrees,
    kPrior: BART_DEFAULTS.kPrior,
    replications: BART_DEFAULTS.replications,
    shown: 0
  };
  let repCache = [];
  let stopPlay = null;

  function stopAnimation() {
    if (stopPlay) {
      stopPlay();
      stopPlay = null;
    }
    liveBtn.textContent = 'Run live';
  }

  function ensureReps(count) {
    const need = Math.max(1, Math.min(pool.maxReplications, count));
    while (repCache.length < need) {
      repCache.push(
        fitBartReplication(pool, repCache.length, {
          numTrees: state.numTrees,
          kPrior: state.kPrior
        })
      );
    }
  }

  function drawCurveCanvas(canvas, modelKey, color) {
    const parent = canvas.parentElement;
    const cssW = Math.max(250, Math.floor(parent.clientWidth));
    const cssH = 244;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;

    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const padL = 40;
    const padR = 14;
    const padT = 22;
    const padB = 34;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;

    const xMin = pool.xMin;
    const xMax = pool.xMax;
    const yMin = -4.5;
    const yMax = 4.5;
    const xToPx = x => padL + ((x - xMin) / (xMax - xMin)) * plotW;
    const yToPx = y => padT + ((yMax - y) / (yMax - yMin)) * plotH;

    // Grid & ticks
    ctx.font = '11px "Source Sans 3", system-ui, sans-serif';
    for (const y of [-4, -2, 0, 2, 4]) {
      const py = yToPx(y);
      ctx.strokeStyle = y === 0 ? '#b7b7a4' : ruleColor;
      ctx.lineWidth = y === 0 ? 1 : 0.7;
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + plotW, py);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(y), padL - 7, py);
    }
    for (const x of [-2, -1, 0, 1, 2]) {
      const px = xToPx(x);
      ctx.strokeStyle = x === 0 ? '#b7b7a4' : ruleColor;
      ctx.lineWidth = x === 0 ? 1 : 0.7;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(String(x), px, padT + plotH + 6);
    }

    ctx.fillStyle = mutedColor;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText('↑ y', 6, padT - 6);
    ctx.textAlign = 'right';
    ctx.fillText('x →', padL + plotW, cssH - 4);

    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    // Shared held-out test points
    ctx.fillStyle = mutedColor;
    ctx.globalAlpha = 0.34;
    for (let i = 0; i < pool.test.length; i += 1) {
      const pt = pool.test[i];
      ctx.beginPath();
      ctx.arc(xToPx(pt.x), yToPx(pt.y), 2.3, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    // Stacked fitted replication curves 1..shown (clear, visible opacity; no band clutter)
    if (state.shown > 0) {
      const nGrid = pool.grid.length;
      for (let r = 0; r < state.shown; r += 1) {
        const pred = repCache[r][modelKey].gridPred;
        const isLast = r === state.shown - 1;
        ctx.strokeStyle = color;
        ctx.lineWidth = isLast ? 2.1 : 1.25;
        ctx.globalAlpha = isLast ? 0.92 : 0.32;
        ctx.beginPath();
        for (let i = 0; i < nGrid; i += 1) {
          const px = xToPx(pool.grid[i]);
          const py = yToPx(pred[i]);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    // True nonlinear function f(x) (purple dashed on top)
    ctx.strokeStyle = truthColor;
    ctx.lineWidth = 2.1;
    ctx.setLineDash([5, 3]);
    ctx.beginPath();
    for (let i = 0; i < pool.grid.length; i += 1) {
      const px = xToPx(pool.grid[i]);
      const py = yToPx(pool.gridTruth[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.restore();
  }

  // ===== Clean collision-free SVG binary tree layout =====
  function layoutBinaryTree(root, x0, x1, y0, y1) {
    // Count leaves for uniform horizontal slot assignment
    const leaves = [];
    let maxD = 0;
    function walk(node, d) {
      if (d > maxD) maxD = d;
      if (node.leaf) leaves.push(node);
      else {
        walk(node.left, d + 1);
        walk(node.right, d + 1);
      }
    }
    walk(root, 0);

    const nLeaves = Math.max(1, leaves.length);
    const leafX = new Map();
    for (let i = 0; i < nLeaves; i += 1) {
      const frac = nLeaves === 1 ? 0.5 : i / (nLeaves - 1);
      leafX.set(leaves[i], x0 + frac * (x1 - x0));
    }

    const nodes = [];
    const edges = [];
    const yStep = maxD === 0 ? 0 : (y1 - y0) / maxD;

    function place(node, d) {
      const y = y0 + d * yStep;
      if (node.leaf) {
        const x = leafX.get(node);
        const item = {node, x, y, depth: d, leaf: true};
        nodes.push(item);
        return item;
      }
      const L = place(node.left, d + 1);
      const R = place(node.right, d + 1);
      const x = 0.5 * (L.x + R.x);
      const item = {node, x, y, depth: d, leaf: false};
      nodes.push(item);
      edges.push({from: item, to: L});
      edges.push({from: item, to: R});
      return item;
    }
    place(root, 0);
    return {nodes, edges, maxDepth: maxD, nLeaves};
  }

  function renderCartTreeSvg(cart) {
    function trimDepth(node, d, cap) {
      if (node.leaf || d >= cap) return {leaf: true, mu: node.mu, depth: d};
      return {
        leaf: false,
        cut: node.cut,
        depth: d,
        left: trimDepth(node.left, d + 1, cap),
        right: trimDepth(node.right, d + 1, cap)
      };
    }
    const visualTree = trimDepth(cart.tree, 0, 5);
    const layout = layoutBinaryTree(visualTree, 14, 366, 18, 152);
    const edgeHtml = layout.edges
      .map(
        e =>
          `<line x1="${e.from.x.toFixed(1)}" y1="${e.from.y.toFixed(1)}" x2="${e.to.x.toFixed(1)}" y2="${e.to.y.toFixed(1)}" stroke="${cartColor}" stroke-opacity="0.48" stroke-width="1.1"/>`
      )
      .join('');
    const nodeHtml = layout.nodes
      .map(nd => {
        if (nd.leaf) {
          return `<rect x="${(nd.x - 2.6).toFixed(1)}" y="${(nd.y - 2.6).toFixed(1)}" width="5.2" height="5.2" rx="1.2" fill="${cartColor}" stroke="${labColor}" stroke-width="0.7"/>`;
        }
        return `<circle cx="${nd.x.toFixed(1)}" cy="${nd.y.toFixed(1)}" r="3.2" fill="${labColor}" stroke="${cartColor}" stroke-width="1.2"/>`;
      })
      .join('');

    cartTreeSvg.innerHTML = `${edgeHtml}${nodeHtml}`;
  }

  function renderBartTreesSvg(bart) {
    const trees = bart.sampleTrees.slice(0, 2);
    const kShow = trees.length;
    const hasMore = bart.numTrees > kShow;

    // Spacious 2-tree layout (~158px per tree card) -> zero overlap even for 4-leaf depth-2 trees
    const totalW = 420;
    const tailW = hasMore ? 64 : 0;
    const usableW = totalW - tailW - 12;
    const gap = 22;
    const slotW = (usableW - gap * Math.max(0, kShow - 1)) / Math.max(1, kShow);

    let html = '';
    for (let t = 0; t < kShow; t += 1) {
      const sx = 6 + t * (slotW + gap);
      const pad = kShow === 1 ? 82 : 22;
      const layout = layoutBinaryTree(trees[t], sx + pad, sx + slotW - pad, 38, 136);

      html += `<rect x="${sx.toFixed(1)}" y="10" width="${slotW.toFixed(1)}" height="154" rx="5" fill="#faf9f2" stroke="${ruleColor}" stroke-width="1"/>`;
      html += `<text x="${(sx + slotW / 2).toFixed(1)}" y="25" text-anchor="middle" fill="${mutedColor}" font-size="11" font-weight="600">Tree ${t + 1}</text>`;

      for (const e of layout.edges) {
        html += `<line x1="${e.from.x.toFixed(1)}" y1="${e.from.y.toFixed(1)}" x2="${e.to.x.toFixed(1)}" y2="${e.to.y.toFixed(1)}" stroke="${bartColor}" stroke-opacity="0.65" stroke-width="1.5"/>`;
      }

      for (const nd of layout.nodes) {
        if (nd.leaf) {
          const val = nd.node.mu;
          const lbl = `${val >= 0 ? '+' : '−'}${Math.abs(val).toFixed(2)}`;
          const bw = kShow === 1 ? 42 : 31;
          html += `<rect x="${(nd.x - bw / 2).toFixed(1)}" y="${(nd.y - 9).toFixed(1)}" width="${bw}" height="18" rx="3" fill="${tintColor}" stroke="${bartColor}" stroke-width="1.2"/>`;
          html += `<text x="${nd.x.toFixed(1)}" y="${(nd.y + 3.5).toFixed(1)}" text-anchor="middle" fill="${bartColor}" font-size="9.5" font-weight="700">${lbl}</text>`;
        } else {
          const cutLbl = `≤${nd.node.cut.toFixed(1)}`;
          html += `<rect x="${(nd.x - 18).toFixed(1)}" y="${(nd.y - 8).toFixed(1)}" width="36" height="16" rx="8" fill="${labColor}" stroke="${bartColor}" stroke-width="1.3"/>`;
          html += `<text x="${nd.x.toFixed(1)}" y="${(nd.y + 3).toFixed(1)}" text-anchor="middle" fill="${inkColor}" font-size="9" font-weight="600">${cutLbl}</text>`;
        }
      }

      // "+" connector between trees
      if (t < kShow - 1) {
        const px = sx + slotW + gap / 2;
        html += `<text x="${px.toFixed(1)}" y="92" text-anchor="middle" fill="${bartColor}" font-size="16" font-weight="700">+</text>`;
      }
    }

    if (hasMore) {
      const tx = 6 + kShow * slotW + (kShow - 1) * gap + 34;
      html += `<text x="${tx.toFixed(1)}" y="86" text-anchor="middle" fill="${bartColor}" font-size="15" font-weight="700">+ …</text>`;
      html += `<text x="${tx.toFixed(1)}" y="104" text-anchor="middle" fill="${mutedColor}" font-size="11">${bart.numTrees} trees</text>`;
    }

    bartTreeSvg.innerHTML = html;
  }

  let staticRenderedFor = '';

  function getRmseCurve(kPrior) {
    const key = kPrior.toFixed(1);
    if (!rmseCurveCache.has(key)) {
      rmseCurveCache.set(key, computeBartRmseCurve(pool, {kPrior}));
    }
    return rmseCurveCache.get(key);
  }

  function interpCurveRmse(points, jVal) {
    if (jVal <= points[0].J) return points[0].testRmse;
    for (let i = 1; i < points.length; i += 1) {
      if (jVal <= points[i].J) {
        const a = points[i - 1];
        const b = points[i];
        const t = (jVal - a.J) / Math.max(1e-9, b.J - a.J);
        return a.testRmse + t * (b.testRmse - a.testRmse);
      }
    }
    return points[points.length - 1].testRmse;
  }

  function drawRmseCurveCanvas() {
    if (!rmseCanvas) return;
    const parent = rmseCanvas.parentElement;
    const cssW = Math.max(240, Math.floor(parent.clientWidth));
    const cssH = 192;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    rmseCanvas.width = Math.round(cssW * dpr);
    rmseCanvas.height = Math.round(cssH * dpr);
    rmseCanvas.style.width = `${cssW}px`;
    rmseCanvas.style.height = `${cssH}px`;

    const ctx = rmseCanvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const padL = 42;
    const padR = 14;
    const padT = 22;
    const padB = 34;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;

    const curveData = getRmseCurve(state.kPrior);
    const {points, cartRmse, noiseFloor} = curveData;
    const curJ = state.numTrees;
    const xMaxJ = Math.max(5, curJ);

    const yMin = 0.45;
    let yMax = Math.max(0.70, cartRmse + 0.04, ...points.map(p => p.testRmse + 0.03));
    yMax = Math.ceil(yMax * 20) / 20;

    const xToPx = j => padL + ((j - 1) / Math.max(1, xMaxJ - 1)) * plotW;
    const yToPx = v => padT + ((yMax - v) / (yMax - yMin)) * plotH;

    // Grid & ticks
    ctx.font = '11px "Source Sans 3", system-ui, sans-serif';
    for (let v = 0.5; v <= yMax + 1e-6; v += 0.1) {
      const py = yToPx(v);
      ctx.strokeStyle = ruleColor;
      ctx.lineWidth = 0.7;
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + plotW, py);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(v.toFixed(1), padL - 7, py);
    }

    // Dynamic x ticks spanning 1 .. xMaxJ
    const stepJ = xMaxJ <= 6 ? 1 : xMaxJ <= 12 ? 2 : 5;
    const xTicks = [1];
    for (let j = stepJ; j < xMaxJ; j += stepJ) {
      if (j > 1 && xMaxJ - j >= Math.ceil(stepJ * 0.45)) xTicks.push(j);
    }
    if (xTicks[xTicks.length - 1] !== xMaxJ) xTicks.push(xMaxJ);

    for (const j of xTicks) {
      const px = xToPx(j);
      ctx.strokeStyle = j === 1 ? '#b7b7a4' : ruleColor;
      ctx.lineWidth = j === 1 ? 1.1 : 0.7;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(String(j), px, padT + plotH + 6);
    }

    ctx.strokeStyle = '#b7b7a4';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT + plotH);
    ctx.lineTo(padL + plotW, padT + plotH);
    ctx.stroke();

    ctx.fillStyle = mutedColor;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText('↑ RMSE', 4, padT - 6);
    ctx.textAlign = 'right';
    ctx.fillText('Trees J →', padL + plotW, cssH - 4);

    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    // Irreducible noise floor sigma = 0.50 (purple dotted)
    const yFloor = yToPx(noiseFloor);
    ctx.strokeStyle = truthColor;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, yFloor);
    ctx.lineTo(padL + plotW, yFloor);
    ctx.stroke();

    // Single CART reference (terracotta dashed)
    const yCart = yToPx(cartRmse);
    ctx.strokeStyle = cartColor;
    ctx.lineWidth = 1.7;
    ctx.setLineDash([5, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, yCart);
    ctx.lineTo(padL + plotW, yCart);
    ctx.stroke();
    ctx.setLineDash([]);

    // Dynamic BART curve drawn from J = 1 up to current slider curJ
    const activePts = points.filter(p => p.J <= curJ);
    const curRmse = interpCurveRmse(points, curJ);
    if (!activePts.length || activePts[activePts.length - 1].J < curJ) {
      activePts.push({J: curJ, testRmse: curRmse});
    }

    ctx.strokeStyle = bartColor;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    for (let i = 0; i < activePts.length; i += 1) {
      const px = xToPx(activePts[i].J);
      const py = yToPx(activePts[i].testRmse);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    ctx.fillStyle = labColor;
    ctx.strokeStyle = bartColor;
    ctx.lineWidth = 1.5;
    for (let i = 0; i < activePts.length - 1; i += 1) {
      ctx.beginPath();
      ctx.arc(xToPx(activePts[i].J), yToPx(activePts[i].testRmse), 2.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // Active endpoint dot at curJ
    ctx.fillStyle = bartColor;
    ctx.strokeStyle = labColor;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(xToPx(curJ), yToPx(curRmse), 4.8, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.font = '600 10px "Source Sans 3", system-ui, sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    ctx.fillStyle = cartColor;
    ctx.fillText(`CART ${cartRmse.toFixed(2)}`, padL + plotW - 4, yCart - 3);
    ctx.fillStyle = truthColor;
    ctx.textBaseline = 'top';
    ctx.fillText(`σ = ${noiseFloor.toFixed(1)}`, padL + plotW - 4, Math.min(padT + plotH - 12, yFloor + 3));

    ctx.restore();

    rmseCaption.innerHTML =
      `${math(tex`J=${curJ}`)}: BART <strong>${curRmse.toFixed(2)}</strong> vs CART ${cartRmse.toFixed(2)} (slide ${math(tex`J`)} to extend)`;
  }

  function drawTraceCanvas(bart) {
    if (!traceCanvas) return;
    const parent = traceCanvas.parentElement;
    const cssW = Math.max(240, Math.floor(parent.clientWidth));
    const cssH = 192;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    traceCanvas.width = Math.round(cssW * dpr);
    traceCanvas.height = Math.round(cssH * dpr);
    traceCanvas.style.width = `${cssW}px`;
    traceCanvas.style.height = `${cssH}px`;

    const ctx = traceCanvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const padL = 42;
    const padR = 14;
    const padT = 22;
    const padB = 34;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;

    const trace = bart.sigmaTrace;
    const total = trace.length;
    const burn = bart.burnIn;
    const yMin = 0.3;
    const yMax = Math.max(0.85, Math.ceil((Math.max(...trace) + 0.05) * 10) / 10);

    const xToPx = i => padL + (i / Math.max(1, total - 1)) * plotW;
    const yToPx = v => padT + ((yMax - v) / (yMax - yMin)) * plotH;

    ctx.font = '11px "Source Sans 3", system-ui, sans-serif';
    for (let v = 0.4; v <= yMax + 1e-6; v += 0.2) {
      const py = yToPx(v);
      ctx.strokeStyle = ruleColor;
      ctx.lineWidth = 0.7;
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + plotW, py);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(v.toFixed(1), padL - 7, py);
    }

    const xTicks = total >= 120 ? [1, 30, 60, 90, 120, total] : [1, 15, 30, 45, total];
    for (const step of xTicks) {
      const px = xToPx(step - 1);
      ctx.strokeStyle = step === 1 ? '#b7b7a4' : ruleColor;
      ctx.lineWidth = step === 1 ? 1.1 : 0.7;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();

      ctx.fillStyle = mutedColor;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(String(step), px, padT + plotH + 6);
    }

    ctx.strokeStyle = '#b7b7a4';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT + plotH);
    ctx.lineTo(padL + plotW, padT + plotH);
    ctx.stroke();

    ctx.fillStyle = mutedColor;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText('↑ σ^(t)', 4, padT - 6);
    ctx.textAlign = 'right';
    ctx.fillText('MCMC sweep t →', padL + plotW, cssH - 4);

    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    // Light warm tint for burn-in region
    const burnX = xToPx(burn);
    ctx.fillStyle = '#f3eee0';
    ctx.fillRect(padL, padT, burnX - padL, plotH);

    // True sigma = 0.50 line (purple dashed)
    const yTrue = yToPx(pool.sigmaTrue);
    ctx.strokeStyle = truthColor;
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, yTrue);
    ctx.lineTo(padL + plotW, yTrue);
    ctx.stroke();
    ctx.setLineDash([]);

    // Burn-in segment (muted) + post-burn-in segment (teal)
    ctx.strokeStyle = mutedColor;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let i = 0; i <= burn; i += 1) {
      const px = xToPx(i);
      const py = yToPx(trace[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    ctx.strokeStyle = bartColor;
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    for (let i = burn; i < total; i += 1) {
      const px = xToPx(i);
      const py = yToPx(trace[i]);
      if (i === burn) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    ctx.font = '600 9.5px "Source Sans 3", system-ui, sans-serif';
    ctx.fillStyle = mutedColor;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText('Burn-in', padL + (burnX - padL) / 2, padT + 4);

    ctx.restore();

    let postMean = 0;
    for (let i = burn; i < total; i += 1) postMean += trace[i];
    postMean /= Math.max(1, total - burn);
    traceCaption.innerHTML =
      `Post-burn-in mean ${math(tex`\hat\sigma=${postMean.toFixed(2)}`)} (true ${math(tex`\sigma=${pool.sigmaTrue.toFixed(1)}`)})`;
  }

  function renderAll() {
    ensureReps(Math.max(1, state.shown));

    treesOutput.value = String(state.numTrees);
    kOutput.value = state.kPrior.toFixed(1);
    repsOutput.value = String(state.replications);
    countOutput.value = `${state.shown}/${state.replications} replications`;

    const firstRep = repCache[0];

    if (state.numTrees === 1) {
      treesHelp.innerHTML = `${math(tex`J=1`)} · single Bayesian tree (${math(tex`\sigma_\mu=${firstRep.bart.sigmaMu.toFixed(2)}`)}).`;
    } else {
      treesHelp.innerHTML = `Leaf prior SD ${math(tex`\sigma_\mu=${firstRep.bart.sigmaMu.toFixed(2)}`)}.`;
    }
    bartSubtitle.innerHTML = `Sum of ${state.numTrees} shallow tree${state.numTrees > 1 ? 's' : ''} (${math(tex`k=${state.kPrior.toFixed(1)}`)})`;

    drawCurveCanvas(cartCanvas, 'cart', cartColor);
    drawCurveCanvas(bartCanvas, 'bart', bartColor);
    drawRmseCurveCanvas();

    const staticKey = `${state.numTrees}:${state.kPrior}`;
    if (staticRenderedFor !== staticKey) {
      staticRenderedFor = staticKey;
      renderCartTreeSvg(firstRep.cart);
      renderBartTreesSvg(firstRep.bart);
      drawTraceCanvas(firstRep.bart);
      cartTreeCaption.innerHTML = `Static fit: <strong>${firstRep.cart.leaves} leaves</strong> · depth ${firstRep.cart.depth}`;
      bartTreeCaption.innerHTML = `Static fit: mean <strong>${firstRep.bart.avgLeaves.toFixed(1)} leaves/tree</strong> · shrunk ${math(tex`\mu_{jl}`)}`;
    }

    if (state.shown === 0) {
      cartCaption.innerHTML = `Click <strong>Run live</strong> or <strong>Step once</strong>.`;
      bartCaption.innerHTML = `Click <strong>Run live</strong> or <strong>Step once</strong>.`;
      statusEl.innerHTML = `Ready (${math(tex`n_{\mathrm{training}}=400,\ n_{\mathrm{testing}}=200`)}).`;
      return;
    }

    const vis = repCache.slice(0, state.shown);
    const avg = fn => vis.reduce((s, r) => s + fn(r), 0) / vis.length;
    const cTest = avg(r => r.cart.testRmse);
    const cSig = avg(r => r.cart.signalRmse);
    const bTest = avg(r => r.bart.testRmse);
    const bSig = avg(r => r.bart.signalRmse);
    const better = bTest < cTest;

    cartCaption.innerHTML = `Mean test RMSE <strong>${cTest.toFixed(2)}</strong> · signal RMSE ${cSig.toFixed(2)}`;
    bartCaption.innerHTML = `Mean test RMSE <strong class="${better ? 'med-bias-ok' : 'med-bias-warn'}">${bTest.toFixed(2)}</strong> · signal RMSE ${bSig.toFixed(2)}`;
    statusEl.innerHTML = `Test RMSE: CART ${cTest.toFixed(2)} vs BART <strong>${bTest.toFixed(2)}</strong>.`;
  }

  function onModelParamChange() {
    stopAnimation();
    state.numTrees = Number(treesInput.value);
    state.kPrior = Number(kInput.value);
    repCache = [];
    staticRenderedFor = '';
    renderAll();
  }

  function onRepsChange() {
    stopAnimation();
    state.replications = Number(repsInput.value);
    state.shown = Math.min(state.shown, state.replications);
    renderAll();
  }

  treesInput.addEventListener('input', onModelParamChange);
  kInput.addEventListener('input', onModelParamChange);
  repsInput.addEventListener('input', onRepsChange);

  liveBtn.addEventListener('click', () => {
    if (stopPlay) {
      stopAnimation();
      return;
    }
    if (state.shown >= state.replications) {
      state.shown = 0;
      renderAll();
    }
    liveBtn.textContent = 'Stop';
    stopPlay = playRounds(
      state.replications,
      replicationStepMs(state.replications),
      round => {
        state.shown = round;
        renderAll();
      },
      () => {
        stopPlay = null;
        liveBtn.textContent = 'Run live';
      },
      state.shown
    );
  });

  stepBtn.addEventListener('click', () => {
    stopAnimation();
    if (state.shown >= state.replications) state.shown = 0;
    state.shown = Math.min(state.replications, state.shown + 1);
    renderAll();
  });

  resetBtn.addEventListener('click', () => {
    stopAnimation();
    state.numTrees = BART_DEFAULTS.numTrees;
    state.kPrior = BART_DEFAULTS.kPrior;
    state.replications = BART_DEFAULTS.replications;
    state.shown = 0;
    treesInput.value = String(BART_DEFAULTS.numTrees);
    kInput.value = String(BART_DEFAULTS.kPrior);
    repsInput.value = String(BART_DEFAULTS.replications);
    repCache = [];
    staticRenderedFor = '';
    renderAll();
  });

  observeResize(
    [cartCanvas.parentElement, bartCanvas.parentElement, rmseCanvas?.parentElement, traceCanvas?.parentElement],
    () => {
      staticRenderedFor = '';
      renderAll();
    }
  );
  renderAll();
}
