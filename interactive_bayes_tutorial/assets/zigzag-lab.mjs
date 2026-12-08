import {normalDensity} from './bayes-math.mjs?v=3ee2bc8d6778';
import {bananaContours, bananaTarget} from './gibbs-math.mjs?v=3ee2bc8d6778';
import {axisMath, math} from './math.mjs?v=3ee2bc8d6778';
import {autocorrelation, effectiveSamples, mhMove} from './mcmc-math.mjs?v=3ee2bc8d6778';
import {zigZagStep} from './zigzag-math.mjs?v=3ee2bc8d6778';

const {d3, Plot} = window;
const byId = id => document.getElementById(id);
const lab = byId('zigzag');
const rho = byId('zigzag-rho');
const live = byId('zigzag-live');
const step = byId('zigzag-step');
const budgetInput = byId('zigzag-limit');
const budgetReadout = byId('zigzag-budget');
const budgetProgress = byId('zigzag-budget-progress');
const pathHost = byId('zigzag-path');
const histogramHost = byId('zigzag-histogram');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const sigma = 3;
const bend = 0.2;
const target = bananaTarget(sigma, bend);
const start = target.starts[0];
const marginal = normalDensity(0, sigma);
const [xDomain, yDomain] = target.domains;
const [left, right] = xDomain;
const binCount = 30;
const binWidth = (right - left) / binCount;
const targetBins = d3.range(binCount).map(i => {
  const lo = left + i * binWidth;
  return binWidth / 6 * (marginal(lo) + 4 * marginal(lo + binWidth / 2) + marginal(lo + binWidth));
});
const tailMass = (1 - d3.sum(targetBins)) / 2;
const targetMasses = [tailMass, ...targetBins, tailMass];
const sampleInterval = 0.25;
let budget = budgetInput.valueAsNumber;
const contourColor = '#77877d';
const theme = getComputedStyle(lab);
const foreground = theme.color;
const mhColor = theme.getPropertyValue('--prior').trim();
const zzColor = theme.getPropertyValue('--zigzag-color').trim();
const mhDash = '6,3';
const rejectedColor = '#68716c';
const xLabel = math('x_1');
const yLabel = math('x_2');
const integer = d3.format(',d');
const percent = d3.format('.1%');
const truth = d3.range(101).map(i => {
  const x = left + (right - left) * i / 100;
  return {x, density: marginal(x)};
});

let frame = 0;
let updates;
let mh;
let zz;
let stage;
let contours;
let lastFrame;
let lastHistogram;
let lastMetrics;
let credit;

function makeChain(seed, color) {
  return {random: d3.randomLcg(seed), color, draws: [], values: [],
    bins: new Uint32Array(binCount + 2), computeMs: 0};
}

function record(chain, [x, y], rejected = false) {
  chain.draws.push({x, y, rejected});
  chain.values.push(x);
  const bin = Math.floor((x - left) / binWidth) + 1;
  chain.bins[Math.max(0, Math.min(binCount + 1, bin))] += 1;
}

function advance(count) {
  const end = updates + count;
  const sd = rho.valueAsNumber;
  let begin = performance.now();
  for (let i = updates; i < end; i += 1) {
    const move = mhMove(mh.point, sd, target, mh.normal, mh.random, mh.logDensity);
    mh.point = move.next;
    mh.logDensity = move.nextLogDensity;
    mh.rejected += Number(!move.accepted);
    record(mh, move.next, !move.accepted);
  }
  mh.computeMs += performance.now() - begin;

  begin = performance.now();
  for (let i = updates; i < end; i += 1) {
    const move = zigZagStep(zz.point, zz.velocity, bend * sigma, zz.random);
    const nextTime = zz.time + move.duration;
    while (zz.sampleTime <= nextTime) {
      const offset = zz.sampleTime - zz.time;
      record(zz, zz.point.map((x, i) => sigma * (x + zz.velocity[i] * offset)));
      zz.sampleTime += sampleInterval;
    }
    zz.time = nextTime;
    zz.point = move.next;
    zz.velocity = move.velocity;
  }
  zz.computeMs += performance.now() - begin;
  updates = end;
}

function makeStage(width) {
  const height = 286;
  const marginLeft = 42;
  const marginRight = 14;
  const marginTop = 24;
  const marginBottom = 38;
  const plotWidth = width - marginLeft - marginRight;
  const plotHeight = height - marginTop - marginBottom;
  contours ??= bananaContours(target, d3);
  const svg = Plot.plot({
    width, height, marginLeft, marginRight, marginTop, marginBottom,
    ariaLabel: 'Zig-Zag and Metropolis-Hastings draws over the same banana density contours',
    style: {background: 'transparent', fontFamily: 'inherit', fontSize: 12},
    x: {domain: xDomain, label: null, ticks: 5},
    y: {domain: yDomain, label: null, ticks: 5, grid: true},
    marks: [Plot.line(contours, {x: 'x', y: 'y', z: 'group', stroke: contourColor, strokeOpacity: 0.62})]
  });
  axisMath(svg, '↑ ' + yLabel, {x: 4, width: width - 8});
  axisMath(svg, xLabel + ' →', {x: 4, y: height - 22, width: width - 20, align: 'right'});
  const canvas = document.createElement('canvas');
  const scale = Math.min(devicePixelRatio, 2);
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  canvas.setAttribute('aria-hidden', 'true');
  const context = canvas.getContext('2d');
  context.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
  context.beginPath();
  context.rect(marginLeft, marginTop, plotWidth, plotHeight);
  context.clip();
  const chart = d3.select(svg);
  chart.append('defs').append('clipPath').attr('id', 'zigzag-sample-clip').append('rect')
    .attr('x', marginLeft).attr('y', marginTop).attr('width', plotWidth).attr('height', plotHeight);
  const overlay = chart.append('g').attr('clip-path', 'url(#zigzag-sample-clip)').attr('aria-hidden', 'true');
  const current = [overlay.append('rect').attr('x', -4).attr('y', -4).attr('width', 8).attr('height', 8),
    overlay.append('circle').attr('r', 4.2)];
  current.forEach((mark, i) => mark.attr('fill', i === 0 ? mhColor : zzColor)
    .attr('stroke', '#fffefa').attr('stroke-width', 1.2));
  const layer = document.createElement('div');
  layer.className = 'sampler-density-stage';
  layer.append(canvas, svg);
  pathHost.replaceChildren(layer);
  return {width, height, context, current, painted: [0, 0], x: svg.scale('x').apply, y: svg.scale('y').apply};
}

function renderDraws() {
  const width = pathHost.clientWidth;
  if (stage?.width !== width) stage = makeStage(width);
  const {context, x, y, painted, current} = stage;
  [mh, zz].forEach((chain, i) => {
    context.fillStyle = chain.color;
    context.strokeStyle = rejectedColor;
    context.lineWidth = 1;
    for (let j = painted[i]; j < chain.draws.length; j += 1) {
      const draw = chain.draws[j];
      const a = x(draw.x);
      const b = y(draw.y);
      context.beginPath();
      if (draw.rejected) {
        context.globalAlpha = 0.24;
        context.moveTo(a - 3, b);
        context.lineTo(a + 3, b);
        context.stroke();
      } else {
        context.globalAlpha = i === 0 ? 0.52 : 0.31;
        if (i === 0) context.rect(a - 2, b - 2, 4, 4);
        else context.arc(a, b, 1.7, 0, 2 * Math.PI);
        context.fill();
      }
    }
    painted[i] = chain.draws.length;
  });
  [mh.point, zz.point.map(value => value * sigma)].forEach(([a, b], i) => {
    current[i].attr('transform', `translate(${x(a)},${y(b)})`).attr('visibility', updates ? 'visible' : 'hidden');
  });
}

function renderHistogram() {
  const width = histogramHost.clientWidth;
  const height = 286;
  const histogram = chain => Array.from(chain.bins.subarray(1, -1), (count, i) => ({
    lo: left + i * binWidth, hi: left + (i + 1) * binWidth,
    density: count / (Math.max(1, chain.values.length) * binWidth)
  }));
  const bars = [mh, zz].filter(chain => chain.values.length).flatMap(chain => {
    const bins = histogram(chain);
    return [
      Plot.rectY(bins, {x1: 'lo', x2: 'hi', y: 'density', fill: chain.color, fillOpacity: 0.1}),
      Plot.line(bins.flatMap(({lo, hi, density}) => [[lo, density], [hi, density]]),
        {stroke: chain.color, strokeWidth: 1.5, strokeOpacity: 0.85, strokeDasharray: chain === mh ? mhDash : null})
    ];
  });
  const svg = Plot.plot({
    width, height, marginLeft: 42, marginRight: 14, marginTop: 24, marginBottom: 38,
    ariaLabel: 'Both empirical x1 histograms over the true marginal density',
    style: {background: 'transparent', color: foreground, fontFamily: 'inherit', fontSize: 12},
    x: {domain: xDomain, label: null, ticks: 5},
    y: {label: 'Density', grid: true, ticks: 5},
    marks: [Plot.ruleY([0]), ...bars, Plot.line(truth,
      {x: 'x', y: 'density', stroke: contourColor, strokeWidth: 2})]
  });
  axisMath(svg, xLabel + ' →', {x: 4, y: height - 22, width: width - 20, align: 'right'});
  histogramHost.replaceChildren(svg);
  budgetReadout.value = `${integer(updates)}/${integer(budget)} updates`;
  step.disabled = updates === budget;
  budgetProgress.value = updates;
  byId('zigzag-mh-rejected').value = `${integer(mh.rejected)} rejected`;
  byId('zigzag-mh-bar').value = updates ? mh.rejected / updates : 0;
  [[mh, 'mh'], [zz, 'zz']].forEach(([{bins, values}, id]) => {
    byId(`zigzag-${id}-error`).value = values.length
      ? percent(d3.sum(bins, (count, i) => Math.abs(count / values.length - targetMasses[i])) / 2)
      : '—';
  });
}

function renderMetrics() {
  const chains = [mh, zz];
  const summaries = chains.map(({values}) =>
    updates >= 200 ? effectiveSamples(values.length, autocorrelation(values, 320)) : null);
  const rates = summaries.map(ess => ess === null ? 0 : 1000 * ess / updates);
  const ceiling = Math.max(200, ...rates);
  ['mh', 'zz'].forEach((id, i) => {
    const {computeMs} = chains[i];
    const rate = summaries[i] === null ? '—' : integer(rates[i]);
    const elapsed = computeMs < 1 ? '<1 ms' : `${integer(computeMs)} ms`;
    byId(`zigzag-${id}-ess`).value =
      `${rate} effective draws / 1,000 updates${updates ? ` · ${elapsed} compute` : ''}`;
    const meter = byId(`zigzag-${id}-rate`);
    meter.max = ceiling;
    meter.value = rates[i];
  });
  const [mhEss, zzEss] = summaries;
  const feedback = byId('zigzag-conclusion');
  feedback.textContent = mhEss === null
    ? 'Compare effective draws at the same update count.'
    : `Approx. effective draws at ${integer(updates)} updates · Zig-Zag ${integer(zzEss)} · MH ${integer(mhEss)}`;
}

function stopLive() {
  cancelAnimationFrame(frame);
  frame = 0;
  live.textContent = 'Run live';
}

function tick(now) {
  frame = 0;
  if (!lab.open) {
    stopLive();
    return;
  }
  credit += Math.max(0, Math.min(50, now - lastFrame)) * (updates < 36 ? 0.028 : 0.12);
  const count = reducedMotion.matches ? budget - updates : Math.min(budget - updates, Math.floor(credit));
  lastFrame = now;
  if (count) {
    credit -= count;
    advance(count);
    renderDraws();
  }
  if (updates === budget || now - lastHistogram >= 140) {
    renderHistogram();
    lastHistogram = now;
  }
  if (updates === budget || now - lastMetrics >= 500) {
    renderMetrics();
    lastMetrics = now;
  }
  if (updates < budget) frame = requestAnimationFrame(tick);
  else stopLive();
}

function show() {
  renderDraws();
  renderHistogram();
  renderMetrics();
}

function reset() {
  updates = credit = 0;
  budget = budgetInput.valueAsNumber;
  budgetProgress.max = budget;
  byId('zigzag-limit-value').value = integer(budget);
  stopLive();
  if (stage) {
    stage.context.clearRect(0, 0, stage.width, stage.height);
    stage.painted.fill(0);
  }
  mh = makeChain(6322, mhColor);
  mh.normal = d3.randomNormal.source(mh.random)();
  mh.point = start;
  mh.logDensity = target.logDensity(start);
  mh.rejected = 0;
  zz = makeChain(6312, zzColor);
  zz.point = start.map(x => x / sigma);
  zz.velocity = [1, -1];
  zz.time = 0;
  zz.sampleTime = sampleInterval;
  byId('zigzag-rho-value').value = rho.valueAsNumber.toFixed(2);
  if (lab.open) show();
}

rho.addEventListener('input', reset);
budgetInput.addEventListener('input', reset);
step.addEventListener('click', () => {
  stopLive();
  advance(1);
  show();
  stopLive();
});
live.addEventListener('click', () => {
  if (frame) {
    stopLive();
    show();
    return;
  }
  if (updates === budget) reset();
  lastFrame = lastHistogram = lastMetrics = performance.now();
  live.textContent = 'Stop';
  frame = requestAnimationFrame(tick);
});
lab.addEventListener('toggle', () => {
  if (lab.open) show();
  else stopLive();
});
window.addEventListener('resize', () => {
  if (lab.open) {
    renderDraws();
    renderHistogram();
  }
});
reset();
