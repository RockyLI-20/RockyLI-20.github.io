import {bananaContours, bananaTarget} from './gibbs-math.mjs?v=f5b5d6c1eecc';
import {math} from './math.mjs?v=f5b5d6c1eecc';
import {autocorrelation, effectiveSamples, mhMove, splitRhat, tracePoints} from './mcmc-math.mjs?v=f5b5d6c1eecc';
import {createPlot, observeResize, reducedMotion} from './tutorial-ui.mjs?v=f5b5d6c1eecc';

const {d3, Plot} = window;
const byId = id => document.getElementById(id);
const theme = getComputedStyle(document.querySelector('.bayes-page'));
const budget = 2000;
const batchSize = 200;
const stepMs = 8;
const traceRefreshMs = 30;
const targetRefreshMs = 120;
const diagnosticRefreshMs = 280;
const recentStates = 1000;
const colors = [theme.getPropertyValue('--posterior').trim(), theme.getPropertyValue('--prior').trim()];
const dashes = [null, '5 3'];
const contourColor = '#77877d';
const formatRound = d3.format(',d');
const formatMean = d3.format('.2f');
const rhatLabel = math('\\hat{R}');
const controls = [...document.querySelectorAll('input[name="sampler-target"]')];
const swatches = [...document.querySelectorAll('[data-sampler-chain]')];
const proposal = byId('sampler-proposal');
const sigma = byId('sampler-sigma');
const bend = byId('sampler-bend');
const live = byId('sampler-live');
const batch = byId('sampler-batch');
const xLabel = math('x_1');
const yLabel = math('x_2');
const pairLabel = math('(x_1,x_2)');

let target;
let targetKey;
let contours;
let complexBend = bend.value;
let sd;
let samplers;
let round = 0;
let frame = 0;
let lastStep;
let lastTrace;
let lastTarget;
let lastDiagnostic;

function makeChains(seed) {
  return target.starts.slice(0, colors.length).map((state, index) => {
    const random = d3.randomLcg(seed + index);
    return {draws: [{state, step: 0}], random, normal: d3.randomNormal.source(random)(), accepted: 0, sums: [0, 0]};
  });
}

function stopLive() {
  cancelAnimationFrame(frame);
  frame = 0;
}

function reset() {
  stopLive();
  round = 0;
  const complex = controls.find(input => input.checked).value === 'complex';
  const sigmaValue = sigma.valueAsNumber;
  bend.disabled = !complex;
  bend.value = complex ? complexBend : 0;
  const bendValue = bend.valueAsNumber;
  const key = `${sigmaValue},${bendValue}`;
  if (key !== targetKey) {
    targetKey = key;
    target = bananaTarget(sigmaValue, bendValue);
    contours = bananaContours(target, d3);
  }
  sd = complex ? proposal.valueAsNumber : sigmaValue;
  byId('sampler-proposal-value').value = proposal.value;
  byId('sampler-sigma-value').value = sigmaValue.toFixed(1);
  byId('sampler-bend-value').value = bendValue.toFixed(2);
  byId('sampler-proposal-control').hidden = !complex;
  samplers = [
    {id: 'gibbs', name: 'Gibbs', chains: makeChains(6312), move: (state, {normal, random}) =>
      target.gibbs(state, normal, random)},
    {id: 'mh', name: 'MH', chains: makeChains(6322), move: (state, chain) => {
      const result = mhMove(state, sd, target, chain.normal, chain.random);
      chain.accepted += Number(result.accepted);
      return result.next;
    }}
  ];
  render();
}

function advance(steps) {
  const remaining = Math.min(steps, budget - round);
  for (let i = 0; i < remaining; i += 1) {
    round += 1;
    for (const {chains, move} of samplers) {
      for (const chain of chains) {
        const state = move(chain.draws.at(-1).state, chain);
        chain.draws.push({state, step: round});
        chain.sums[0] += state[0];
        chain.sums[1] += state[1];
      }
    }
  }
}

function plotLayer(svg, id, left, right, top, bottom) {
  const chart = d3.select(svg);
  chart.append('defs').append('clipPath').attr('id', id).append('rect')
    .attr('x', left).attr('y', top).attr('width', right - left).attr('height', bottom - top);
  return chart.append('g').attr('clip-path', `url(#${id})`);
}

function makeDensity(sampler, host, width) {
  const [xDomain, yDomain] = target.domains;
  const plotWidth = width - 51;
  const height = Math.min(350, 63 + Math.round(plotWidth * (yDomain[1] - yDomain[0]) / (xDomain[1] - xDomain[0])));
  const svg = createPlot(host, {
    width, height, marginLeft: 39, marginRight: 12, marginTop: 22, marginBottom: 41,
    ariaLabel: `${sampler.name} chain draws over the true density contours for x1 and x2`,
    x: {domain: xDomain, label: null, ticks: 5},
    y: {domain: yDomain, label: null, ticks: 5, grid: true},
    xMath: xLabel, yMath: yLabel,
    marks: [Plot.line(contours, {x: 'x', y: 'y', z: 'group', stroke: contourColor, strokeWidth: 1.15})]
  });
  const canvas = document.createElement('canvas');
  const pixelRatio = Math.min(window.devicePixelRatio, 2);
  canvas.width = Math.round(width * pixelRatio);
  canvas.height = Math.round(height * pixelRatio);
  canvas.setAttribute('aria-hidden', 'true');
  const context = canvas.getContext('2d');
  context.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
  context.beginPath();
  context.rect(39, 22, plotWidth, height - 63);
  context.clip();
  context.globalAlpha = 0.32;

  const layer = plotLayer(svg, `sampler-${sampler.id}-cloud-clip`, 39, width - 12, 22, height - 41);
  const current = sampler.chains.map((_, i) =>
    layer.append('circle').attr('fill', colors[i]).attr('r', 5).attr('stroke', '#fffefa').attr('stroke-width', 1.3)
  );
  const stage = document.createElement('div');
  stage.className = 'sampler-density-stage';
  stage.style.width = `${width}px`;
  stage.append(canvas, svg);
  host.replaceChildren(stage);
  return {width, x: svg.scale('x').apply, y: svg.scale('y').apply, context, current, painted: -1};
}

function densityPlot(sampler) {
  const host = byId(`sampler-${sampler.id}-density`);
  const width = Math.min(host.clientWidth, 530);
  if (!sampler.density || sampler.density.width !== width) {
    sampler.density = makeDensity(sampler, host, width);
  }
  const density = sampler.density;
  if (density.painted === round) return;
  const {x, y, context, current} = density;
  for (let step = density.painted + 1; step <= round; step += 1) {
    sampler.chains.forEach(({draws}, i) => {
      const [x1, x2] = draws[step].state;
      context.fillStyle = colors[i];
      context.beginPath();
      context.arc(x(x1), y(x2), 2.4, 0, 2 * Math.PI);
      context.fill();
    });
  }
  density.painted = round;
  sampler.chains.forEach(({draws}, i) => {
    const [x1, x2] = draws.at(-1).state;
    current[i].attr('cx', x(x1)).attr('cy', y(x2));
  });
}

function makeTrace(sampler, host, width, coordinate) {
  const bottom = 121;
  const right = width - 12;
  const svg = createPlot(host, {
    width, height: 160, marginLeft: 39, marginRight: 12, marginTop: 8, marginBottom: 39,
    ariaLabel: `${sampler.name} traces for x${coordinate + 1} from the start of each chain`,
    x: {axis: null},
    y: {domain: target.domains[coordinate], label: null, grid: true, ticks: 5},
    marks: []
  });
  const chart = d3.select(svg);
  const axis = chart.append('g').attr('transform', `translate(0,${bottom})`);
  chart.append('text').attr('x', right).attr('y', 153).attr('text-anchor', 'end')
    .attr('fill', 'currentColor').text('Round →');
  const layer = plotLayer(svg, `${host.id}-clip`, 39, right, 8, bottom);
  const paths = sampler.chains.map((_, i) => layer.append('path').attr('fill', 'none')
    .attr('stroke', colors[i]).attr('stroke-dasharray', dashes[i]).attr('stroke-opacity', 0.75));
  const current = sampler.chains.map((_, i) => layer.append('circle').attr('fill', colors[i]).attr('r', 2.5));
  host.replaceChildren(svg);
  return {width, axis, paths, current, x: d3.scaleLinear([0, 1], [39, right]), y: svg.scale('y').apply};
}

function tracePlot(sampler, coordinate) {
  const host = byId(`sampler-${sampler.id}-trace-${coordinate + 1}`);
  const width = host.clientWidth;
  const traces = sampler.traces ??= [];
  if (traces[coordinate]?.width !== width) traces[coordinate] = makeTrace(sampler, host, width, coordinate);
  const {x, y, axis, paths, current} = traces[coordinate];
  x.domain([0, Math.max(1, round)]);
  axis.call(d3.axisBottom(x).ticks(5).tickFormat(n => Number.isInteger(n) ? formatRound(n) : '').tickSizeOuter(0));
  const buckets = Math.max(1, Math.floor((width - 51) / 2));
  const line = d3.line().x(d => x(d.step)).y(d => y(d.state[coordinate]));
  sampler.chains.forEach(({draws}, i) => {
    paths[i].attr('d', line(tracePoints(draws, coordinate, buckets)));
    current[i].attr('cx', x(round)).attr('cy', y(draws.at(-1).state[coordinate]));
  });
}

function render(update = 'all') {
  for (const sampler of samplers) {
    tracePlot(sampler, 0);
    tracePlot(sampler, 1);
    if (update === 'all') densityPlot(sampler);
  }
  if (update === 'trace') return;
  const complete = round >= budget;
  live.textContent = frame ? 'Stop' : 'Run live';
  live.disabled = complete;
  batch.disabled = Boolean(frame) || complete;
  byId('sampler-rounds').value = `${formatRound(round)}/${formatRound(budget)} rounds per chain${complete ? ' · Budget reached' : ''}`;
  if (update !== 'all') return;
  const formatRhat = value => {
    if (value === null) return '—';
    if (!Number.isFinite(value) || value > 10) return '>10';
    return value.toFixed(2);
  };
  const rhatClass = value => {
    if (value === null) return '';
    if (!Number.isFinite(value) || value > 1.1) return ' class="mh-low"';
    if (value > 1.05) return ' class="sampler-rhat-warn"';
    return '';
  };
  const [gibbs, mh] = samplers.map(sampler => {
    const {id, chains} = sampler;
    const recent = chains.map(({draws}) => draws.slice(Math.max(1, draws.length - recentStates)));
    const perChainEss = round < 20 ? null : recent.map(draws =>
      [0, 1].map(axis => Math.round(effectiveSamples(draws.length, autocorrelation(draws.map(d => d.state[axis])))))
    );
    const rhats = round < 20 ? [null, null] : [0, 1].map(axis =>
      splitRhat(recent.map(draws => draws.map(d => d.state[axis])))
    );
    byId(`sampler-${id}-metrics`).innerHTML = chains.map((chain, i) => {
      const meanText = round ? `(${formatMean(chain.sums[0] / round)}, ${formatMean(chain.sums[1] / round)})` : '—';
      const ess1 = perChainEss ? perChainEss[i][0] : '—';
      const ess2 = perChainEss ? perChainEss[i][1] : '—';
      return `<tr><th scope="row"><span class="mh-swatch" style="--chain-color:${colors[i]};--chain-style:${i === 0 ? 'solid' : 'dashed'}"></span>${i + 1}</th><td>${meanText}</td><td>${ess1}</td><td>${ess2}</td></tr>`;
    }).join('');
    const maxRhat = rhats.every(v => v === null) ? null : Math.max(...rhats.filter(v => v !== null));
    const mixingStatus = maxRhat === null
      ? 'Run ≥ 20 rounds for split-R̂'
      : !Number.isFinite(maxRhat) || maxRhat > 1.1
        ? 'Chains not mixed (> 1.10)'
        : maxRhat > 1.05
          ? 'Still converging (1.05–1.10)'
          : 'Chains well mixed (≤ 1.05)';
    byId(`sampler-${id}-rhat`).innerHTML =
      `<strong>Split ${rhatLabel}</strong> · ${xLabel}: <span${rhatClass(rhats[0])}>${formatRhat(rhats[0])}</span> · ${yLabel}: <span${rhatClass(rhats[1])}>${formatRhat(rhats[1])}</span> · <span${rhatClass(maxRhat)}>${mixingStatus}</span>`;
    return {
      minEss: perChainEss ? [0, 1].map(axis => Math.min(perChainEss[0][axis], perChainEss[1][axis])) : null,
      maxRhat
    };
  });

  const gibbsHint = byId('sampler-gibbs-hint');
  gibbsHint.dataset.state = gibbs.maxRhat !== null && (!Number.isFinite(gibbs.maxRhat) || gibbs.maxRhat > 1.1)
    ? 'rejection'
    : gibbs.maxRhat !== null && gibbs.maxRhat > 1.05
      ? 'slow'
      : 'ready';
  gibbsHint.textContent = gibbs.maxRhat === null
    ? 'Draws directly from the two full conditionals.'
    : gibbsHint.dataset.state === 'ready'
      ? 'Full conditionals mix well across both chains.'
      : 'Chains are still adapting along the curved ridge.';

  const chains = samplers[1].chains;
  const acceptance = round ? d3.sum(chains, c => c.accepted) / (round * chains.length) : 0;
  const rate = round ? `${d3.format('.0%')(acceptance)} accepted. ` : '';
  const hint = byId('sampler-mh-hint');
  const poorRhat = mh.maxRhat !== null && (!Number.isFinite(mh.maxRhat) || mh.maxRhat > 1.1);
  const marginalRhat = mh.maxRhat !== null && mh.maxRhat > 1.05;
  hint.dataset.state = (round >= 20 && acceptance < 0.2) || poorRhat
    ? 'rejection'
    : sd / sigma.valueAsNumber <= 1 / 6 || marginalRhat
      ? 'slow'
      : 'ready';
  hint.textContent = rate + (round >= 20 && acceptance < 0.2
    ? 'High rejection rate. The chain often repeats its current state.'
    : poorRhat
      ? 'Chains have not converged yet (split R̂ > 1.10).'
      : sd / sigma.valueAsNumber <= 1 / 6
        ? 'Small moves. Watch the chain crawl even when proposals are accepted.'
        : marginalRhat
          ? 'Chains are still converging (split R̂ > 1.05).'
          : `Normal random walk with SD ${d3.format('.2~f')(sd)}.`);

  const summary = byId('sampler-conclusion');
  const compare = (i, label) => gibbs.minEss[i] === mh.minEss[i] ? `${label} min-chain ESS is tied`
    : `${gibbs.minEss[i] > mh.minEss[i] ? 'Gibbs' : 'MH'} has higher min-chain ${label} ESS`;
  summary.innerHTML = gibbs.minEss
    ? `After ${formatRound(round)} rounds per chain, ${compare(0, xLabel)}; ${compare(1, yLabel)}.`
    : 'Run at least 20 rounds to compare per-chain ESS and split-R̂ convergence.';
}

function runLive(now) {
  frame = requestAnimationFrame(runLive);
  const elapsed = now - lastStep;
  const steps = Math.min(8, Math.floor(elapsed / stepMs));
  if (steps > 0) {
    advance(steps);
    samplers.forEach(densityPlot);
    lastStep = now - elapsed % stepMs;
  }
  if (round === budget) {
    stopLive();
    render();
    return;
  }
  if (now - lastDiagnostic >= diagnosticRefreshMs) {
    lastTrace = lastTarget = lastDiagnostic = now;
    render();
  } else if (now - lastTarget >= targetRefreshMs) {
    lastTrace = lastTarget = now;
    render('target');
  } else if (now - lastTrace >= traceRefreshMs) {
    lastTrace = now;
    render('trace');
  }
}

live.addEventListener('click', () => {
  if (frame) {
    stopLive();
    render();
    return;
  }
  if (reducedMotion.matches) {
    advance(budget);
    render();
    return;
  }
  lastStep = lastTrace = lastTarget = lastDiagnostic = performance.now();
  advance(1);
  frame = requestAnimationFrame(runLive);
  render();
});
reducedMotion.addEventListener('change', () => {
  stopLive();
  render();
});
batch.addEventListener('click', () => {
  advance(batchSize);
  render();
});
for (const control of controls) control.addEventListener('change', reset);
proposal.addEventListener('input', reset);
sigma.addEventListener('input', reset);
bend.addEventListener('input', () => {
  complexBend = bend.value;
  reset();
});
byId('sampler-reset').addEventListener('click', () => {
  for (const control of controls) control.checked = control.defaultChecked;
  proposal.value = proposal.defaultValue;
  sigma.value = sigma.defaultValue;
  complexBend = bend.defaultValue;
  bend.value = bend.defaultValue;
  reset();
});
observeResize(byId('gibbs-mh'), () => render());
swatches.forEach((item, i) => item.style.setProperty('--chain-color', colors[i]));
reset();
