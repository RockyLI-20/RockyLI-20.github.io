import {logistic} from './core-math.mjs?v=80707faa0a4e';
import {math} from './math.mjs?v=80707faa0a4e';
import {ordinalCutpoints} from './ordinal-math.mjs?v=80707faa0a4e';
import {createPlot, observeResize, playRounds, replicationStepMs} from './tutorial-ui.mjs?v=80707faa0a4e';

const {d3, Plot} = window;
const byId = id => document.getElementById(id);
const lab = byId('ordinal-logit');
const levelsInput = byId('ordinal-levels');
const slope = byId('ordinal-slope');
const replications = byId('ordinal-replications');
const live = byId('ordinal-live');
const step = byId('ordinal-step');
const viewRadios = [...document.querySelectorAll('input[name="ordinal-view"]')];
const comparison = byId('ordinal-comparison');

const doseDomain = [-3.5, 3.5];
const doseGrid = d3.range(-35, 36).map(i => i / 10);
const styles = getComputedStyle(lab);
const colorPosterior = styles.getPropertyValue('--posterior').trim();
const colorEvidence = styles.getPropertyValue('--evidence').trim();
const colorOchre = '#97752c';
const colorPrior = styles.getPropertyValue('--prior').trim();
const colorLab = styles.getPropertyValue('--lab').trim();
const tickPercent = d3.format('.0%');
const format2 = d3.format('.2f');

const clampLogit = p => {
  const c = Math.max(1e-4, Math.min(1 - 1e-4, p));
  return Math.log(c / (1 - c));
};
const currentView = () => viewRadios.find(r => r.checked).value;

function paletteFor(k) {
  if (k === 1) return [colorPosterior];
  if (k === 2) return [colorPosterior, colorPrior];
  if (k === 3) return [colorPosterior, colorEvidence, colorPrior];
  return [colorPosterior, colorEvidence, colorOchre, colorPrior];
}

function buildViewSpec(view, levels) {
  const k = levels - 1;
  if (view === 'cumulative') {
    const colors = paletteFor(k);
    return {
      clip: false,
      y: {domain: [0, 1], ticks: 5, tickFormat: tickPercent, grid: true, label: 'Cumulative probability'},
      series: colors.map((color, j) => ({
        color,
        label: math(`P(Y\\le ${j + 1}\\mid x)`),
        value: cum => cum[j]
      })),
      styleLegend: [
        {cls: 'ordinal-key-true', html: 'True curves'},
        {cls: 'ordinal-key-fit', html: 'Fitted replications'}
      ]
    };
  }
  if (view === 'categories') {
    const mid = Math.floor(levels / 2);
    const series = levels === 2
      ? [
          {color: colorPosterior, label: `${math('P(Y=1\\mid x)')} Mild`, value: cum => cum[0]},
          {color: colorPrior, label: `${math('P(Y=2\\mid x)')} Severe`, value: cum => 1 - cum[0]}
        ]
      : [
          {color: colorEvidence, label: `${math(`P(Y=${mid + 1}\\mid x)`)} Moderate`, value: cum => cum[mid] - cum[mid - 1]},
          {color: colorPrior, label: `${math(`P(Y=${levels}\\mid x)`)} Severe`, value: cum => 1 - cum[k - 1]}
        ];
    return {
      clip: false,
      y: {domain: [0, 1], ticks: 5, tickFormat: tickPercent, grid: true, label: 'Category probability'},
      series,
      styleLegend: [
        {cls: 'ordinal-key-true', html: 'True curves'},
        {cls: 'ordinal-key-fit', html: 'Fitted replications'}
      ]
    };
  }
  const colors = paletteFor(k);
  return {
    clip: true,
    y: {domain: [-6, 6], ticks: 5, grid: true, label: 'Cumulative log-odds'},
    series: colors.map((color, j) => ({
      color,
      label: math(`\\operatorname{logit}P(Y\\le ${j + 1}\\mid x)`),
      value: cum => clampLogit(cum[j])
    })),
    styleLegend: [
      {cls: 'ordinal-key-true', html: levels === 2 ? 'True line' : 'True parallel lines'},
      {cls: 'ordinal-key-fit', html: 'Fitted replications'}
    ]
  };
}

const workerUrl = new URL('./ordinal-worker.mjs', import.meta.url);
workerUrl.search = new URL(import.meta.url).search;
const worker = new Worker(workerUrl, {type: 'module'});

let simulation;
let round = 0;
let run;
let revision = 0;
let nextFit;
let fitting = false;

function trueCumulativeGrid(betaVal, levels) {
  const cuts = ordinalCutpoints(levels);
  return doseGrid.map(x => ({
    x,
    cum: cuts.map(a => logistic(a - betaVal * x))
  }));
}

function updateLegend(spec) {
  const items = [
    ...spec.series.map(({color, label}) =>
      `<li class="ordinal-key-swatch" style="--swatch:${color}">${label}</li>`
    ),
    ...spec.styleLegend.map(({cls, html}) => `<li class="${cls}">${html}</li>`)
  ];
  byId('ordinal-legend').innerHTML = items.join('');
}

function drawCard(hostId, modelKey, ariaTitle, spec, truthGrid) {
  const host = byId(hostId);
  const width = host.clientWidth;
  if (!width) return;
  const shown = simulation && round > 0 ? simulation.fits.slice(0, round) : [];
  const baseOpacity = spec.series.length >= 4 ? 3.8 : 4.5;
  const trailOpacity = shown.length ? Math.max(0.11, Math.min(0.3, baseOpacity / shown.length)) : 0.24;

  const marks = [];
  if (spec.clip) marks.push(Plot.ruleY([0], {stroke: '#b8beb8'}));

  if (shown.length) {
    for (const {color, value} of spec.series) {
      const trails = shown.flatMap((fit, index) =>
        fit[modelKey].curve.map(({x, cum}) => ({replication: index, x, y: value(cum)}))
      );
      marks.push(Plot.lineY(trails, {
        x: 'x', y: 'y', z: 'replication',
        stroke: color, strokeWidth: 1.1, strokeOpacity: trailOpacity, clip: spec.clip
      }));
    }
  }

  // Draw fixed true curves with a crisp halo so they stay legible over up to 100 overlaid fits.
  for (const {color, value} of spec.series) {
    const pts = truthGrid.map(({x, cum}) => ({x, y: value(cum)}));
    marks.push(Plot.lineY(pts, {x: 'x', y: 'y', stroke: colorLab, strokeWidth: 4.2, strokeOpacity: 0.9, clip: spec.clip}));
    marks.push(Plot.lineY(pts, {x: 'x', y: 'y', stroke: color, strokeWidth: 2.4, clip: spec.clip}));
  }

  host.replaceChildren(createPlot(host, {
    ariaLabel: `${ariaTitle}: true curves and ${shown.length} fitted replications across centered dose`,
    width, height: 270, marginLeft: 48, marginRight: 16, marginTop: 28, marginBottom: 42,
    x: {domain: doseDomain, label: null, ticks: 6},
    xMath: `Centered dose ${math('x')}`,
    y: spec.y,
    marks
  }));
}

function updateScores() {
  const levels = levelsInput.valueAsNumber;
  const ordParams = levels;
  const multParams = 2 * (levels - 1);
  const total = simulation ? simulation.fits.length : replications.valueAsNumber;
  byId('ordinal-levels-value').value = levels === 2 ? '2 (binary)' : `${levels} levels`;
  byId('ordinal-param-ordered').textContent = `${ordParams}`;
  byId('ordinal-param-mult').textContent = `${multParams}`;
  byId('ordinal-count').value = `${round}/${total} replications`;
  step.disabled = !simulation || round === total;

  const degEl = byId('ordinal-degeneration-kpi');
  if (levels === 2) {
    degEl.innerHTML = `<strong>Exact reduction (${math('J=2')}):</strong> Both models have 2 parameters and reduce identically to Binary Logistic Regression.`;
  } else {
    degEl.innerHTML = `<strong>Parameter gap (${math(`J=${levels}`)}):</strong> Cumulative logit uses <strong>${ordParams}</strong> params (1 shared slope) vs Multinomial logit’s <strong>${multParams}</strong> params (${levels - 1} separate slopes).`;
  }

  const ordScore = byId('ordinal-ordered-score');
  const multScore = byId('ordinal-unordered-score');
  if (!round || !simulation) {
    const waiting = 'True curves shown. Click Run live or Step once to stack fitted replications.';
    ordScore.textContent = waiting;
    multScore.textContent = waiting;
    if (!fitting) comparison.textContent = 'Ready to stack fitted curves over the true relationship.';
    return;
  }

  const shown = simulation.fits.slice(0, round);
  const meanOrdTest = d3.mean(shown, f => f.ordered.testLL);
  const meanMultTest = d3.mean(shown, f => f.multinomial.testLL);

  ordScore.innerHTML =
    `<strong>Mean test log-likelihood</strong> ${format2(meanOrdTest)} · ${ordParams} parameters`;
  multScore.innerHTML =
    `<strong>Mean test log-likelihood</strong> ${format2(meanMultTest)} · ${multParams} parameters`;

  const diff = meanOrdTest - meanMultTest;
  if (round < total) {
    comparison.textContent = `Stacking replication ${round}/${total}: compare curve spread around the true curves.`;
  } else if (levels === 2 || Math.abs(diff) < 0.005) {
    comparison.textContent = levels === 2
      ? `At J = 2, both models reduce identically to Binary Logistic Regression (mean test log-likelihood ${format2(meanOrdTest)}).`
      : `Across ${total} replications, both models tie on mean test log-likelihood.`;
  } else if (diff > 0) {
    comparison.textContent = `Across ${total} replications at J = ${levels}, Cumulative logit stays tighter and beats Multinomial logit on mean test log-likelihood by +${format2(diff)} (${ordParams} vs ${multParams} params).`;
  } else {
    comparison.textContent = `Across ${total} replications at J = ${levels}, Multinomial logit leads on mean test log-likelihood by +${format2(-diff)}.`;
  }
}

function draw() {
  if (!lab.open) return;
  const levels = levelsInput.valueAsNumber;
  const spec = buildViewSpec(currentView(), levels);
  const truthGrid = trueCumulativeGrid(slope.valueAsNumber, levels);
  updateLegend(spec);
  drawCard('ordinal-ordered', 'ordered', 'Cumulative logit', spec, truthGrid);
  drawCard('ordinal-unordered', 'multinomial', 'Multinomial logit', spec, truthGrid);
  updateScores();
}

function paintRound(next) {
  round = next;
  draw();
}

function stop() {
  run?.();
  run = undefined;
  live.textContent = 'Run live';
}

function requestFit() {
  if (fitting || !nextFit) return;
  fitting = true;
  worker.postMessage(nextFit);
  nextFit = undefined;
}

function scheduleFit() {
  stop();
  live.disabled = step.disabled = true;
  const levels = levelsInput.valueAsNumber;
  const betaVal = slope.valueAsNumber;
  const total = replications.valueAsNumber;
  byId('ordinal-levels-value').value = levels === 2 ? '2 (binary)' : `${levels} levels`;
  byId('ordinal-slope-value').value = format2(betaVal);
  byId('ordinal-replications-value').value = total;
  byId('ordinal-count').value = `0/${total} replications`;
  comparison.textContent = `Fitting both models across ${total} replications…`;
  round = 0;
  if (lab.open) draw();
  nextFit = {id: ++revision, beta: betaVal, levels, replications: total};
  requestFit();
}

worker.onmessage = ({data}) => {
  fitting = false;
  if (data.id === revision) {
    if (data.error) {
      simulation = undefined;
      comparison.textContent = 'A replication could not be fitted. Try changing settings or resetting.';
    } else {
      simulation = data;
      round = 0;
      stop();
      live.disabled = simulation.fits.length === 0;
      if (lab.open) draw();
    }
  }
  requestFit();
};
worker.onerror = () => { comparison.textContent = 'The simulation could not start. Try reloading the page.'; };

live.addEventListener('click', () => {
  if (run) {
    stop();
    return;
  }
  const total = simulation.fits.length;
  if (round === total) round = 0;
  live.textContent = 'Stop';
  run = playRounds(total, replicationStepMs(total), paintRound, stop, round);
});
step.addEventListener('click', () => {
  stop();
  paintRound(round + 1);
});
for (const input of [levelsInput, slope, replications]) input.addEventListener('input', scheduleFit);
for (const radio of viewRadios) radio.addEventListener('change', draw);
byId('ordinal-reset').addEventListener('click', () => {
  levelsInput.value = levelsInput.defaultValue;
  slope.value = slope.defaultValue;
  replications.value = replications.defaultValue;
  for (const radio of viewRadios) radio.checked = radio.defaultChecked;
  scheduleFit();
});
lab.addEventListener('toggle', () => {
  if (!lab.open) stop();
  else if (!fitting) {
    if (simulation) draw();
    else scheduleFit();
  }
});
observeResize(lab, () => {
  if (lab.open) draw();
});
if (lab.open) scheduleFit();
