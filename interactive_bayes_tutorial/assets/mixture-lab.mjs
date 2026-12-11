import {math} from './math.mjs?v=b2dea509b014';
import {
  drawMixtureFromRaw,
  mixtureComponentDensity,
  mixtureDensity,
  mixtureDomain,
  mixtureLogLikelihood,
  runGibbsMixture,
  trueMixtureSpec
} from './mixture-math.mjs?v=b2dea509b014';
import {createPlot, observeResize, playRounds, replicationStepMs} from './tutorial-ui.mjs?v=b2dea509b014';

const {d3, Plot} = window;
const byId = id => document.getElementById(id);

const styles = getComputedStyle(document.querySelector('.bayes-page'));
const fitColor = styles.getPropertyValue('--posterior').trim();
const truthColor = styles.getPropertyValue('--evidence').trim();
const priorColor = styles.getPropertyValue('--prior').trim();
const mutedColor = styles.getPropertyValue('--muted').trim();
const labColor = styles.getPropertyValue('--lab').trim();
const ruleColor = styles.getPropertyValue('--rule').trim();
const componentColors = [fitColor, truthColor, priorColor];

const xGrid = Array.from({length: 141}, (_, i) =>
  mixtureDomain[0] + (mixtureDomain[1] - mixtureDomain[0]) * (i / 140)
);
const format2 = d3.format('.2f');
const format3 = d3.format('.3f');

// =========================================================================
// Section 1: Finite Mixture Model & Live Gibbs Sampler
// =========================================================================
(function initGibbsSection() {
  const section = byId('finite-mixture-gibbs');
  if (!section) return;

  const kRadios = [...section.querySelectorAll('input[name="mix-gibbs-k"]')];
  const sepInput = byId('mix-gibbs-sep');
  const liveBtn = byId('mix-gibbs-live');
  const stepBtn = byId('mix-gibbs-step');
  const resetBtn = byId('mix-gibbs-reset');

  const sampleSize = 240;
  const totalSteps = 100;
  const dataRng = d3.randomLcg(620640);
  const stdNorm = d3.randomNormal.source(dataRng)(0, 1);
  const rawSample = Array.from({length: sampleSize}, () => ({u: dataRng(), z: stdNorm()}));

  let state;
  let step = 0;
  let run;

  const currentK = () => Number(kRadios.find(r => r.checked).value);

  function buildData() {
    const k = currentK();
    const sep = sepInput.valueAsNumber;
    const truth = trueMixtureSpec(k, sep);
    const data = drawMixtureFromRaw(rawSample, truth);
    const singleStates = runGibbsMixture(data, 1, totalSteps, d3.randomLcg(771), {ordered: false, initMode: 'neutral'});
    const gibbsStates = runGibbsMixture(data, k, totalSteps, d3.randomLcg(777), {ordered: true, initMode: 'neutral'});

    const llTrue = mixtureLogLikelihood(data, truth) / data.length;
    const llSingleTrace = singleStates.map((s, iter) => ({iter, ll: mixtureLogLikelihood(data, s) / data.length}));
    const llMixTrace = gibbsStates.map((s, iter) => ({iter, ll: mixtureLogLikelihood(data, s) / data.length}));

    const binner = d3.bin().domain(mixtureDomain).thresholds(26);
    const bins = binner(data).map(b => ({
      x0: b.x0,
      x1: b.x1,
      density: b.length / (data.length * Math.max(1e-6, b.x1 - b.x0))
    }));
    const trueTotal = xGrid.map(x => ({x, y: mixtureDensity(x, truth)}));
    const maxY = Math.max(
      0.35,
      d3.max(bins, b => b.density) * 1.12,
      d3.max(trueTotal, d => d.y) * 1.15
    );

    return {k, sep, truth, data, singleStates, gibbsStates, llTrue, llSingleTrace, llMixTrace, bins, trueTotal, maxY};
  }

  function drawModelCard(hostId, current, showComponents, ariaTitle) {
    const host = byId(hostId);
    const width = host.clientWidth;
    if (!width || !state) return;

    const marks = [
      Plot.rectY(state.bins, {
        x1: 'x0', x2: 'x1', y: 'density',
        fill: '#e6e8e1', stroke: '#c7ccc2', strokeWidth: 0.75
      })
    ];

    if (showComponents) {
      for (let j = 0; j < current.weights.length; j += 1) {
        const compCurve = xGrid.map(x => ({x, y: mixtureComponentDensity(x, current, j)}));
        const color = componentColors[j % componentColors.length];
        marks.push(
          Plot.areaY(compCurve, {x: 'x', y: 'y', fill: color, fillOpacity: step ? 0.12 : 0.06}),
          Plot.lineY(compCurve, {x: 'x', y: 'y', stroke: color, strokeWidth: 1.1, strokeOpacity: step ? 0.52 : 0.32})
        );
      }
    }

    // True mixture density as a crisp solid-color dashed line
    marks.push(Plot.lineY(state.trueTotal, {
      x: 'x', y: 'y',
      stroke: truthColor, strokeWidth: 2.1, strokeDasharray: '6 4'
    }));

    // Live Gibbs posterior density as a crisp solid line
    const fitTotal = xGrid.map(x => ({x, y: mixtureDensity(x, current)}));
    marks.push(
      Plot.lineY(fitTotal, {x: 'x', y: 'y', stroke: labColor, strokeWidth: 4.0, strokeOpacity: 0.85}),
      Plot.lineY(fitTotal, {x: 'x', y: 'y', stroke: fitColor, strokeWidth: 2.4})
    );

    host.replaceChildren(createPlot(host, {
      ariaLabel: `${ariaTitle}: histogram, true mixture density, and Gibbs posterior fit at iteration ${step}`,
      width, height: 255, marginLeft: 46, marginRight: 14, marginTop: 16, marginBottom: 42,
      x: {domain: mixtureDomain, label: null, ticks: 6},
      xMath: `Observation ${math('y')}`,
      y: {domain: [0, state.maxY], label: 'Density', grid: true, ticks: 5},
      marks
    }));
  }

  function drawTrace() {
    const host = byId('mix-gibbs-trace');
    const width = host.clientWidth;
    if (!width || !state) return;

    const shownMix = state.llMixTrace.slice(0, step + 1);
    const shownSingle = state.llSingleTrace.slice(0, step + 1);
    const minLL = Math.min(
      d3.min(state.llSingleTrace, d => d.ll),
      d3.min(state.llMixTrace, d => d.ll)
    ) - 0.06;
    const maxLL = Math.max(state.llTrue, d3.max(state.llMixTrace, d => d.ll)) + 0.06;

    host.replaceChildren(createPlot(host, {
      ariaLabel: `Gibbs sampler average log-likelihood per observation for Single Normal and Finite Mixture from iteration 0 to ${step}`,
      width, height: 170, marginLeft: 54, marginRight: 16, marginTop: 28, marginBottom: 38,
      x: {domain: [0, totalSteps], label: 'Gibbs iteration →', ticks: 6},
      y: {domain: [minLL, maxLL], label: 'Log-lik / obs', grid: true, ticks: 4},
      marks: [
        Plot.ruleY([state.llTrue], {stroke: truthColor, strokeDasharray: '6 4', strokeWidth: 1.5}),
        Plot.lineY(shownSingle, {x: 'iter', y: 'll', stroke: priorColor, strokeWidth: 1.8}),
        Plot.lineY(shownMix, {x: 'iter', y: 'll', stroke: fitColor, strokeWidth: 2.2}),
        Plot.dot([shownSingle[shownSingle.length - 1]], {x: 'iter', y: 'll', r: 3.3, fill: priorColor, stroke: labColor, strokeWidth: 1.2}),
        Plot.dot([shownMix[shownMix.length - 1]], {x: 'iter', y: 'll', r: 3.8, fill: fitColor, stroke: labColor, strokeWidth: 1.3})
      ]
    }));
  }

  function updateReadout() {
    byId('mix-gibbs-sep-value').value = format2(state.sep);
    byId('mix-gibbs-count').value = `${step}/${totalSteps} Gibbs steps`;
    byId('mix-gibbs-mixture-title').textContent = `Finite mixture (K = ${state.k})`;
    stepBtn.disabled = step >= totalSteps;

    const curSingle = state.singleStates[step];
    const curMix = state.gibbsStates[step];
    const singleLL = state.llSingleTrace[step].ll;
    const mixLL = state.llMixTrace[step].ll;
    byId('mix-gibbs-single-params').innerHTML =
      `<strong>Step ${step}:</strong> ${math(`\\mu=${format2(curSingle.means[0])},\\ \\sigma=${format2(curSingle.sds[0])}`)}`
      + `<br><strong>Log-lik / obs:</strong> ${format3(singleLL)}`;
    const meansText = curMix.means.map((m, j) => `${math(`\\mu_${j + 1}=${format2(m)}`)} (${Math.round(curMix.weights[j] * 100)}%)`).join(' · ');
    byId('mix-gibbs-params').innerHTML =
      `<strong>Step ${step}:</strong> ${meansText}`
      + `<br><strong>Log-lik / obs:</strong> ${format3(mixLL)}`;

    const status = byId('mix-gibbs-status');
    if (state.sep === 0) {
      status.textContent = 'At separation 0.00, all components merge into a single Normal—both models converge to the same curve.';
    } else if (step === 0) {
      status.textContent = 'Starting from wide initial draws. Click Run live to compare both Gibbs posteriors side by side.';
    } else if (step < totalSteps) {
      status.textContent = `Gibbs iteration ${step}/${totalSteps}: Single Normal stays unimodal while Finite Mixture splits into the peaks.`;
    } else {
      const gain = mixLL - singleLL;
      status.textContent = `Converged: Finite Mixture tracks the true ${state.k} peaks (+${format3(gain)} log-lik/obs over Single Normal).`;
    }
  }

  function draw() {
    drawModelCard('mix-gibbs-single-plot', state.singleStates[step], false, 'Single Normal Gibbs fit');
    drawModelCard('mix-gibbs-plot', state.gibbsStates[step], true, `Finite Mixture (K = ${state.k}) Gibbs fit`);
    drawTrace();
    updateReadout();
  }

  function stop() {
    run?.();
    run = undefined;
    liveBtn.textContent = 'Run live';
  }

  function paintStep(next) {
    step = next;
    draw();
  }

  function rebuild() {
    stop();
    state = buildData();
    step = 0;
    draw();
  }

  liveBtn.addEventListener('click', () => {
    if (run) {
      stop();
      return;
    }
    if (step >= totalSteps) step = 0;
    liveBtn.textContent = 'Stop';
    run = playRounds(totalSteps, 55, paintStep, stop, step);
  });
  stepBtn.addEventListener('click', () => {
    stop();
    if (step < totalSteps) paintStep(step + 1);
  });
  for (const r of kRadios) r.addEventListener('change', rebuild);
  sepInput.addEventListener('input', rebuild);
  resetBtn.addEventListener('click', () => {
    for (const r of kRadios) r.checked = r.defaultChecked;
    sepInput.value = sepInput.defaultValue;
    rebuild();
  });
  observeResize(section, draw);
  rebuild();
})();

// =========================================================================
// Section 2: Single Normal vs Finite Mixture (Test-Set Replications)
// =========================================================================
(function initReplicationSection() {
  const section = byId('finite-mixture-compare');
  if (!section) return;

  const kRadios = [...section.querySelectorAll('input[name="mix-rep-k"]')];
  const sepInput = byId('mix-rep-sep');
  const repsInput = byId('mix-rep-replications');
  const liveBtn = byId('mix-rep-live');
  const stepBtn = byId('mix-rep-step');
  const resetBtn = byId('mix-rep-reset');
  const comparison = byId('mix-rep-comparison');

  const workerUrl = new URL('./mixture-worker.mjs', import.meta.url);
  workerUrl.search = new URL(import.meta.url).search;
  const worker = new Worker(workerUrl, {type: 'module'});

  let simulation;
  let round = 0;
  let run;
  let revision = 0;
  let nextJob;
  let fitting = false;

  const currentK = () => Number(kRadios.find(r => r.checked).value);

  function drawCard(hostId, modelKey, ariaTitle) {
    const host = byId(hostId);
    const width = host.clientWidth;
    if (!width) return;

    const k = currentK();
    const sep = sepInput.valueAsNumber;
    const truthCurve = simulation && simulation.k === k && simulation.separation === sep
      ? simulation.truthCurve
      : xGrid.map(x => ({x, y: mixtureDensity(x, trueMixtureSpec(k, sep))}));
    const shown = simulation && round > 0 ? simulation.fits.slice(0, round) : [];
    const trailOpacity = shown.length ? Math.max(0.14, Math.min(0.32, 4.5 / shown.length)) : 0.25;
    const trails = shown.flatMap((fit, idx) =>
      fit[modelKey].curve.map(pt => ({replication: idx, x: pt.x, y: pt.y}))
    );

    const maxY = Math.max(
      0.35,
      d3.max(truthCurve, d => d.y) * 1.22,
      trails.length ? d3.max(trails, d => d.y) * 1.08 : 0
    );

    const marks = [
      ...(trails.length ? [
        Plot.lineY(trails, {
          x: 'x', y: 'y', z: 'replication',
          stroke: fitColor, strokeWidth: 1.15, strokeOpacity: trailOpacity
        })
      ] : []),
      Plot.lineY(truthCurve, {x: 'x', y: 'y', stroke: labColor, strokeWidth: 4.4, strokeOpacity: 0.9}),
      Plot.lineY(truthCurve, {x: 'x', y: 'y', stroke: truthColor, strokeWidth: 2.5})
    ];

    host.replaceChildren(createPlot(host, {
      ariaLabel: `${ariaTitle}: true mixture density and ${shown.length} fitted replications`,
      width, height: 265, marginLeft: 48, marginRight: 16, marginTop: 22, marginBottom: 42,
      x: {domain: mixtureDomain, label: null, ticks: 6},
      xMath: `Observation ${math('y')}`,
      y: {domain: [0, maxY], label: 'Density', grid: true, ticks: 5},
      marks
    }));
  }

  function updateScores() {
    const k = currentK();
    const sep = sepInput.valueAsNumber;
    const total = simulation ? simulation.fits.length : repsInput.valueAsNumber;
    byId('mix-rep-sep-value').value = format2(sep);
    byId('mix-rep-replications-value').value = repsInput.valueAsNumber;
    byId('mix-rep-count').value = `${round}/${total} replications`;
    byId('mix-rep-mixture-title').textContent = `Finite mixture (K = ${k})`;
    byId('mix-rep-mixture-params').textContent = `${3 * k - 1} parameters`;
    stepBtn.disabled = !simulation || round === total;

    const singleScore = byId('mix-rep-single-score');
    const mixScore = byId('mix-rep-mixture-score');
    if (!round || !simulation) {
      const waiting = 'True density shown. Click Run live or Step once to stack fitted densities.';
      singleScore.textContent = waiting;
      mixScore.textContent = waiting;
      if (!fitting) {
        comparison.textContent = sep === 0
          ? 'At separation 0.00, the true density is a single Normal—both models coincide.'
          : 'Ready to stack posterior fitted densities across replications.';
      }
      return;
    }

    const shown = simulation.fits.slice(0, round);
    const meanSingle = d3.mean(shown, f => f.single.testLL);
    const meanMix = d3.mean(shown, f => f.mixture.testLL);
    singleScore.innerHTML = `<strong>Mean test log-likelihood</strong> ${format3(meanSingle)} / obs · 2 parameters`;
    mixScore.innerHTML = `<strong>Mean test log-likelihood</strong> ${format3(meanMix)} / obs · ${3 * k - 1} parameters`;

    const diff = meanMix - meanSingle;
    if (round < total) {
      comparison.textContent = `Stacking replication ${round}/${total}: compare how closely each model tracks the true peaks.`;
    } else if (sep === 0 || Math.abs(diff) < 0.01) {
      comparison.textContent = `Across ${total} replications at separation ${format2(sep)}, both models tie on held-out test log-likelihood.`;
    } else if (diff > 0) {
      comparison.textContent = `Across ${total} replications, the ${k}-component mixture beats Single Normal by +${format3(diff)} log-lik/obs on the test set.`;
    } else {
      comparison.textContent = `Across ${total} replications, Single Normal achieves +${format3(-diff)} higher test log-lik/obs.`;
    }
  }

  function draw() {
    drawCard('mix-rep-single-plot', 'single', 'Single Normal model');
    drawCard('mix-rep-mixture-plot', 'mixture', `Finite mixture (K = ${currentK()})`);
    updateScores();
  }

  function stop() {
    run?.();
    run = undefined;
    liveBtn.textContent = 'Run live';
  }

  function paintRound(next) {
    round = next;
    draw();
  }

  function requestFit() {
    if (fitting || !nextJob) return;
    fitting = true;
    worker.postMessage(nextJob);
    nextJob = undefined;
  }

  function scheduleFit() {
    stop();
    liveBtn.disabled = stepBtn.disabled = true;
    const k = currentK();
    const sep = sepInput.valueAsNumber;
    const total = repsInput.valueAsNumber;
    byId('mix-rep-sep-value').value = format2(sep);
    byId('mix-rep-replications-value').value = total;
    byId('mix-rep-count').value = `0/${total} replications`;
    comparison.textContent = `Fitting both models across ${total} replications…`;
    round = 0;
    draw();
    nextJob = {id: ++revision, k, separation: sep, replications: total};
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
        liveBtn.disabled = simulation.fits.length === 0;
        draw();
      }
    }
    requestFit();
  };
  worker.onerror = () => { comparison.textContent = 'The simulation could not start. Try reloading the page.'; };

  liveBtn.addEventListener('click', () => {
    if (run) {
      stop();
      return;
    }
    const total = simulation.fits.length;
    if (round === total) round = 0;
    liveBtn.textContent = 'Stop';
    run = playRounds(total, replicationStepMs(total), paintRound, stop, round);
  });
  stepBtn.addEventListener('click', () => {
    stop();
    paintRound(round + 1);
  });
  for (const r of kRadios) r.addEventListener('change', scheduleFit);
  for (const input of [sepInput, repsInput]) input.addEventListener('input', scheduleFit);
  resetBtn.addEventListener('click', () => {
    for (const r of kRadios) r.checked = r.defaultChecked;
    sepInput.value = sepInput.defaultValue;
    repsInput.value = repsInput.defaultValue;
    scheduleFit();
  });
  observeResize(section, draw);
  scheduleFit();
})();

void mutedColor;
void ruleColor;
