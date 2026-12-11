import {math} from './math.mjs?v=b2dea509b014';
import {
  drawMixtureFromRaw,
  mixtureComponentDensity,
  mixtureDensity,
  mixtureLogLikelihood,
  runPermutationSampler2D,
  swapTwoComponents
} from './mixture-math.mjs?v=b2dea509b014';
import {createPlot, observeResize, playRounds} from './tutorial-ui.mjs?v=b2dea509b014';

const {d3, Plot} = window;
const byId = id => document.getElementById(id);
const lab = byId('label-switching');

if (lab) {
  const liveBtn = byId('ls-live');
  const stepBtn = byId('ls-step');
  const resetBtn = byId('ls-reset');
  const statusEl = byId('ls-status');

  const styles = getComputedStyle(lab);
  const comp1Color = styles.getPropertyValue('--posterior').trim();
  const comp2Color = styles.getPropertyValue('--prior').trim();
  const inkColor = styles.getPropertyValue('--ink').trim();
  const labColor = styles.getPropertyValue('--lab').trim();
  const format2 = d3.format('.2f');
  const format3 = d3.format('.3f');

  const domain = [-5, 5];
  const xGrid = Array.from({length: 121}, (_, i) => domain[0] + (domain[1] - domain[0]) * (i / 120));
  const totalDraws = 200;
  const specA = {k: 2, weights: [0.35, 0.65], means: [-2, 2], sds: [0.75, 0.75]};
  const specB = swapTwoComponents(specA);

  const dataRng = d3.randomLcg(620643);
  const stdNormal = d3.randomNormal.source(dataRng)(0, 1);
  const raw = Array.from({length: 160}, () => ({u: dataRng(), z: stdNormal()}));
  const data = drawMixtureFromRaw(raw, specA);

  const binner = d3.bin().domain(domain).thresholds(24);
  const bins = binner(data).map(b => ({
    x0: b.x0,
    x1: b.x1,
    density: b.length / (data.length * Math.max(1e-6, b.x1 - b.x0))
  }));
  const maxY = Math.max(0.42, d3.max(bins, b => b.density) * 1.12);
  const llA = mixtureLogLikelihood(data, specA);
  const llB = mixtureLogLikelihood(data, specB);

  const prior = {alpha: 2, mu0: 0, tau0: 3, a0: 2.5, b0: 1.2};
  const ignoreDraws = runPermutationSampler2D(data, totalDraws, d3.randomLcg(9101), {ordered: false, prior});
  const considerDraws = runPermutationSampler2D(data, totalDraws, d3.randomLcg(9101), {ordered: true, prior});

  let count = 0;
  let run;

  function drawLabelingCard(hostId, spec, captionId, title) {
    const host = byId(hostId);
    const width = host.clientWidth;
    if (!width) return;

    const c1 = xGrid.map(x => ({x, y: mixtureComponentDensity(x, spec, 0)}));
    const c2 = xGrid.map(x => ({x, y: mixtureComponentDensity(x, spec, 1)}));
    const total = xGrid.map(x => ({x, y: mixtureDensity(x, spec)}));

    host.replaceChildren(createPlot(host, {
      ariaLabel: `${title}: identical total mixture density with component labels assigned to mu1 = ${spec.means[0]} and mu2 = ${spec.means[1]}`,
      width, height: 225, marginLeft: 46, marginRight: 14, marginTop: 28, marginBottom: 38,
      x: {domain, label: null, ticks: 6},
      xMath: `Observation ${math('y')}`,
      y: {domain: [0, maxY], label: 'Density', grid: true, ticks: 4},
      marks: [
        Plot.rectY(bins, {x1: 'x0', x2: 'x1', y: 'density', fill: '#e6e8e1', stroke: '#c7ccc2', strokeWidth: 0.7}),
        Plot.areaY(c1, {x: 'x', y: 'y', fill: comp1Color, fillOpacity: 0.24}),
        Plot.areaY(c2, {x: 'x', y: 'y', fill: comp2Color, fillOpacity: 0.24}),
        Plot.lineY(c1, {x: 'x', y: 'y', stroke: comp1Color, strokeWidth: 2}),
        Plot.lineY(c2, {x: 'x', y: 'y', stroke: comp2Color, strokeWidth: 2}),
        Plot.lineY(total, {x: 'x', y: 'y', stroke: inkColor, strokeWidth: 1.9, strokeDasharray: '5 3'})
      ]
    }));

    const ll = spec === specA ? llA : llB;
    byId(captionId).innerHTML =
      `${math(`\\mu_1=${format2(spec.means[0])},\\ \\pi_1=${format2(spec.weights[0])}`)} · `
      + `${math(`\\mu_2=${format2(spec.means[1])},\\ \\pi_2=${format2(spec.weights[1])}`)}`
      + `<br><strong>Log-likelihood:</strong> ${format3(ll)}`;
  }

  function drawTrace(hostId, draws, label) {
    const host = byId(hostId);
    const width = host.clientWidth;
    if (!width) return;

    const shown = draws.slice(0, count);
    const marks = [
      Plot.ruleY([-2, 2], {stroke: '#b8beb8', strokeDasharray: '4 3'}),
      ...(shown.length ? [
        Plot.lineY(shown, {x: 'iter', y: 'mu1', stroke: comp1Color, strokeWidth: 1.5, strokeOpacity: 0.9}),
        Plot.lineY(shown, {x: 'iter', y: 'mu2', stroke: comp2Color, strokeWidth: 1.5, strokeOpacity: 0.9})
      ] : [])
    ];

    host.replaceChildren(createPlot(host, {
      ariaLabel: `${label}: MCMC trace plot of mu1 and mu2 over ${count} draws`,
      width, height: 215, marginLeft: 44, marginRight: 14, marginTop: 28, marginBottom: 40,
      x: {domain: [0, totalDraws], label: 'Iteration →', ticks: 6},
      y: {domain: [-3.5, 3.5], label: 'Component mean μ', grid: true, ticks: 5},
      marks
    }));
  }

  function drawScatter(hostId, draws, label) {
    const host = byId(hostId);
    const width = host.clientWidth;
    if (!width) return;

    const shown = draws.slice(0, count);
    const mean1 = shown.length ? d3.mean(shown, d => d.mu1) : null;
    const mean2 = shown.length ? d3.mean(shown, d => d.mu2) : null;

    const marks = [
      Plot.line([{x: -3.5, y: -3.5}, {x: 3.5, y: 3.5}], {
        x: 'x', y: 'y', stroke: '#9aa29a', strokeDasharray: '5 4', strokeWidth: 1.3
      }),
      Plot.dot([{mu1: -2, mu2: 2}, {mu1: 2, mu2: -2}], {
        x: 'mu1', y: 'mu2', r: 5.5, fill: labColor, stroke: inkColor, strokeWidth: 1.5
      }),
      ...(shown.length ? [
        Plot.dot(shown, {x: 'mu1', y: 'mu2', r: 2.8, fill: comp1Color, fillOpacity: 0.35}),
        Plot.dot([{mu1: mean1, mu2: mean2}], {
          x: 'mu1', y: 'mu2', r: 6.5, fill: comp2Color, stroke: labColor, strokeWidth: 1.8
        })
      ] : [])
    ];

    host.replaceChildren(createPlot(host, {
      ariaLabel: `${label}: posterior scatter of (mu1, mu2) across ${count} draws`,
      width, height: 215, marginLeft: 44, marginRight: 14, marginTop: 28, marginBottom: 40,
      x: {domain: [-3.5, 3.5], label: null, grid: true, ticks: 5},
      xMath: `${math('\\mu_1')}`,
      y: {domain: [-3.5, 3.5], label: 'μ₂', grid: true, ticks: 5},
      marks
    }));
  }

  function updateReadout() {
    byId('ls-count').value = `${count}/${totalDraws} draws`;
    stepBtn.disabled = count >= totalDraws;

    const ignoreKpi = byId('ls-ignore-kpi');
    const considerKpi = byId('ls-consider-kpi');

    if (count === 0) {
      ignoreKpi.innerHTML = `<strong>Ignore:</strong> ${math('\\bar\\mu_1')} — · ${math('\\bar\\mu_2')} —`;
      considerKpi.innerHTML = `<strong>Consider:</strong> ${math('\\bar\\mu_1')} — · ${math('\\bar\\mu_2')} —`;
      byId('ls-ignore-trace-cap').textContent = 'Click Run live to see unconstrained labels jump between −2 and +2.';
      byId('ls-ignore-scatter-cap').textContent = 'Hollow circles mark the two symmetric mirror modes (−2, 2) and (2, −2).';
      byId('ls-consider-trace-cap').textContent = 'With μ₁ < μ₂ enforced, both chains stay separated on their own peaks.';
      byId('ls-consider-scatter-cap').textContent = 'All draws stay above the diagonal boundary μ₁ = μ₂.';
      statusEl.textContent = 'Click Run live or Step once to compare both samplers simultaneously.';
      return;
    }

    const shownIgnore = ignoreDraws.slice(0, count);
    const shownConsider = considerDraws.slice(0, count);
    const im1 = d3.mean(shownIgnore, d => d.mu1);
    const im2 = d3.mean(shownIgnore, d => d.mu2);
    const cm1 = d3.mean(shownConsider, d => d.mu1);
    const cm2 = d3.mean(shownConsider, d => d.mu2);

    ignoreKpi.innerHTML = `<strong>Ignore:</strong> ${math(`\\bar\\mu_1=${format2(im1)}`)} · ${math(`\\bar\\mu_2=${format2(im2)}`)}`;
    considerKpi.innerHTML = `<strong>Consider:</strong> ${math(`\\bar\\mu_1=${format2(cm1)}`)} · ${math(`\\bar\\mu_2=${format2(cm2)}`)}`;

    byId('ls-ignore-trace-cap').textContent = 'Component 1 and Component 2 repeatedly swap peaks across iterations.';
    byId('ls-ignore-scatter-cap').innerHTML = `<strong>Red dot (${format2(im1)}, ${format2(im2)}):</strong> sample mean collapses onto the empty diagonal between both modes.`;
    byId('ls-consider-trace-cap').textContent = 'Component 1 stays at the left peak (−2) and Component 2 stays at the right peak (+2).';
    byId('ls-consider-scatter-cap').innerHTML = `<strong>Red dot (${format2(cm1)}, ${format2(cm2)}):</strong> ordered draws cleanly recover both true component means.`;

    statusEl.textContent = count < totalDraws
      ? `Draw ${count}/${totalDraws}: compare the collapsed mean (Group 2) against the identified mean (Group 3).`
      : `Ignoring label switching pulls posterior means toward 0 (${format2(im1)}, ${format2(im2)}); enforcing μ₁ < μ₂ recovers (${format2(cm1)}, ${format2(cm2)}).`;
  }

  function draw() {
    if (!lab.open) return;
    drawLabelingCard('ls-label-a', specA, 'ls-label-a-cap', 'Labeling A');
    drawLabelingCard('ls-label-b', specB, 'ls-label-b-cap', 'Labeling B');
    drawTrace('ls-ignore-trace', ignoreDraws, 'Ignore label switching');
    drawScatter('ls-ignore-scatter', ignoreDraws, 'Ignore label switching');
    drawTrace('ls-consider-trace', considerDraws, 'Consider label switching');
    drawScatter('ls-consider-scatter', considerDraws, 'Consider label switching');
    updateReadout();
  }

  function stop() {
    run?.();
    run = undefined;
    liveBtn.textContent = 'Run live';
  }

  function paint(next) {
    count = next;
    draw();
  }

  liveBtn.addEventListener('click', () => {
    if (run) {
      stop();
      return;
    }
    if (count >= totalDraws) count = 0;
    liveBtn.textContent = 'Stop';
    run = playRounds(totalDraws, 45, paint, stop, count);
  });
  stepBtn.addEventListener('click', () => {
    stop();
    if (count < totalDraws) paint(count + 1);
  });
  resetBtn.addEventListener('click', () => {
    stop();
    count = 0;
    draw();
  });
  lab.addEventListener('toggle', () => {
    if (!lab.open) stop();
    else draw();
  });
  observeResize(lab, () => {
    if (lab.open) draw();
  });
  if (lab.open) draw();
}
