import {math} from './math.mjs?v=b2dea509b014';
import {createPlot, observeResize, playRounds, replicationStepMs} from './tutorial-ui.mjs?v=b2dea509b014';
import {
  drawTwoPartFromRaw,
  fitSinglePartOls,
  fitTwoPartModel,
  testRmse,
  trueLogPositiveMean,
  trueOverallMean,
  truePart1Prob,
  twoPartDomain
} from './twopart-math.mjs?v=b2dea509b014';

const {d3, Plot} = window;
const byId = id => document.getElementById(id);
const lab = byId('two-part-model');

if (lab) {
  const zeroInput = byId('tp-zero');
  const repsInput = byId('tp-replications');
  const liveBtn = byId('tp-live');
  const stepBtn = byId('tp-step');
  const resetBtn = byId('tp-reset');
  const viewRadios = [...lab.querySelectorAll('input[name="tp-view"]')];
  const comparison = byId('tp-comparison');

  const styles = getComputedStyle(lab);
  const fitColor = styles.getPropertyValue('--posterior').trim();
  const truthColor = styles.getPropertyValue('--evidence').trim();
  const inkColor = styles.getPropertyValue('--ink').trim();
  const labColor = styles.getPropertyValue('--lab').trim();
  const format2 = d3.format('.2f');
  const format1 = d3.format('.1f');
  const formatPct = d3.format('.0%');

  const trainSize = 80;
  const testSize = 50;
  const maxReplications = 100;
  const xGrid = d3.range(-30, 31).map(i => i / 10);

  const rng = d3.randomLcg(620644);
  const normX = d3.randomNormal.source(rng)(0, 1.2);
  const normZ = d3.randomNormal.source(rng)(0, 1);
  const makeRaw = n => Array.from({length: n}, () => ({x: normX(), u: rng(), z: normZ()}));
  const testRaw = makeRaw(testSize);
  const trainRaws = Array.from({length: maxReplications}, () => makeRaw(trainSize));

  let simulation;
  let round = 0;
  let run;

  const currentView = () => viewRadios.find(r => r.checked).value;

  function buildSimulation() {
    const zeroRate = zeroInput.valueAsNumber / 100;
    const total = repsInput.valueAsNumber;
    const test = drawTwoPartFromRaw(testRaw, zeroRate);
    const truthOverall = xGrid.map(x => ({x, y: trueOverallMean(x, zeroRate)}));
    const truthPart1 = xGrid.map(x => ({x, y: truePart1Prob(x, zeroRate)}));
    const truthPart2 = xGrid.map(x => ({x, y: trueLogPositiveMean(x)}));

    const fits = trainRaws.slice(0, total).map(raw => {
      const train = drawTwoPartFromRaw(raw, zeroRate);
      const ols = fitSinglePartOls(train);
      const tp = fitTwoPartModel(train);
      return {
        ols: {
          rmse: testRmse(test, ols.predictMean),
          negCount: test.filter(d => ols.predictMean(d.x) < 0).length,
          overall: xGrid.map(x => ({x, y: ols.predictMean(x)}))
        },
        tp: {
          rmse: testRmse(test, tp.predictMean),
          negCount: test.filter(d => tp.predictMean(d.x) < 0).length,
          overall: xGrid.map(x => ({x, y: tp.predictMean(x)})),
          part1: xGrid.map(x => ({x, y: tp.predictProb(x)})),
          part2: xGrid.map(x => ({x, y: tp.predictLogPosMean(x)}))
        }
      };
    });

    const obsZeros = test.filter(d => d.positive === 0).length;
    return {zeroRate, test, obsZeros, truthOverall, truthPart1, truthPart2, fits};
  }

  function drawOverallCards() {
    const shown = round > 0 ? simulation.fits.slice(0, round) : [];
    const trailOpacity = shown.length ? Math.max(0.16, Math.min(0.35, 4.8 / shown.length)) : 0.25;
    const yDomain = [-3.5, 16];

    const render = (hostId, key, title) => {
      const host = byId(hostId);
      const width = host.clientWidth;
      if (!width) return;
      const trails = shown.flatMap((f, idx) =>
        f[key].overall.map(pt => ({replication: idx, x: pt.x, y: pt.y}))
      );
      host.replaceChildren(createPlot(host, {
        ariaLabel: `${title}: held-out semicontinuous test observations, true overall mean, and ${shown.length} fitted replications`,
        width, height: 265, marginLeft: 46, marginRight: 16, marginTop: 28, marginBottom: 42,
        x: {domain: twoPartDomain, label: null, ticks: 6},
        xMath: `Financial literacy ${math('x')}`,
        y: {domain: yDomain, label: 'Outcome y', grid: true, ticks: 5},
        marks: [
          Plot.ruleY([0], {stroke: '#99a399', strokeWidth: 1.3}),
          Plot.dot(simulation.test, {
            x: 'x', y: 'y', r: 2.8, fill: inkColor, fillOpacity: 0.55, clip: true
          }),
          ...(trails.length ? [
            Plot.lineY(trails, {
              x: 'x', y: 'y', z: 'replication',
              stroke: fitColor, strokeWidth: 1.15, strokeOpacity: trailOpacity, clip: true
            })
          ] : []),
          Plot.lineY(simulation.truthOverall, {x: 'x', y: 'y', stroke: labColor, strokeWidth: 4.4, strokeOpacity: 0.9, clip: true}),
          Plot.lineY(simulation.truthOverall, {x: 'x', y: 'y', stroke: truthColor, strokeWidth: 2.5, clip: true})
        ]
      }));
    };

    render('tp-left-plot', 'ols', 'Single-part OLS');
    render('tp-right-plot', 'tp', 'Two-part model');
  }

  function drawDecomposedCards() {
    const shown = round > 0 ? simulation.fits.slice(0, round) : [];
    const trailOpacity = shown.length ? Math.max(0.16, Math.min(0.35, 4.8 / shown.length)) : 0.25;

    // Left card: Part 1 Logistic P(Y > 0 | x)
    const leftHost = byId('tp-left-plot');
    if (leftHost.clientWidth) {
      const p1Trails = shown.flatMap((f, idx) =>
        f.tp.part1.map(pt => ({replication: idx, x: pt.x, y: pt.y}))
      );
      leftHost.replaceChildren(createPlot(leftHost, {
        ariaLabel: `Part 1 logistic probability P(Y > 0 | x) across ${shown.length} replications`,
        width: leftHost.clientWidth, height: 265, marginLeft: 48, marginRight: 16, marginTop: 28, marginBottom: 42,
        x: {domain: twoPartDomain, label: null, ticks: 6},
        xMath: `Financial literacy ${math('x')}`,
        y: {domain: [0, 1], label: 'P(Y > 0 | x)', grid: true, ticks: 5, tickFormat: formatPct},
        marks: [
          ...(p1Trails.length ? [
            Plot.lineY(p1Trails, {
              x: 'x', y: 'y', z: 'replication',
              stroke: fitColor, strokeWidth: 1.15, strokeOpacity: trailOpacity
            })
          ] : []),
          Plot.lineY(simulation.truthPart1, {x: 'x', y: 'y', stroke: labColor, strokeWidth: 4.4, strokeOpacity: 0.9}),
          Plot.lineY(simulation.truthPart1, {x: 'x', y: 'y', stroke: truthColor, strokeWidth: 2.5})
        ]
      }));
    }

    // Right card: Part 2 Log-Normal E[log Y | Y > 0, x]
    const rightHost = byId('tp-right-plot');
    if (rightHost.clientWidth) {
      const posTest = simulation.test.filter(d => d.positive === 1);
      const p2Trails = shown.flatMap((f, idx) =>
        f.tp.part2.map(pt => ({replication: idx, x: pt.x, y: pt.y}))
      );
      rightHost.replaceChildren(createPlot(rightHost, {
        ariaLabel: `Part 2 positive log-outcome regression across ${shown.length} replications`,
        width: rightHost.clientWidth, height: 265, marginLeft: 46, marginRight: 16, marginTop: 28, marginBottom: 42,
        x: {domain: twoPartDomain, label: null, ticks: 6},
        xMath: `Financial literacy ${math('x')}`,
        y: {domain: [-1.5, 4], label: 'log(y) | y > 0', grid: true, ticks: 5},
        marks: [
          Plot.dot(posTest, {x: 'x', y: 'logY', r: 2.8, fill: inkColor, fillOpacity: 0.55, clip: true}),
          ...(p2Trails.length ? [
            Plot.lineY(p2Trails, {
              x: 'x', y: 'y', z: 'replication',
              stroke: fitColor, strokeWidth: 1.15, strokeOpacity: trailOpacity, clip: true
            })
          ] : []),
          Plot.lineY(simulation.truthPart2, {x: 'x', y: 'y', stroke: labColor, strokeWidth: 4.4, strokeOpacity: 0.9, clip: true}),
          Plot.lineY(simulation.truthPart2, {x: 'x', y: 'y', stroke: truthColor, strokeWidth: 2.5, clip: true})
        ]
      }));
    }
  }

  function updateSummary() {
    const view = currentView();
    const zeroPct = zeroInput.valueAsNumber;
    const total = simulation.fits.length;

    byId('tp-zero-value').value = `${zeroPct}%`;
    byId('tp-replications-value').value = total;
    byId('tp-count').value = `${round}/${total} replications`;
    stepBtn.disabled = round >= total;

    byId('tp-zero-kpi').innerHTML = zeroPct === 0
      ? `<strong>Degeneration (0% zeros):</strong> All outcomes are positive (${math('P(Y>0)=1')}); Two-Part reduces to a single Log-Normal regression.`
      : `Held-out test set: <strong>${simulation.obsZeros}/${testSize}</strong> exact zeros (${formatPct(simulation.obsZeros / testSize)}) and ${testSize - simulation.obsZeros} positive values.`;

    const leftTitle = byId('tp-left-title');
    const leftFormula = byId('tp-left-formula');
    const rightTitle = byId('tp-right-title');
    const rightFormula = byId('tp-right-formula');
    const leftScore = byId('tp-left-score');
    const rightScore = byId('tp-right-score');

    if (view === 'overall') {
      leftTitle.textContent = 'Single-part OLS';
      leftFormula.innerHTML = `${math('E[Y\\mid x]=a+bx')} · mixes zeros and positives`;
      rightTitle.textContent = 'Two-part model';
      rightFormula.innerHTML = `${math('E[Y\\mid x]=P(Y>0\\mid x)\\cdot E[Y\\mid Y>0,x]')}`;
    } else {
      leftTitle.textContent = 'Part 1: Participation (Logistic)';
      leftFormula.innerHTML = `${math('\\operatorname{logit}P(Y>0\\mid x)=\\alpha_1+\\beta_1x')}`;
      rightTitle.textContent = 'Part 2: Positive magnitude (Log-Normal)';
      rightFormula.innerHTML = `${math('\\log(Y)\\mid (Y>0,x)\\sim\\mathcal N(\\alpha_2+\\beta_2x,\\sigma^2)')}`;
    }

    if (round === 0) {
      const waiting = 'True curve shown. Click Run live or Step once to stack fitted replications.';
      leftScore.textContent = waiting;
      rightScore.textContent = waiting;
      comparison.textContent = 'Ready to stack fitted curves over the true semicontinuous relationship.';
      return;
    }

    const shown = simulation.fits.slice(0, round);
    const olsRmse = d3.mean(shown, f => f.ols.rmse);
    const tpRmse = d3.mean(shown, f => f.tp.rmse);
    const olsNeg = d3.mean(shown, f => f.ols.negCount);

    if (view === 'overall') {
      leftScore.innerHTML = `<strong>Mean test RMSE:</strong> ${format2(olsRmse)} · Avg negative predictions: ${format1(olsNeg)}/${testSize}`;
      rightScore.innerHTML = `<strong>Mean test RMSE:</strong> ${format2(tpRmse)} · Avg negative predictions: 0/${testSize}`;
    } else {
      leftScore.innerHTML = zeroPct === 0
        ? `At 0% zeros, Part 1 collapses to ${math('P(Y>0\\mid x)\\equiv 1')}.`
        : `Models the point mass at zero separately from positive values.`;
      rightScore.innerHTML = `Fitted strictly on positive observations (${math('Y_i>0')}) on the log scale.`;
    }

    if (round < total) {
      comparison.textContent = `Stacking replication ${round}/${total}: notice Single-part OLS dipping below 0 at low x.`;
    } else if (tpRmse < olsRmse) {
      comparison.textContent = `Across ${total} replications, Two-Part achieves lower test RMSE (${format2(tpRmse)} vs ${format2(olsRmse)}) and never predicts impossible negative values (OLS averaged ${format1(olsNeg)} negative test predictions).`;
    } else {
      comparison.textContent = `Across ${total} replications, both models achieve similar test RMSE (${format2(tpRmse)} vs ${format2(olsRmse)}).`;
    }
  }

  function draw() {
    if (!lab.open || !simulation) return;
    if (currentView() === 'overall') drawOverallCards();
    else drawDecomposedCards();
    updateSummary();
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

  function rebuild() {
    stop();
    simulation = buildSimulation();
    round = 0;
    draw();
  }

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
    if (round < simulation.fits.length) paintRound(round + 1);
  });
  for (const input of [zeroInput, repsInput]) input.addEventListener('input', rebuild);
  for (const r of viewRadios) r.addEventListener('change', draw);
  resetBtn.addEventListener('click', () => {
    zeroInput.value = zeroInput.defaultValue;
    repsInput.value = repsInput.defaultValue;
    for (const r of viewRadios) r.checked = r.defaultChecked;
    rebuild();
  });
  lab.addEventListener('toggle', () => {
    if (!lab.open) stop();
    else {
      if (!simulation) simulation = buildSimulation();
      draw();
    }
  });
  observeResize(lab, () => {
    if (lab.open) draw();
  });
  if (lab.open) rebuild();
}
