import {classificationAccuracy, hmmMeans, hmmSteps, inferTwoStateHmm, simulateHmmSequence} from './hmm-math.mjs?v=b2dea509b014';
import {createPlot, observeResize, playRounds} from './tutorial-ui.mjs?v=b2dea509b014';

const {d3, Plot} = window;
const byId = id => document.getElementById(id);
const section = byId('hmm-lab');

if (section) {
  const stayInput = byId('hmm-stay');
  const noiseInput = byId('hmm-noise');
  const liveBtn = byId('hmm-live');
  const stepBtn = byId('hmm-step');
  const resetBtn = byId('hmm-reset');
  const statusEl = byId('hmm-status');

  const styles = getComputedStyle(section);
  const hmmColor = styles.getPropertyValue('--posterior').trim();
  const mixColor = styles.getPropertyValue('--prior').trim();
  const inkColor = styles.getPropertyValue('--ink').trim();
  const labColor = styles.getPropertyValue('--lab').trim();
  const format2 = d3.format('.2f');
  const formatPct = d3.format('.1%');

  const rng = d3.randomLcg(620642);
  const stdNormal = d3.randomNormal.source(rng)(0, 1);
  const rawSteps = Array.from({length: hmmSteps}, () => ({u: rng(), z: stdNormal()}));

  let data;
  let time = 0;
  let run;

  function buildSegments(states) {
    const segs = [];
    let start = 0;
    while (start < states.length) {
      const s = states[start];
      let end = start;
      while (end + 1 < states.length && states[end + 1] === s) end += 1;
      segs.push({x1: start + 0.5, x2: end + 1.5, state: s});
      start = end + 1;
    }
    return segs;
  }

  function buildData() {
    const pStay = stayInput.valueAsNumber;
    const sigma = noiseInput.valueAsNumber;
    const seq = simulateHmmSequence(rawSteps, pStay, sigma);
    const inf = inferTwoStateHmm(seq.obs, pStay, sigma);
    const rows = seq.obs.map((y, idx) => ({
      t: idx + 1,
      y,
      state: seq.states[idx],
      filter: inf.filterProb[idx],
      smooth: inf.smoothProb[idx],
      mix: inf.mixProb[idx]
    }));
    const segments = buildSegments(seq.states);
    const yMin = Math.min(-2.5, d3.min(seq.obs) - 0.6);
    const yMax = Math.max(4.5, d3.max(seq.obs) + 0.6);
    return {pStay, sigma, seq, inf, rows, segments, yDomain: [yMin, yMax]};
  }

  function stateBandMarks(segments, y1, y2) {
    return [
      Plot.rect(segments.filter(d => d.state === 1), {
        x1: 'x1', x2: 'x2', y1, y2,
        fill: mixColor, fillOpacity: 0.11
      }),
      Plot.rect(segments.filter(d => d.state === 0), {
        x1: 'x1', x2: 'x2', y1, y2,
        fill: hmmColor, fillOpacity: 0.06
      })
    ];
  }

  function drawObservations() {
    const host = byId('hmm-obs-plot');
    const width = host.clientWidth;
    if (!width || !data) return;

    const shown = data.rows.slice(0, time);
    const [yLo, yHi] = data.yDomain;
    const marks = [
      ...stateBandMarks(data.segments, yLo, yHi),
      Plot.ruleY([hmmMeans[0]], {stroke: hmmColor, strokeDasharray: '3 3', strokeOpacity: 0.55}),
      Plot.ruleY([hmmMeans[1]], {stroke: mixColor, strokeDasharray: '3 3', strokeOpacity: 0.55}),
      ...(shown.length ? [
        Plot.lineY(shown, {x: 't', y: 'y', stroke: inkColor, strokeWidth: 1.4, strokeOpacity: 0.55}),
        Plot.dot(shown, {
          x: 't', y: 'y', r: 3.1,
          fill: d => (d.state === 1 ? mixColor : hmmColor),
          stroke: labColor, strokeWidth: 0.8
        })
      ] : [])
    ];
    if (time > 0 && time < hmmSteps) {
      marks.push(Plot.ruleX([time], {stroke: inkColor, strokeDasharray: '2 3', strokeOpacity: 0.45}));
    }

    host.replaceChildren(createPlot(host, {
      ariaLabel: `Observed sequence over ${hmmSteps} time steps with true Remission and Relapse state shading`,
      width, height: 210, marginLeft: 48, marginRight: 16, marginTop: 28, marginBottom: 34,
      x: {domain: [0.5, hmmSteps + 0.5], label: null, ticks: 10},
      y: {domain: data.yDomain, label: 'Observed yₜ', grid: true, ticks: 5},
      marks
    }));
  }

  function drawPosteriors() {
    const host = byId('hmm-prob-plot');
    const width = host.clientWidth;
    if (!width || !data) return;

    const shown = data.rows.slice(0, time);
    const marks = [
      ...stateBandMarks(data.segments, 0, 1),
      Plot.ruleY([0.5], {stroke: '#9ba39b', strokeDasharray: '4 3', strokeWidth: 1.2}),
      ...(shown.length ? [
        Plot.lineY(shown, {x: 't', y: 'mix', stroke: mixColor, strokeWidth: 1.75, strokeDasharray: '5 4'}),
        Plot.lineY(shown, {x: 't', y: 'filter', stroke: hmmColor, strokeWidth: 2.35})
      ] : [])
    ];
    if (time > 0 && time < hmmSteps) {
      marks.push(Plot.ruleX([time], {stroke: inkColor, strokeDasharray: '2 3', strokeOpacity: 0.45}));
    }

    host.replaceChildren(createPlot(host, {
      ariaLabel: `Posterior probability of Relapse state from time 1 to ${time}, comparing HMM and i.i.d. Finite Mixture`,
      width, height: 210, marginLeft: 48, marginRight: 16, marginTop: 28, marginBottom: 40,
      x: {domain: [0.5, hmmSteps + 0.5], label: 'Time step t →', ticks: 10},
      y: {domain: [0, 1], label: 'P(Relapse)', grid: true, ticks: 5, tickFormat: d3.format('.0%')},
      marks
    }));
  }

  function updateReadout() {
    byId('hmm-stay-value').value = format2(data.pStay);
    byId('hmm-noise-value').value = format2(data.sigma);
    byId('hmm-count').value = `${time}/${hmmSteps} time steps`;
    stepBtn.disabled = time >= hmmSteps;

    const scoreEl = byId('hmm-score');
    if (time === 0) {
      scoreEl.textContent = 'True hidden state bands shown. Click Run live or Step once to stream observations and compare state inference.';
      statusEl.textContent = Math.abs(data.pStay - 0.5) < 1e-9
        ? 'At stay probability 0.50, consecutive states are independent—HMM reduces identically to an i.i.d. Finite Mixture.'
        : `Ready to stream ${hmmSteps} observations (stay prob ${format2(data.pStay)}, noise σ = ${format2(data.sigma)}).`;
      return;
    }

    const hmmAcc = classificationAccuracy(data.seq.states, data.inf.filterProb, time);
    const mixAcc = classificationAccuracy(data.seq.states, data.inf.mixProb, time);
    const hmmLL = data.inf.hmmCumLL[time - 1];
    const mixLL = data.inf.mixCumLL[time - 1];

    scoreEl.innerHTML =
      `<strong>HMM filtering:</strong> accuracy ${formatPct(hmmAcc)} · log-lik ${format2(hmmLL)}`
      + ` &nbsp;|&nbsp; <strong>i.i.d. Mixture:</strong> accuracy ${formatPct(mixAcc)} · log-lik ${format2(mixLL)}`;

    if (Math.abs(data.pStay - 0.5) < 1e-9) {
      statusEl.textContent = `Exact reduction (p_stay = 0.50): HMM and i.i.d. Mixture produce identical probabilities (${formatPct(hmmAcc)} accuracy, log-lik ${format2(hmmLL)}).`;
    } else if (time < hmmSteps) {
      statusEl.textContent = `Streaming t = ${time}/${hmmSteps}: compare how HMM filtering resists isolated noise spikes better than i.i.d. Mixture.`;
    } else {
      const gainAcc = (hmmAcc - mixAcc) * 100;
      const gainLL = hmmLL - mixLL;
      statusEl.textContent = gainAcc >= 0
        ? `Over ${hmmSteps} steps, HMM filtering improves state accuracy by +${gainAcc.toFixed(1)} pp (${formatPct(hmmAcc)} vs ${formatPct(mixAcc)}) and log-likelihood by +${format2(gainLL)}.`
        : `Over ${hmmSteps} steps, HMM filtering achieves ${formatPct(hmmAcc)} accuracy vs ${formatPct(mixAcc)} for i.i.d. Mixture.`;
    }
  }

  function draw() {
    drawObservations();
    drawPosteriors();
    updateReadout();
  }

  function stop() {
    run?.();
    run = undefined;
    liveBtn.textContent = 'Run live';
  }

  function paintTime(next) {
    time = next;
    draw();
  }

  function rebuild() {
    stop();
    data = buildData();
    time = 0;
    draw();
  }

  liveBtn.addEventListener('click', () => {
    if (run) {
      stop();
      return;
    }
    if (time >= hmmSteps) time = 0;
    liveBtn.textContent = 'Stop';
    run = playRounds(hmmSteps, 65, paintTime, stop, time);
  });
  stepBtn.addEventListener('click', () => {
    stop();
    if (time < hmmSteps) paintTime(time + 1);
  });
  for (const input of [stayInput, noiseInput]) input.addEventListener('input', rebuild);
  resetBtn.addEventListener('click', () => {
    stayInput.value = stayInput.defaultValue;
    noiseInput.value = noiseInput.defaultValue;
    rebuild();
  });
  observeResize(section, draw);
  rebuild();
}
