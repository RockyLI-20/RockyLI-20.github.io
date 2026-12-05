import {cumulativeProbabilities, ordinalFits} from './ordinal-math.mjs?v=cac5f4cf0ba4';

const {d3, Plot} = window;
const byId = id => document.getElementById(id);
const lab = byId('ordinal-logit');
const slope = byId('ordinal-slope');
const size = byId('ordinal-size');
const defaultSeed = 6257;
const testSize = n => Math.floor(n / 2);
const truth = [0.5, 3];
const doseDomain = [-4, 4];
const levels = ['Mild', 'Moderate', 'Severe'];
const styles = getComputedStyle(lab);
const colors = ['--posterior', '--evidence', '--prior'].map(name => styles.getPropertyValue(name).trim());
const format = d3.format('.1%');
const tickFormat = d3.format('.0%');
const style = {background: 'transparent', fontFamily: 'inherit', fontSize: 12};
const doseRanges = [
  {name: 'Lowest', lo: -Infinity, hi: -1.75},
  {name: 'Lower', lo: -1.75, hi: -0.6},
  {name: 'Middle', lo: -0.6, hi: 0.6},
  {name: 'Higher', lo: 0.6, hi: 1.75},
  {name: 'Highest', lo: 1.75, hi: Infinity}
];

let seed = defaultSeed;
let example = generate(seed);
let models;
let bins;
let frame = 0;

function generate(seed) {
  const random = d3.randomLcg(seed);
  const normal = d3.randomNormal.source(random)(0, 1.25);
  const sample = n => Array.from({length: n}, () => ({x: normal(), u: random()}));
  const maxSize = Number(size.max);
  return {training: sample(maxSize), test: sample(testSize(maxSize))};
}

function drawBars(id, title, model) {
  const values = bins.flatMap(({name, rows}) => {
    if (!rows.length) return [];
    const means = levels.map((_, i) => d3.mean(rows, ({y, fitted}) => model ? fitted[model][i] : Number(y === i)));
    let end = 0;
    return means.map((probability, i) => {
      const start = end;
      end += probability;
      return {name, level: levels[i], probability, start, end, labelX: (i + 0.5) / levels.length};
    });
  });
  const host = byId(id);
  const counts = new Map(bins.map(({name, rows}) => [name, rows.length]));
  host.replaceChildren(Plot.plot({
    ariaLabel: `${title} pain proportions in five dose ranges`,
    ariaDescription: values.map(({name, level, probability}) => `${name}, ${level}, ${format(probability)}`).join('. '),
    width: host.clientWidth, height: 320, marginLeft: 108, marginRight: 18, marginBottom: 36,
    style,
    x: {domain: [0, 1], ticks: 3, tickFormat, grid: true, label: 'Proportion'},
    y: {domain: doseRanges.map(({name}) => name), label: null, tickFormat: name => `${name} (n=${counts.get(name)})`},
    color: {domain: levels, range: colors},
    marks: [
      Plot.barX(values, {y: 'name', x1: 'start', x2: 'end', fill: 'level', insetTop: 4, insetBottom: 24,
        title: ({name, level, probability}) => `${name} dose · ${level}: ${format(probability)}`}),
      Plot.text(values, {
        x: 'labelX', y: 'name', text: ({probability}) => format(probability), fill: 'level',
        dy: 13, fontWeight: 700, fontSize: 11
      }),
      Plot.text(bins.filter(({rows}) => !rows.length), {
        x: 0.5, y: 'name', text: () => 'No patients'
      })
    ]
  }));
}

function drawCurves() {
  const model = models[0];
  const [lo, hi] = doseDomain;
  const curve = d3.range(lo, hi + 0.01, 0.05).map(x => {
    const [mild, moderate] = model.predict(x);
    return {x, mild, throughModerate: mild + moderate};
  });
  const host = byId('ordinal-cumulative');
  host.replaceChildren(Plot.plot({
    ariaLabel: 'Fitted cumulative probabilities for mild and at most moderate pain by centered dose',
    width: host.clientWidth, height: 260, marginLeft: 46, marginRight: 20, marginBottom: 42, style,
    x: {domain: doseDomain, ticks: 6, label: 'Centered dose'},
    y: {domain: [0, 1], ticks: 5, tickFormat, grid: true, label: 'Probability'},
    marks: [
      Plot.lineY(curve, {x: 'x', y: 'mild', stroke: colors[0], strokeWidth: 2.4}),
      Plot.lineY(curve, {x: 'x', y: 'throughModerate', stroke: colors[1], strokeWidth: 2.4, strokeDasharray: '5 4'})
    ]
  }));
}

function draw() {
  if (!lab.open || !models) return;
  drawBars('ordinal-observed', 'Observed');
  drawBars('ordinal-ordered', 'Cumulative logit', 'ordered');
  drawBars('ordinal-unordered', 'Category logit', 'unordered');
  drawCurves();
}

function fit() {
  frame = 0;
  const params = [...truth, slope.valueAsNumber];
  const outcome = ({x, u}) => {
    const [mild, moderate] = cumulativeProbabilities(x, params);
    return {x, y: u < mild ? 0 : u < mild + moderate ? 1 : 2};
  };
  const n = size.valueAsNumber;
  const training = example.training.slice(0, n).map(outcome);
  const test = example.test.slice(0, testSize(n)).map(outcome);
  models = ordinalFits(training);
  const [ordered, unordered] = models;
  const fitted = training.map(row => ({...row, fitted: {ordered: ordered.predict(row.x), unordered: unordered.predict(row.x)}}));
  bins = doseRanges.map(({name, lo, hi}) => ({name, rows: fitted.filter(({x}) => lo <= x && x < hi)}));

  const testScores = models.map((model, i) => {
    byId(`ordinal-train-${i}`).textContent = model.logLikelihood(training).toFixed(2);
    const score = model.logLikelihood(test).toFixed(2);
    byId(`ordinal-test-${i}`).textContent = score;
    return Number(score);
  });
  const [lower, upper, beta] = ordered.params.map(value => value.toFixed(2));
  byId('ordinal-cumulative-values').textContent = `Fitted cutpoints: ${lower} and ${upper} · Fitted shared slope: ${beta}`;
  const [orderedScore, unorderedScore] = testScores;
  byId('ordinal-comparison').textContent = orderedScore === unorderedScore
    ? 'The models tie on test log likelihood to two decimal places.'
    : orderedScore > unorderedScore
      ? 'Cumulative logit predicts better than treating the levels as unordered on this test set.'
      : 'Category logit predicts better on this test set.';
  draw();
}

function scheduleFit() {
  byId('ordinal-slope-value').value = slope.valueAsNumber.toFixed(2);
  byId('ordinal-size-value').value = size.value;
  byId('ordinal-training-size').value = size.value;
  byId('ordinal-test-size').value = testSize(size.valueAsNumber);
  frame ||= requestAnimationFrame(fit);
}

slope.addEventListener('input', scheduleFit);
size.addEventListener('input', scheduleFit);
byId('ordinal-resimulate').addEventListener('click', () => {
  example = generate(++seed);
  scheduleFit();
});
byId('ordinal-reset').addEventListener('click', () => {
  slope.value = slope.defaultValue;
  size.value = size.defaultValue;
  seed = defaultSeed;
  example = generate(seed);
  scheduleFit();
});
lab.addEventListener('toggle', () => {
  if (!lab.open) return;
  if (models) draw();
  else scheduleFit();
});
window.addEventListener('resize', draw);
if (lab.open) scheduleFit();
