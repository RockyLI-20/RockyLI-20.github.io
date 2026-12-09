import {imageSide, partitionClients, roundLimits, weightPixels} from './fedavg-math.mjs?v=80707faa0a4e';
import {math} from './math.mjs?v=80707faa0a4e';
import {createPlot, observeResize, reducedMotion} from './tutorial-ui.mjs?v=80707faa0a4e';

const {d3, Plot} = window;
const element = name => document.getElementById('fed-' + name);
const lab = document.getElementById('federated-learning');
const clientOptions = [...document.querySelectorAll('[name="fed-clients"]')];
const roundInput = element('rounds');
Object.assign(roundInput, {min: roundLimits.min, max: roundLimits.max, value: roundLimits.initial});
const radios = [...document.querySelectorAll('[name="fed-mode"]')];
const live = element('live');
const step = element('step');
const reset = element('reset');
const status = element('status');
const accuracyChart = element('accuracy');
const clientNodes = element('network-clients');
const predictionCards = element('predictions');
const networkLinks = element('links');
const serverStage = element('server-stage');
const percent = value => (value * 100).toFixed(1) + '%';
const clientCount = () => Number(clientOptions.find(radio => radio.checked).value);
const mode = () => radios.find(radio => radio.checked).value;
const budget = () => +roundInput.value;
const latest = () => history.at(-1);
const shareLabel = d3.format('.1~%');
const clientColors = ['var(--posterior)', 'var(--prior)', 'var(--evidence)', '#506c85', '#786131'];
const clientDashes = [null, '8,3', '2,3', '7,3,2,3', '4,2,2,2,2,2'];
const overallDash = '11,5';
const weightPositions = [15.7, 50, 84.3];
const weightConnections = weightPositions.flatMap(y => weightPositions.map(to =>
  `M4 ${y} 50 ${to} M50 ${y} 96 ${to}`)).join(' ');
const weightMarkup = `<svg class="fed-weight-links" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
  <path d="${weightConnections}" vector-effect="non-scaling-stroke"/>
  ${weightPositions.map(y => `<circle cx="4" cy="${y}" r="1.7"/><circle cx="96" cy="${y}" r="1.7"/>`).join('')}
</svg>` + weightPixels.map(([row, column], index) =>
  `<span class="fed-weight-node" title="Digit 0 weight for pixel row ${row}, column ${column}">${math(`w_${index + 1}`)}<output>–</output></span>`).join('');
element('server-weights').innerHTML = weightMarkup;
const serverWeightOutputs = element('server-weights').querySelectorAll('output');
const signed = d3.format('+.3f');

let worker;
let runId = 0;
let initialized = false;
let ready = false;
let pending = false;
let running = false;
let timer;
let frame;
let history = [];
let previews = [];
let packets = [];
let exchangeTimers = [];

function updateButtons() {
  const busy = pending || running;
  const finished = latest()?.round === budget();
  live.textContent = running ? 'Stop' : 'Run live';
  live.disabled = !ready || (pending && !running) || finished;
  step.disabled = !ready || busy || finished;
  reset.disabled = false;
  for (const control of [roundInput, ...clientOptions, ...radios]) control.disabled = busy;
}

function drawDistributions() {
  const clients = partitionClients(clientCount(), mode());
  element('distribution').innerHTML = `<div class="fed-client-grid fed-label-grid" style="--fed-client-count:${clients.length}">${clients.map(({rows, counts}, index) => {
    const shares = counts.map(count => count / rows.length);
    const labels = shares.map((share, digit) => `Digit ${digit}: ${shareLabel(share)}`);
    return `<div class="fed-distribution-client">
      <figure class="fed-label-card">
        <figcaption>Client ${index + 1}</figcaption>
        <div class="fed-label-columns" role="img" aria-label="Client ${index + 1} label shares. ${labels.join(', ')}">
          ${shares.map((share, digit) => `<div class="fed-digit-column fed-digit-${digit}" style="--fed-share:${share * 100}%">
            <div class="fed-digit-track"><span class="fed-digit-bar"></span><span class="fed-digit-percent">${shareLabel(share)}</span></div>
            <span class="fed-digit-tick">${digit}</span>
          </div>`).join('')}
        </div>
      </figure>
      <p class="fed-sample-size">Sample size: <strong>${rows.length.toLocaleString('en')}</strong></p>
    </div>`;
  }).join('')}</div>`;
}

function drawNetwork() {
  const count = clientCount();
  const positions = Array.from({length: count}, (_, index) => (index + 0.5) / count * 100);
  clientNodes.style.setProperty('--fed-client-count', count);
  clientNodes.innerHTML = positions.map((_, index) => `<div class="fed-client-node" style="--fed-series:${clientColors[index]}">
    <div class="fed-client-name">
      <svg viewBox="0 0 24 20" aria-hidden="true"><rect x="2" y="2" width="20" height="13" rx="1"/><path d="M8 18h8m-4-3v3"/></svg>
      <strong>Client ${index + 1}</strong>
    </div>
    <div class="fed-weights" role="group" aria-label="Client ${index + 1} layer weights">${weightMarkup}</div>
  </div>`).join('');
  predictionCards.style.setProperty('--fed-client-count', count);
  predictionCards.innerHTML = positions.map((_, index) => `<section class="fed-prediction-card">
    <h5>Client ${index + 1}</h5>
    <div class="fed-prediction-example">
      <div class="fed-digit-image"><canvas width="${imageSide}" height="${imageSide}" role="img" aria-label="Input digit"></canvas></div>
      <p class="fed-prediction-labels">True label <strong>—</strong><br>Predicted label <strong>—</strong></p>
    </div>
    <ul class="fed-probabilities" aria-label="Predicted probabilities by digit">${d3.range(5).map(digit =>
      `<li><span aria-hidden="true">${digit}</span><meter aria-label="Digit ${digit} probability" min="0" max="1" value="0" hidden></meter><span aria-hidden="true">—</span></li>`).join('')}</ul>
  </section>`).join('');
  networkLinks.innerHTML = `<svg viewBox="0 0 100 100" preserveAspectRatio="none">${positions.map(x =>
    `<line x1="50" y1="0" x2="${x}" y2="100" vector-effect="non-scaling-stroke"/>`).join('')}</svg>
    ${positions.map(x => `<span class="fed-packet" data-x="${x}%"></span>`).join('')}`;
  previews = [...predictionCards.children].map((card, index) => ({
    canvas: card.querySelector('canvas'),
    weights: clientNodes.children[index].querySelectorAll('.fed-weights output'),
    labels: card.querySelectorAll('.fed-prediction-labels strong'),
    meters: card.querySelectorAll('meter')
  }));
  packets = [...networkLinks.querySelectorAll('.fed-packet')];
}

function drawWeights(outputs, weights) {
  outputs.forEach((output, index) => { output.value = signed(weights[index]); });
}

function drawModelState({serverWeights, clientWeights, predictions, round}) {
  drawWeights(serverWeightOutputs, serverWeights);
  previews.forEach(({weights}, index) => drawWeights(weights, clientWeights[index]));
  drawPredictions(predictions);
  serverStage.textContent = `Global model · Round ${round}`;
}

function clearExchange() {
  exchangeTimers.forEach(clearTimeout);
  exchangeTimers = [];
  for (const packet of packets) packet.getAnimations().forEach(animation => animation.cancel());
}

function animatePackets(upload) {
  for (const packet of packets) {
    const server = {left: '50%', top: '0%'};
    const client = {left: packet.dataset.x, top: '100%'};
    const backgroundColor = upload ? 'var(--evidence)' : 'var(--posterior)';
    packet.animate((upload ? [client, server] : [server, client]).map(position =>
      ({...position, backgroundColor, opacity: 0.9})), {duration: 200});
  }
}

function animateExchange(previous, current) {
  if (reducedMotion.matches) return;
  drawWeights(serverWeightOutputs, previous.serverWeights);
  previews.forEach(({weights}) => drawWeights(weights, previous.serverWeights));
  serverStage.textContent = `Broadcasting · Round ${current.round}`;
  animatePackets(false);
  exchangeTimers = [
    setTimeout(() => {
      previews.forEach(({weights}, index) => drawWeights(weights, current.clientWeights[index]));
      drawPredictions(current.predictions);
      serverStage.textContent = `Receiving updates · Round ${current.round}`;
      animatePackets(true);
    }, 205),
    setTimeout(() => {
      exchangeTimers = [];
      drawModelState(current);
    }, 410)
  ];
}

function drawDigit(canvas, pixels) {
  const context = canvas.getContext('2d');
  const image = context.createImageData(canvas.width, canvas.height);
  for (let i = 0; i < pixels.length; i++) {
    const pixel = 255 - pixels[i] * 255;
    image.data.set([pixel, pixel, pixel, 255], i * 4);
  }
  context.putImageData(image, 0, 0);
}

function drawPredictions(predictions) {
  predictions.forEach(({digit, label, probabilities}, index) => {
    const {labels, meters} = previews[index];
    labels[0].textContent = label;
    labels[1].textContent = digit;
    meters.forEach((meter, k) => {
      const value = probabilities[k];
      const formatted = percent(value);
      meter.hidden = false;
      meter.value = value;
      meter.setAttribute('aria-valuetext', formatted);
      meter.nextElementSibling.textContent = formatted;
    });
  });
}

function drawAccuracy() {
  accuracyChart.replaceChildren(createPlot(accuracyChart, {
    ariaLabel: 'Accuracy on the shared MNIST test set by communication round',
    width: Math.max(280, accuracyChart.clientWidth),
    height: 285,
    marginLeft: 54,
    x: {domain: [0, budget()], label: 'Communication round', ticks: 6},
    y: {domain: [0, 1], label: 'Test accuracy', tickFormat: '.0%', grid: true},
    marks: [
      Plot.ruleY([0.2], {stroke: 'var(--muted)', strokeDasharray: '1,4', strokeOpacity: 0.5}),
      ...d3.range(clientCount()).map(client => Plot.lineY(history, {
        x: 'round', y: d => d.local[client], stroke: clientColors[client], strokeWidth: 1.75, strokeDasharray: clientDashes[client]
      })),
      Plot.lineY(history, {x: 'round', y: 'accuracy', stroke: 'var(--ink)', strokeWidth: 2.5, strokeDasharray: overallDash}),
      Plot.dot(latest() ? [latest()] : [], {x: 'round', y: 'accuracy', fill: 'var(--ink)', r: 3.5})
    ]
  }));
}

function accuracyKey(color, dash) {
  return `<svg viewBox="0 0 32 8" aria-hidden="true"><path d="M0 4h32" stroke="${color}" stroke-width="2"${dash ? ` stroke-dasharray="${dash}"` : ''}/></svg>`;
}

function renderRound() {
  frame = undefined;
  const current = latest();
  element('round').textContent = `${current?.round ?? 0}/${budget()} communication rounds`;
  element('accuracy-value').innerHTML = current ? `<li class="fed-overall">${accuracyKey('var(--ink)', overallDash)}Overall ${percent(current.accuracy)}</li>
    ${current.local.map((value, index) => `<li>${accuracyKey(clientColors[index], clientDashes[index])}Client ${index + 1} ${percent(value)}</li>`).join('')}` : '';
  if (current && !exchangeTimers.length) drawModelState(current);
  drawAccuracy();
}

function queueRender() {
  frame ??= requestAnimationFrame(renderRound);
}

function receive({data}) {
  if (data.runId !== runId) return;
  pending = false;
  if (data.type === 'error') {
    ready = false;
    running = false;
    status.textContent = data.message + ' Select Reset to try again.';
    updateButtons();
    return;
  }
  const previous = latest();
  history.push(data.metrics);
  if (data.type === 'ready') {
    ready = true;
    data.clientImages.forEach((pixels, index) => {
      const {canvas} = previews[index];
      drawDigit(canvas, pixels);
      canvas.setAttribute('aria-label', `Input digit ${data.metrics.predictions[index].label}`);
    });
    status.textContent = 'Ready to train.';
  } else {
    if (running) animateExchange(previous, data.metrics);
    if (data.metrics.round === budget()) {
      running = false;
      status.textContent = 'Training complete.';
    } else if (running) {
      timer = setTimeout(requestRound, 620);
    } else {
      status.textContent = `Stopped at round ${data.metrics.round}.`;
    }
  }
  updateButtons();
  queueRender();
}

function configure() {
  clearExchange();
  clearTimeout(timer);
  runId++;
  ready = pending = false;
  running = false;
  history = [];
  element('rounds-value').value = roundInput.value;
  status.textContent = 'Preparing the training split…';
  serverStage.textContent = 'Global model';
  serverWeightOutputs.forEach(output => { output.value = '–'; });
  drawDistributions();
  drawNetwork();
  updateButtons();
  queueRender();
  if (!worker) {
    const url = new URL('./fedavg-worker.mjs', import.meta.url);
    url.search = new URL(import.meta.url).search;
    worker = new Worker(url, {type: 'module'});
    worker.onmessage = receive;
    worker.onerror = () => {
      worker.terminate();
      worker = undefined;
      receive({data: {type: 'error', runId, message: 'The training worker could not start.'}});
    };
  }
  worker.postMessage({type: 'configure', runId, clientCount: clientCount(), mode: mode(), roundBudget: budget()});
}

function requestRound() {
  clearExchange();
  const round = latest().round + 1;
  pending = true;
  if (!running) status.textContent = `Training round ${round}…`;
  worker.postMessage({type: 'round', runId, round});
  updateButtons();
}

function play() {
  if (running) {
    clearTimeout(timer);
    running = false;
    status.textContent = pending ? 'Stopping after the current round…' : `Stopped at round ${latest().round}.`;
    updateButtons();
    return;
  }
  running = true;
  status.textContent = 'Playing one communication round at a time…';
  requestRound();
}

live.addEventListener('click', play);
step.addEventListener('click', requestRound);
reset.addEventListener('click', () => {
  for (const radio of [...clientOptions, ...radios]) radio.checked = radio.defaultChecked;
  roundInput.value = roundLimits.initial;
  configure();
});
roundInput.addEventListener('input', configure);
for (const radio of [...clientOptions, ...radios]) radio.addEventListener('change', configure);
observeResize(accuracyChart, () => {
  if (lab.open) queueRender();
});

function handleToggle() {
  if (!lab.open) {
    clearTimeout(timer);
    clearExchange();
    if (running) {
      running = false;
      status.textContent = pending ? 'Stopping after the current round…' : `Stopped at round ${latest()?.round ?? 0}.`;
      updateButtons();
    }
    return;
  }
  if (!initialized) {
    initialized = true;
    configure();
  } else {
    queueRender();
  }
}

lab.addEventListener('toggle', handleToggle);
if (lab.open) handleToggle();
