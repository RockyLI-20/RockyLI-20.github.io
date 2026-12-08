export const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
export const replicationStepMs = total => Math.max(38, 1800 / total) / 0.7;
let curveClipCount = 0;

export function playRounds(total, stepMs, update, finish, from = 0) {
  let frame;
  let start;
  let shown = from;
  function tick(now) {
    start ??= now;
    const round = reducedMotion.matches ? total : Math.min(total, from + 1 + Math.floor((now - start) / stepMs));
    if (round > shown) {
      update(round);
      shown = round;
    }
    if (round < total) frame = requestAnimationFrame(tick);
    else finish();
  }
  frame = requestAnimationFrame(tick);
  return () => cancelAnimationFrame(frame);
}

export function replicateCurves(chart, curves, color) {
  const {d3} = window;
  const x = chart.scale('x');
  const y = chart.scale('y');
  const line = d3.line().x(d => x.apply(d.x)).y(d => y.apply(d.y));
  const [left, right] = d3.extent(x.range);
  const [top, bottom] = d3.extent(y.range);
  const clipId = `replication-clip-${++curveClipCount}`;
  const svg = d3.select(chart);
  svg.append('defs').append('clipPath').attr('id', clipId).append('rect')
    .attr('x', left).attr('y', top).attr('width', right - left).attr('height', bottom - top);
  const layer = svg.insert('g', 'g[aria-label="line"]')
    .attr('class', 'replicate-curves').attr('aria-hidden', 'true')
    .attr('clip-path', `url(#${clipId})`)
    .attr('fill', 'none').attr('stroke', color).attr('stroke-opacity', 0.27).attr('stroke-width', 1.1);
  let painted = 0;
  return count => {
    while (painted < count) layer.append('path').attr('d', line(curves[painted++]));
  };
}

const disclosureMotion = {duration: 520, easing: 'cubic-bezier(.3, 0, .25, 1)', fill: 'both'};

document.querySelectorAll('.bayes-page > .bayes-advanced > .bayes-advanced-body').forEach(body => {
  const details = body.parentElement;
  const summary = details.firstElementChild;
  const reveal = document.createElement('div');
  reveal.className = 'bayes-advanced-reveal';
  const content = document.createElement('div');
  content.className = 'bayes-advanced-content';
  body.replaceWith(reveal);
  content.append(body);
  reveal.append(content);

  let animations = [];
  let closing = false;

  function settle() {
    if (closing) details.open = false;
    closing = reveal.inert = false;
    for (const animation of animations) animation.cancel();
    animations = [];
  }

  summary.addEventListener('click', event => {
    if (reducedMotion.matches || event.defaultPrevented) return;
    event.preventDefault();
    closing = details.open && !closing;
    if (closing && reveal.contains(document.activeElement)) summary.focus({preventScroll: true});
    reveal.inert = closing;
    details.open = true;

    if (animations.length) {
      for (const animation of animations) animation.reverse();
      return;
    }
    animations = [
      reveal.animate({gridTemplateRows: ['0fr', '1fr'], overflow: ['clip', 'clip'], opacity: [.25, 1]}, disclosureMotion),
      content.animate({transform: ['translateY(-.75rem)', 'translateY(0)']}, disclosureMotion)
    ];
    if (closing) {
      for (const animation of animations) {
        animation.currentTime = disclosureMotion.duration;
        animation.reverse();
      }
    }
    animations[0].onfinish = () => {
      if (animations[0]?.playState === 'finished') settle();
    };
  });
  reveal.addEventListener('focusin', () => {
    for (const animation of animations) animation.finish();
  });
  reducedMotion.addEventListener('change', () => {
    if (reducedMotion.matches) settle();
  });
});
