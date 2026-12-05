export const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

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
