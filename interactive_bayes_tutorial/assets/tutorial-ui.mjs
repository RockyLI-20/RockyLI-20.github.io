import {axisMath} from './math.mjs?v=f5b5d6c1eecc';

export const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
export const replicationStepMs = total => Math.max(38, 1800 / total) / 0.7;
export const plotStyle = Object.freeze({background: 'transparent', fontFamily: 'inherit', fontSize: 12});
let curveClipCount = 0;

export function createPlot(host, {xMath, yMath, style, ...options}) {
  const {Plot} = window;
  const container = typeof host === 'string' ? document.getElementById(host) : host;
  const width = options.width ?? container.clientWidth;
  const height = options.height ?? 240;
  const marginRight = options.marginRight ?? 14;
  const chart = Plot.plot({
    width,
    height,
    marginTop: 24,
    marginBottom: 42,
    marginLeft: 46,
    marginRight,
    ...options,
    style: {...plotStyle, ...style}
  });
  if (xMath) {
    axisMath(chart, `${xMath} →`, {
      x: 4, y: height - 22, width: Math.max(0, width - marginRight - 4), align: 'right'
    });
  }
  if (yMath) {
    axisMath(chart, `↑ ${yMath}`, {x: 4, width: Math.max(0, width - 8)});
  }
  return chart;
}

export function observeResize(targets, callback) {
  const elements = (Array.isArray(targets) ? targets : [targets]).filter(Boolean);
  if (!elements.length) return () => {};
  const widths = new WeakMap();
  for (const el of elements) widths.set(el, el.clientWidth);
  let frame = 0;
  const schedule = () => {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      callback();
    });
  };
  if ('ResizeObserver' in window) {
    const observer = new ResizeObserver(entries => {
      let changed = false;
      for (const {target} of entries) {
        const next = target.clientWidth;
        if (next > 0 && next !== widths.get(target)) {
          widths.set(target, next);
          changed = true;
        }
      }
      if (changed) schedule();
    });
    for (const el of elements) observer.observe(el);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
    };
  }
  window.addEventListener('resize', schedule);
  return () => {
    window.removeEventListener('resize', schedule);
    cancelAnimationFrame(frame);
  };
}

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

const disclosureMotion = {duration: 360, easing: 'cubic-bezier(.22, 1, .36, 1)', fill: 'both'};

function enhanceDisclosure(details) {
  if (details.dataset.disclosureEnhanced) return;
  const summary = details.firstElementChild;
  if (!summary || summary.tagName !== 'SUMMARY') return;
  details.dataset.disclosureEnhanced = 'true';

  let body = details.querySelector(':scope > .bayes-advanced-body');
  if (!body) {
    body = document.createElement('div');
    body.className = 'bayes-explanation-body';
    while (summary.nextSibling) body.append(summary.nextSibling);
    details.append(body);
  }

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
    delete details.dataset.closing;
    for (const animation of animations) animation.cancel();
    animations = [];
  }

  summary.addEventListener('click', event => {
    if (reducedMotion.matches || event.defaultPrevented) return;
    event.preventDefault();
    closing = details.open && !closing;
    details.dataset.closing = closing ? 'true' : 'false';
    if (closing && reveal.contains(document.activeElement)) summary.focus({preventScroll: true});
    reveal.inert = closing;
    details.open = true;

    if (animations.length) {
      for (const animation of animations) animation.reverse();
      return;
    }
    animations = [
      reveal.animate({gridTemplateRows: ['0fr', '1fr'], overflow: ['clip', 'clip'], opacity: [.25, 1]}, disclosureMotion),
      content.animate({transform: ['translateY(-.65rem)', 'translateY(0)']}, disclosureMotion)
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
}

let selectCounter = 0;
let activeSelect = null;
const nativeValueDesc = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value');
const nativeIndexDesc = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'selectedIndex');
const dropdownOpenMotion = {duration: 210, easing: 'cubic-bezier(.22, 1, .36, 1)', fill: 'both'};
const dropdownCloseMotion = {duration: 140, easing: 'cubic-bezier(.4, 0, 1, 1)', fill: 'both'};

function closeActiveSelect(restoreFocus = false) {
  if (!activeSelect) return;
  const current = activeSelect;
  activeSelect = null;
  current.close(restoreFocus);
}

document.addEventListener('pointerdown', event => {
  if (activeSelect && !activeSelect.wrapper.contains(event.target)) {
    closeActiveSelect(false);
  }
});

document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && activeSelect) {
    event.preventDefault();
    closeActiveSelect(true);
  }
});

export function enhanceSelect(select) {
  if (!select || select.dataset.selectEnhanced || select.multiple) return;
  select.dataset.selectEnhanced = 'true';

  const id = `bayes-select-menu-${++selectCounter}`;
  const wrapper = document.createElement('div');
  wrapper.className = 'bayes-select';
  wrapper.dataset.open = 'false';

  const trigger = document.createElement('button');
  trigger.type = 'button';
  trigger.className = 'bayes-select-trigger';
  trigger.setAttribute('aria-haspopup', 'listbox');
  trigger.setAttribute('aria-expanded', 'false');
  trigger.setAttribute('aria-controls', id);

  const labelSpan = document.createElement('span');
  labelSpan.className = 'bayes-select-label';
  const chevron = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  chevron.setAttribute('class', 'bayes-select-chevron');
  chevron.setAttribute('viewBox', '0 0 12 8');
  chevron.setAttribute('aria-hidden', 'true');
  chevron.innerHTML = '<path d="M1.5 1.5L6 6l4.5-4.5"/>';
  trigger.append(labelSpan, chevron);

  if (select.hasAttribute('aria-describedby')) {
    trigger.setAttribute('aria-describedby', select.getAttribute('aria-describedby'));
  }
  if (select.id) {
    const extLabel = document.querySelector(`label[for="${CSS.escape(select.id)}"]`);
    if (extLabel) {
      extLabel.id ||= `${select.id}-label`;
      trigger.setAttribute('aria-labelledby', extLabel.id);
      extLabel.addEventListener('click', event => {
        event.preventDefault();
        trigger.focus({preventScroll: true});
        if (open) closeActiveSelect(false);
        else openMenu();
      });
    }
  }

  const menu = document.createElement('ul');
  menu.className = 'bayes-select-menu';
  menu.id = id;
  menu.setAttribute('role', 'listbox');
  menu.hidden = true;

  select.parentNode.insertBefore(wrapper, select);
  wrapper.append(trigger, select, menu);
  select.classList.add('bayes-select-native');
  select.tabIndex = -1;
  select.setAttribute('aria-hidden', 'true');

  let open = false;
  let activeIndex = 0;
  let menuAnim = null;

  function syncOptions() {
    const options = [...select.options];
    const selected = select.selectedIndex >= 0 ? select.selectedIndex : 0;
    labelSpan.textContent = options[selected]?.textContent ?? '';
    trigger.disabled = select.disabled;
    menu.replaceChildren(...options.map((opt, idx) => {
      const li = document.createElement('li');
      li.className = 'bayes-select-option';
      li.setAttribute('role', 'option');
      li.dataset.index = String(idx);
      li.dataset.value = opt.value;
      li.setAttribute('aria-selected', String(idx === selected));
      if (opt.disabled) li.setAttribute('aria-disabled', 'true');
      const text = document.createElement('span');
      text.textContent = opt.textContent;
      li.append(text);
      return li;
    }));
    activeIndex = selected;
    highlight(activeIndex);
  }

  function highlight(index) {
    const items = menu.children;
    if (!items.length) return;
    activeIndex = Math.max(0, Math.min(items.length - 1, index));
    for (let i = 0; i < items.length; i += 1) {
      items[i].dataset.active = String(i === activeIndex);
    }
  }

  function choose(index) {
    const options = select.options;
    if (index < 0 || index >= options.length || options[index].disabled) return;
    const changed = select.selectedIndex !== index;
    nativeIndexDesc.set.call(select, index);
    syncOptions();
    closeActiveSelect(true);
    if (changed) {
      select.dispatchEvent(new Event('input', {bubbles: true}));
      select.dispatchEvent(new Event('change', {bubbles: true}));
    }
  }

  function openMenu() {
    if (open || select.disabled) return;
    closeActiveSelect(false);
    syncOptions();
    open = true;
    menuAnim?.cancel();
    menu.hidden = false;
    wrapper.dataset.open = 'true';
    trigger.setAttribute('aria-expanded', 'true');
    const rect = trigger.getBoundingClientRect();
    const spaceBelow = window.innerHeight - rect.bottom;
    const spaceAbove = rect.top;
    const menuHeight = Math.min(menu.scrollHeight, 280);
    const placement = spaceBelow < menuHeight + 16 && spaceAbove > spaceBelow ? 'top' : 'bottom';
    wrapper.dataset.placement = placement;
    activeSelect = controller;

    if (!reducedMotion.matches) {
      const shift = placement === 'top' ? 'translateY(8px) scaleY(.94)' : 'translateY(-8px) scaleY(.94)';
      menuAnim = menu.animate(
        [{opacity: 0, transform: shift}, {opacity: 1, transform: 'translateY(0) scaleY(1)'}],
        dropdownOpenMotion
      );
      menuAnim.onfinish = () => { menuAnim = null; };
    }
  }

  function close(restoreFocus = false) {
    if (!open) return;
    open = false;
    wrapper.dataset.open = 'false';
    trigger.setAttribute('aria-expanded', 'false');
    menuAnim?.cancel();
    if (restoreFocus) trigger.focus({preventScroll: true});
    if (reducedMotion.matches) {
      menu.hidden = true;
      return;
    }
    const shift = wrapper.dataset.placement === 'top' ? 'translateY(6px) scaleY(.96)' : 'translateY(-6px) scaleY(.96)';
    menuAnim = menu.animate(
      [{opacity: 1, transform: 'translateY(0) scaleY(1)'}, {opacity: 0, transform: shift}],
      dropdownCloseMotion
    );
    menuAnim.onfinish = () => {
      if (!open) menu.hidden = true;
      menuAnim = null;
    };
  }

  const controller = {wrapper, close};

  trigger.addEventListener('click', event => {
    event.preventDefault();
    event.stopPropagation();
    if (open) closeActiveSelect(false);
    else openMenu();
  });

  trigger.addEventListener('keydown', event => {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      if (!open) {
        openMenu();
        return;
      }
      highlight(activeIndex + (event.key === 'ArrowDown' ? 1 : -1));
    } else if (event.key === 'Home' && open) {
      event.preventDefault();
      highlight(0);
    } else if (event.key === 'End' && open) {
      event.preventDefault();
      highlight(select.options.length - 1);
    } else if ((event.key === 'Enter' || event.key === ' ') && open) {
      event.preventDefault();
      choose(activeIndex);
    } else if (event.key === 'Tab' && open) {
      closeActiveSelect(false);
    }
  });

  menu.addEventListener('pointermove', event => {
    const item = event.target.closest('[role="option"]');
    if (item) highlight(Number(item.dataset.index));
  });

  menu.addEventListener('click', event => {
    event.preventDefault();
    event.stopPropagation();
    const item = event.target.closest('[role="option"]');
    if (item) choose(Number(item.dataset.index));
  });

  select.addEventListener('focus', () => trigger.focus({preventScroll: true}));
  select.addEventListener('change', syncOptions);

  Object.defineProperty(select, 'value', {
    configurable: true,
    get() { return nativeValueDesc.get.call(this); },
    set(val) {
      nativeValueDesc.set.call(this, val);
      syncOptions();
    }
  });
  Object.defineProperty(select, 'selectedIndex', {
    configurable: true,
    get() { return nativeIndexDesc.get.call(this); },
    set(val) {
      nativeIndexDesc.set.call(this, val);
      syncOptions();
    }
  });

  new MutationObserver(syncOptions).observe(select, {
    childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ['disabled']
  });

  syncOptions();
}

export function enhanceSelects(root = document) {
  root.querySelectorAll('.bayes-page select:not([data-select-enhanced])').forEach(enhanceSelect);
}

const pageRoot = document.querySelector('.bayes-page');
if (pageRoot) {
  pageRoot.querySelectorAll('.bayes-advanced, .bayes-explanation').forEach(enhanceDisclosure);
  enhanceSelects(pageRoot);
  new MutationObserver(mutations => {
    for (const mutation of mutations) {
      for (const node of mutation.addedNodes) {
        if (!(node instanceof Element)) continue;
        if (node.matches('select')) enhanceSelect(node);
        node.querySelectorAll('select:not([data-select-enhanced])').forEach(enhanceSelect);
        if (node.matches('.bayes-advanced, .bayes-explanation')) enhanceDisclosure(node);
        node.querySelectorAll('.bayes-advanced, .bayes-explanation').forEach(enhanceDisclosure);
      }
    }
  }).observe(pageRoot, {childList: true, subtree: true});
}
