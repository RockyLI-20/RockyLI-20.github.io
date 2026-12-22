const menu = document.querySelector('.menu-toggle');
const nav = document.querySelector('#nav');
menu.addEventListener('click', () => {
  const open = menu.getAttribute('aria-expanded') !== 'true';
  menu.setAttribute('aria-expanded', String(open));
  nav.classList.toggle('open', open);
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true') {
    menu.setAttribute('aria-expanded', 'false');
    nav.classList.remove('open');
    menu.focus();
  }
});

const lowerSections = document.querySelectorAll('.site-entry > :not(:first-child)');
if (lowerSections.length && 'IntersectionObserver' in window &&
    !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
  const anchor = document.getElementById(location.hash.slice(1));
  const observer = new IntersectionObserver(entries => {
    for (const {target, isIntersecting} of entries) {
      if (!isIntersecting) continue;
      target.classList.replace('site-entry-pending', 'site-entry-revealed');
      observer.unobserve(target);
    }
  }, {rootMargin: '0px 0px 36px 0px'});

  for (const section of lowerSections) {
    if (section.contains(anchor) || section.getBoundingClientRect().top < window.innerHeight) continue;
    section.classList.add('site-entry-pending');
    observer.observe(section);
  }
}

const buttons = document.querySelectorAll('.topic-button');
const paths = document.querySelector('.pathways .paths');
if (paths) {
  const highlight = document.createElement('span');
  highlight.className = 'path-highlight';
  highlight.setAttribute('aria-hidden', 'true');
  paths.prepend(highlight);

  function highlightPath(link) {
    if (link) {
      const card = link.getBoundingClientRect();
      const grid = paths.getBoundingClientRect();
      highlight.style.width = `${card.width}px`;
      highlight.style.height = `${card.height}px`;
      highlight.style.transform = `translate(${card.left - grid.left}px, ${link.offsetTop}px)`;
    }
    highlight.classList.toggle('visible', Boolean(link));
  }

  paths.addEventListener('pointerover', event => {
    if (event.pointerType === 'mouse') highlightPath(event.target.closest('.paths > a'));
  });
  paths.addEventListener('pointerleave', () => highlightPath(paths.querySelector('a:focus-visible')));
  paths.addEventListener('focusin', event => highlightPath(event.target.closest('.paths > a')));
  paths.addEventListener('focusout', event => {
    if (!paths.contains(event.relatedTarget)) highlightPath(null);
  });
  window.addEventListener('resize', () => highlightPath(paths.querySelector('a:focus-visible, a:hover')));
}

function setPanel(button, panel, open) {
  const accordion = button.matches('.topic-button, .reading-toggle');
  const from = accordion && !panel.hidden ? panel.getBoundingClientRect().height : 0;
  const measured = getComputedStyle(panel);
  const paddingTop = measured.paddingTop;
  const paddingBottom = measured.paddingBottom;
  button.setAttribute('aria-expanded', String(open));
  panel.getAnimations().forEach(animation => animation.cancel());
  panel.hidden = false;
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches || (accordion && !from && !open)) {
    panel.style.overflow = '';
    panel.hidden = !open;
    return;
  }
  const height = panel.scrollHeight;
  panel.style.overflow = 'hidden';
  const resting = getComputedStyle(panel);
  const expanded = {height: `${height}px`, paddingTop: resting.paddingTop, paddingBottom: resting.paddingBottom};
  const collapsed = {height: '0px', paddingTop: '0px', paddingBottom: '0px'};
  const start = from ? {height: `${from}px`, paddingTop, paddingBottom} : collapsed;
  const animation = panel.animate(
    accordion ? [start, open ? expanded : collapsed] :
      (open ? [{height:'0px', opacity:0}, {height:`${height}px`, opacity:1}] : [{height:`${height}px`, opacity:1}, {height:'0px', opacity:0}]),
    accordion ? {duration: open ? 380 : 280, easing: 'cubic-bezier(.2, 0, 0, 1)'} :
      {duration:400, easing:'ease-in-out'}
  );
  animation.onfinish = () => {
    panel.style.overflow = '';
    panel.hidden = !open;
  };
}
document.querySelectorAll('.disclosure-button').forEach(button => button.addEventListener('click', () => {
  const panel = document.getElementById(button.getAttribute('aria-controls'));
  const open = button.getAttribute('aria-expanded') !== 'true';
  setPanel(button, panel, open);
  const icon = button.querySelector('[aria-hidden]');
  if (icon && !button.matches('.reading-toggle')) icon.textContent = open ? '−' : '+';
}));
let topicsPromise;
let current = -1;
buttons.forEach(button => button.addEventListener('click', async () => {
  const index = Number(button.dataset.topic);
  const panel = document.getElementById(button.getAttribute('aria-controls'));
  if (current === index) {
    current = -1;
    setPanel(button, panel, false);
    return;
  }
  current = index;
  buttons.forEach(item => {
    if (item !== button && item.getAttribute('aria-expanded') === 'true') setPanel(item, document.getElementById(item.getAttribute('aria-controls')), false);
  });
  button.setAttribute('aria-expanded', 'true');
  panel.textContent = 'Loading topic…';
  try {
    topicsPromise ||= fetch('topics.json').then(response => { if (!response.ok) throw Error('Unable to load topics'); return response.json(); });
    const topics = await topicsPromise;
    if (current !== index) return;
    const topic = topics[index];
    panel.replaceChildren();
    const heading = document.createElement('h2');
    heading.textContent = topic.title;
    const extract = document.createElement('p');
    extract.textContent = topic.introduction;
    const source = document.createElement('p');
    source.innerHTML = `<small>Abridged from <a href="https://en.wikipedia.org/wiki/${topic.wiki}">Wikipedia</a> · <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA</a></small>`;
    const label = document.createElement('h3');
    label.textContent = 'Selected foundational papers';
    const list = document.createElement('ol');
    topic.papers.forEach(paper => {
      const item = document.createElement('li');
      const citation = document.createElement('div');
      citation.textContent = paper.citation;
      const meta = document.createElement('small');
      meta.textContent = `${paper.journal} · `;
      const link = document.createElement('a');
      link.href = `https://doi.org/${paper.doi}`;
      link.textContent = `DOI: ${paper.doi}`;
      meta.append(link);
      const note = document.createElement('div');
      note.className = 'reading-note';
      note.textContent = paper.note;
      item.append(citation, meta, note);
      list.append(item);
    });
    panel.append(heading, extract, source, label, list);
    if (topic.wiki === 'Deep_learning') {
      const scope = document.createElement('p');
      scope.textContent = 'My focus: statistical theory, nonparametric estimation, convergence rates, and inference.';
      panel.insertBefore(scope, label);
    }
    setPanel(button, panel, true);

  } catch {
    if (current === index) {
      panel.textContent = 'Unable to load the reading list. Please try again.';
      setPanel(button, panel, true);
    }
    topicsPromise = null;
  }
}));
