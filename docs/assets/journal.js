/* Progressive enhancement for this static project page. */
(() => {
  'use strict';
  const $ = s => document.querySelector(s);
  const all = s => Array.from(document.querySelectorAll(s));
  const html = document.documentElement;
  const nav = $('#chapters');
  const menu = $('.menu');
  const status = $('.notice');
  html.classList.add('js');

  // Keep bookmarks from the bilingual site, including their section anchors.
  const url = new URL(location.href);
  if (url.searchParams.has('lang')) {
    url.searchParams.delete('lang');
    history.replaceState(history.state, '', url.href);
  }

  function toggleMenu(open) {
    nav.classList.toggle('visible', open);
    menu.setAttribute('aria-expanded', String(open));
  }
  menu.addEventListener('click', () => toggleMenu(!nav.classList.contains('visible')));
  document.addEventListener('click', e => {
    if (!menu.contains(e.target)) toggleMenu(false);
  });
  document.addEventListener('focusin', e => {
    if (!e.target.closest('.nav-bar')) toggleMenu(false);
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && nav.classList.contains('visible')) {
      toggleMenu(false);
      menu.focus();
    }
  });
  matchMedia('(max-width:780px)').addEventListener('change', () => toggleMenu(false));
  const links = all('#chapters a');
  const targets = links.map(link => $(link.hash));
  let lastIndex = -1;
  function highlight() {
    const end = window.scrollY + window.innerHeight >= html.scrollHeight - 3;
    let index = -1;
    targets.forEach((section, i) => {
      if (section.getBoundingClientRect().top <= 114) index = i;
    });
    if (end && (location.hash === '#citation' || index < 2)) index = targets.length - 1;
    if (index === lastIndex) return;
    lastIndex = index;
    links.forEach((link, i) => {
      if (i === index) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }
  window.addEventListener('scroll', highlight, {passive: true});
  window.addEventListener('resize', highlight);
  window.addEventListener('load', highlight);

  // Preserve research links to the guide, individual workflows and sections.
  const usage = $('#use-your-data');
  const choices = all('[data-view]');
  function choose(id) {
    for (const choice of choices) {
      const selected = choice.dataset.view === id;
      choice.setAttribute('aria-pressed', String(selected));
      document.getElementById(choice.dataset.view).hidden = !selected;
    }
  }
  function route() {
    // Old bookmarks for the replaced table should still land on this section.
    if (location.hash === '#reproducible-evaluation') {
      history.replaceState(null, '', '#research-questions');
      $('#research-questions').scrollIntoView();
    }
    const fragment = location.hash;
    if (['#reproduce', '#own-data', '#use-your-data'].includes(fragment)) {
      choose(fragment === '#reproduce' ? 'reproduce' : 'own-data');
      usage.scrollIntoView();
    }
    highlight();
  }
  for (const choice of choices) {
    choice.addEventListener('click', () => {
      const start = usage.getBoundingClientRect().top;
      choose(choice.dataset.view);
      history.replaceState(null, '', '#' + choice.dataset.view);
      window.scrollBy(0, usage.getBoundingClientRect().top - start);
      highlight();
    });
  }
  window.addEventListener('hashchange', route);
  choose(location.hash === '#reproduce' ? 'reproduce' : 'own-data');
  route();
  if (['#reproduce', '#own-data'].includes(location.hash)) {
    window.addEventListener('load', route, {once: true});
  }

  let clearNotice;
  for (const button of all('[data-copy]')) {
    button.addEventListener('click', async () => {
      const source = document.getElementById(button.dataset.copy);
      const bib = source.id === 'bib';
      clearTimeout(clearNotice);
      all('.copied').forEach(el => el.classList.remove('copied'));
      try {
        await navigator.clipboard.writeText(source.textContent);
        button.classList.add('copied');
        status.textContent = bib ? 'BibTeX copied' : 'Commands copied';
      } catch {
        source.hidden = false;
        const selection = window.getSelection();
        const range = document.createRange();
        range.selectNodeContents(source);
        selection.removeAllRanges();
        selection.addRange(range);
        status.textContent = 'Copy the selected text manually';
      }
      clearNotice = setTimeout(() => {
        status.textContent = '';
        button.classList.remove('copied');
      }, 2300);
    });
  }
})();
