/* Progressive enhancement for this static project page. */
(() => {
  'use strict';
  const $ = s => document.querySelector(s);
  const all = s => Array.from(document.querySelectorAll(s));
  const html = document.documentElement;
  const language = $('#language');
  const nav = $('#chapters');
  const menu = $('.menu');
  const status = $('.notice');
  const zh = () => html.lang === 'zh-CN';
  const properties = all('[data-zh]').map(node => [node, node.textContent]);
  const labels = all('[data-zh-label]').map(node => [node, node.getAttribute('aria-label')]);
  const figures = all('img[data-zh-src]').map(img => [img, img.getAttribute('src')]);
  const title = document.title;
  const sections = all('main > .paper > header, main section');
  html.classList.add('js');

  function translationURL() {
    const url = new URL(location.href);
    if (zh()) url.searchParams.delete('lang');
    else url.searchParams.set('lang', 'zh');
    language.href = url.href;
  }
  function localize() {
    const isZh = new URL(location.href).searchParams.get('lang') === 'zh';
    html.lang = isZh ? 'zh-CN' : 'en';
    document.title = isZh ? 'MolActAgent · 基于有限实验数据的分子生物活性评估' : title;
    for (const [node, en] of properties) node.textContent = isZh ? node.dataset.zh : en;
    for (const [node, en] of labels) node.setAttribute('aria-label', isZh ? node.dataset.zhLabel : en);
    for (const [img, en] of figures) img.src = isZh ? img.dataset.zhSrc : en;
    language.lang = language.hreflang = isZh ? 'en' : 'zh-CN';
    language.querySelector('span').textContent = isZh ? 'EN' : '中文';
    status.textContent = '';
    translationURL();
  }
  language.addEventListener('click', event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    const current = sections.filter(el => el.getBoundingClientRect().top < 120).pop();
    const offset = current?.getBoundingClientRect().top;
    history.replaceState(null, '', language.href);
    localize();
    if (current) window.scrollBy(0, current.getBoundingClientRect().top - offset);
    highlight();
  });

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
    translationURL();
    highlight();
  }
  for (const choice of choices) {
    choice.addEventListener('click', () => {
      const start = usage.getBoundingClientRect().top;
      choose(choice.dataset.view);
      history.replaceState(null, '', '#' + choice.dataset.view);
      translationURL();
      window.scrollBy(0, usage.getBoundingClientRect().top - start);
      highlight();
    });
  }
  window.addEventListener('hashchange', route);
  window.addEventListener('popstate', () => {
    if ((new URL(location.href).searchParams.get('lang') === 'zh') !== zh()) localize();
  });
  localize();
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
        status.textContent = bib ? (zh() ? '已复制 BibTeX' : 'BibTeX copied')
                                 : (zh() ? '已复制命令' : 'Commands copied');
      } catch {
        source.hidden = false;
        const selection = window.getSelection();
        const range = document.createRange();
        range.selectNodeContents(source);
        selection.removeAllRanges();
        selection.addRange(range);
        status.textContent = zh() ? '请复制已选中的文本' : 'Copy the selected text manually';
      }
      clearNotice = setTimeout(() => {
        status.textContent = '';
        button.classList.remove('copied');
      }, 2300);
    });
  }
})();
