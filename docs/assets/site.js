/* All interactions are local. No page data are sent to a prediction service. */
(() => {
  'use strict';
  document.documentElement.classList.add('js');
  const $ = selector => document.querySelector(selector);
  const all = selector => Array.from(document.querySelectorAll(selector));
  const lang = $('.switch');
  const isChinese = () => document.documentElement.lang === 'zh-CN';
  const englishTitle = document.title;
  const english = new Map();
  for (const el of all('[data-zh]')) english.set(el, el.textContent);
  const labels = new Map();
  for (const el of all('[data-zh-label]')) labels.set(el,el.getAttribute('aria-label'));

  function localize() {
    const url = new URL(location.href);
    const zh = url.searchParams.get('lang') === 'zh';
    document.documentElement.lang = zh ? 'zh-CN' : 'en';
    document.title = zh ? 'MolActAgent · 利用有限实验数据评估分子生物活性' : englishTitle;
    for (const [el, text] of english) el.textContent = zh ? el.dataset.zh : text;
    for (const [el, text] of labels) el.setAttribute('aria-label', zh ? el.dataset.zhLabel : text);
    const reset = $('[data-reset]');
    reset.title = reset.getAttribute('aria-label');
    if (zh) url.searchParams.delete('lang');
    else url.searchParams.set('lang','zh');
    lang.href=url;
    lang.lang=lang.hreflang=zh?'en':'zh-CN';
    lang.querySelector('span').textContent = zh ? 'EN' : '中文';
    $('.notice').classList.remove('visible');
  }
  localize();
  window.addEventListener('popstate',localize);
  window.addEventListener('hashchange',localize);
  lang.addEventListener('click',e=>{
    if(e.ctrlKey || e.metaKey || e.shiftKey || e.altKey)return;
    e.preventDefault();
    // Preserve the reader's place even when the translated sections change height.
    const section=all('main section').filter(el=>el.getBoundingClientRect().top<120).pop();
    const before=section?.getBoundingClientRect().top;
    history.replaceState(null, '', lang.href);
    localize();
    if(section)window.scrollBy({top:section.getBoundingClientRect().top-before,behavior:'instant'});
  });

  const menu=$('.menu'),nav=$('#nav'),anchors=all('#nav a');
  const openMenu=open=>{
    nav.classList.toggle('open',open);
    menu.setAttribute('aria-expanded',String(open));
  };
  menu.addEventListener('click',()=>openMenu(!nav.classList.contains('open')));
  document.addEventListener('click',e=>{if(!menu.contains(e.target))openMenu(false)});
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape'&&nav.classList.contains('open')){openMenu(false);menu.focus()}
  });
  document.addEventListener('focusin',e=>{if(!e.target.closest('.bar'))openMenu(false)});
  matchMedia('(max-width:790px)').addEventListener('change',()=>openMenu(false));
  let active=-1;
  function highlight(){
    const end=window.innerHeight+window.scrollY>=document.documentElement.scrollHeight-3;
    let next=-1;
    anchors.forEach((a,i)=>{if(end||$(a.hash).getBoundingClientRect().top<=130)next=i});
    if(next===active)return;
    active=next;
    anchors.forEach((a,i)=>i===active?a.setAttribute('aria-current','location'):a.removeAttribute('aria-current'));
  }
  window.addEventListener('scroll',highlight,{passive:true});
  window.addEventListener('resize',highlight);
  window.addEventListener('load',highlight);

  for (const choice of all('[data-sub]')) choice.addEventListener('click',()=>{
    for (const btn of all('[data-sub]'))btn.setAttribute('aria-pressed',String(btn===choice));
    $('.comparison').classList.toggle('bromine',choice.dataset.sub==='Br');
    for (const text of all('[data-state]'))text.hidden=text.dataset.state!==choice.dataset.sub;
  });
  for (const tab of all('[data-code]')) tab.addEventListener('click',()=>{
    for (const btn of all('[data-code]'))btn.setAttribute('aria-pressed',String(btn===tab));
    for (const pane of all('[data-pane]')){
      pane.hidden=tab.dataset.code!==pane.dataset.pane;
      pane.classList.toggle('show',!pane.hidden);
    }
    $('.terminal .copy').dataset.copy=tab.dataset.code;
  });
  let timer;
  async function copyText(text) {
    if (navigator.clipboard) {
      try {await navigator.clipboard.writeText(text);return true} catch {}
    }
    const box=document.createElement('textarea');
    const prev=document.activeElement;
    box.style.cssText='position:fixed;inset:0;opacity:0';
    box.value=text;box.readOnly=true;document.body.append(box);box.select();
    try {return document.execCommand('copy')} catch {return false}
    finally {box.remove();prev?.focus({preventScroll:true})}
  }
  for(const btn of all('[data-copy]'))btn.addEventListener('click',async()=>{
    const id=btn.dataset.copy;
    const source=document.getElementById(id);
    const ok=await copyText(source.textContent);
    const zh=isChinese();
    const notice=$('.notice');
    notice.textContent=ok ? (id==='bib'?(zh?'已复制 BibTeX':'BibTeX copied'):(zh?'已复制命令':'Commands copied')):
      (zh?'请手动复制选中的文字。':'Please copy the selected text manually.');
    if(!ok){
      source.hidden=false;
      const range=document.createRange();
      range.selectNodeContents(source);
      const selection=window.getSelection();
      selection.removeAllRanges();selection.addRange(range);
    }
    notice.classList.add('visible');
    clearTimeout(timer);
    timer=setTimeout(()=>notice.classList.remove('visible'),2500);
  });
})();
