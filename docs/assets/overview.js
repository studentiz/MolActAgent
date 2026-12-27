/* Six narrated-by-caption scenes. Pure SVG with a single, seekable clock.
 * CDK2 measurements from ChEMBL 36, assay CHEMBL897015, CC BY-SA 3.0.
 * The four inputs, five judgments and withheld result belong to one recorded
 * retrospective example. See examples/cdk2/README.md for the full record.
 */
(() => {
  'use strict';
  const film = document.querySelector('#overview');
  const stage = film.querySelector('#stage');
  const button = film.querySelector('.playback');
  const scrub = film.querySelector('#playhead');
  const clock = film.querySelector('time');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const total = Number(scrub.max);
  const say = (en, zh) => document.documentElement.lang === 'zh-CN' ? zh : en;
  const captions = [
    [
      ['Which compounds should you test first?', '下一轮实验，先测哪些分子？'],
      ['You have many candidates, but little sample and only a few measurements. Which structures are worth a closer look?', '候选分子很多，样品却有限，手里也只有几条实验记录。哪些分子值得优先测试？']
    ], [
      ['Compare hits and misses', '两类实测结果都很重要'],
      ['In one CDK2 assay, we gave MolActAgent two active and two inactive compounds. We kept a fifth result hidden.', '在同一项 CDK2 抑制实验中，我们给 MolActAgent 看了两个有活性和两个没有活性的分子，隐藏了第五个分子的结果。']
    ], [
      ['What changed in the molecule?', '一个取代基带来的疑问'],
      ['MolActAgent finds similar structures in both groups. The closest active match has OH where the candidate has Br. Everything else is identical.', '智能体从两组分子中寻找相似结构。最相似的活性分子和候选分子只有一处不同，羟基换成了溴。']
    ], [
      ['Would bromine preserve activity?', '换成溴，还会有活性吗？'],
      ['None of the four measurements answers that question. Only one of five AI judgments favored activity. The report flags the uncertainty.', '四个参照分子都不能回答这个问题。五次 AI 判断中，只有一次倾向有活性，四次保留意见。报告给出了“暂时无法判断”的结论。']
    ], [
      ['Now reveal the experiment', '再看隐藏的实验结果'],
      ['The brominated compound was active. Its measured IC₅₀ was 75 nM, below the 100 nM cutoff. Discarding it would have lost a hit.', '这个含溴分子确实有活性。实测 IC₅₀ 为 75 nM，低于 100 nM 的活性阈值。如果因为证据不足就排除它，会错过一个活性分子。']
    ], [
      ['Choose the next experiment', '决定下一轮先测什么'],
      ['Review the evidence behind each prediction. Prioritize promising compounds and keep uncertain ones when testing them could resolve a key question.', '查看判断依据，优先测试有希望的分子。对证据不足的候选分子，可以挑出最能解答关键疑问的，留待实验验证。']
    ]
  ];

  // Each illustration is constructed once per scene. Timed attributes can
  // be evaluated in either direction, so scrubbing also works while paused.
  const ink='#173747', teal='#008273', mid='#729991', pale='#d6f1e9', copper='#9f562b';
  const circle=(x,y,r,fill='#fff',stroke='none',width=2)=>
    `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${width}"/>`;
  const line=(d,color=ink,width=3,extras='')=>
    `<path d="${d}" stroke="${color}" stroke-width="${width}" fill="none" stroke-linejoin="round" stroke-linecap="round" ${extras}/>`;
  const type=(x,y,label,style='')=>`<text x="${x}" y="${y}" class="${style}">${label}</text>`;
  const block=(x,y,w,h,r,fill='#fff',stroke=ink)=>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${stroke}" stroke-width="2"/>`;
  const group=(items,x,y,scale=1)=>`<g transform="translate(${x} ${y}) scale(${scale})">${items}</g>`;
  const items=(count,fn)=>Array.from({length:count},(_,i)=>fn(i)).join('');
  let moves=[];
  function animated(svg,from,length,move){
    const index=moves.push({from,length,move})-1;
    return `<g data-move="${index}">${svg}</g>`;
  }
  function enter(svg,at=0,duration=.68,dx=0,dy=12){
    return animated(svg,at,duration,(el,u)=>{
      el.setAttribute('transform',`translate(${dx*(1-u)} ${dy*(1-u)})`);
      el.setAttribute('opacity',u);
    });
  }
  function trace(d,color,width,at=0,duration=1){
    return animated(line(d,color,width,'pathLength="1" stroke-dasharray="1"'),at,duration,
      (el,u)=>{el.setAttribute('stroke-dashoffset',1-u);el.setAttribute('opacity',Math.min(1,10*u))});
  }
  function ripple(x,y,r,at,color=teal){
    return animated(circle(x,y,r,'none',color,2.3),at,1.7,(el,u)=>{
      el.setAttribute('opacity',Math.sin(Math.PI*u)*.72);
      el.firstChild.setAttribute('r',r+19*u);
    });
  }
  function vial(i){
    const x=106+(i%5)*47,y=79+Math.floor(i/5)*78;
    const glass=block(-14,-16,28,43,6)+block(-16,-25,32,11,3,'#fff')+
      line('M-9 -20h18',mid,2);
    const liquid=animated(block(-10,-1,20,24,4,i%3===1?'#aac7cb':(i%3?'#45ae9e':'#94d9c8'),'none'),
      .6+i*.117,.83,(el,u)=>el.setAttribute('transform',`translate(0 ${(1-u)*23}) scale(1 ${u})`));
    return enter(group(glass+liquid,x,y),i*.09,.72,-16,0);
  }
  function wells(x,y){
    return group(block(-110,-72,220,144,15,'#fff',ink)+
      items(24,i=>circle((i%6-2.5)*34,(Math.floor(i/6)-1.5)*33,11.5,'#e4f0ee','#9db6b3',1.5))+
      items(3,i=>enter(circle((i-.5)*34,16.5,11.5,pale,teal,2.4),2.8+i*.48))+
      items(3,i=>ripple((i-.5)*34,16.5,10,3.0+i*.48)),x,y);
  }

  // The two substituents are meta and para with respect to the shared scaffold R.
  function ring(br,at){
    const base=type(-112,8,'R','bold')+
      trace('M-93 0H-58L-29 -50H29L58 0L29 50H-29L-58 0',ink,3.1,at,.96)+
      trace('M-44 -2L-22 -40M23 -40L45 -2M-21 40H21M58 0H92M29 50L46 79',ink,3,at+.6,.66)+
      enter(type(117,8,'OH','bold'),at+1.16,.45,0,0);
    return base+enter(circle(57,98,29,br?'#fae5d2':pale)+type(57,107,br?'Br':'OH',br?'bold copper':'bold green'),at+1.35,.69,0,-13)+
      ripple(57,98,26,at+1.78,br?copper:teal);
  }
  const scenes=[
    () => items(10,vial)+wells(551,121)+
      trace('M326 120C362 120 364 120 413 120M400 108L413 120 400 132',teal,3,1.75,1.2)+
      enter(type(200,250,say('Candidates','候选分子')),.2)+
      enter(type(551,250,say('Limited assay capacity','可测试的样品有限')),2.1),
    () => {
      const values=['56','87','20,000','40,000'];
      return type(380,43,'CDK2   ·   IC₅₀  (nM)','tag')+
        line('M380 79V247','#c1d8d4',1.6)+
        items(4,i=>{
          const x=[151,285,475,609][i];
          const hit=i<2;
          return enter(circle(x,136,55,hit?pale:'#fff',hit?teal:ink,2.4)+
            type(x,144,values[i],hit?'bold green':'bold'),.2+.71*i,.97,380-x,(i%2?12:-12));
        })+
        enter(type(218,246,say('Active','有活性'),'bold green'),1.65)+
        enter(type(542,246,say('Inactive','无活性'),'bold'),3.1)+
        ripple(285,136,56,4.3)+ripple(285,136,56,5.4);
    },
    () => group(ring(false,0),189,111,.94)+group(ring(true,1.65),565,111,.94)+
      enter(type(189,34,say('Active reference','活性参照'),'green'),0)+
      enter(type(565,34,say('Candidate','候选分子')),1.65)+
      trace('M312 200H540M528 189L540 200 528 211',mid,2.4,3.35,1.18)+
      enter(type(380,272,say('R = shared structure','R 表示相同的其余结构'),'tag'),.68)+
      ripple(243,203,28,4.95)+ripple(619,203,28,4.95,copper),
    () => {
      const row = items(5,i=> {
        const x=158+i*111;
        return enter(circle(x,89,32,i?'#fff':teal,i?'#889fa4':teal,2)+
          (i?line(`M${x-10} 89h20`,'#698086',3.8):line(`M${x-11} 89l8 8 16-17`,'white',4)),.25+i*.52,.74,0,-20);
      });
      return row+
        enter(type(158,163,say('1 favored activity','1 次倾向有活性'),'green'),.74)+
        enter(type(436,163,say('4 inconclusive','4 次保留意见')),2.72)+
        trace('M271 134H602','#b9cecc',1.8,2.57,.96)+
        enter(block(239,206,282,58,29,'#e3f3ef','#aed5cb')+
          type(380,244,say('Inconclusive','暂时无法判断'),'bold'),3.86,.98,0,22);
    },
    () => {
      // A linear scale, sharing a zero and a cutoff between both structures.
      const start=155, px=4.3;
      const value=(x,y,sub,n,color,at)=>
        circle(95,y,31,sub==='OH'?pale:'#fae5d2')+type(95,y+8,sub,sub==='OH'?'bold green':'bold copper')+
        trace(`M${x} ${y}h${px*n}`,color,9,at,1.5)+
        enter(circle(x+px*n,y,9,color)+type(x+px*n-22,y-20,n+' nM','bold'),at+1.23);
      return type(382,36,say('Measured IC₅₀','实测 IC₅₀'),'tag')+
        line('M155 108h471M155 196h471','#dbe8e5',9)+
        trace('M585 54V232','#658285',2.2,.25,.94)+
        value(start,108,'OH',87,teal,.6)+
        value(start,196,'Br',75,copper,2.42)+
        enter(type(585,266,say('Cutoff  100 nM','活性阈值 100 nM'),'tag'),.67)+
        enter(type(683,203,say('Active','有活性'),'bold green'),4.28)+ripple(start+75*px,196,11,4.1,copper);
    },
    () => {
      const entries=items(3,i=>enter(
        circle(134,80+51*i,11,i===0?teal:'#fff',i===0?teal:ink)+
        trace(`M159 ${80+51*i}h${[114,84,94][i]}`,i===0?teal:mid,5,.6+i*.39,.8),.28+i*.42));
      return block(91,36,223,191,12)+entries+
        trace('M283 189L307 213',ink,8,2.16,.74)+
        enter(circle(259,165,36,'#effaf6',ink,3),1.59,.9,75,25)+
        trace('M241 174C262 174 251 157 276 157',teal,3.8,2.16,1.05)+
        enter(circle(241,174,5,'#fff',ink,2.4)+circle(276,157,6,teal),2.53)+
        enter(type(204,270,say('Review the evidence','审查证据')),.4)+
        trace('M337 131H421M408 119L421 131 408 143',teal,3.3,2.58,.87)+
        enter(wells(568,131),2.42,.8,25,0)+
        enter(type(568,270,say('Plan the next assay','安排下一轮实验'),'green'),3.26);
    }
  ];
  let scene=-1,seconds=0,frame=0,start=0,playing=false,last=-1;
  function show(t) {
    seconds=Math.min(total,Math.max(0,t));
    const i=Math.min(scenes.length-1,Math.floor(seconds/7));
    if(scene!==i){
      scene=i;
      moves=[];
      stage.innerHTML=scenes[i]();
      for (const el of stage.querySelectorAll('[data-move]'))moves[el.dataset.move].el=el;
      const [heading,detail]=captions[i];
      film.querySelector('.narrative h2').textContent=say(...heading);
      film.querySelector('.narrative p').textContent=say(...detail);
    }
    const local=seconds-7*i;
    for(const item of moves){
      const p=motion.matches?1:Math.min(1,Math.max(0,(local-item.from)/item.length));
      if(p===item.last)continue;
      item.move(item.el,p*p*(3-2*p));
      item.last=p;
    }
    stage.style.opacity = motion.matches ? '1' : String(Math.min(1,.27+local*3,i===scenes.length-1?1:.27+(7-local)*3));
    clock.textContent='0:'+String(Math.floor(seconds)).padStart(2,'0');
    scrub.value=String(seconds);
    scrub.setAttribute('aria-valuetext',clock.textContent+' / 0:42');
  }
  function state(){
    const replay=seconds>=total;
    button.dataset.state=playing?'playing':replay?'ended':'paused';
    const label=playing?say('Pause','暂停'):replay?say('Replay','重播'):say('Play','播放');
    button.setAttribute('aria-label',label);button.title=label;
  }
  function pause(){
    playing=false;
    cancelAnimationFrame(frame);
    state();
  }
  function tick(now) {
    if(!playing)return;
    const time=(now-start)/1000;
    if(now-last>30 || time>=total){show(time);last=now}
    if(time>=total)pause();
    else frame=requestAnimationFrame(tick);
  }
  function play(){
    if(seconds>=total)show(0);
    playing=true;
    start=performance.now()-seconds*1000;
    state();
    frame=requestAnimationFrame(tick);
  }
  function launch(){
    if(film.open)return;
    film.showModal();
    film.scrollTop=0;
    scene=-1;show(0);play();
  }
  function toggle(){if(playing)pause();else play()}
  function seek(t){
    show(t);
    start=performance.now()-seconds*1000;
    if(seconds===total)pause();else state();
  }
  button.addEventListener('click',toggle);
  film.querySelector('.animation').addEventListener('click',toggle);
  scrub.addEventListener('input',()=>seek(Number(scrub.value)));
  const watch=document.querySelector('.watch');
  watch.addEventListener('click',launch);
  film.querySelector('.close').addEventListener('click',()=>film.close());
  film.addEventListener('keydown',e=>{
    if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
      e.preventDefault();seek(seconds+(e.key==='ArrowRight'?5:-5));
    } else if(e.code==='Space'&&!e.target.matches('button')){
      e.preventDefault();toggle();
    }
  });
  film.addEventListener('click',e=>{
    if(e.target!==film)return;
    const r=film.getBoundingClientRect();
    if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)film.close();
  });
  film.addEventListener('close',()=>{
    pause();
    if(location.hash==='#overview')history.replaceState(null,'',location.pathname+location.search);
  });
  document.addEventListener('visibilitychange',()=>{if(document.hidden&&playing)pause()});
  window.addEventListener('hashchange',()=>{
    if(location.hash==='#overview')launch();
    else if(film.open)film.close();
  });
  if(location.hash==='#overview')launch();
})();
