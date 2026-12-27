/* Small orthographic ball-and-stick viewer. Idealized coordinates in units
 * of one aromatic C–C bond. The rendering is illustrative, not a binding pose.
 * Quercetin, a reference structure in examples/cdk2/reference.csv (CHEMBL50).
 * C15H10O7, PubChem CID 5280343. */
(() => {
  'use strict';
  const { sin, cos, PI, sqrt, hypot, min, max, round } = Math;
  const rad = PI / 180;
  const atoms = [], bonds = [];
  function atom(element, x, y, parent = -1, order = 1) {
    if (parent >= 0) bonds.push([parent, atoms.length, order]);
    return atoms.push([x, y, 0, element]) - 1;
  }
  function branch(i, angle, el, distance, order = 1) {
    return atom(el, atoms[i][0] + distance * cos(rad * angle),
      atoms[i][1] + distance * sin(rad * angle), i, order);
  }
  const hydrogen = (i, a) => branch(i, a, 'H', .78);
  const hydroxyl = (i, a, dir) => branch(branch(i, a, 'O', .98), a + dir * 71, 'H', .7);

  // Numbering of the central flavonol and its fused benzene ring.
  const b = sqrt(3) / 2;
  const O1 = atom('O', 0, 1);
  const C2 = atom('C', b, .5, O1);
  const C3 = atom('C', b, -.5, C2, 2);
  const C4 = atom('C', 0, -1, C3);
  const C10 = atom('C', -b, -.5, C4);
  const C9 = atom('C', -b, .5, C10, 2);
  bonds.push([C9, O1, 1]);
  const C5 = atom('C', -2*b, -1, C10);
  const C6 = atom('C', -3*b, -.5, C5, 2);
  const C7 = atom('C', -3*b, .5, C6);
  const C8 = atom('C', -2*b, 1, C7, 2);
  bonds.push([C8, C9, 1]);
  branch(C4, -90, 'O', .88, 2);
  hydroxyl(C3, -30, -1);
  hydroxyl(C5, -90, 1);
  hydroxyl(C7, 150, -1);
  hydrogen(C6, 210);
  hydrogen(C8, 90);

  const aryl = branch(C2, 30, 'C', 1.06);
  let prev = aryl;
  for (let i=0; i<5; ++i) prev = branch(prev, -30 + 60*i, 'C', 1, i%2 ? 1 : 2);
  bonds.push([prev, aryl, 1]);
  hydrogen(aryl+1, -90);
  hydroxyl(aryl+2, -30, 1);
  hydroxyl(aryl+3, 30, 1);
  hydrogen(aryl+4, 90);
  hydrogen(aryl+5, 150);

  // Rotate the phenyl group about its single bond.
  for (let i=aryl; i<atoms.length; ++i) {
    const [x, y] = atoms[i], u = b*x + .5*y, v = b*y - .5*x;
    atoms[i][0] = b*u - .5*v*cos(24*rad);
    atoms[i][1] = .5*u + b*v*cos(24*rad);
    atoms[i][2] = v*sin(24*rad);
  }
  const radii = { C: .396, O: .39, H: .246 };
  const home = [-.61, -.31, .218];
  function rotate(x,y,z, [ax,ay,az]) {
    let u = y*cos(ax) - z*sin(ax), w = y*sin(ax) + z*cos(ax);
    let v = x*cos(ay) + w*sin(ay);
    return [v*cos(az) - u*sin(az), -v*sin(az) - u*cos(az), w*cos(ay) - x*sin(ay)];
  }
  // Lookup textures for view-space normals. Light from a large window at top left.
  function material(base, light, edge) {
    const pixels = new Uint32Array(256*256);
    for (let j=0; j<256; j++) for (let i=0; i<256; i++) {
      const x=i/127.5-1, y=j/127.5-1, z=sqrt(max(0,1-x*x-y*y));
      const key=max(0,-.49*x-.74*y+.45*z);
      const strip=Math.exp(-8*(x+.28)**2 - 20*(y+.55)**2);
      const glint=Math.exp(-24*(x+.32)**2-72*(y+.46)**2);
      const fill=max(0, .72*x + .68*y);
      const rim=(1-z)**2;
      const t=key*.78 + strip*.13 + rim*.20 + fill**4*.24;
      const sheen=.12*strip+.48*glint + rim*.09 + .1*Math.exp(-72*(x-.69)**2-8*(y+.36)**2);
      let value=0xff000000;
      for(let k=0;k<3;k++){
        const ch = base[k]+(light[k]-base[k])*t + edge[k]*fill**2*(1-z)*.68;
        value |= min(255,round(ch+(255-ch)*sheen))<<(8*k);
      }
      pixels[256*j+i]=value;
    }
    return pixels;
  }
  const paint = {
    C: material([5,18,30],[87,116,138],[75,111,131]),
    O: material([0,57,56],[13,197,168],[16,170,152]),
    H: material([134,156,166],[255,255,255],[84,100,114]),
    bond: material([68,97,106],[228,241,243],[100,157,157])
  };
  function render(W,H,angles) {
    const image=new Uint32Array(W*H), depth=new Float32Array(W*H).fill(-1e5);
    const points=atoms.map(([x,y,z,el])=>[...rotate(x-.44,y-.49,z,angles),el]);
    const minMax=i=>[min(...points.map(p=>p[i]-radii[p[3]])),max(...points.map(p=>p[i]+radii[p[3]]))];
    const [x1,x2]=minMax(0), [y1,y2]=minMax(1);
    const px=min(W/(x2-x1+.34), H/(y2-y1+.34),W/8.1);
    const coords=points.map(([x,y,z,el])=>[W/2+(x-(x1+x2)/2)*px,H/2+(y-(y1+y2)/2)*px,z*px,el]);
    function drawBond(p,q,r,shift) {
      const dx=q[0]-p[0],dy=q[1]-p[1],dz=q[2]-p[2],len=hypot(dx,dy);
      if(len<.5)return;
      const ux=dx/len,uy=dy/len;
      const X=p[0]-uy*shift,Y=p[1]+ux*shift;
      const L=hypot(len,dz), a=len/L,b=dz/L;
      const width=Math.ceil(r),shade=paint.bond;
      const y0=max(0,Math.floor(Y+min(0,dy)-width)),yE=min(H-1,Math.ceil(Y+max(0,dy)+width));
      const x0=max(0,Math.floor(X+min(0,dx)-width)),xE=min(W-1,Math.ceil(X+max(0,dx)+width));
      for(let y=y0;y<=yE;y++)for(let x=x0;x<=xE;x++){
        const u=(x-X)*ux+(y-Y)*uy, v=((y-Y)*ux-(x-X)*uy)/r;
        if(v*v>1 || u<0 || u>len)continue;
        const front=sqrt(1-v*v), z=p[2]+(u*b+r*front)/a;
        const t=(u+b*r*front)/a;
        const i=y*W+x;
        if(t<0||t>L||z<depth[i])continue;
        const nx=-uy*v-b*ux*front,ny=ux*v-b*uy*front;
        let rgb=shade[round((ny+1)*127.5)*256+round((nx+1)*127.5)];
        const ao=1-.35*(Math.exp(-8*(t/L-.24)**2*8)+Math.exp(-8*(t/L-.76)**2*8));
        image[i]=0xff000000|((rgb&255)*ao)|(((rgb>>>8&255)*ao)<<8)|(((rgb>>>16&255)*ao)<<16);
        depth[i]=z;
      }
    }
    for (const [i,j,n] of bonds) {
      const p=coords[i],q=coords[j],r=px*(n===2?.078:q[3]==='H'?.094:.124);
      if(n===2)drawBond(p,q,r,-.112*px);
      drawBond(p,q,r,n===2?.112*px:0);
    }
    for (const [X,Y,Z,el] of coords) {
      const r=px*radii[el], shade=paint[el];
      const y0=max(0,Math.floor(Y-r)),yE=min(H-1,Math.ceil(Y+r));
      for(let y=y0;y<=yE;y++){
        const ny=(y-Y)/r,half=r*sqrt(max(0,1-ny*ny)),offset=round((ny+1)*127.5)*256;
        const xE=min(W-1,Math.floor(X+half));
        for(let x=max(0,Math.ceil(X-half));x<=xE;x++){
          const nx=(x-X)/r,z=Z+r*sqrt(max(0,1-ny*ny-nx*nx)),i=y*W+x;
          if(z>depth[i]){
            image[i]=shade[offset+round((nx+1)*127.5)];
            depth[i]=z;
          }
        }
      }
    }
    return new Uint8ClampedArray(image.buffer);
  }
  if (typeof module !== 'undefined') { module.exports={render,atoms,bonds,home};return; }
  const canvas=document.querySelector('#structure');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const holder=canvas.closest('figure');
  let angles=home.slice(), raf=0, hold, lastX, lastY;
  function draw(fast=false) {
    const w=Math.round(min(fast?630:1580,canvas.clientWidth*(fast?1:2.6)));
    if(w<8)return;
    const h=round(w*.735);
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
    ctx.putImageData(new ImageData(render(w,h,angles),w,h),0,0);
    holder.classList.add('ready');
  }
  function schedule(){
    if(!raf)raf=requestAnimationFrame(()=>{raf=0;draw(hold!=null)});
  }
  function reset() { angles=home.slice();schedule(); }
  canvas.addEventListener('pointerdown',e=>{
    if(hold!=null||e.button!==0)return;
    hold=e.pointerId; lastX=e.clientX;lastY=e.clientY;
    canvas.setPointerCapture(hold);
  });
  canvas.addEventListener('pointermove',e=>{
    if(e.pointerId!==hold)return;
    angles[1]+=(e.clientX-lastX)*.011;
    angles[0]+=(e.clientY-lastY)*.011;
    lastX=e.clientX;lastY=e.clientY;schedule();
  });
  canvas.addEventListener('lostpointercapture',()=>{hold=null;schedule()});
  canvas.addEventListener('keydown',e=>{
    const keys = {ArrowUp:[0,-.17],ArrowDown:[0,.17],ArrowLeft:[1,-.17],ArrowRight:[1,.17]};
    if(e.key==='Home'){e.preventDefault();reset();return;}
    if(!Object.hasOwn(keys,e.key))return;
    e.preventDefault();
    const [index,d]=keys[e.key];angles[index]+=d;schedule();
  });
  holder.querySelector('[data-reset]').addEventListener('click',reset);
  canvas.addEventListener('dblclick',reset);
  draw();
  if(window.ResizeObserver)new ResizeObserver(schedule).observe(canvas);
  else window.addEventListener('resize',schedule);
})();
