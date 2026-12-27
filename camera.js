/* Caméra + modèle ahie/darts-model (Apache-2.0). S'appuie sur S, throwDart(), next(), label() de index.html */
(()=>{
const el=(t,h,p={})=>{const d=document.createElement(t);d.innerHTML=h;return Object.assign(d,p)};
document.head.append(el('style',`#cam{position:fixed;inset:0;z-index:20;background:#0a0909;overflow:auto;padding:calc(env(safe-area-inset-top,0px) + 10px) 10px 20px;text-align:center}
#cam canvas{display:block;max-width:100%;max-height:60vh;margin:6px auto;border-radius:12px;touch-action:none}#cam .row button{flex:1;padding:11px 6px}#cam p{margin:4px 0}`));
const box=el('div',`<p id="cmsg"></p><p><small id="cinfo"></small></p><canvas id="ccv" width="1024" height="1024"></canvas>
<div class="row"><button id="ccal">Recalibrer</button><button id="chand">Placer à la main</button><button id="cquit">Fermer</button></div>`,{id:'cam',hidden:true});
document.body.append(box);
const row=el('div','<label for="saisie">Saisie</label><select id="saisie"><option value="man">Manuelle</option><option value="cam">Automatique (caméra)</option></select>',{className:'row'});
$('go').parentElement.before(row);
const toggle=el('button','📷 Caméra');$('quit').before(toggle);

const ORT='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
const c=$('ccv'),g=c.getContext('2d',{willReadFrequently:true}),v=el('video','',{muted:true,playsInline:true});
const small=el('canvas','',{width:256,height:256}),sg=small.getContext('2d',{willReadFrequently:true});
/* 40 coins du double : extérieur (170 mm) puis intérieur (162 mm), un par fil */
const BRD=[170,162].flatMap(r=>Array.from({length:20},(_,i)=>{const a=(9+18*i)*Math.PI/180;return[r*Math.sin(a),-r*Math.cos(a)]}));
let session,provider,stream,timer,run=0,view,H,tries,tracked,seen=0,prev;
const msg=t=>$('cmsg').textContent=t;
function homography(a,b){
 const M=[];a.forEach(([x,y],i)=>{const[u,w]=b[i];M.push([x,y,1,0,0,0,-u*x,-u*y,u],[0,0,0,x,y,1,-w*x,-w*y,w])});
 for(let i=0;i<8;i++){let m=i;for(let r=i+1;r<8;r++)if(Math.abs(M[r][i])>Math.abs(M[m][i]))m=r;[M[i],M[m]]=[M[m],M[i]];
  for(let r=0;r<8;r++)if(r!==i){const f=M[r][i]/M[i][i];for(let k=i;k<9;k++)M[r][k]-=f*M[i][k]}}
 const h=M.map((r,i)=>r[8]/r[i]);return(x,y)=>{const d=h[6]*x+h[7]*y+1;return[(h[0]*x+h[1]*y+h[2])/d,(h[3]*x+h[4]*y+h[5])/d]};
}
function score([X,Y]){
 const r=Math.hypot(X,Y);if(r<=6.35)return{v:25,m:2};if(r<=15.9)return{v:25,m:1};if(r>170)return{v:0,m:0};
 return{v:ORDER[Math.floor((Math.atan2(X,-Y)*180/Math.PI+369)%360/18)],m:r>=162?2:r>=99&&r<=107?3:1};
}
const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
/* homographie robuste : tirages de 4 points, puis ajustement sur les points concordants */
function fitBoard(src,dst){
 let best=[];
 for(let it=0;it<150&&src.length>=8;it++){
  const pick=new Set();while(pick.size<4)pick.add(Math.random()*src.length|0);
  const h=homography([...pick].map(i=>src[i]),[...pick].map(i=>dst[i]));
  const inl=src.map((p,i)=>i).filter(i=>dist(h(...src[i]),dst[i])<3);
  if(inl.length>best.length)best=inl;
 }
 if(best.length<12)return null;
 const a=best.map(i=>src[i]),b=best.map(i=>dst[i]);return{to:lsq(a,b),back:lsq(b,a),n:best.length};
}
function lsq(a,b){
 const M=Array.from({length:8},()=>Array(9).fill(0));
 a.forEach(([x,y],i)=>{const[u,w]=b[i];for(const[r,t]of[[[x,y,1,0,0,0,-u*x,-u*y],u],[[0,0,0,x,y,1,-w*x,-w*y],w]])for(let p=0;p<8;p++){for(let q=0;q<8;q++)M[p][q]+=r[p]*r[q];M[p][8]+=r[p]*t}});
 for(let i=0;i<8;i++){let m=i;for(let r=i+1;r<8;r++)if(Math.abs(M[r][i])>Math.abs(M[m][i]))m=r;[M[i],M[m]]=[M[m],M[i]];
  for(let r=0;r<8;r++)if(r!==i){const f=M[r][i]/M[i][i];for(let k=i;k<9;k++)M[r][k]-=f*M[i][k]}}
 const h=M.map((r,i)=>r[8]/r[i]);return(x,y)=>{const d=h[6]*x+h[7]*y+1;return[(h[0]*x+h[1]*y+h[2])/d,(h[3]*x+h[4]*y+h[5])/d]};
}
async function loadModel(){
 if(session)return;
 msg('Chargement du modèle (20 Mo au premier lancement)…');
 const store=await caches.open('flechettes-modele');let r=await store.match('dart512.onnx');
 if(!r){const f=await fetch('dart512.onnx');if(!f.ok)throw new Error('dart512.onnx absent du dépôt');await store.put('dart512.onnx',f.clone());r=f}
 if(!window.ort)await new Promise((ok,ko)=>document.head.append(el('script','',{src:ORT+'ort.webgpu.min.js',crossOrigin:'anonymous',onload:ok,onerror:ko})));
 ort.env.wasm.wasmPaths=ORT;ort.env.wasm.numThreads=1;
 const data=await r.arrayBuffer();
 try{if(!navigator.gpu||localStorage.getItem('flechettes-cpu'))throw 0;session=await ort.InferenceSession.create(data,{executionProviders:['webgpu']});provider='GPU'}
 catch(e){session=await ort.InferenceSession.create(data,{executionProviders:['wasm']});provider='processeur'}
}
/* coordonnées en pixels de la vidéo / 1000 */
function grab(){g.fillStyle='#000';g.fillRect(0,0,1024,1024);const k=1024/view.side;g.drawImage(v,-(view.x-view.side/2)*k,-(view.y-view.side/2)*k,v.videoWidth*k,v.videoHeight*k)}
const toVideo=(x,y)=>[(view.x+(x-.5)*view.side)/1000,(view.y+(y-.5)*view.side)/1000];
const toCanvas=([x,y])=>[((x*1000-view.x)/view.side+.5)*1024,((y*1000-view.y)/view.side+.5)*1024];
let taps=null;
const inp=el('canvas','',{width:512,height:512}),ig=inp.getContext('2d',{willReadFrequently:true});
/* analyse une image 512 px : soit un extrait de la vue, soit la vue entière réduite */
async function detect(win){
 ig.drawImage(c,...(win?[win[0],win[1],512,512]:[0,0,1024,1024]),0,0,512,512);
 const d=ig.getImageData(0,0,512,512).data,N=262144,x=new Float32Array(3*N);
 for(let i=0;i<N;i++){x[i]=d[4*i];x[N+i]=d[4*i+1];x[2*N+i]=d[4*i+2]}
 const out=await session.run({image:new ort.Tensor('float32',x,[1,3,512,512])}),o={};for(const k in out)o[k]=out[k].data;return o;
}
/* vote de Hough puis accrochage sur la pointe (positions de 0 à 1 dans l'extrait) */
function readDarts(o){
 const B=128,acc=new Float32Array(B*B),vote=[],cl=v=>Math.max(0,Math.min(B-1,v*B|0));
 for(let i=0;i<o.dart_score.length&&o.dart_score[i]>=.5;i++){const bx=cl(o.dart_centre[2*i]),by=cl(o.dart_centre[2*i+1]);acc[by*B+bx]+=o.dart_score[i];vote.push({i,bx,by})}
 const tips=[];for(let i=0;i<o.tip_score.length;i++)if(o.tip_score[i]>=.3)tips.push([o.tip_xy[2*i],o.tip_xy[2*i+1]]);
 const darts=[];
 for(const p of vote.slice().sort((a,b)=>acc[b.by*B+b.bx]-acc[a.by*B+a.bx])){
  if(p.used)continue;const mine=vote.filter(q=>!q.used&&Math.abs(q.bx-p.bx)<=1&&Math.abs(q.by-p.by)<=1);if(mine.length<3)continue;
  let x=0,y=0,w=0;for(const q of mine){q.used=true;const k=o.dart_score[q.i];w+=k;x+=k*o.dart_tip[2*q.i];y+=k*o.dart_tip[2*q.i+1]}
  let d=[x/w,y/w],best=40/512,t=null;for(const u of tips){const e=dist(u,d);if(e<best){best=e;t=u}}
  darts.push({p:t||d,w})}
 return darts;
}
function centre(){view={x:v.videoWidth/2,y:v.videoHeight/2,side:Math.min(v.videoWidth,v.videoHeight)*[1,.8,.65,1.2][tries%4]}}
function calibrate(o){
 const src=[],dst=[];for(let i=0;i<40;i++)if(o.kp_conf[i]>.3){src.push(toVideo(o.kp_xy[2*i],o.kp_xy[2*i+1]));dst.push(BRD[i])}
 return fitBoard(src,dst);
}
function reframe(){
 const P=BRD.slice(0,20).map(p=>H.back(...p)),xs=P.map(p=>p[0]*1000),ys=P.map(p=>p[1]*1000),mid=a=>(Math.min(...a)+Math.max(...a))/2,len=a=>Math.max(...a)-Math.min(...a);
 view={x:mid(xs),y:mid(ys),side:1.35*Math.max(len(xs),len(ys))};
}
/* suivi des changements sur une vue réduite à 256 px */
let ref,empty,zone,area,retry=0,last=[];
function frame(){sg.drawImage(c,0,0,256,256);const d=sg.getImageData(0,0,256,256).data,o=new Uint8Array(65536);for(let i=0;i<65536;i++)o[i]=(d[4*i]*3+d[4*i+1]*6+d[4*i+2])/10;return o}
function diff(a,b){const m=new Uint8Array(65536);let n=0;for(let i=0;i<65536;i++)if(zone[i]&&Math.abs(a[i]-b[i])>26){m[i]=1;n++}return{m,n}}
function blob(m){
 let best=[];
 for(let i=0;i<65536;i++)if(m[i]){const q=[i];m[i]=0;for(let k=0;k<q.length;k++)for(let dx=-2;dx<=2;dx++)for(let dy=-2;dy<=2;dy++){const j=q[k]+dx+dy*256;if(m[j]){m[j]=0;q.push(j)}}if(q.length>best.length)best=q}
 if(best.length<20)return null;
 const xs=best.map(i=>i%256*4),ys=best.map(i=>(i>>8)*4);return{x0:Math.min(...xs),x1:Math.max(...xs),y0:Math.min(...ys),y1:Math.max(...ys)};
}
async function step(){
 const now=frame();
 if(!ref){ref=empty=now;msg('Prêt, lance tes fléchettes.');small2(true);return}
 const e=diff(now,empty).n;
 if(e<area*.002){ref=empty=now;retry=0;
  if(tracked.length){tracked=[];last=[];if(seen&&S){seen=0;while(!S.over)throwDart(0,0);if(S.winner===null)next()}msg('À toi de lancer.')}
  return}
 const a=diff(now,ref);
 if(a.n<area*.002){ref=now;return}
 if(a.n>area*.25){msg('Image très différente. Si le téléphone a bougé, touche la vignette puis Recalibrer.');return}
 if(e<diff(ref,empty).n){ref=now;return} // retrait en cours
 const b=blob(a.m);if(!b){ref=now;return}
 const clamp=v=>Math.max(0,Math.min(512,Math.round(v))),win=[clamp((b.x0+b.x1)/2-256),clamp((b.y0+b.y1)/2-256)],t=performance.now();
 const o=await detect(win);if(!S)return;
 /* parmi les fléchettes vues, la nouvelle : pointe dans la zone modifiée, pas déjà comptée */
 let pick=null,best=-1;
 for(const d of readDarts(o)){const x=win[0]+d.p[0]*512,y=win[1]+d.p[1]*512,mm=H.to(...toVideo(x/1024,y/1024));
  const gap=Math.hypot(Math.max(b.x0-x,0,x-b.x1),Math.max(b.y0-y,0,y-b.y1));
  if(gap<30&&Math.hypot(...mm)<215&&tracked.every(q=>dist(mm,q)>8)&&d.w-gap/10>best){best=d.w-gap/10;pick=mm}}
 $('cinfo').textContent=`Fléchette analysée en ${((performance.now()-t)/1000).toFixed(1)} s (${provider})`;
 if(pick){tracked.push(pick);last=tracked;ref=now;retry=0;if(!S.over){const s=score(pick);seen++;throwDart(s.v,s.m);msg(label(s.v,s.m))}}
 else if(++retry>2){retry=0;ref=now;msg('Fléchette non lue : touche la cible.')}
}
function moved(){
 const d=frame();let n=0;if(prev)for(let i=0;i<d.length;i++)if(Math.abs(d[i]-prev[i])>26)n++;
 prev=d;return n>65536*.006;
}
function setZone(){
 zone=new Uint8Array(65536);area=0;
 for(let y=0;y<256;y++)for(let x=0;x<256;x++)if(Math.hypot(...H.to(...toVideo(x/256,y/256)))<215){zone[y*256+x]=1;area++}
}
function draw(darts){
 if(!H)return;g.strokeStyle='#ffd166';g.lineWidth=2;
 for(const r of[16,99,107,162,170]){g.beginPath();for(let a=0;a<=72;a++){const p=toCanvas(H.back(r*Math.sin(a*Math.PI/36),r*Math.cos(a*Math.PI/36)));a?g.lineTo(...p):g.moveTo(...p)}g.stroke()}
 g.fillStyle='#4dabf7';g.font='bold 36px sans-serif';
 for(const p of darts){const q=toCanvas(H.back(...p)),s=score(p);g.beginPath();g.arc(...q,8,0,7);g.fill();g.fillText(label(s.v,s.m),q[0]+12,q[1]-10)}
}
function small2(on){box.style.cssText=on?'inset:auto 8px 90px auto;width:140px;padding:4px;border:2px solid #d0202e;border-radius:14px':'';for(const r of box.querySelectorAll('.row'))r.style.display=on?'none':''}
async function loop(id){
 if(id!==run)return;
 if(!S)return stop();
 try{
  if(v.videoWidth){
   if(!view)centre();grab();
   if(taps){g.fillStyle='#ff4b57';for(const p of taps){const q=toCanvas(p);g.beginPath();g.arc(...q,10,0,7);g.fill()}timer=setTimeout(loop,120,id);return}
   if(!H){
    const used=view,o=await detect();if(id!==run||!S||taps)return timer=setTimeout(loop,120,id);
    const h=used===view&&calibrate(o);
    if(h&&h.n>=16){H=h;reframe();grab();setZone();ref=null;prev=null;msg('Cible reconnue, ne bouge plus…');$('cinfo').textContent=`${h.n}/40 points de cible (${provider})`}
    else{tries++;view=null;
     let max=0;for(const q of o.kp_conf)max=Math.max(max,q);
     msg(tries>6?'Cible non reconnue : appuie sur « Placer à la main ».':'Recherche de la cible : cadre-la en entier.');
     $('cinfo').textContent=`v15 · ${h?h.n:0}/40 points · confiance ${max.toFixed(2)} · ${provider} · ${v.videoWidth}×${v.videoHeight}`;
     if(provider==='GPU'&&tries===3){msg('Le GPU ne répond pas correctement, passage sur le processeur…');try{localStorage.setItem('flechettes-cpu','1')}catch(e){}session=await ort.InferenceSession.create(await (await (await caches.open('flechettes-modele')).match('dart512.onnx')).arrayBuffer(),{executionProviders:['wasm']});provider='processeur';tries=0}}
   }else{
    if(!moved())await step();
    if(id!==run)return;
    draw(last);
   }
  }
 }catch(e){msg('Erreur : '+(e.message||e))}
 timer=setTimeout(loop,120,id);
}
function reset(){taps=null;view=H=prev=ref=null;tries=0;tracked=[];last=[];retry=0;seen=0;small2(false)}
async function start(){
 stop();const id=++run;reset();box.hidden=false;$('cinfo').textContent='';
 try{
  await loadModel();if(id!==run)return;
  msg('Ouverture de la caméra, cible vide…');
  const s=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment',width:{ideal:1920},height:{ideal:1080}}});
  if(id!==run)return s.getTracks().forEach(t=>t.stop());
  stream=s;v.srcObject=s;await v.play();msg('Recherche de la cible…');loop(id);
 }catch(e){msg('Démarrage impossible : '+(e.message||'autorise la caméra et vérifie la connexion.'))}
}
function stop(){run++;clearTimeout(timer);if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;box.hidden=true}
const HAND=['entre le 20 et le 1','entre le 6 et le 10','entre le 3 et le 19','entre le 11 et le 14'];
c.onclick=e=>{
 if(box.style.width)return small2(false);
 if(!taps)return;const r=c.getBoundingClientRect();taps.push(toVideo((e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height));
 if(taps.length<4)return msg('Puis le bord extérieur du double '+HAND[taps.length]+'.');
 const dst=[9,99,189,279].map(a=>[170*Math.sin(a*Math.PI/180),-170*Math.cos(a*Math.PI/180)]);
 H={to:lsq(taps,dst),back:lsq(dst,taps),n:4};taps=null;reframe();grab();setZone();ref=null;prev=null;msg('Cible placée, ne bouge plus…');
};
$('chand').onclick=()=>{if(!stream)return;reset();tries=0;centre();taps=[];msg('Cible vide. Touche le bord extérieur du double '+HAND[0]+'.')};
$('ccal').onclick=()=>{reset();msg('Cible vide. Recherche…')};
$('cquit').onclick=stop;
toggle.onclick=()=>stream?stop():start();
$('go').addEventListener('click',()=>{if($('saisie').value==='cam'&&S)start()});
['next','undo'].forEach(id=>$(id).addEventListener('click',()=>{seen=0}));
})();
