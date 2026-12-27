/* Caméra + modèle entraîné sur le téléphone. S'appuie sur S, throwDart(), next(), label() de index.html */
(()=>{
const el=(t,h,p={})=>{const d=document.createElement(t);d.innerHTML=h;return Object.assign(d,p)};
document.head.append(el('style',`#cam{position:fixed;inset:0;z-index:20;background:#0a0909;overflow:auto;padding:calc(env(safe-area-inset-top,0px) + 10px) 10px 20px;text-align:center}
#cam canvas{display:block;max-width:100%;max-height:60vh;margin:6px auto;border-radius:12px;touch-action:none}#cam .row button{flex:1;padding:11px 6px}#cam p{margin:4px 0}`));
const box=el('div',`<p id="cmsg"></p><p><small id="cinfo"></small></p><canvas id="ccv"></canvas><canvas id="czoom" width="480" height="480" hidden></canvas>
<div class="row" id="rlab" hidden><button id="cskip">Ignorer</button><button id="csave" class="go" disabled>Enregistrer</button></div>
<div class="row"><button id="ccal">Recalibrer</button><button id="ctrain">Entraîner</button></div>
<div class="row"><button id="cexp">Exporter</button><button id="cimp">Importer</button><button id="cquit">Fermer</button></div><input id="cfile" type="file" accept=".json" hidden>`,{id:'cam',hidden:true});
document.body.append(box);
const row=el('div','<label for="saisie">Saisie</label><select id="saisie"><option value="man">Manuelle</option><option value="cam">Automatique (caméra)</option></select>',{className:'row'});
const tab=el('div','<button id="ctab" style="flex:1">🧠 Modèle (apprentissage)</button>',{className:'row'});
$('go').parentElement.before(row);$('go').parentElement.after(tab);
const toggle=el('button','📷 Caméra');$('quit').before(toggle);

const TF='https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js',N=96,HM=24,MIN=150;
const c=$('ccv'),g=c.getContext('2d',{willReadFrequently:true}),z=$('czoom'),zg=z.getContext('2d'),v=el('video','',{muted:true,playsInline:true});
const pc=el('canvas','',{width:N,height:N}),pg=pc.getContext('2d',{willReadFrequently:true});
const zfull=el('canvas','',{width:480,height:480});
const STEPS=['entre le 20 et le 1','entre le 6 et le 10','entre le 3 et le 19','entre le 11 et le 14'];
const BRD=[9,99,189,279].map(a=>[170*Math.sin(a*Math.PI/180),-170*Math.cos(a*Math.PI/180)]);
let mode='train',stream,timer,run=0,W,H,pts=[],zone,area=0,prev,ref,empty,still=0,pend=null,seen=0,model,training=false,count=0;
const msg=t=>$('cmsg').textContent=t;

function homography(a,b){
 const M=[];a.forEach(([x,y],i)=>{const[u,w]=b[i];M.push([x,y,1,0,0,0,-u*x,-u*y,u],[0,0,0,x,y,1,-w*x,-w*y,w])});
 for(let i=0;i<8;i++){let m=i;for(let r=i+1;r<8;r++)if(Math.abs(M[r][i])>Math.abs(M[m][i]))m=r;[M[i],M[m]]=[M[m],M[i]];
  for(let r=0;r<8;r++)if(r!==i){const f=M[r][i]/M[i][i];for(let k=i;k<9;k++)M[r][k]-=f*M[i][k]}}
 const h=M.map((r,i)=>r[8]/r[i]);return(x,y)=>{const d=h[6]*x+h[7]*y+1;return[(h[0]*x+h[1]*y+h[2])/d,(h[3]*x+h[4]*y+h[5])/d]};
}
function score([X,Y]){
 const r=Math.hypot(X,Y);if(r<=7.15)return{v:25,m:2};if(r<=16.7)return{v:25,m:1};if(r>170)return{v:0,m:0};
 return{v:ORDER[Math.floor((Math.atan2(X,-Y)*180/Math.PI+369)%360/18)],m:r>=160?2:r>=97.4&&r<=107.4?3:1};
}
/* base d'exemples */
const db=new Promise((ok,ko)=>{const r=indexedDB.open('flechettes-ia',1);r.onupgradeneeded=()=>r.result.createObjectStore('s',{autoIncrement:true});r.onsuccess=()=>ok(r.result);r.onerror=ko});
const tx=async(m,f)=>{const t=(await db).transaction('s',m),r=f(t.objectStore('s'));return new Promise((ok,ko)=>{t.oncomplete=()=>ok(r.result);t.onerror=ko})};
const samples=()=>tx('readonly',s=>s.getAll());
async function info(){count=await tx('readonly',s=>s.count());let m='';try{m=localStorage.getItem('flechettes-ia-score')||''}catch(e){}
 $('cinfo').textContent=count+' fléchettes apprises'+(m?' · '+m:' · modèle pas encore entraîné')}

/* réseau créé de zéro : entrée = image + différence, sortie = carte de position de la pointe */
function loadTf(){return window.tf?Promise.resolve():new Promise((ok,ko)=>document.head.append(el('script','',{src:TF,crossOrigin:'anonymous',onload:ok,onerror:ko})))}
function build(){
 const m=tf.sequential(),conv=(filters,o={})=>m.add(tf.layers.conv2d({filters,kernelSize:3,padding:'same',activation:'relu',kernelInitializer:'heNormal',...o}));
 conv(16,{inputShape:[N,N,2],strides:2});conv(16);conv(32,{strides:2});conv(32);const up=()=>m.add(tf.layers.upSampling2d({size:[2,2]}));
 conv(48,{strides:2});conv(64,{strides:2});conv(64);up();conv(48);up();conv(32);
 m.add(tf.layers.conv2d({filters:1,kernelSize:1,padding:'same'}));m.add(tf.layers.flatten());return m;
}
async function getModel(){await loadTf();if(!model)try{model=await tf.loadLayersModel('indexeddb://flechette')}catch(e){}return model}
/* variante aléatoire d'un exemple : décalage, rotation, zoom, lumière */
function augment(s,x,o,on){
 const a=on?(Math.random()-.5)*.5:0,k=on?.85+Math.random()*.3:1,dx=on?(Math.random()-.5)*16:0,dy=on?(Math.random()-.5)*16:0,gain=on?.75+Math.random()*.5:1,bias=on?(Math.random()-.5)*.15:0;
 const co=Math.cos(a)*k,si=Math.sin(a)*k,h=N/2;
 for(let y=0;y<N;y++)for(let u=0;u<N;u++){const X=u-h-dx,Y=y-h-dy,sx=Math.round((co*X+si*Y)/(k*k)+h),sy=Math.round((co*Y-si*X)/(k*k)+h),i=o+(y*N+u)*2;
  if(sx>=0&&sy>=0&&sx<N&&sy<N){const j=(sy*N+sx)*2;x[i]=s.img[j]/255*gain+bias;x[i+1]=(s.img[j+1]-128)/128*gain}}
 const X=s.tx*N-h,Y=s.ty*N-h;return[(co*X-si*Y+h+dx)/4,(si*X+co*Y+h+dy)/4];
}
function batch(list,on){
 const x=new Float32Array(list.length*N*N*2),y=new Float32Array(list.length*HM*HM);
 list.forEach((s,b)=>{const[px,py]=augment(s,x,b*N*N*2,on);let sum=0;const o=b*HM*HM;
  for(let j=0;j<HM;j++)for(let i=0;i<HM;i++)sum+=y[o+j*HM+i]=Math.exp(-((i+.5-px)**2+(j+.5-py)**2)/1.5)+1e-12;
  for(let i=0;i<HM*HM;i++)y[o+i]/=sum});
 return[tf.tensor4d(x,[list.length,N,N,2]),tf.tensor2d(y,[list.length,HM*HM])];
}
function decode(p,o){
 let best=o;for(let i=o;i<o+HM*HM;i++)if(p[i]>p[best])best=i;
 const bx=(best-o)%HM,by=(best-o)/HM|0;let sx=0,sy=0,s=0;
 for(let j=Math.max(0,by-2);j<=Math.min(HM-1,by+2);j++)for(let i=Math.max(0,bx-2);i<=Math.min(HM-1,bx+2);i++){const q=p[o+j*HM+i];s+=q;sx+=q*(i+.5);sy+=q*(j+.5)}
 return{tx:sx/s/HM,ty:sy/s/HM,sure:s};
}
const predict=list=>tf.tidy(()=>{const[x]=batch(list,false),p=tf.softmax(model.predict(x)).dataSync();return list.map((_,i)=>decode(p,i*HM*HM))});
const board=(s,tx,ty)=>homography(s.cal,BRD)(s.box.x+tx*s.box.side,s.box.y+ty*s.box.side);
async function train(){
 if(training)return;const all=await samples();if(all.length<40)return msg('Il faut au moins 40 fléchettes avant un premier entraînement.');
 training=true;let lock;
 try{lock=await navigator.wakeLock.request('screen')}catch(e){}
 try{
  msg('Préparation…');await getModel();model=model||build();
  const val=all.filter((_,i)=>i%5===4),tr=all.filter((_,i)=>i%5!==4),opt=tf.train.adam(.001);
  model.compile({optimizer:opt,loss:(y,p)=>tf.losses.softmaxCrossEntropy(y,p)});
  const EPOCHS=80;
  for(let e=0;e<EPOCHS&&training;e++){
   if(e===55)opt.learningRate=.0002;
   tf.util.shuffle(tr);let loss=0,n=0;
   for(let i=0;i<tr.length;i+=16){const[x,y]=batch(tr.slice(i,i+16),true);loss+=await model.trainOnBatch(x,y);n++;x.dispose();y.dispose();await tf.nextFrame()}
   msg(`Apprentissage ${e+1}/${EPOCHS} · erreur ${(loss/n).toFixed(2)} · laisse l’écran allumé`);
  }
  await model.save('indexeddb://flechette');
  /* mesure sur des fléchettes jamais utilisées pour apprendre */
  const errs=[];let good=0;
  for(let i=0;i<val.length;i+=32){const part=val.slice(i,i+32);predict(part).forEach((p,k)=>{const s=part[k],a=board(s,p.tx,p.ty),b=board(s,s.tx,s.ty),A=score(a),B=score(b);errs.push(Math.hypot(a[0]-b[0],a[1]-b[1]));if(A.v===B.v&&A.m===B.m)good++})}
  errs.sort((a,b)=>a-b);
  const res=`${Math.round(good/val.length*100)} % de scores justes sur ${val.length} tests, écart médian ${errs[errs.length>>1].toFixed(1)} mm`;
  try{localStorage.setItem('flechettes-ia-score',res)}catch(e){}
  msg('Entraînement terminé : '+res+'.');await info();
 }catch(e){msg('Entraînement impossible : '+(e.message||e))}
 training=false;if(lock)lock.release();
}

/* analyse d'image */
function frame(){const d=g.getImageData(0,0,W,H).data,o=new Uint8Array(W*H);for(let i=0;i<o.length;i++)o[i]=(d[4*i]*3+d[4*i+1]*6+d[4*i+2])/10;return o}
function diff(a,b){const m=new Uint8Array(a.length);let n=0;for(let i=0;i<a.length;i++)if(zone[i]&&Math.abs(a[i]-b[i])>25){m[i]=1;n++}return{m,n}}
/* découpe carrée autour de la zone qui a changé */
function patch(m,now,before){
 let best=[];
 for(let i=0;i<m.length;i++)if(m[i]){const q=[i];m[i]=0;for(let k=0;k<q.length;k++)for(let dx=-3;dx<=3;dx++)for(let dy=-3;dy<=3;dy++){const j=q[k]+dx+dy*W;if(m[j]){m[j]=0;q.push(j)}}if(q.length>best.length)best=q}
 if(best.length<60)return null;
 let x0=W,x1=0,y0=H,y1=0;for(const i of best){const x=i%W,y=i/W|0;x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y)}
 const side=Math.max(160,1.3*Math.max(x1-x0,y1-y0)),b={x:(x0+x1-side)/2,y:(y0+y1-side)/2,side};
 const img=new Uint8Array(N*N*2);
 for(let j=0;j<N;j++)for(let i=0;i<N;i++){const x=Math.round(b.x+(i+.5)*side/N),y=Math.round(b.y+(j+.5)*side/N);
  if(x>=0&&y>=0&&x<W&&y<H){const p=y*W+x,k=(j*N+i)*2;img[k]=now[p];img[k+1]=Math.max(0,Math.min(255,128+now[p]-before[p]))}else img[(j*N+i)*2+1]=128}
 return{img,box:b,cal:pts.map(p=>p.slice())};
}
function zoom(){
 zg.drawImage(zfull,0,0);
 if(pend.tx!=null){zg.strokeStyle='#ff4b57';zg.lineWidth=2;const x=pend.tx*480,y=pend.ty*480;zg.beginPath();zg.arc(x,y,9,0,7);zg.moveTo(x-18,y);zg.lineTo(x+18,y);zg.moveTo(x,y-18);zg.lineTo(x,y+18);zg.stroke()}
}
function labelUI(on){$('czoom').hidden=$('rlab').hidden=!on;c.hidden=on;$('csave').disabled=true;if(!on)pend=null}
async function analyse(now){
 const a=diff(now,ref),e=diff(now,empty);
 if(e.n<area*.0012){ref=empty=now;
  if(mode==='play'&&seen&&S){seen=0;while(!S.over)throwDart(0,0);if(S.winner===null)next()}
  return}
 if(a.n<area*.0012){ref=now;return}
 if(a.n>area*.15||e.n<diff(ref,empty).n){return}
 const p=patch(a.m,now,ref);ref=now;if(!p)return;
 if(mode==='train'){pend=p;const k=v.videoWidth/W;zfull.getContext('2d').drawImage(v,p.box.x*k,p.box.y*k,p.box.side*k,p.box.side*k,0,0,480,480);labelUI(true);zoom();msg('Touche précisément la POINTE de la fléchette.')}
 else if(!S.over){const[q]=predict([p]),s=score(board(p,q.tx,q.ty));seen++;throwDart(s.v,s.m);msg(label(s.v,s.m)+(q.sure<.6?' : incertain, vérifie':''))}
}
function setZone(){
 const to=homography(pts,BRD);zone=new Uint8Array(W*H);area=0;
 for(let y=3;y<H-3;y++)for(let x=3;x<W-3;x++)if(Math.hypot(...to(x,y))<230){zone[y*W+x]=1;area++}
 ref=empty=null;still=0;prev=new Uint8Array(W*H);
}
function calibrate(){pts=[];zone=null;labelUI(false);try{localStorage.removeItem('flechettes-cal')}catch(e){}msg('Cible VIDE. Touche le bord extérieur du double '+STEPS[0]+'.')}
async function loop(id){
 if(id!==run)return;
 if(mode==='play'&&!S)return stop();
 try{
  if(v.videoWidth&&!pend&&!training){
   const k=960/Math.max(v.videoWidth,v.videoHeight),w=Math.round(v.videoWidth*k),h=Math.round(v.videoHeight*k);
   if(w!==W||h!==H){W=c.width=w;H=c.height=h;let old;try{old=JSON.parse(localStorage.getItem('flechettes-cal'))}catch(e){}
    if(old&&old.W===W&&old.H===H){pts=old.pts;setZone();msg('Calibration reprise. Cible vide, ne bouge plus…')}else calibrate()}
   g.drawImage(v,0,0,W,H);
   if(zone){const now=frame(),moving=diff(now,prev).n>area*.002;prev=now;still=moving?0:still+1;
    if(still===4){if(!ref){ref=empty=now;msg(mode==='train'?'Prêt : lance une fléchette.':'Caméra prête.')}else await analyse(now)}}
   g.fillStyle='#ff4b57';for(const p of pts){g.beginPath();g.arc(...p,6,0,7);g.fill()}
   if(zone){const back=homography(BRD,pts);g.strokeStyle='#ffd166';g.lineWidth=1;for(const r of[16,99,107,162,170]){g.beginPath();for(let a=0;a<=72;a++){const p=back(r*Math.sin(a*Math.PI/36),r*Math.cos(a*Math.PI/36));a?g.lineTo(...p):g.moveTo(...p)}g.stroke()}}
  }
 }catch(e){msg('Erreur : '+(e.message||e))}
 timer=setTimeout(loop,150,id);
}
async function start(m){
 stop();mode=m;const id=++run;box.hidden=false;W=H=0;seen=0;labelUI(false);$('ctrain').hidden=$('cexp').hidden=$('cimp').hidden=m==='play';
 await info();
 try{
  if(m==='play'&&!(await getModel()&&count>=MIN))return msg(`Modèle pas prêt : enregistre au moins ${MIN} fléchettes puis entraîne-le dans l’onglet Modèle.`);
  msg('Ouverture de la caméra…');
  const s=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment',width:{ideal:1920},height:{ideal:1080}}});
  if(id!==run)return s.getTracks().forEach(t=>t.stop());
  stream=s;v.srcObject=s;await v.play();loop(id);
 }catch(e){msg('Caméra ou bibliothèque indisponible. Vérifie l’autorisation et la connexion.')}
}
function stop(){run++;training=false;clearTimeout(timer);if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;box.hidden=true}
const at=(e,el,w,h)=>{const r=el.getBoundingClientRect();return[(e.clientX-r.left)*w/r.width,(e.clientY-r.top)*h/r.height]};
c.onclick=e=>{
 if(!stream||zone||pts.length>3)return;pts.push(at(e,c,W,H));
 if(pts.length<4)return msg('Puis '+STEPS[pts.length]+'.');
 setZone();try{localStorage.setItem('flechettes-cal',JSON.stringify({W,H,pts}))}catch(e){}
 msg('Vérifie les cercles jaunes (sinon Recalibrer). Ne bouge plus…');
};
z.onclick=e=>{if(!pend)return;const[x,y]=at(e,z,1,1);pend.tx=x;pend.ty=y;zoom();const s=score(board(pend,x,y));msg('Score : '+label(s.v,s.m)+'. Ajuste la croix ou enregistre.');$('csave').disabled=false};
$('csave').onclick=async()=>{const s=pend;labelUI(false);still=0;await tx('readwrite',o=>o.add(s));await info();msg('Enregistré. Fléchette suivante, ou retire les fléchettes.')};
$('cskip').onclick=()=>{labelUI(false);still=0;msg('Ignoré.')};
$('ccal').onclick=calibrate;$('ctrain').onclick=train;$('cquit').onclick=stop;
$('cexp').onclick=async()=>{const d=(await samples()).map(s=>({...s,img:btoa(String.fromCharCode(...s.img))}));
 el('a','',{href:URL.createObjectURL(new Blob([JSON.stringify(d)])),download:'exemples-flechettes.json'}).click()};
$('cimp').onclick=()=>$('cfile').click();
$('cfile').onchange=async()=>{try{for(const s of JSON.parse(await $('cfile').files[0].text())){s.img=Uint8Array.from(atob(s.img),q=>q.charCodeAt(0));await tx('readwrite',o=>o.add(s))}msg('Exemples importés.')}catch(e){msg('Fichier illisible.')}info()};
$('ctab').onclick=()=>start('train');
toggle.onclick=()=>start('play');
$('go').addEventListener('click',()=>{if($('saisie').value==='cam'&&S)start('play')});
['next','undo'].forEach(id=>$(id).addEventListener('click',()=>{seen=0}));
/* en match, la page se réduit en vignette */
new MutationObserver(()=>{const mini=mode==='play'&&$('cmsg').textContent==='Caméra prête.';if(mini)small(true)}).observe($('cmsg'),{childList:true});
function small(on){box.style.cssText=on?'inset:auto 8px 90px auto;width:130px;padding:4px;border:2px solid #d0202e;border-radius:14px':'';for(const r of box.querySelectorAll('.row'))r.style.display=on?'none':''}
box.addEventListener('click',e=>{if(e.target===c&&box.style.width)small(false)},true);
['ctab','go'].forEach(id=>$(id).addEventListener('click',()=>small(false)));
})();
