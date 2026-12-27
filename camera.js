/* Saisie automatique par caméra : s'appuie sur S, throwDart() et next() de index.html */
(()=>{
const el=(t,h)=>{const d=document.createElement(t);d.innerHTML=h;return d};
document.head.append(el('style',`
#cam{position:fixed;inset:0;z-index:20;background:#0a0909;overflow:auto;padding:calc(env(safe-area-inset-top,0px) + 12px) 12px 12px;text-align:center}
#cam canvas{display:block;max-width:100%;max-height:65vh;margin:8px auto;touch-action:none;border-radius:12px}
#cam p{margin:4px 0;font-weight:700}
#cam .row button{flex:1}
#cam.mini{inset:auto 8px calc(env(safe-area-inset-bottom,0px) + 90px) auto;width:120px;padding:4px;border:2px solid #d0202e;border-radius:14px}
#cam.mini canvas{margin:0;max-height:160px}
#cam.mini .row{display:none}
#cam.mini p{font-size:12px}`));
const box=el('div',`<p id="cmsg"></p><canvas id="ccv" width="800" height="800"></canvas><div class="row"><button id="cok" class="go">Valider</button></div><div class="row"><button id="cfile">Charger le modèle</button><button id="cman">Saisie manuelle</button></div><input id="cinput" type="file" accept=".onnx" hidden><p><small>Modèle Dart Sense © Ben Willshaw, CC BY-NC 4.0</small></p>`);
box.id='cam';box.hidden=true;document.body.append(box);
const row=el('div',`<label for="saisie">Saisie</label><select id="saisie"><option value="man">Manuelle (cible cliquable)</option><option value="cam">Automatique (caméra)</option></select>`);
row.className='row';$('go').parentElement.before(row);
try{$('saisie').value=localStorage.getItem('flechettes-saisie')||'man'}catch(e){}
$('saisie').onchange=()=>{try{localStorage.setItem('flechettes-saisie',$('saisie').value)}catch(e){}};
const toggle=el('button','📷 Caméra');$('quit').before(toggle);


const ORT='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/', STORE='flechettes-modele', KEYM='modele.onnx';
const c=$('ccv'),g=c.getContext('2d',{willReadFrequently:true}),v=document.createElement('video');v.muted=true;v.playsInline=true;
const small=document.createElement('canvas');small.width=small.height=160;const sg=small.getContext('2d',{willReadFrequently:true});
/* angle (degrés, sens horaire depuis le haut) des repères détectés par le modèle */
const CAL={0:351,1:171,2:261,3:81,5:297,6:117};
let session,stream,timer,run=0,H=null,shown=[],tracked=[],pending=[],empties=0,seen=0,prev,valid=false;
const msg=t=>$('cmsg').textContent=t;

async function loadModel(){
 if(session)return true;
 msg('Chargement du modèle (12 Mo au premier lancement)…');
 const store=await caches.open(STORE);let r=await store.match(KEYM);
 if(!r){const f=await fetch('modele-flechettes.onnx');
  if(!f.ok){msg('Modèle introuvable : vérifie que modele-flechettes.onnx est bien sur GitHub.');return false}
  await store.put(KEYM,f.clone());r=f}
 if(!window.ort)await new Promise((ok,ko)=>{const t=document.createElement('script');t.src=ORT+'ort.webgpu.min.js';t.crossOrigin='anonymous';t.onload=ok;t.onerror=ko;document.head.append(t)});
 ort.env.wasm.wasmPaths=ORT;ort.env.wasm.numThreads=1;
 const data=await r.arrayBuffer();
 try{session=await ort.InferenceSession.create(data,{executionProviders:['webgpu','wasm']})}
 catch(e){session=await ort.InferenceSession.create(data,{executionProviders:['wasm']})}
 return true;
}
async function detect(){
 const d=g.getImageData(0,0,800,800).data,N=640000,x=new Float32Array(3*N);
 for(let i=0;i<N;i++){x[i]=d[4*i]/255;x[N+i]=d[4*i+1]/255;x[2*N+i]=d[4*i+2]/255}
 const out=Object.values(await session.run({[session.inputNames[0]]:new ort.Tensor('float32',x,[1,3,800,800])}))[0];
 const o=out.data,n=out.dims[2],nc=out.dims[1]-4,found=[];
 for(let i=0;i<n;i++){let s=0,k=0;for(let j=0;j<nc;j++){const q=o[(4+j)*n+i];if(q>s){s=q;k=j}}
  if(s>(k===4?.3:.6))found.push({k,s,x:o[i],y:o[n+i]})}
 found.sort((a,b)=>b.s-a.s);
 const keep=[];for(const f of found)if(keep.every(q=>q.k!==f.k||(f.k===4&&Math.hypot(q.x-f.x,q.y-f.y)>8)))keep.push(f);
 return keep;
}
/* homographie aux moindres carrés (4 à 6 repères) */
function homography(a,b){
 const M=Array.from({length:8},()=>Array(9).fill(0));
 a.forEach(([x,y],i)=>{const[u,w]=b[i];for(const[r,t]of[[[x,y,1,0,0,0,-u*x,-u*y],u],[[0,0,0,x,y,1,-w*x,-w*y],w]])for(let p=0;p<8;p++){for(let q=0;q<8;q++)M[p][q]+=r[p]*r[q];M[p][8]+=r[p]*t}});
 for(let i=0;i<8;i++){let m=i;for(let r=i+1;r<8;r++)if(Math.abs(M[r][i])>Math.abs(M[m][i]))m=r;[M[i],M[m]]=[M[m],M[i]];
  for(let r=0;r<8;r++)if(r!==i){const f=M[r][i]/M[i][i];for(let k=i;k<9;k++)M[r][k]-=f*M[i][k]}}
 const h=M.map((r,i)=>r[8]/r[i]);
 return(x,y)=>{const d=h[6]*x+h[7]*y+1;return[(h[0]*x+h[1]*y+h[2])/d,(h[3]*x+h[4]*y+h[5])/d]};
}
/* coordonnées : image / 800, cible en rayons de 170 mm */
function calibrate(found){
 const cal=found.filter(f=>f.k!==4);if(cal.length<4)return false;
 const img=cal.map(f=>[f.x/800,f.y/800]),brd=cal.map(f=>{const a=CAL[f.k]*Math.PI/180;return[Math.sin(a),-Math.cos(a)]});
 H={to:homography(img,brd),back:homography(brd,img)};return true;
}
function scoreAt([X,Y]){
 const r=Math.hypot(X,Y)*170,a=(Math.atan2(X,-Y)*180/Math.PI+369)%360;
 const ringGap=Math.min(...[7.15,16.7,97.4,107.4,160,170].map(e=>Math.abs(r-e)));
 const wireGap=r>16.7&&r<170?Math.min(a%18,18-a%18)*Math.PI/180*r:99;
 const near=Math.min(ringGap,wireGap)<2;
 if(r<=7.15)return{v:25,m:2,near};if(r<=16.7)return{v:25,m:1,near};if(r>170)return{v:0,m:0,near};
 return{v:ORDER[Math.floor(a/18)],m:r>=160?2:r>=97.4&&r<=107.4?3:1,near};
}
const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1])*170;
function update(darts){
 if(!darts.length){
  pending=[];
  if(tracked.length&&++empties>=2){tracked=[];if(seen){seen=0;while(!S.over)throwDart(0,0);if(S.winner===null)next()}}
  return}
 empties=0;
 const fresh=darts.filter(p=>tracked.every(q=>dist(p,q)>10));
 // une fléchette n'est comptée qu'après deux images concordantes
 for(const p of fresh)if(pending.some(q=>dist(p,q)<6)){
  tracked.push(p);
  if(!S.over){const s=scoreAt(p);seen++;throwDart(s.v,s.m);msg(label(s.v,s.m)+(s.near?' : près du fil, vérifie':''))}
 }
 pending=fresh.filter(p=>!tracked.includes(p));
}
function moved(){
 sg.drawImage(c,0,0,160,160);const d=sg.getImageData(0,0,160,160).data;let n=0;
 if(prev)for(let i=0;i<d.length;i+=4)if(Math.abs(d[i+1]-prev[i+1])>30)n++;
 const first=!prev;prev=d;return first||n>160*160*.015;
}
function grab(){const s=Math.min(v.videoWidth,v.videoHeight);g.drawImage(v,(v.videoWidth-s)/2,(v.videoHeight-s)/2,s,s,0,0,800,800)}
function draw(){
 if(!H)return;g.strokeStyle='#ffd166';g.lineWidth=2;
 for(const mm of[16,99,107,162,170]){g.beginPath();for(let a=0;a<=72;a++){const[x,y]=H.back(mm/170*Math.sin(a*Math.PI/36),mm/170*Math.cos(a*Math.PI/36));a?g.lineTo(x*800,y*800):g.moveTo(x*800,y*800)}g.stroke()}
 g.fillStyle='#ff4b57';g.font='bold 30px sans-serif';
 for(const p of shown){const[x,y]=H.back(...p),s=scoreAt(p);g.beginPath();g.arc(x*800,y*800,6,0,7);g.fill();g.fillText(label(s.v,s.m),x*800+10,y*800-8)}
}
async function loop(id){
 if(id!==run)return;
 if(!S){stop();return}
 try{
  if(v.videoWidth){
   grab();
   if(!moved()){
    const turn=()=>S&&S.id+':'+S.leg+':'+S.cur+':'+S.darts.length,before=turn();
    const found=await detect();
    if(id!==run||!S)return;
    const ok=calibrate(found);
    shown=H?found.filter(f=>f.k===4).map(f=>H.to(f.x/800,f.y/800)).filter(p=>Math.hypot(...p)<1.3):[];
    if(!ok){if(!valid)msg('Repères introuvables : cadre toute la cible au centre, avec plus de lumière.')}
    else if(!valid){$('cok').disabled=false;msg('Cible reconnue. Vérifie les cercles jaunes puis valide.')}
    else if(before===turn())update(shown.slice());
    draw();
   }
  }
 }catch(e){msg('Erreur d’analyse : '+(e.message||e))}
 timer=setTimeout(loop,250,id);
}
async function start(){
 box.hidden=false;if(stream)return;
 const id=++run;valid=false;H=null;prev=null;tracked=[];pending=[];seen=0;box.classList.remove('mini');$('cok').disabled=true;
 try{
  if(!await loadModel()||id!==run)return;
  msg('Ouverture de la caméra…');
  const s=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment',width:{ideal:1920},height:{ideal:1080}}});
  if(id!==run){s.getTracks().forEach(t=>t.stop());return}
  stream=s;v.srcObject=s;await v.play();msg('Recherche de la cible…');loop(id);
 }catch(e){msg('Impossible de démarrer : autorise la caméra et vérifie la connexion au premier lancement.')}
}
function stop(){run++;clearTimeout(timer);if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;box.hidden=true}
c.onclick=()=>box.classList.remove('mini');
$('cok').onclick=()=>{valid=true;box.classList.add('mini');msg('Caméra prête')};
$('cfile').onclick=()=>$('cinput').click();
$('cinput').onchange=async()=>{const f=$('cinput').files[0];if(!f)return;stop();await (await caches.open(STORE)).put(KEYM,new Response(f));session=null;start()};
$('cman').onclick=stop;
toggle.onclick=()=>stream?stop():start();
$('go').addEventListener('click',()=>{if($('saisie').value==='cam'&&S)start()});
['next','undo'].forEach(id=>$(id).addEventListener('click',()=>{seen=0;pending=[]}));
})();
