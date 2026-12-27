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
const box=el('div',`<p id="cmsg"></p><canvas id="ccv"></canvas><div class="row"><button id="credo">Refaire les repères</button><button id="cok" class="go">Valider</button></div><div class="row"><button id="cman">Passer en saisie manuelle</button></div>`);
box.id='cam';box.hidden=true;document.body.append(box);
const row=el('div',`<label for="saisie">Saisie</label><select id="saisie"><option value="man">Manuelle (cible cliquable)</option><option value="cam">Automatique (caméra)</option></select>`);
row.className='row';$('go').parentElement.before(row);
try{$('saisie').value=localStorage.getItem('flechettes-saisie')||'man'}catch(e){}
$('saisie').onchange=()=>{try{localStorage.setItem('flechettes-saisie',$('saisie').value)}catch(e){}};
const toggle=el('button','📷 Caméra');$('quit').before(toggle);

const c=$('ccv'),g=c.getContext('2d',{willReadFrequently:true}),v=document.createElement('video');v.muted=true;v.playsInline=true;
const STEPS=['entre le 20 et le 1 (en haut)','entre le 6 et le 10 (à droite)','entre le 3 et le 19 (en bas)','entre le 11 et le 14 (à gauche)'];
const MM=[9,99,189,279].map(a=>[170*Math.sin(a*Math.PI/180),-170*Math.cos(a*Math.PI/180)]);
let stream,timer,starting=false,W,H,pts=[],toBoard,toImg,zone,prev,ref,empty,still=0,seen=0,tips=[],valid=false;
const msg=t=>$('cmsg').textContent=t;

function homography(a,b){
 const M=[];a.forEach(([x,y],i)=>{const[u,w]=b[i];M.push([x,y,1,0,0,0,-u*x,-u*y,u],[0,0,0,x,y,1,-w*x,-w*y,w])});
 for(let i=0;i<8;i++){let m=i;for(let r=i+1;r<8;r++)if(Math.abs(M[r][i])>Math.abs(M[m][i]))m=r;[M[i],M[m]]=[M[m],M[i]];
  for(let r=0;r<8;r++)if(r!==i){const f=M[r][i]/M[i][i];for(let k=i;k<9;k++)M[r][k]-=f*M[i][k]}}
 const h=M.map((r,i)=>r[8]/r[i]);
 return(x,y)=>{const d=h[6]*x+h[7]*y+1;return[(h[0]*x+h[1]*y+h[2])/d,(h[3]*x+h[4]*y+h[5])/d]};
}
function scoreAt(x,y){
 const[X,Y]=toBoard(x,y),r=Math.hypot(X,Y);
 if(r<=6.4)return[25,2];if(r<=16)return[25,1];if(r>170)return[0,0];
 const a=(Math.atan2(X,-Y)*180/Math.PI+369)%360;
 return[ORDER[Math.floor(a/18)],r>=162?2:r>=99&&r<=107?3:1];
}
function gray(){
 const d=g.getImageData(0,0,W,H).data,o=new Uint8Array(W*H);
 for(let i=0;i<o.length;i++)o[i]=(d[4*i]*3+d[4*i+1]*6+d[4*i+2])/10;
 return o;
}
function diff(a,b){const m=new Uint8Array(a.length);let n=0;for(let i=0;i<a.length;i++)if(zone[i]&&Math.abs(a[i]-b[i])>28){m[i]=1;n++}return{m,n}}
function findTip(m){
 let best=[];
 for(let i=0;i<m.length;i++)if(m[i]){const q=[i];m[i]=0;for(let k=0;k<q.length;k++)for(let dx=-2;dx<=2;dx++)for(let dy=-2;dy<=2;dy++){const j=q[k]+dx+dy*W;if(m[j]){m[j]=0;q.push(j)}}
  if(q.length>best.length)best=q}
 if(best.length<40)return null;
 const P=best.map(i=>[i%W,i/W|0]);let mx=0,my=0;P.forEach(p=>{mx+=p[0];my+=p[1]});mx/=P.length;my/=P.length;
 let xx=0,yy=0,xy=0;P.forEach(([x,y])=>{xx+=(x-mx)**2;yy+=(y-my)**2;xy+=(x-mx)*(y-my)});
 const t=Math.atan2(2*xy,xx-yy)/2,ux=Math.cos(t),uy=Math.sin(t);
 const Q=P.map(([x,y])=>({x,y,a:(x-mx)*ux+(y-my)*uy,w:Math.abs((y-my)*ux-(x-mx)*uy)})).sort((p,q)=>p.a-q.a);
 const k=Math.max(5,Q.length/5|0),wid=s=>s.reduce((t,p)=>t+p.w,0);
 const end=wid(Q.slice(0,k))<wid(Q.slice(-k))?Q.slice(0,4):Q.slice(-4); // pointe = extrémité la plus fine
 return[end.reduce((s,p)=>s+p.x,0)/4,end.reduce((s,p)=>s+p.y,0)/4];
}
function analyse(now){
 const a=diff(now,ref),e=diff(now,empty),area=zone.area;
 if(e.n<area*.0012){ // cible de nouveau vide
  ref=empty=now;tips=[];
  if(seen){seen=0;while(!S.over)throwDart(0,0);if(S.winner===null)next()}
  return}
 if(a.n<area*.0015){ref=now;return}
 if(a.n>area*.12)return; // main ou joueur devant la cible
 if(e.n<diff(ref,empty).n){ref=now;return} // retrait en cours
 const tip=findTip(a.m);ref=now;
 if(tip&&!S.over){tips.push(tip);seen++;throwDart(...scoreAt(...tip))}
}
function reset(){pts=[];toBoard=toImg=ref=null;valid=false;tips=[];seen=0;$('cok').disabled=true;box.classList.remove('mini');msg('Cible vide. Touche le bord extérieur du double, '+STEPS[0]+'.')}
function loop(){
 if(!S){stop();return}
 if(v.videoWidth){
  const k=640/Math.max(v.videoWidth,v.videoHeight),w=Math.round(v.videoWidth*k),h=Math.round(v.videoHeight*k);
  if(w!==W||h!==H){W=c.width=w;H=c.height=h;reset()} // démarrage ou rotation du téléphone
  g.drawImage(v,0,0,W,H);
  if(valid){const now=gray(),moving=diff(now,prev).n>zone.area*.002;prev=now;still=moving?0:still+1;
   if(still===4){if(!ref){ref=empty=now;msg('Caméra prête')}else analyse(now)}}
  g.strokeStyle='#ffd166';g.lineWidth=1;
  if(toImg)for(const r of[16,99,107,162,170]){g.beginPath();for(let a=0;a<=72;a++){const p=toImg(r*Math.sin(a*Math.PI/36),r*Math.cos(a*Math.PI/36));a?g.lineTo(...p):g.moveTo(...p)}g.stroke()}
  g.fillStyle='#ff4b57';for(const p of valid?tips:pts){g.beginPath();g.arc(p[0],p[1],6,0,7);g.fill()}
 }
 timer=setTimeout(loop,120);
}
async function start(){
 if(stream||starting){box.hidden=false;return}
 starting=true;box.hidden=false;msg('Ouverture de la caméra…');
 try{stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment',width:{ideal:1280}}});v.srcObject=stream;await v.play();W=H=0;loop()}
 catch(e){stop(false);box.hidden=false;box.classList.remove('mini');msg('Caméra indisponible. Ouvre l’application en https et autorise la caméra.')}
 starting=false;
}
function stop(){clearTimeout(timer);if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;box.hidden=true}
c.onpointerdown=ev=>{
 if(box.classList.contains('mini')){box.classList.remove('mini');return}
 if(!stream||pts.length>3)return;
 const r=c.getBoundingClientRect();pts.push([(ev.clientX-r.left)*W/r.width,(ev.clientY-r.top)*H/r.height]);
 if(pts.length<4)return msg('Puis '+STEPS[pts.length]+'.');
 toImg=homography(MM,pts);toBoard=homography(pts,MM);
 zone=new Uint8Array(W*H);zone.area=0;
 for(let y=2;y<H-2;y++)for(let x=2;x<W-2;x++)if(Math.hypot(...toBoard(x,y))<230){zone[y*W+x]=1;zone.area++}
 $('cok').disabled=false;msg('Les cercles jaunes doivent suivre les anneaux. Sinon, refais les repères.');
};
$('cok').onclick=()=>{if(!toBoard)return;if(!valid){valid=true;ref=null;still=0;prev=new Uint8Array(W*H);msg('Ne bouge plus…')}box.classList.add('mini')};
$('credo').onclick=reset;
$('cman').onclick=()=>stop();
toggle.onclick=()=>stream?stop():start();
$('go').addEventListener('click',()=>{if($('saisie').value==='cam'&&S)start()});
['next','undo'].forEach(id=>$(id).addEventListener('click',()=>{seen=0}));
})();
