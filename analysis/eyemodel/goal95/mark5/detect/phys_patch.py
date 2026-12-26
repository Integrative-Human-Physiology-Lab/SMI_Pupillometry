import re
s=open("page.html",encoding="utf8").read()
def r(a,b,n=1):
    global s;assert s.count(a)==n,(a[:80],s.count(a));s=s.replace(a,b)
r('<div id="ly"></div>','<div id="ly"></div><canvas id="c1" width="480" height="540"></canvas>');r('<div id="ly2"></div>','<div id="ly2"></div><canvas id="c2" width="480" height="540"></canvas>')
r(".in img,.in svg{",".in img,.in svg,.in canvas{")
r('<div class="r" id="lp">','<label style="display:flex;gap:9px;align-items:center"><input type="checkbox" id="ph" style="width:18px;height:18px"> Real shadow: dark and soft (J)</label><div id="px" class="pl" style="display:none;flex-direction:column;gap:8px"><label>Lash thickness <b id="hvw"></b><input id="hw" type="range" min=".04" max=".8" step=".02" value=".12"></label><label>Lamp size <b id="hvz"></b><input id="hz" type="range" min=".5" max="5" step=".1" value="1.5"></label><label>Light from all around <b id="hva"></b><input id="ha" type="range" min="0" max="95" step="5" value="65"></label></div><div class="r" id="lp">')
r("#tag2{",".pl label input{display:block;width:100%}#tag2{")
r("L=[g.L[lamp][0],g.L[lamp][1]+up,g.L[lamp][2]]","l0=Array.isArray(lamp)?lamp:g.L[lamp],L=[l0[0],l0[1]+up,l0[2]]")
r("function lash(){if(!GE)return null;","""// real shadow: both lamps on (one nasal, one temporal). Each lamp is a disc: the lashes are thrown from many points of it and averaged, which gives soft edges.
// Light at each point of the eye = strength x cos(angle) / distance^2, as measured shares 0.55 nasal, 0.45 temporal at the eye's centre, plus light from all around.
const CW=480,CH=540,wk=document.createElement('canvas');wk.width=CW;wk.height=CH;const wc=wk.getContext('2d',{willReadFrequently:true});let phKey='';
function lampMap(L){const g=GE,T=g.T[cp()],D=(u,v)=>u[0]*v[0]+u[1]*v[1]+u[2]*v[2],n=24,m=27,o=new Float32Array(n*m);const F0=[T[0],T[1],T[2]-g.R],d0=Math.hypot(L[0]-F0[0],L[1]-F0[1],L[2]-F0[2]);for(let j=0;j<m;j++)for(let i=0;i<n;i++){const X=(i+.5)*960/n+899.5,Y=(j+.5)*1080/m-.5,sx=g.W-1-(X-235),sy=g.H-Y;let d=[0,1,2].map(k=>g.fwd[k]+g.rt[k]*(sx-g.W/2)/g.F+g.up[k]*(sy-g.H/2)/g.F),q=Math.hypot(...d);d=d.map(v=>v/q);const c=[0,1,2].map(k=>g.pos[k]-T[k]),B=D(c,d),e=Math.max(0,B*B-D(c,c)+g.R*g.R),t=-B-Math.sqrt(e),P=[0,1,2].map(k=>g.pos[k]+d[k]*t),N=P.map((v,k)=>(v-T[k])/g.R),l=[0,1,2].map(k=>L[k]-P[k]),r=Math.hypot(...l);o[j*n+i]=Math.max(0,D(N,l)/r)*d0*d0/r/r}
return(x,y)=>{const a=Math.min(n-1.001,Math.max(0,x*n/CW-.5)),b=Math.min(m-1.001,Math.max(0,y*m/CH-.5)),i=a|0,j=b|0,u=a-i,v=b-j;return(o[j*n+i]*(1-u)+o[j*n+i+1]*u)*(1-v)+(o[j*n+n+i]*(1-u)+o[j*n+n+i+1]*u)*v}}
function physics(){const on=$('ph').checked,l=on&&!hide?lash():null,A=$('c1'),B=$('c2');A.style.display=on&&!split&&l?'block':'none';B.style.display=on&&split&&l?'block':'none';if(!l){phKey='';return}
const up=+$('hu').value,nz=LP==='far'?'far':'near',V=[...['h0','h1','hm','ht','hu','hw','hz','ha'].map(k=>$(k).value),nz,f,l.id,split].join();if(V===phKey)return;phKey=V;
const LL=l.g?l.g.map(t=>[t.p,t.uv.map(gh)]):[[l.p,null]],NS=24,out=[];for(const[lamp,w]of[[nz,.55],['temporal',.45]]){const c=GE.L[lamp],T=GE.T[cp()],ax=[0,1,2].map(k=>T[k]-c[k]),q=Math.hypot(...ax),n=ax.map(v=>v/q);let a=[n[2],0,-n[0]];const an=Math.hypot(...a);a=a.map(v=>v/an);const b=[n[1]*a[2]-n[2]*a[1],n[2]*a[0]-n[0]*a[2],n[0]*a[1]-n[1]*a[0]];
wc.globalCompositeOperation='source-over';wc.globalAlpha=1;wc.fillStyle='#000';wc.fillRect(0,0,CW,CH);wc.globalCompositeOperation='lighter';wc.strokeStyle='rgb('+Math.floor(255/NS)+',0,0)';wc.lineCap=wc.lineJoin='round';wc.lineWidth=Math.max(.6,+$('hw').value*GE.F/72/2);
for(let i=0;i<NS;i++){const R=+$('hz').value/2*Math.sqrt((i+.5)/NS),h=i*2.39996,s0=[0,1,2].map(k=>c[k]+R*(Math.cos(h)*a[k]+Math.sin(h)*b[k]));wc.beginPath();for(const[P,E]of LL){const S=cast(P,+$('h0').value,+$('h1').value,up,s0,l.z,E);S.forEach((p,j)=>{const z=un(p);wc[j?'lineTo':'moveTo'](z[0]/2,z[1]/2)});if(l.z)wc.closePath()}l.z?wc.fill():wc.stroke()}
const LU=[c[0],c[1]+up,c[2]];out.push([wc.getImageData(0,0,CW,CH).data,lampMap(LU),w,255/(NS*Math.floor(255/NS))])}
const cv=split?B:A,cx=cv.getContext('2d'),I=cx.createImageData(CW,CH),d=I.data,am=$('ha').value/100;let mx=0;for(let y=0;y<CH;y++)for(let x=0;x<CW;x++){const k=4*(y*CW+x);let all=am,lit=am;for(const[o,m,w,u]of out){const e=(1-am)*w*m(x,y);all+=e;lit+=e*(1-Math.min(1,o[k]*u/255))}const S=lit/all;if(1-S>mx)mx=1-S;if(split){const v=Math.max(0,Math.min(255,175*S*Math.min(1.25,.55+.6*all)));d[k]=d[k+1]=d[k+2]=v;d[k+3]=255}else{d[k]=95;d[k+1]=240;d[k+2]=230;d[k+3]=255*Math.min(1,(1-S)*1.3)}}cx.putImageData(I,0,0);$('ph').title='Darkest point: '+Math.round(mx*100)+'%';$('hvp')&&($('hvp').textContent=Math.round(mx*100)+' % darker')}
function lash(){if(!GE)return null;""")
r('<label>Light from all around <b id="hva">','<p>Darkest point: <b id="hvp"></b></p><label>Light from all around <b id="hva">')
r("$('gx').style.display=l.g?'flex':'none';","$('gx').style.display=l.g?'flex':'none';$('px').style.display=$('ph').checked?'flex':'none';$('hvw').textContent=(+$('hw').value).toFixed(2)+' mm';$('hvz').textContent=(+$('hz').value).toFixed(1)+' mm';$('hva').textContent=$('ha').value+' %';")
r("function draw(){let h='';","function draw(){physics();let h='';")
r("""'" fill="none" stroke="#5ff0e6" stroke-width="9" stroke-linecap="round" stroke-linejoin="round" opacity=".28"/>""","""'" fill="none" stroke="#5ff0e6" stroke-width="9" stroke-linecap="round" stroke-linejoin="round" opacity="'+($('ph').checked?0:.28)+'"/>""")
r("""'" fill="none" stroke="#5ff0e6" stroke-width="'+1.6/s+'" stroke-dasharray="'+7/s+' '+4/s+'"/>'}""","""'" fill="none" stroke="#5ff0e6" stroke-width="'+1.6/s+'" stroke-dasharray="'+7/s+' '+4/s+'" opacity="'+($('ph').checked?0:1)+'"/>'}""")
r("of['h0','h1','hu','hm','ht']","of['h0','h1','hu','hm','ht','hw','hz','ha']")
r("$('sb').onclick=()=>setSplit(!split);","$('sb').onclick=()=>setSplit(!split);const setP=()=>{shadowUI();draw();live()};$('ph').onchange=e=>{e.target.blur();setP()};")
r("k:setG,b:","k:setG,j:()=>{$('ph').checked=!$('ph').checked;setP()},b:")
r("up:+$('hu').value,lamp:LP}:null","up:+$('hu').value,lamp:LP,real:$('ph').checked,thick:+$('hw').value,size:+$('hz').value,around:+$('ha').value}:null")
r("tilt:+$('ht').value,lines:","tilt:+$('ht').value,thick:+$('hw').value,size:+$('hz').value,around:+$('ha').value,lines:")
r("$('tag2').textContent=vs.length?nm:","$('tag2').textContent=$('ph').checked&&lash()?'Simulated eye: only this shadow':vs.length?nm:")
open("page_new4.html","w",encoding="utf8").write(s);open("detect/p.js","w",encoding="utf8").write("\n".join(re.findall(r"<script[^>]*>(.*?)</script>",s,re.S)))
