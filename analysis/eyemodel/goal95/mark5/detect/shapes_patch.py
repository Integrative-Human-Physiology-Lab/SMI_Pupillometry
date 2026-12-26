import re,json,os
import numpy as np
d=json.load(open("detect/shapes5.json"));K=[2,3,4,5,6,7];O={}
for f,A in d["A"].items():
    A=np.array(A);O[f]=[dict(n="S%d"%(i+1),p=((np.c_[np.array(d["shapes"][k-1]["p"])[::2],np.ones(len(d["shapes"][k-1]["p"][::2]))]@A.T)+[900,0]).round(1).tolist()) for i,k in enumerate(K)]
json.dump(O,open("detect/shapes_page.json","w"))
s=open("page.html",encoding="utf8").read()
def r(a,b):
    global s;assert s.count(a)==1,(a[:70],s.count(a));s=s.replace(a,b)
r("function draw(){physics();","let SH={};const shapes=()=>$('kz').checked?(SH[fn()]||[]).filter(q=>!Object.values(I).some(m=>m.from===q.n)):[],inside=(p,P)=>{let o=false;for(let i=0,j=P.length-1;i<P.length;j=i++)if((P[i][1]>p[1])!==(P[j][1]>p[1])&&p[0]<(P[j][0]-P[i][0])*(p[1]-P[i][1])/(P[j][1]-P[i][1])+P[i][0])o=!o;return o},adopt=q=>{const id='s'+Date.now().toString(36),c=1+Math.max(0,...Object.values(I).filter(m=>m.kind==='shadow').map(m=>+m.name.split(' ')[1]||0)),keys={},cl={};for(const n in SH){const g=SH[n].find(t=>t.n===q.n);if(g){keys[n]=g.p;cl[n]=true}}change(id,()=>{I[id]={kind:'shadow',name:'Shadow '+c,keys,closed:cl,link:null,note:'',from:q.n,t:Date.now()};sel=id})};\nfunction draw(){physics();")
r("for(const a of me.marks||[])if(a.frame===fn())","for(const q of shapes())h+='<path d=\"'+path(q.p,true)+'\" fill=\"#5cb8ff14\" stroke=\"#5cb8ff\" stroke-width=\"'+1.6/s+'\" stroke-dasharray=\"'+4/s+' '+4/s+'\"/>'+lab(q.p[0],q.n,'#5cb8ff');\nfor(const a of me.marks||[])if(a.frame===fn())")
r("tl=sel?null:near(p);if(sel||tl)grp=false;ui()}","tl=sel?null:near(p);if(sel||tl)grp=false;else{const q=shapes().find(q=>inside(p,q.p.map(un)));if(q){adopt(q);return pan=null}}ui()}")
r('<label><input type="checkbox" id="kl">','<label><input type="checkbox" id="kz">Shadow clumps I found (frames 10 to 24)</label><label><input type="checkbox" id="kl">')
r("$('kt').onchange=$('kl').onchange=","$('kt').onchange=$('kz').onchange=$('kl').onchange=")
r("LID=l.lid;","LID=l.lid;SH=l.shapes||{};")
open("page_new10.html","w",encoding="utf8").write(s);open("detect/p.js","w",encoding="utf8").write("\n".join(re.findall(r"<script[^>]*>(.*?)</script>",s,re.S)))
L=json.load(open("lines.json"));L["shapes"]=O;json.dump(L,open("_test/lines.json","w"))
L=open("_test/t12.mjs").read().splitlines();i=[k for k,l in enumerate(L) if l.startswith("for(const n of")][0]
L=L[:i]+'''await ev("localStorage.clear();location.hash='42718'");await c('Page.reload');await w(2500);
const st=()=>ev("JSON.stringify([document.querySelectorAll('#g path[stroke=\\"#5cb8ff\\"][stroke-dasharray]').length,document.querySelectorAll('#g path[stroke=\\"#5cb8ff\\"]:not([stroke-dasharray])').length,[...document.querySelectorAll('#list button')].map(b=>b.textContent)])");
console.log('start',await st());await ev("document.getElementById('kz').click()");await w(300);console.log('on',await st());
const P=JSON.parse(await ev("JSON.stringify((()=>{const e=[...document.querySelectorAll('#g path[stroke=\\"#5cb8ff\\"]')][5],b=e.getBoundingClientRect();return[b.x+b.width*.62,b.y+b.height*.5]})())"));await stroke([P,P]);await w(900);console.log('clicked S6',await st());
await key('ArrowRight','ArrowRight',39);await w(300);console.log('next frame',await st());const S=await c('Page.captureScreenshot',{format:'png'});fs.writeFileSync('shot.png',Buffer.from(S.data||S.result?.data||'','base64'));await c('Page.reload');await w(2500);await ev("document.getElementById('kz').click()");await w(300);console.log('reload',await st());
await c('Browser.close');ch.kill();process.exit(0);'''.splitlines()
open("_test/t15.mjs","w").write("\n".join(L))
