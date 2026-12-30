# longer versions of the middle and right trident lash, clip 5 (Valentin: "now the right lash is actually longer right?"). Followed on pictures lined up on each lash's own end, even / odd frames apart; smooth curve; carried to every frame with the lash. Right: ends on the line beside it, so it may be another lash.
import sys,json,io,contextlib;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
with contextlib.redirect_stdout(io.StringIO()):from right_tip import *
X={f:{} for f in T5};S={}
for key in("?","19"):
    ref=np.array(T5["42718"][key])-[900,0];e0=ref[-1];d=u(ref[-1]-ref[-9]);o=e0-[90,110];n=np.array([-d[1],d[0]])
    def warp(f):
        q=np.array(T5[str(f)][key])-[900,0];s=(q[-12:]-ref[-12:]).mean(0);return cv2.GaussianBlur(np.minimum(cv2.warpAffine(rd(f),np.float32([[1,0,-(o+s)[0]],[0,1,-(o+s)[1]]]),(220,240),borderMode=cv2.BORDER_REPLICATE),200),(0,0),1.)
    P=[warp(f) for f in FR];A,B=np.mean(P[::2],0),np.mean(P[1::2],0);a0=np.arctan2(d[1],d[0]);r=[go(a,b,e0-o,a0) for a,b in((A,B),(B,A))];q=min((x[0] for x in r),key=len);print(key,"goes on",[4*(len(x[0])-1) for x in r],"px | ends",[(x[0][-1]+o).round().tolist() for x in r],"| control sideways",{s:4*(len(go(A,B,e0-o+s*n,a0)[0])-1) for s in(-25,-15,15,25)})
    if len(q)<4:continue
    E=q[-1]+o;b=np.linspace(0,1,40)[:,None];L_=np.hypot(*(E-e0));t1=u(q[-1]-q[-min(8,len(q))]);t0=.7*d+.3*u(E-e0);z=(2*b**3-3*b**2+1)*e0+(b**3-2*b**2+b)*t0*L_+(3*b**2-2*b**3)*E+(b**3-b**2)*t1*L_
    sp=np.hypot(*np.diff(ref,axis=0).T).mean();c_=np.r_[0,np.cumsum(np.hypot(*np.diff(z,axis=0).T))];g=np.arange(sp,c_[-1],sp);z=np.c_[np.interp(g,c_,z[:,0]),np.interp(g,c_,z[:,1])]
    for f in T5:s=(np.array(T5[f][key])[-12:]-[900,0]-ref[-12:]).mean(0);X[f][key]=(z+s+[900,0]).round(1).tolist()
    S[key]=round(float(c_[-1]))
json.dump(X,open("detect/long5.json","w"));print("added px",S)
p=open("page.html",encoding="utf8").read()
def rep(a,c):
    global p
    assert p.count(a)==1,(a[:70],p.count(a));p=p.replace(a,c)
rep("const c5=()=>cp()===4&&!!T3[fn()];","const X5="+json.dumps(X,separators=(",",":"))+";let LG={};try{LG=JSON.parse(localStorage.long5||'{}')}catch(e){}const ext=n=>LG[n]&&X5[fn()]&&X5[fn()][n]||[];const c5=()=>cp()===4&&!!T3[fn()];")
rep("const E=H===KS.T&&KS['L'+q.n],m=q.p.length-1;o.push(E?{p:q.p,h:q.p.map(","const E=H===KS.T&&KS['L'+q.n],m=q.p.length-1,x=H===KS.T&&q.n?ext(q.n):[],V=q.uv.map(u=>hf(H,u)),D=V[m]-V[m-1];o.push(E?{p:q.p.concat(x),h:q.p.concat(x).map(")
rep("up:E.up}:{p:q.p,h:q.uv.map(u=>hf(H,u)),up:H.up})","up:E.up}:{p:q.p.concat(x),h:V.concat(x.map((_,i)=>Math.max(0,V[m]+D*(i+1)))),up:H.up})")
rep("if(c5())for(const q of g)r+=lab(q.p[q.p.length-1],","if(c5())for(const q of g){const x=ext(q.n);if(x.length)r+='<path d=\"M'+q.p.slice(-1).concat(x).map(p=>un(p).join(' ')).join('L')+'\" stroke=\"#ff7ad9\" stroke-width=\"'+2.5/s+'\" stroke-dasharray=\"'+6/s+' '+4/s+'\" fill=\"none\"/>'}if(c5())for(const q of g)r+=lab(q.p[q.p.length-1],")
rep('<button data-m="L19">Right</button></span>','<button data-m="L19">Right</button></span><span id="kmx" style="display:none;gap:8px;flex-wrap:wrap;width:100%;align-items:center">Longer: <button data-n="?">Middle</button><button data-n="19">Right</button></span>')
rep("$('kml').style.display=tOn&&c5()?'flex':'none';","$('kml').style.display=$('kmx').style.display=tOn&&c5()?'flex':'none';for(const b of $('kmx').children)b.setAttribute('aria-pressed',!!LG[b.dataset.n]);")
rep("$('kml').onclick=","$('kmx').onclick=e=>{const n=e.target.dataset.n;if(!n)return;LG[n]=!LG[n];try{localStorage.long5=JSON.stringify(LG)}catch(x){}phKey='';kmKey='';ui()};$('kml').onclick=")
rep("LS.map(z=>[LN_[z],KS[z]]))}:{}),","LS.map(z=>[LN_[z],KS[z]]))}:{}),...(c5()&&l.id==='trident'?{longer:LG}:{}),")
rep("tOn?'T':'K';if(kOn","tOn?'T':'K';if(kOn") if False else None
rep("cm()?JSON.stringify(KS):''","cm()?JSON.stringify(KS)+JSON.stringify(LG):''")
open("page.html.new","w",encoding="utf8").write(p)
s=open("_test/tk6.mjs").read();s=s[:s.index("await click('gt');console")]+'''const L="[...document.querySelectorAll('path[stroke=\\"#5ff0e6\\"][stroke-dasharray]')].map(q=>q.getAttribute('d').length).join()";
await click('gt');console.log('short',await ev(L),await ev(st));for(const n of['?','19']){await ev("document.querySelector('#kmx [data-n=\\""+n+"\\"]').click()");await w(400);console.log('longer',n,await ev(L),await ev("document.querySelector('#kmx [data-n=\\""+n+"\\"]').getAttribute('aria-pressed')"),await ev(st))}await shot('k5e.png');await click('gt');await w(300);await ev("document.querySelectorAll('#cl button')[1].click()");await w(900);console.log('clip 2 still draws',await ev("document.getElementById('kmx').style.display"));ch.kill();process.exit(0)
'''
open("_test/tk7.mjs","w").write(s)
