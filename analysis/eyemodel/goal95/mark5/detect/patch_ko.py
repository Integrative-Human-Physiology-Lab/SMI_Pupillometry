import itertools
# P flips the trident, O flips clump K, separately (Valentin 2026-12-27). Frames 4-11: own lists; frames 28-41: next arrangement with the same other clump. O past the last one = K as he left it.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
from patch_before import *
S=json.load(open("detect/before_scores.json"));g=lambda own,k2,ks:{f:{k:v for k,v in build(f,own,k2).items() if k in ks} for f in B}
def kform(f,h2,tip):      # K: how the 2nd hair goes x what the tip does
    b=build(f,"?",h2 if h2 in("ends","joins","straight on") else "ends");lo=build(f,"K","ends")["K"];o={"K":lo if tip=="on" else b["K"]}
    if tip=="short":
        q=np.array(b["K"]);d=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];u=np.linspace(0,max(d[-1]-22,d[-1]*.7),26);o["K"]=np.round(np.c_[np.interp(u,d,q[:,0]),np.interp(u,d,q[:,1])],1).tolist()
    if h2=="on":o["K2"]=build(f,"K2","-")["K2"]
    elif h2!="one":o["K2"]=b["K2"]
    if tip=="split":o["K3"]=lo
    return o
H2=[("ends","2nd hair ends at the edge"),("joins","2nd hair joins"),("straight on","2nd hair runs straight on"),("one","one hair only"),("on","2nd hair runs on below")];TI=[("traced","tip as traced"),("short","tip shorter"),("split","tip splits in two"),("on","tip runs on below")]
KP=[(a+", "+b,h,t) for h,a in H2 for t,b in TI if not(h=="on" and t in("split","on"))]
TP=[("? long, 18 short, 19 long","?"),("18 long, ? short, 19 long","18"),("18 and ? short, 19 long","K"),("18 and ? long, 19 long","18?"),("? long, 18 and 19 short","?-"),("18 long, ? and 19 short","18-"),("all three short","K-"),("18 and ? long, 19 short","18?-")]   # every lash short or long; first = as traced
def tform(f,q):
    c=q.replace("-","");b=build(f,"?" if c=="18?" else c,"ends")
    if c=="18?":b["18"]=(np.array(build(f,"18","ends")["18"])+[-1.5,1]).round(1).tolist()
    if "-" in q:
        n=np.array(b["19"]);k=np.array(build(f,"?","ends")["K"])[-1];i=max(near(n,k),8);b["19"]=np.round(rs(n[:i+1],26),1).tolist()
    return {k:b[k] for k in("18","?","19")}
sc={}
SP="detect/pair_scores.json";S2=json.load(open(SP)) if os.path.exists(SP) else {}
for i,(t,h,ti) in enumerate(KP):
    for j,(u_,q) in enumerate(TP):
        n="|".join((q,h,ti))
        if n in S2:sc["%d,%d"%(i,j)]=S2[n]
PAIR=[dict(n="|".join((q,h,ti)),f={f:{**kform(f,h,ti),**tform(f,q)} for f in B}) for u_,q in sorted(TP,key=lambda x:x[1]!="?") for t,h,ti in KP]
json.dump(PAIR,open("detect/pairs_before.json","w"))
KJ=[dict(t=t,f={f:kform(f,h,ti) for f in B}) for t,h,ti in KP]
import strand_forms as SF
FA=list(B)+SF.REST;NS=len(SF.SHOW)
R1=lambda q:np.round(q,1).tolist()
BASE={f:{k:v for k,v in SF.form(f,{}).items()} for f in FA}
for f in SF.HAIR:BASE[f]={"h"+k:R1(q) for k,q in SF.hairs(f).items() if k in("65","66","67","73")}
def delta(f,on):
    if f in SF.HAIR or not on:return None
    o=SF.form(f,on);return dict(a={k:v for k,v in o.items() if BASE[f].get(k)!=v},r=[k for k in BASE[f] if k not in o])
KJ=[dict(t=t,s=1,d={f:delta(f,on) for f in FA if on}) for t,on in SF.SHOW];sc={}
KQ={f:[x>=1.5 or i==7 for i,x in enumerate(SF.X[f]["q"])] for f in SF.REST}
def tall(f,q):
    if f in B:return tform(f,q)
    if f in SF.HAIR:
        h=SF.hairs(f);return {a:R1(h[b]) for a,b in(("18","68"),("?","71"),("19","72")) if b in h}
    t={k:np.array(v,float) for k,v in SF.X[f]["T"].items()};k6=SF.L66[f];o={}
    def x(z):d=np.hypot(*(z[None]-k6[:,None]).transpose(2,0,1));return int(np.unravel_index(d.argmin(),d.shape)[1])
    c_=q.replace("-","");L18="18" in c_;Lq="?" in c_;m=x(t["?"]);n18=x(t["18"])
    o["?"]=t["?"] if Lq else t["?"][:max(m+1,8)]
    if L18:o["18"]=t["18"] if f>="42636" else np.vstack([t["18"][:max(n18-3,8)],t["?"][min(m+8,len(t["?"])-3):]])
    else:o["18"]=t["18"][:max(n18+1,8)]
    e=o["?"][-1] if not Lq else t["?"][m];j=int(np.hypot(*(t["19"]-e).T).argmin());o["19"]=t["19"][:max(j,8)] if "-" in q else t["19"]
    return {k:R1(rs(v,26)) for k,v in o.items()}
T3X={f:tall(f,"18?") for f in FA+list(SF.HAIR) if f not in B};T3X={f:v for f,v in T3X.items() if len(v)==3}
HR=json.load(open("detect/hairs.json"));END=["short","tip","half","long","joins 19"];E19=["short","long","longest"]
KJ+=[dict(t=", ".join(n+" "+END[e] for n,e in zip(("a","b","c"),h)),s=1,h=list(h)) for h in itertools.product((3,1,0,2),repeat=3)]
TH_=[dict(t=", ".join(n+" "+x for n,x in(("18",END[a]),("?",END[b]),("19",E19[c]))),h=[a,b,c]) for c in(1,2,0) for b in(3,1,0,2,4) for a in(3,1,0,2)]
TJ=[dict(t=t,f={f:v for f in FA+list(SF.HAIR) for v in [tall(f,q)] if len(v)==3}) for t,q in TP]
p=open("page_v_before_flipbefore.html",encoding="utf8").read()
def r(a,b,c=1):
    global p
    assert p.count(a)==c,(p.count(a),a[:100]);p=p.replace(a,b)
js=lambda o:json.dumps(o,separators=(",",":"),ensure_ascii=False)
i=p.index("const setQ=()=>");e=p.index("ui()};",i)+6
p=p[:i]+"""const KPO="""+js(KJ)+""",TPO="""+js([dict(t=t["t"],h=t["h"],f={f:v for f,v in TJ[3]["f"].items() if f in SF.HAIR}) for t in TH_])+""",HR="""+js(HR)+""",COV=["42620","42626","42636","42650"],SCO="""+js(sc)+""";const KB_="""+js(BASE)+""",KQ="""+js(KQ)+""",HAIR="""+js(list(SF.HAIR))+""";const HE=(n,k,e)=>HR[n][k][e]||HR[n][k][1];for(const q of TPO)for(const n in HR)q.f[n]={18:HE(n,'D',q.h[0]),'?':HE(n,'E',q.h[1]),19:HE(n,'F',q.h[2])};for(const q of KPO){q.f={};if(q.h){for(const n in KB_){if(!HR[n]){q.f[n]=KB_[n];continue}const o={};for(const k in KB_[n])if(!['s0','s4','s5','s6','s9','s11'].includes(k))o[k]=KB_[n][k];'abc'.split('').forEach((c,i)=>o['j'+c]=HE(n,'ABC'[i],q.h[i]));q.f[n]=o}continue}for(const n in KB_){const d=q.d&&q.d[n];if(!d)q.f[n]=KB_[n];else{const o={};for(const k in KB_[n])if(!d.r.includes(k)&&!(k in d.a))o[k]=KB_[n][k];q.f[n]=Object.assign(o,d.a)}}}Object.assign(T3,"""+js(T3X)+""");let ki=0,ti=0,ko=false;const KO=()=>ko||preB();
const preB=()=>!!KPO[0].f[fn()],postB=()=>false,Kof=q=>q.t.split('; ')[0],Tof=q=>q.t.split('; ').slice(1).join('; ');
const cyc=(same,diff)=>{const c=POSS[pi];let n=pi;for(let k=1;k<=POSS.length;k++){const j=(pi+k)%POSS.length;if(same(POSS[j])===same(c)&&diff(POSS[j])!==diff(c)){n=j;break}}pi=n};
const setQ=()=>{if(!tOn){setT();return}preB()?ti=(ti+1)%TPO.length:cyc(Kof,Tof);phKey='';ui()};
const setO=()=>{if(!kOn)setG();if(preB())ki=(ki+1)%KPO.length;else if(!ko)ko=true;else{const a=pi;cyc(Tof,Kof);if(pi<=a)ko=false}phKey='';ui()};
const endK=i=>()=>{if(!preB())return;const K=i<3,P=K?KPO:TPO,c=P[K?ki:ti].h||[3,3,3],m=K||i===3?4:i===4?5:3,h=c.slice();if(P[K?ki:ti].h)h[i%3]=(h[i%3]+1)%m;if(K&&!kOn)setG();if(!K&&!tOn)setT();const n=P.findIndex(q=>q.h&&q.h.join()===h.join());K?ki=n:ti=n;phKey='';ui()};
const KH={h0:1.8,h1:4.2,hm:-.9,ht:.2,up:9},TH={h0:1.8,h1:4.2,hm:.3,ht:.4,up:18},hf=(H,u)=>Math.max(0,H.h0+(H.h1-H.h0)*u[1]+4*u[1]*(1-u[1])*H.hm+(u[0]-.5)*H.ht),bb=P=>{const X=P.map(q=>q[0]),Y=P.map(q=>q[1]),a=Math.min(...X),c=Math.min(...Y),b=Math.max(...X)-a,d=Math.max(...Y)-c;return p=>[Math.min(1,Math.max(0,(p[0]-a)/b)),Math.min(1,Math.max(0,(p[1]-c)/d))]};
const L5="""+js(json.load(open('detect/lash5.json')))+""";const kgroup=()=>{const g0=grp;grp=true;let g=group();grp=g0;const w=L5[fn()];if(g&&w){const b=bb(g.flatMap(q=>q.p)),D=g.map(q=>q.p.reduce((a,z)=>a+Math.min(...w.map(v=>Math.hypot(v[0]-z[0],v[1]-z[1]))),0)/q.p.length),i=D.indexOf(Math.min(...D));if(D[i]<12)g=g.map((q,j)=>j===i?{...q,p:w,uv:w.map(b)}:q)}return !g&&preB()?(P=>P.map(p=>({p,uv:p.map(bb(P.flat()))})))(Object.values(KPO[0].f[fn()])):g};
const other=()=>TR.filter(q=>q.only&&q.i===f&&[65,73].includes(q.line)).map(q=>q.pts);
"""+p[e:]
r("t:setT,p:setQ,","t:setT,p:setQ,o:setO,1:endK(0),2:endK(1),3:endK(2),4:endK(3),5:endK(4),6:endK(5),")
# what throws the shadow
a=p.index("const PG=l=>{");b=p.index("const throwS=",a)
p=p[:a]+"""const PG=l=>{if(!l.g||l.id!=='trident'&&l.id!=='clumpA')return null;if(HAIR.includes(String(fn())))return [];const tS=grp===2,sl=(H,u)=>({h:u.map(q=>hf(H,q)),up:H.up}),sli=u=>({h:u.map(gh)});if(preB()){const o=[];if(tOn&&TPO[ti].f[fn()]){const b=bb(['18','?','19'].flatMap(k=>T3[fn()][k]));for(const q of Object.values(TPO[ti].f[fn()])){const u=q.map(b);o.push({p:q,...(tS?sli(u):sl(TH,u))})}}
if(kOn){const g=kgroup();if(!KO()){if(g)for(const q of g)o.push({p:q.p,...(tS?sl(KH,q.uv):sli(q.uv))})}else{const st=KPO[ki].s,L=[...Object.values(KPO[ki].f[fn()]),...(st?[]:other())],b=bb(g?g.flatMap(q=>q.p):L.flat());for(const q of L){const u=q.map(b);o.push({p:q,...(tS?sl(KH,u):sli(u))})}if(g&&!st)for(const q of g){const far=q.p.filter(z=>Math.min(...L.concat([KB_[fn()].s9]).flat().map(v=>Math.hypot(v[0]-z[0],v[1]-z[1])))>7).length;if(far>q.p.length/2)o.push({p:q.p,...(tS?sl(KH,q.uv):sli(q.uv))})}}}return o.length?o:null}
if(postB()&&(tOn||ko)){const c=POSS[pi].f[fn()].c,n=c.length-3,o=c.filter((q,i)=>i<n?kOn&&ko:tOn).map(q=>({p:q[0],h:q[1]}));if(kOn&&!ko){const g=kgroup();if(g)for(const q of g)o.push({p:q.p,h:q.uv.map(u=>hf(KH,u)),up:KH.up})}return o.length?o:null}return null};"""+p[b:]
r("const throwS=l=>PG(l)?PG(l).map(t=>cast(t.p,0,0,+$('hu').value,LP,false,t.h))","const throwS=l=>PG(l)?PG(l).map(t=>cast(t.p,0,0,t.up??+$('hu').value,LP,false,t.h))")
r("PG(l).map(t=>[t.p,t.h])","PG(l).map(t=>[t.p,t.h,t.up])");r("for(const[P,E]of LL){const S=cast(P,+$('h0').value,+$('h1').value,up,s0,l.z,E)","for(const[P,E,U]of LL){const S=cast(P,+$('h0').value,+$('h1').value,U??up,s0,l.z,E)");r("l.id,split,pi].join()","l.id,split,pi,ki,ti,ko,kOn,tOn].join()")
r("const o=J[fid(l)];if(fid(l)!==lastL)","const o=J[fid(l)]||(fid(l)==='fit_trident_42615'?{fits:true,h:[1.8,4.2],up:18,lamp:'far',bulge:.3,tilt:.4}:undefined);if(fid(l)!==lastL)")
# lines and words
LN="""const LN=(q,c,n,w)=>'<path d="M'+q.map(p=>un(p).join(' ')).join('L')+'" stroke="'+c+'" stroke-width="'+(w||3)/s+'" fill="none"/>'+(n?lab(q[q.length-1],n,c):'');"""
r("drawGroup=()=>{let r='';","drawGroup=()=>{"+LN+"""let r='';if(!preB()&&(tOn||kOn)&&fn()>=42609&&fn()<=42650)return lab([1330,560],'Lid shut: K and T are not followed here','#fff');if(preB()&&(tOn||kOn)){const F_=fn(),K_=KPO[ki].f[F_],T_=TPO[ti].f[F_],W=[];if(kOn&&KPO[ki].s){for(const z in K_)r+=LN(K_[z],'#ffe04a',z[0]==='j'?(isNaN(z.slice(1))?z.slice(1):z.slice(1)*1+1):'',z[0]==='j'?4.5:KQ[F_]&&!KQ[F_][+z.slice(1)]&&z[0]==='s'?1:2.5);W.push(['K '+(ki+1)+' of '+KPO.length+' (O = next): '+KPO[ki].t,'#ffe04a'])}else if(kOn){for(const z in K_)r+=LN(K_[z],'#ffe04a',{K:'K',K2:'K 2',K3:'K 3'}[z]);for(const q of other())r+=LN(q,'#ffe04a','',2);W.push(['K '+(ki+1)+' of '+KPO.length+' (O = next): '+KPO[ki].t,'#ffe04a'])}if(HAIR.includes(String(F_)))W.push(['Only whole hairs are followed in this frame, same for every version','#fff']);if(tOn&&T_){for(const z in T_)r+=LN(T_[z],'#ff7ad9',z);W.push(['T '+(ti+1)+' of '+TPO.length+' (P = next): '+TPO[ti].t,'#ff7ad9'])}if(kOn&&tOn&&T_){const e=SCO[ki+','+ti];const H=[...(KPO[ki].h||[]),...(TPO[ti].h||[]).slice(0,2)];if(KPO[ki].h&&!HAIR.includes(String(F_))){if(!H.includes(3))W.push(['No lash explains the full lower line','#ff8a6a']);if(!H.includes(1))W.push(["No lash explains K's tip",'#ff8a6a'])}}if(!HAIR.includes(String(F_)))W.push(['One lash at a time: 1 2 3 = a b c, 4 5 6 = 18 ? 19','#cfd3da']);if(COV.includes(String(F_)))W.push(['Tails are only carried here, not seen','#fff']);const c=(T_||K_)[T_?'18':Object.keys(K_)[0]][0];W.forEach((w,j)=>r+=lab([c[0]-60,c[1]+(245+j*18)],w[0],w[1]));return r}
if(postB()&&kOn&&ko&&!tOn){const w=POSS[pi].f[fn()],c=T3[fn()]['18'][0];for(const z of['K','K2'])if(w[z])r+=LN(w[z],'#ffe04a',{K:'K',K2:'K 2',K3:'K 3'}[z]);[Kof(POSS[pi])+' (O = next)','error: all '+POSS[pi].e[0]+', crossing '+POSS[pi].e[1]+', below K '+POSS[pi].e[2]+(POSS[pi].o?'  RULED OUT':'')].forEach((t,j)=>r+=lab([c[0]-120,c[1]+(180+j*17)],t,'#ffe04a'));return r}""")
r("for(const z of['K','K2'])if(w[z]){","for(const z of['K','K2'])if(w[z]&&(ko||!kOn)){");r("if(w.K)r+=lab(","if(kOn&&!ko)r+=lab([c0_[0]-120,c0_[1]+162],'K: your original (O = next)','#ffe14a');else if(w.K)r+=lab(");r("if(w){if(POSS[pi].f[fn()]){","if(w){const c0_=T3[fn()]['18'][0];if(POSS[pi].f[fn()]){")
r("(P = next)',...POSS","(P = next T, O = next K)',...POSS")
r("if(kOn&&cp()===1&&fn()>=42628&&fn()!==42648){","if(kOn&&!(ko&&postB())&&cp()===1&&fn()>=42628&&fn()!==42648){");r("if(kOn&&KT[fn()])r+=","if(kOn&&!(ko&&postB())&&KT[fn()])r+=")
r("if(l&&l.g){for(const t of l.g)h+=","if(l&&l.g){const KL=preB()&&l.id==='clumpA'?KPO[ki].s?[]:[...Object.values(KPO[ki].f[fn()]),KB_[fn()].s9,...other()].flat():null;for(const t of preB()&&tOn&&l.id==='trident'?[]:KL&&!KL.length?[]:KL?l.g.filter(t=>t.p.filter(z=>Math.min(...KL.map(v=>Math.hypot(v[0]-z[0],v[1]-z[1])))>7).length>t.p.length/2):l.g)h+=")
r("if(grp){const g=group();return g?","if(grp){const g=grp===2?group():kgroup();return g?")
r("const here=m=>m.keys[fn()]?[m.keys[fn()],false]:","const here=m=>m.keys[fn()]?[m.keys[fn()],false]:m.name==='Lash 5'&&L5[fn()]?[L5[fn()],false]:")
i=p.index("(P = next T, O = next K)'");e=p.index("if(kOn&&!ko)r+=lab([c0_",i);q=p[i:e]
for x,y in((",...POSS[pi].t.split('; '),",",...POSS[pi].t.split('; ').slice(kOn&&!ko?1:0),"),("+POSS[pi].e[2]+","+POSS[pi].e[2]+(kOn&&!ko?' (with the fitted K)':'')+"),("j===1?","t.startsWith('K:')?")):
    assert q.count(x)==1,(q.count(x),x);q=q.replace(x,y)
p=p[:i]+q+p[e:]
# knobs: every clump keeps its own heights and lamp height; the switch says which one the knobs move
r("const tS=grp===2,sl=","const sl=")
r("o.push({p:q,...(tS?sli(u):sl(TH,u))})","o.push({p:q,...sl(KS.T,u)})")
r("o.push({p:q.p,...(tS?sl(KH,q.uv):sli(q.uv))})}else","o.push({p:q.p,...sl(KS.K,q.uv)})}else");r("o.push({p:q,...(tS?sl(KH,u):sli(u))})","o.push({p:q,...sl(KS.K,u)})");r("o.push({p:q.p,...(tS?sl(KH,q.uv):sli(q.uv))})}}}","o.push({p:q.p,...sl(KS.K,q.uv)})}}}")
r("const L5=","""const KN={h0:'h0',h1:'h1',hm:'hm',ht:'ht',hu:'up'},NEWKS=()=>({K:{...KH},T:{...TH},lamp:'far'});let KS=NEWKS(),KM='K',kmKey='';try{const o=JSON.parse(localStorage.knobsKT||'null');if(o&&o.K&&o.T)KS=o}catch(e){}
const cm=()=>preB()&&!!grp&&(kOn||tOn),who=()=>KM==='B'?['K','T']:[KM];
const load=()=>{for(const k in KN)$(k).value=KS[who()[0]][KN[k]]};
const setKM=m=>{KM=m;if(m!=='B')grp=m==='K'?true:2;kmKey='';ui()};
const knob=k=>{if(!cm()||!KN[k])return;const n=KN[k],e=$(k),v=+e.value,d=v-KS[who()[0]][n];for(const c of who())KS[c][n]=KM==='B'?+Math.min(+e.max,Math.max(+e.min,KS[c][n]+d)).toFixed(2):v;try{localStorage.knobsKT=JSON.stringify(KS)}catch(e){}};
const kmUI=()=>{const on=cm();$('km').style.display=on?'flex':'none';if(!on){kmKey='';return}if(kOn!==tOn)KM=kOn?'K':'T';const y=[KM,kOn,tOn].join();if(y!==kmKey){kmKey=y;load();LP=KS.lamp||'far'}for(const[i,m,ok]of[['kmk','K',kOn],['kmt','T',tOn],['kmb','B',kOn&&tOn]]){$(i).disabled=!ok;$(i).setAttribute('aria-pressed',KM===m)}};
const kmTx=()=>{if(!cm())return;for(const[k,i]of[['h0','hv0'],['h1','hv1'],['hm','hvm'],['ht','hvt'],['hu','hvu']])$(i).textContent=who().map(c=>(KM==='B'?c+' ':'')+(+KS[c][KN[k]]).toFixed(k==='hu'?0:1)).join(', ')+' mm'};
const L5=""")
r("$('sd').style.display=l?'flex':'none';if(!l){","$('sd').style.display=l?'flex':'none';kmUI();if(!l){")
r("if(fid(l)!==lastL){if(o&&o.fits){","if(fid(l)!==lastL){if(o&&o.fits&&!cm()){")
r("document.querySelectorAll('#lp button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.l===LP));","kmTx();document.querySelectorAll('#lp button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.l===LP));")
r("ki,ti,ko,kOn,tOn].join()","ki,ti,ko,kOn,tOn,cm()?JSON.stringify(KS):''].join()")
r("$(k).oninput=()=>{shadowUI();","$(k).oninput=()=>{knob(k);shadowUI();")
r("const setG=()=>{kOn=!kOn;","const setG=()=>{kOn=!kOn;if(kOn)KM='K';");r("const setT=()=>{tOn=!tOn;","const setT=()=>{tOn=!tOn;if(tOn)KM='T';")
r("const saveFit=ok=>{const l=lash();if(!l)return;","const saveFit=ok=>{if(cm()&&!saveFit.one){const g=grp,m=KM,a=kOn,b=tOn,W=who();saveFit.one=true;for(const c of W){KM=c;grp=c==='K'?true:2;kOn=c==='K';tOn=c==='T';load();saveFit(ok)}saveFit.one=false;kOn=a;tOn=b;KM=m;grp=g;kmKey='';ui();return}const l=lash();if(!l)return;")
r("{clump:grp,out:","{knobs:cm()?KS:null,moves:KM,clump:grp,out:")
r("<p>Slide until the turquoise shape sits on the dark area you think is this shadow.</p>","""<p>Slide until the turquoise shape sits on the dark area you think is this shadow.</p><div id="km" style="display:none;flex-direction:column;gap:6px"><b>The knobs move:</b><div class="r"><button id="kmk">K</button><button id="kmt">T</button><button id="kmb">Both</button><button id="kmr">Back to saved</button></div></div>""")
r("$('gt').onclick=setT;","$('gt').onclick=setT;$('lp').addEventListener('click',e=>{if(e.target.dataset.l&&cm()){KS.lamp=e.target.dataset.l;try{localStorage.knobsKT=JSON.stringify(KS)}catch(x){}}});$('kmk').onclick=()=>setKM('K');$('kmt').onclick=()=>setKM('T');$('kmb').onclick=()=>setKM('B');$('kmr').onclick=()=>{const n=NEWKS();for(const c of who())KS[c]=n[c];KS.lamp=n.lamp;try{localStorage.knobsKT=JSON.stringify(KS)}catch(e){}kmKey='';ui()};")
open("page_new_ko.html","w",encoding="utf8").write(p);open("detect/p.js","w",encoding="utf8").write(p[p.rindex("<script>")+8:p.rindex("</script>")])
open("_test/page.html","w",encoding="utf8").write(p.replace("function group(){","window.X={go:n=>go(ix(n)),st:()=>[kOn,tOn,ko,ki,ti,pi,throwS(lash()).map(q=>q.length).join()].join('|')};function group(){",1))
