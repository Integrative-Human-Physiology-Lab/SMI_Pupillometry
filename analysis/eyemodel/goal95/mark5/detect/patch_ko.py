# P flips the trident, O flips clump K, separately (Valentin 2026-12-27). Frames 4-11: own lists; frames 28-41: next arrangement with the same other clump. O past the last one = K as he left it.
import sys;sys.path[:0]=["detect"]
from patch_before import *
S=json.load(open("detect/before_scores.json"));g=lambda own,k2,ks:{f:{k:v for k,v in build(f,own,k2).items() if k in ks} for f in B}
KP=[("two hairs, 2nd ends at the edge","?","ends"),("two hairs, 2nd runs straight on","?","straight on"),("two hairs that join","?","joins"),("own tip runs on below","K","ends"),("2nd hair runs on below","K2","-")]
TP=[("18 long, ? stops at K","18"),("? long, 18 stops at K","?"),("18 and ? both stop at K","K")]
sc={}
for i,(t,o,k) in enumerate(KP):
    for j,(u_,q) in enumerate(TP):
        n=(q+"|"+k) if o=="?" and q!="K" else (o+"|"+k) if o!="?" and q=="K" else None
        if n in S:sc["%d,%d"%(i,j)]=S[n]
KJ=[dict(t=t,f=g(o,k,("K","K2"))) for t,o,k in KP];TJ=[dict(t=t,f=g(q,"ends",("18","?","19"))) for t,q in TP]
p=open("page_v_before_flipbefore.html",encoding="utf8").read()
def r(a,b,c=1):
    global p
    assert p.count(a)==c,(p.count(a),a[:100]);p=p.replace(a,b)
js=lambda o:json.dumps(o,separators=(",",":"),ensure_ascii=False)
i=p.index("const setQ=()=>");e=p.index("ui()};",i)+6
p=p[:i]+"""const KPO="""+js(KJ)+""",TPO="""+js(TJ)+""",SCO="""+js(sc)+""";let ki=0,ti=0,ko=false;
const preB=()=>!!KPO[0].f[fn()],postB=()=>!!POSS[pi].f[fn()]&&!preB(),Kof=q=>q.t.split('; ')[0],Tof=q=>q.t.split('; ').slice(1).join('; ');
const cyc=(same,diff)=>{const c=POSS[pi];let n=pi;for(let k=1;k<=POSS.length;k++){const j=(pi+k)%POSS.length;if(same(POSS[j])===same(c)&&diff(POSS[j])!==diff(c)){n=j;break}}pi=n};
const setQ=()=>{if(!tOn){setT();return}preB()?ti=(ti+1)%TPO.length:cyc(Kof,Tof);phKey='';ui()};
const setO=()=>{if(!kOn)setG();if(!ko)ko=true;else if(preB()){ki=(ki+1)%KPO.length;if(!ki)ko=false}else cyc(Tof,Kof);phKey='';ui()};
const KH={h0:1.8,h1:4.2,hm:-.9,ht:.2,up:9},TH={h0:1.8,h1:4.2,hm:.3,ht:.4,up:18},hf=(H,u)=>Math.max(0,H.h0+(H.h1-H.h0)*u[1]+4*u[1]*(1-u[1])*H.hm+(u[0]-.5)*H.ht),bb=P=>{const X=P.map(q=>q[0]),Y=P.map(q=>q[1]),a=Math.min(...X),c=Math.min(...Y),b=Math.max(...X)-a,d=Math.max(...Y)-c;return p=>[Math.min(1,Math.max(0,(p[0]-a)/b)),Math.min(1,Math.max(0,(p[1]-c)/d))]};
const kgroup=()=>{const g0=grp;grp=true;const g=group();grp=g0;return g};
const other=()=>TR.filter(q=>q.only&&q.i===f&&[65,73].includes(q.line)).map(q=>q.pts);
"""+p[e:]
r("t:setT,p:setQ,","t:setT,p:setQ,o:setO,")
# what throws the shadow
a=p.index("const PG=l=>{");b=p.index("const throwS=",a)
p=p[:a]+"""const PG=l=>{if(!l.g||l.id!=='trident'&&l.id!=='clumpA')return null;const tS=grp===2,sl=(H,u)=>({h:u.map(q=>hf(H,q)),up:H.up}),sli=u=>({h:u.map(gh)});if(preB()){const o=[];if(tOn){const b=bb(['18','?','19'].flatMap(k=>T3[fn()][k]));for(const q of Object.values(TPO[ti].f[fn()])){const u=q.map(b);o.push({p:q,...(tS?sli(u):sl(TH,u))})}}
if(kOn){const g=kgroup();if(!ko){if(g)for(const q of g)o.push({p:q.p,...(tS?sl(KH,q.uv):sli(q.uv))})}else{const L=[...Object.values(KPO[ki].f[fn()]),...other()],b=bb(g?g.flatMap(q=>q.p):L.flat());for(const q of L){const u=q.map(b);o.push({p:q,...(tS?sl(KH,u):sli(u))})}if(g)for(const q of g){const far=q.p.filter(z=>Math.min(...L.flat().map(v=>Math.hypot(v[0]-z[0],v[1]-z[1])))>7).length;if(far>q.p.length/2)o.push({p:q.p,...(tS?sl(KH,q.uv):sli(q.uv))})}}}return o.length?o:null}
if(postB()&&(tOn||ko)){const c=POSS[pi].f[fn()].c,n=c.length-3,o=c.filter((q,i)=>i<n?kOn&&ko:tOn).map(q=>({p:q[0],h:q[1]}));return o.length?o:null}return null};"""+p[b:]
r("const throwS=l=>PG(l)?PG(l).map(t=>cast(t.p,0,0,+$('hu').value,LP,false,t.h))","const throwS=l=>PG(l)?PG(l).map(t=>cast(t.p,0,0,t.up??+$('hu').value,LP,false,t.h))")
r("PG(l).map(t=>[t.p,t.h])","PG(l).map(t=>[t.p,t.h,t.up])");r("for(const[P,E]of LL){const S=cast(P,+$('h0').value,+$('h1').value,up,s0,l.z,E)","for(const[P,E,U]of LL){const S=cast(P,+$('h0').value,+$('h1').value,U??up,s0,l.z,E)");r("l.id,split,pi].join()","l.id,split,pi,ki,ti,ko,kOn,tOn].join()")
r("const o=J[fid(l)];if(fid(l)!==lastL)","const o=J[fid(l)]||(fid(l)==='fit_trident_42615'?{fits:true,h:[1.8,4.2],up:18,lamp:'far',bulge:.3,tilt:.4}:undefined);if(fid(l)!==lastL)")
# lines and words
LN="""const LN=(q,c,n,w)=>'<path d="M'+q.map(p=>un(p).join(' ')).join('L')+'" stroke="'+c+'" stroke-width="'+(w||3)/s+'" fill="none"/>'+(n?lab(q[q.length-1],n,c):'');"""
r("drawGroup=()=>{let r='';","drawGroup=()=>{"+LN+"""let r='';if(preB()&&(tOn||kOn&&ko)){const F_=fn(),K_=KPO[ki].f[F_],T_=TPO[ti].f[F_],W=[];if(kOn&&ko){for(const z in K_)r+=LN(K_[z],'#ffe04a',z==='K2'?'K 2':'K');for(const q of other())r+=LN(q,'#ffe04a','',2);W.push(['K '+(ki+1)+' of '+KPO.length+' (O = next): '+KPO[ki].t,'#ffe04a'])}if(tOn){for(const z in T_)r+=LN(T_[z],'#ff7ad9',z);W.push(['T '+(ti+1)+' of '+TPO.length+' (P = next): '+TPO[ti].t,'#ff7ad9'])}if(kOn&&ko&&tOn){const e=SCO[ki+','+ti];W.push([e?'error: all '+e[0]+', where they meet '+e[1]+', below '+e[2]:'this pair is not scored yet','#fff'])}const c=TPO[0].f[F_]['18'][0];W.forEach((w,j)=>r+=lab([c[0]-60,c[1]+(245+j*18)],w[0],w[1]));return r+(ko?'':drawK())}
if(postB()&&kOn&&ko&&!tOn){const w=POSS[pi].f[fn()],c=T3[fn()]['18'][0];for(const z of['K','K2'])if(w[z])r+=LN(w[z],'#ffe04a',z==='K2'?'K 2':'K');[Kof(POSS[pi])+' (O = next)','error: all '+POSS[pi].e[0]+', crossing '+POSS[pi].e[1]+', below K '+POSS[pi].e[2]+(POSS[pi].o?'  RULED OUT':'')].forEach((t,j)=>r+=lab([c[0]-120,c[1]+(180+j*17)],t,'#ffe04a'));return r}""")
r("(P = next)',...POSS","(P = next T, O = next K)',...POSS")
r("if(kOn&&cp()===1&&fn()>=42628&&fn()!==42648){","if(kOn&&!(ko&&postB())&&cp()===1&&fn()>=42628&&fn()!==42648){");r("if(kOn&&KT[fn()])r+=","if(kOn&&!(ko&&postB())&&KT[fn()])r+=")
open("page_new_ko.html","w",encoding="utf8").write(p);open("detect/p.js","w",encoding="utf8").write(p[p.rindex("<script>")+8:p.rindex("</script>")])
open("_test/page.html","w",encoding="utf8").write(p.replace("function group(){","window.X={go:n=>go(ix(n)),st:()=>[kOn,tOn,ko,ki,ti,pi,throwS(lash()).map(q=>q.length).join()].join('|')};function group(){",1))
