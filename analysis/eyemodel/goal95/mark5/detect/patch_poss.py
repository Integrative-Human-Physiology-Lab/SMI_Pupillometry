# T holds several possibilities (Valentin #105): P flips. From every tested arrangement (long.json, long2.json, many2.json), sorted by the error below K on unseen frames; near-duplicates (lines within 4 px, same order) kept once.
import sys,json,os,re;sys.path[:0]=["toolbox","detect"]
from same_hair import curve,sub
from lineup import *
D=json.load(open("detect/trident_long.json"));K=json.load(open("detect/ktip.json"));Q=("18","?","19");H=[]
for fn in("long.json","long2.json"):
    for nm,h in json.load(open("detect/"+fn)).items():
        only=nm.startswith("only");run=[not nm.startswith("stops") and (not only or nm.split()[1]==q) for q in Q];H.append(dict(run=run,front=["in front" in nm]*3,L=h["L"],a=h["a"],b=h["b"],k="joins",e=np.array(h["test"]).mean(0)))
if os.path.exists("detect/many2.json"):
    for h in json.load(open("detect/many2.json")):H.append(dict(run=h["h"]["run"],front=h["h"]["front"],L=h["L"],a=h["a"],b=h["b"],k=h["h"]["k"],e=np.array(h["test"]).mean(0)))
def toK(f,q,a):
    n=int(f)-42608;k=np.array(K[str(max(n,29))])-[900,0];h=rs(sub(D[f][q]),60)[:57];s=h[-1]-h[-14];th=np.arctan2(s[1],s[0]);p=h[-1].copy();d=0
    while p[1]<np.interp(p[0],k[:,0],k[:,1]) and d<120:p=p+[np.cos(th),np.sin(th)];d+=1
    return d
from lineup import motion
Q40={x["line"]:np.array(x["pts"])-[900,0] for x in json.load(open("lines.json"))["lines"] if x["frame"]==42648 and x.get("only")}
def klines(h,f):          # K's edge and its second hair as in run_tree (joining point drawn at its usual fitted place, +4 px along; not saved per run)
    n=max(int(f)-42608,29);e=np.array(K[str(n)])-[900,0];o={"K":np.round(rs(e,30)+[900,0],1).tolist()}
    if h["k"]=="no":return o
    M,_=motion(*[np.vstack([rs(d[k]) for k in Q])-[900,0] for d in(D["42648"],D[f])]);c=Q40[67]@M[:,:2].T+M[:,2];t=c[-1]-c[-8];t=t/np.hypot(*t)
    if h["k"]=="straight on":q=np.vstack([c,c[-1]+t*np.linspace(3,20,8)[:,None]])
    else:
        c=np.vstack([c,c[-1]+t*np.linspace(3,200,40)[:,None]]);x=np.arange(max(c[0,0],e[0,0]),e[-1,0]);ke=np.interp(x,e[:,0],e[:,1]);g=ke-np.interp(x-4,c[:,0],c[:,1]);y=ke-3*np.logaddexp(0,g/3)-1.5;q=np.c_[x,y]
        if h["k"]=="ends":i=np.argmax(g<4) if (g<4).any() else len(x)-1;q=q[:i+11]
    o["K2"]=np.round(rs(q,30)+[900,0],1).tolist();return o
KT_={"no":"one hair","ends":"two hairs, 2nd ends at the edge","joins":"two hairs that join","slides":"two hairs, joint slides in time","straight on":"two hairs, 2nd runs straight on"}
def lines(h,f):
    n=int(f)-42608;o={}
    for i,q in enumerate(Q):
        c=curve(q,h["run"][i],h["L"][i],h["a"][i],h["b"][i],0 if h["run"][i] else toK(f,q,0),n);m=np.hypot(*(c-sub(D[f][q])[-1]).T).argmin();o[q+"d"]=np.round(rs(c[max(m-1,0):],12)+[900,0],1).tolist()
    return o
H.sort(key=lambda h:h["e"][2]);S=[];T=[]
for h in H:
    x=lines(h,"42644");w=lambda h,i:(h["front"][i] if h["run"][i] else None)
    if any(h["k"]==g["k"] and [w(h,i) for i in range(3)]==[w(g,i) for i in range(3)] and max(np.hypot(*(np.array(x[q+"d"])-np.array(y[q+"d"])).T).mean() for q in Q)<4 for g,y in S):continue
    S.append((h,x));T.append(dict(t="K: "+KT_[h["k"]]+"; "+"; ".join(q+(" stops at K" if not h["run"][i] else " long, in front of K" if h["front"][i] else " long, behind K") for i,q in enumerate(Q)),e=[round(float(v),2) for v in h["e"]],f={f:{**lines(h,f),**klines(h,f)} for f in D if int(f)>=42636}))
print(len(H),"tested,",len(T),"different");[print(i+1,t["e"],t["t"]) for i,t in enumerate(T)]
json.dump(T,open("detect/poss.json","w"));p=open("page.html",encoding="utf8").read()
def r(a,b):
    global p
    assert p.count(a)==1,(p.count(a),a);p=p.replace(a,b)
if "POSS=" in p:
    p=re.sub(r"/\*P0\*/.*?/\*P1\*/",lambda m:"/*P0*/"+json.dumps(T,separators=(",",":"))+"/*P1*/",p,flags=re.S)
else:
    r(";function group(){",",POSS=/*P0*/"+json.dumps(T,separators=(",",":"))+"/*P1*/;let pi=0;const setQ=()=>{if(!tOn)setT();else pi=(pi+1)%POSS.length;ui()};function group(){")
    r("t:setT,","t:setT,p:setQ,");r("const w=T3[fn()];if(w){for(const q of g)","const w=POSS[pi].f[fn()]||T3[fn()];if(w){if(POSS[pi].f[fn()]){const c=T3[fn()]['18'][0];['Possibility '+(pi+1)+' of '+POSS.length+' (P = next)',...POSS[pi].t.split('; '),'error below K '+POSS[pi].e[2]].forEach((t,j)=>r+=lab([c[0]-120,c[1]+(180+j*17)],t,'#ff7ad9'))}for(const q of g)")
if "for(const z of['K','K2'])" not in p:
    r("'error below K '+POSS[pi].e[2]].forEach(","'error below K '+POSS[pi].e[2]].forEach(")
    r("t,'#ff7ad9'))}for(const q of g)","t,j===1?'#ffe14a':'#ff7ad9'));for(const z of['K','K2'])if(w[z]){r+='<path d=\"M'+w[z].map(p=>un(p).join(' ')).join('L')+'\" stroke=\"#ffe14a\" stroke-width=\"'+3/s+'\" fill=\"none\"/>'}if(w.K)r+=lab(w.K[29],'K','#ffe14a')}for(const q of g)")
open("page_new_poss.html","w",encoding="utf8").write(p);open("detect/p.js","w",encoding="utf8").write(p[p.rindex("<script>")+8:p.rindex("</script>")]);open("_test/page.html","w",encoding="utf8").write(p.replace("function group(){","window.X={go:n=>go(ix(n))};function group(){",1))
