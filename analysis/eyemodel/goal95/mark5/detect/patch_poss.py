# T holds several possibilities (Valentin #105): P flips. From every tested arrangement (long.json, long2.json, many2.json), sorted by the error below K on unseen frames; near-duplicates (lines within 4 px, same order) kept once.
import sys,json,os,re;sys.path[:0]=["toolbox","detect"]
from same_hair import curve,sub
from lineup import *
D=json.load(open("detect/trident_long.json"));K=json.load(open("detect/ktip.json"));Q=("18","?","19");H=[]
for fn in("long.json","long2.json"):
    for nm,h in json.load(open("detect/"+fn)).items():
        only=nm.startswith("only");run=[not nm.startswith("stops") and (not only or nm.split()[1]==q) for q in Q];H.append(dict(run=run,front=["in front" in nm]*3,L=h["L"],a=h["a"],b=h["b"],e=np.array(h["test"]).mean(0)))
if os.path.exists("detect/many2.json"):
    for h in json.load(open("detect/many2.json")):H.append(dict(run=h["h"]["run"],front=h["h"]["front"],L=h["L"],a=h["a"],b=h["b"],e=np.array(h["test"]).mean(0)))
def toK(f,q,a):
    n=int(f)-42608;k=np.array(K[str(max(n,29))])-[900,0];h=rs(sub(D[f][q]),60)[:57];s=h[-1]-h[-14];th=np.arctan2(s[1],s[0]);p=h[-1].copy();d=0
    while p[1]<np.interp(p[0],k[:,0],k[:,1]) and d<120:p=p+[np.cos(th),np.sin(th)];d+=1
    return d
def lines(h,f):
    n=int(f)-42608;o={}
    for i,q in enumerate(Q):
        c=curve(q,h["run"][i],h["L"][i],h["a"][i],h["b"][i],0 if h["run"][i] else toK(f,q,0),n);m=np.hypot(*(c-sub(D[f][q])[-1]).T).argmin();o[q+"d"]=np.round(rs(c[max(m-1,0):],12)+[900,0],1).tolist()
    return o
H.sort(key=lambda h:h["e"][2]);S=[];T=[]
for h in H:
    x=lines(h,"42644");w=lambda h,i:(h["front"][i] if h["run"][i] else None)
    if any([w(h,i) for i in range(3)]==[w(g,i) for i in range(3)] and max(np.hypot(*(np.array(x[q+"d"])-np.array(y[q+"d"])).T).mean() for q in Q)<4 for g,y in S):continue
    S.append((h,x));T.append(dict(t="; ".join(q+(" stops at K" if not h["run"][i] else " long, in front of K" if h["front"][i] else " long, behind K") for i,q in enumerate(Q)),e=[round(float(v),2) for v in h["e"]],f={f:lines(h,f) for f in D if int(f)>=42636}))
print(len(H),"tested,",len(T),"different");[print(i+1,t["e"],t["t"]) for i,t in enumerate(T)]
json.dump(T,open("detect/poss.json","w"));p=open("page.html",encoding="utf8").read()
def r(a,b):
    global p
    assert p.count(a)==1,(p.count(a),a);p=p.replace(a,b)
if "POSS=" in p:p=re.sub(r"/\*P0\*/.*?/\*P1\*/",lambda m:"/*P0*/"+json.dumps(T,separators=(",",":"))+"/*P1*/",p,flags=re.S)
else:
    r(";function group(){",",POSS=/*P0*/"+json.dumps(T,separators=(",",":"))+"/*P1*/;let pi=0;const setQ=()=>{if(!tOn)setT();else pi=(pi+1)%POSS.length;ui()};function group(){")
    r("t:setT,","t:setT,p:setQ,");r("const w=T3[fn()];if(w){for(const q of g)","const w=POSS[pi].f[fn()]||T3[fn()];if(w){if(POSS[pi].f[fn()]){const c=T3[fn()]['18'][0];['Possibility '+(pi+1)+' of '+POSS.length+' (P = next)',...POSS[pi].t.split('; '),'error below K '+POSS[pi].e[2]].forEach((t,j)=>r+=lab([c[0]-120,c[1]+(180+j*17)],t,'#ff7ad9'))}for(const q of g)")
open("page_new_poss.html","w",encoding="utf8").write(p);open("detect/p.js","w",encoding="utf8").write(p[p.rindex("<script>")+8:p.rindex("</script>")]);open("_test/page.html","w",encoding="utf8").write(p.replace("function group(){","window.X={go:n=>go(ix(n))};function group(){",1))
