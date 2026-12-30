"""Compare page (8774): RIGHT = the tracker exactly as saved 2026-12-30 08:21 (SAVED/2026-12-30_tracking_works: its lashes, numbers and lid line, nothing rerun). LEFT = same tracker now, new lid line, curved, carrying the SAVED numbers. Both list lashes on a line in >= 8 frames. python run.py tracker/compare_saved.py"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from compare_lid import *
import re
SV=os.environ["LASH_DATA"].replace("new_blinks","SAVED/2026-12-30_tracking_works");NR="SAVED 8:21 this morning, untouched";NL="NOW: curved lid, saved numbers"
def near_pairs(A,B,F):   # the found lines were redone after 8:21, so pair by place: median distance over shared open frames, both ways, < 6 px and parallel
    ok=[f for i,f in enumerate(F) if 2<=i<=19 or i>=32];W=np.full((len(A),len(B)),99.)
    for i,a in enumerate(A):
        for j,b in enumerate(B):
            if a is None:continue
            c=[f for f in ok if f in a["h"] and f in b["h"]][::3]
            if len(c)<3 or np.hypot(*(a["h"][c[0]].mean(0)-b["h"][c[0]].mean(0)))>60:continue
            e=[]
            for f in c:
                p,q=rt.res(a["h"][f],20),rt.res(b["h"][f],20);d=np.hypot(*(p[:,None]-q[None]).transpose(2,0,1));v=abs((rt.dirs(p).mean(0)*rt.dirs(q).mean(0)).sum());e.append(min(np.median(d.min(1)),np.median(d.min(0)))+(30 if v<.85 else 0))
            W[i,j]=np.median(e)
    r,k=LSA(W);return {i:j for i,j in zip(r,k) if W[i,j]<6}
if __name__=="__main__":
    I=pickle.load(open(SV+"/tracker/inventory.pkl","rb"));Q=json.load(open(SV+"/review/data.json"));G=sorted([dict(map(tuple,g)) for g in I["G"] if len(g)>=3],key=lambda g:-len(g));r1=lambda q:[[round(float(x)+.5,1),round(float(y)+.5,1)] for x,y in q];cs=sorted(rt.FF);V={NL:{},NR:{}};L={NL:{},NR:{}}
    with ProcessPoolExecutor(8) as ex:R=dict(ex.map(one,[(c,"root") for c in cs]))
    old=Q["versions"]["Same lash, same number in every blink"];same=0;df=[]
    for c in cs:
        k=str(c);A=I["TT"][c];ia={t["id"]:t for t in A};X=[ia.get(g.get(c)) for g in G];use={id(t) for t in X if t};X+=[t for t in A if id(t) not in use];B=[t for t in R[c,"root"] if len(t["seen"])>=8];m=near_pairs(X,B,rt.FF[c]);Y=[B[m[i]] if i in m else None for i in range(len(X))]+[t for j,t in enumerate(B) if j not in set(m.values())]
        for n,Z in((NL,Y),(NR,X)):V[n][k]={str(f):[r1(t["h"][f]) if t and f in t["h"] else None for t in Z] for f in rt.FF[c]};L[n][k]={str(f):[int(bool(t) and f in t["seen"]) for t in Z] for f in rt.FF[c]}
        for f in rt.FF[c]:
            for a,b in zip(old[k][str(f)],V[NR][k][str(f)]):df.append(a==b)
        print("clip %2d: saved %d lashes, now %d, same lash in both %d"%(c+1,len(A),len(B),len(m)))
    print("right side equals the saved page: %.4f of entries | same found lines then and now: %.3f"%(np.mean(df),np.mean([Q["single"][f]==json.loads(json.dumps(v)) for f,v in json.load(open(O))["single"].items()])))
    D=json.load(open(O));D["versions"].update(V);D["live"].update(L);D["topv"][NR]=Q["top"]
    dd=np.array([np.abs(np.array(Q["top"][f])-np.array(D["top"][f])) for f in D["top"]]);print("lid line saved vs now: median %.0f px, 90 %% %.0f px"%(np.median(dd),np.percentile(dd,90)));json.dump(D,open(O+".tmp","w"));os.replace(O+".tmp",O)
    p=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+"/centreline/REVIEW/page_compare.html";h=open(p,encoding="utf8").read();open(p,"w",encoding="utf8").write(re.sub(r'ver="[^"]*";ver2="[^"]*";',lambda m:'ver="%s";ver2="%s";'%(NL,NR),h))
