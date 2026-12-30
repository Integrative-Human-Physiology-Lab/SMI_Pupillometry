# adds idcard/rt4.py (Kalman + lash memory) in front of the other versions; label a=b/c: unsure which old lash it is
import sys,json,pickle
sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))+"/idcard")
import rt,lash_strip as S
P="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/review/";D=json.load(open(P+"data.json"));B=pickle.load(open(S.K.OUT+"rt4.pkl","rb"));N="Lashes fixed on the lid, with memory";r1=lambda q:[[round(float(x)+.5,1),round(float(y)+.5,1)] for x,y in q];V={};L={};G={}
for c in B:
    T=sorted(B[c],key=lambda x:(min(x["h"]),x["h"][min(x["h"])][:,0].mean()));no={x["id"]:i+1 for i,x in enumerate(T)};k=str(c);V[k]={};L[k]={};G[k]={}
    for f in rt.FF[c]:
        V[k][str(f)]=[r1(x["h"][f]) if f in x["h"] else None for x in T];L[k][str(f)]=[int(f in x["seen"]) for x in T];G[k][str(f)]={i:"%d=%s"%(i+1,"/".join(str(no[j]) for j in list(x["maybe"][f])[:3] if j in no)) for i,x in enumerate(T) if f in x["maybe"]}
D["versions"]={N:V,**{a:b for a,b in D["versions"].items() if a!=N}};D["live"][N]=L;D["tag"][N]=G;D["start"]["3"]=6;json.dump(D,open(P+"data.json","w"));print("page data written")
