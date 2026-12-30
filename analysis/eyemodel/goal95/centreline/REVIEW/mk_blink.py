# adds the two through-the-blink runs (idcard/blinkrun.py) in front of the other versions
import sys,json,pickle
sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))+"/idcard")
import rt,lash_strip as S
P="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/review/";D=json.load(open(P+"data.json"));B=pickle.load(open(S.K.OUT+"blinkrun.pkl","rb"));r1=lambda q:[[round(float(x)+.5,1),round(float(y)+.5,1)] for x,y in q];N={"lid from the GPU search":"Blink: lid move from GPU search","lid from Kalman alone":"Blink: lid move from Kalman alone"};V={};D["start"]={}
for k,nm in N.items():
    V[nm]={};D["live"][nm]={}
    for c,t in rt.LOW.items():
        TT=sorted(B[k,c],key=lambda x:(min(x["h"]),x["h"][min(x["h"])][:,0].mean()));F=rt.FF[c];V[nm][str(c)]={str(f):[r1(x["h"][f]) if f in x["h"] else None for x in TT] for f in F};D["live"][nm][str(c)]={str(f):[int(f in x["seen"]) for x in TT] for f in F}
        D["start"][str(c)]=next((i for i in range(max(0,t-14),t) if abs(S.H[F[i+1]]-S.H[F[i]])>18),max(0,t-8))
D["versions"]={**V,**{k:v for k,v in D["versions"].items() if k not in V}};json.dump(D,open(P+"data.json","w"));print({int(c)+1:s+1 for c,s in D["start"].items()})
