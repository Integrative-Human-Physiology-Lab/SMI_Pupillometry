# adds the standard real-time tracker (idcard/rt2.py, all found lines given) and clip 4 to data.json. a track that does not exist in a frame = null
import sys,json,pickle
sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))+"/idcard")
import rt2,rt,lash_strip as S
P="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/review/";D=json.load(open(P+"data_before_live.json"));r1=lambda q:[[round(float(x)+.5,1),round(float(y)+.5,1)] for x,y in q];NEW="Real-time Kalman (standard tracker)";V={};M={};info={}
for c in sorted(rt.FF):
    TT,_,ms=rt2.run(c,hide=False);TT=sorted(TT,key=lambda t:(min(t.h),t.h[min(t.h)][:,0].mean()));F=rt.FF[c];V[c]={str(f):[r1(t.h[f]) if f in t.h else None for t in TT] for f in F};M[c]={str(f):[int(f in t.seen) for t in TT] for f in F};info[c]=(len(TT),max(len(t.h) for t in TT))
D["versions"]={NEW:V,**D["versions"]};D["live"]={NEW:M};D["low"]["3"]=0;D["frames"]["3"]=rt.FF[3]
for f in rt.FF[3]:D["lid"][str(f)]=round(S.H[f],1);D["single"][str(f)]=[r1(q["pts"][::4]) for q in S.C[f]]
json.dump(D,open(P+"data.json","w"));print({c+1:v for c,v in info.items()})
