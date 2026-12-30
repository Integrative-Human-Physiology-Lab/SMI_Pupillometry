# followed lashes -> data.json for the review page. xy in picture pixels (page adds .5)
import sys,json,pickle,os
sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))+"/idcard")
import lash_strip as S
OUT="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/review/data.json";LOW={0:30,1:21,2:49,4:35};V={}
def pack(o,F):return {str(f):[[ [round(float(x)+.5,1),round(float(y)+.5,1)] for x,y in S.K.toxy(f,q)[::3]] for q in o[f][0]] for f in F}
FF={c:[f for q,f in S.FR if q==c] for c in LOW}
for c,t,own,o in pickle.load(open(S.K.OUT+"band.pkl","rb")):
    if own:V.setdefault("Whole band first (newest)",{})[c]=pack(o,FF[c])
for c,t,nm,o in pickle.load(open(S.K.OUT+"strip.pkl","rb")):
    if nm=="full" and c in LOW:V.setdefault("Lash strips only (older)",{})[c]=pack(o,FF[c])
json.dump(dict(versions=V,low=LOW,frames=FF,lid={str(f):round(S.H[f],1) for c in LOW for f in FF[c]},single={str(f):[[[round(float(x)+.5,1),round(float(y)+.5,1)] for x,y in q["pts"][::4]] for q in S.C[f]] for c in LOW for f in FF[c]}),open(OUT,"w"));print(os.path.getsize(OUT)//1000,"kB",{k:list(v) for k,v in V.items()})
