"""add the lid line to review page data that already exists (page 8772)"""
import os,sys;_r=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));sys.path[:0]=[_r+"/tracker"]
from parts import *
import json
p=S.K.G95+"centreline/review/data.json";D=json.load(open(p));D["topstep"]=12;D["top"]={str(f):[round(float(y)+.5,1) for y in S.K.TOP[f][:787:12]] for c in D["frames"] for f in D["frames"][c]};json.dump(D,open(p,"w"));h={c:np.array([S.H[f] for f in F]) for c,F in D["frames"].items()}
print("lid line added; one-frame jumps there and back per clip:",{int(c)+1:int(((abs(np.diff(v)[:-1])>10)&(abs(np.diff(v)[1:])>10)&(np.diff(v)[:-1]*np.diff(v)[1:]<0)).sum()) for c,v in h.items()})
