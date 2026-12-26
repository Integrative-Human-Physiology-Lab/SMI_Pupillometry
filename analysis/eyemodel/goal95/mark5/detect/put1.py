# lines_new.json: frame 1 (f1c), frame 2 full length and frames 3..11 carried without bending (f2c), each cut where the lash network no longer supports it
import sys;sys.path[:0]=["detect","."]
from feat import *
from scipy.ndimage import map_coordinates as mc
L=json.load(open("lines.json"));L["lines"]=[q for q in L["lines"] if q["view"]!="clip2_open"];add=lambda n,f,p:L["lines"].append(dict(line=int(n),n=str(n),view="clip2_open",frame=f,only=1,pts=[[round(a+900,1),round(b,1)] for a,b in p]))
for n,p in json.load(open("detect/f1c.json")).items():add(n,42609,p)
J=json.load(open("detect/f2c.json"));cut={}
for g in range(42610,42620):
    N=cv2.GaussianBlur(cv2.imread(f"v/lashnet/{g}.png",0).astype(np.float32)/255,(0,0),2)
    for n,p in J[str(g)].items():
        q=np.array(p);v=mc(N,[q[:,1],q[:,0]],order=1);k=len(q)
        if g>42610:
            while k>6 and v[max(0,k-3):k].mean()<.18:k-=1
        cut.setdefault(n,[]).append(round(k/len(q),2));add(n,g,q[:k].tolist())
print("share of the full length shown, frames 2..11:");[print("  ",n,c) for n,c in cut.items()]
L["version"]=str(int(L["version"])+1);json.dump(L,open("lines_new.json","w"))
