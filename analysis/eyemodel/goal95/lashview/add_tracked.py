# tracked / re-found frames -> lines.json (frames + 'sure' = likeness per carried frame). limit .4 and the two best starts within 2 px
import json,pickle,numpy as np
d=pickle.load(open("../track/find.pkl","rb"));L=json.load(open("lines_before_tracked.json"));s={}
for f,c,x,sp,_ in d["rest"]:
    if c>=.4 and sp<2:L["frames"][str(f)]=[np.round(l,1).tolist() for l in x];s[str(f)]=round(c,2)
t=pickle.load(open("../track/tracked.pkl","rb"))
for f,x in t["out"].items():
    if str(f) not in L["frames"]:L["frames"][str(f)]=[np.round(l,1).tolist() for l in x];s[str(f)]=round(t["c"][f],2)
L["frames"]=dict(sorted(L["frames"].items(),key=lambda q:int(q[0])));L["sure"]=s;json.dump(L,open("lines.json","w"));print("carried frames",len(s),"all frames with lashes",len(L["frames"]))
