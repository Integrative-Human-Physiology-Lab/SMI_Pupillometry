# put the frame 1 lashes and their followed positions (frames 2..11) into lines_new.json, same number = same lash
import json
L=json.load(open("lines.json"));L["lines"]=[q for q in L["lines"] if q["view"]!="clip2_open"];add=lambda n,f,p:L["lines"].append(dict(line=int(n),n=str(n),view="clip2_open",frame=f,only=1,pts=[[round(a+900,1),round(b,1)] for a,b in p]))
for n,p in json.load(open("detect/f1c.json")).items():add(n,42609,p)
ID=[64,65,66,70,68,71,72];C=json.load(open("detect/chain2.json"))
for f in range(42610,42620):
    for n,p in zip(ID,C[str(f)]):add(n,f,p)
L["version"]=str(int(L["version"])+1);json.dump(L,open("lines_new.json","w"));print(L["version"],len(L["lines"]))
