# lines_new.json, view clip2_open: frame 1 (f1c), frame 2 (f2c), frames 3..11 (f3c: frame 3 traced directly, then tracked with a shared bend)
import json
L=json.load(open("lines.json"));L["lines"]=[q for q in L["lines"] if q["view"]!="clip2_open"];add=lambda n,f,p:L["lines"].append(dict(line=int(n),n=str(n),view="clip2_open",frame=f,only=1,pts=[[round(a+900,1),round(b,1)] for a,b in p]))
A={42609:json.load(open("detect/f1c.json")),42610:json.load(open("detect/f2c.json"))["42610"],**{int(g):o for g,o in json.load(open("detect/f3c.json")).items()}}
for g,o in A.items():
    for n,p in o.items():add(n,g,p)
L["version"]=str(int(L["version"])+1);json.dump(L,open("lines_new.json","w"));print(L["version"],len(L["lines"]))
# frame 40: same seven lashes, same numbers
L=json.load(open("lines_new.json"))
for n,m in zip(("80","81","82","83","84","85","86"),(64,65,66,67,68,71,72)):L["lines"].append(dict(line=m,n=str(m),view="clip2_open",frame=42648,only=1,pts=[[round(a+900,1),round(b,1)] for a,b in json.load(open("detect/f40.json"))[n]]))
json.dump(L,open("lines_new.json","w"));print("with frame 40:",len(L["lines"]))
