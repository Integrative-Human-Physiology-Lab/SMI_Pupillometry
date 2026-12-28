# what Valentin sees now: live.json + marks -> view.png
import json,cv2,time,numpy as np,sys
L=json.load(open("live.json"));M=json.load(open("marks.json"));W={k:v for k,v in M.items() if v["kind"]=="verdict"};H=[v for v in M.values() if v["kind"]=="fit"];M={k:v for k,v in M.items() if v["kind"] not in("verdict","fit")};f=str(L["frame"]);im=cv2.imread(f"f/{f}.png");x,y,w,h=L["view"];x0,y0=max(0,int(x)),max(0,int(y));x1,y1=min(960,int(x+w)),min(1080,int(y+h));s=1100/max(x1-x0,1)
V=L.get("shows") or [];o=L.get("strength",100)/100;im=im if not V else np.clip(im*(1-o)+sum(cv2.imread(f"v/{k}/{f}.png").astype(float) for k in V)/len(V)*o,0,255).astype(np.uint8)
q=cv2.resize(im[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC);q=np.clip(q.astype(float)*1.3,0,255).astype(np.uint8);C=dict(lash=(94,224,94),clump=(60,216,255),shadow=(255,184,92))
for i,m in M.items():
    p=m["keys"].get(f)
    if p:
        a=((np.array(p)-[900-.5,-.5]-[x0,y0])*s).astype(np.int32);cv2.polylines(q,[a],m["kind"]!="lash" and m.get("closed",{}).get(f,False),C[m["kind"]],4 if i==L.get("sel") else 2,16);cv2.putText(q,m["name"],tuple(int(v) for v in a[0]),0,.9,C[m["kind"]],2,16)
cv2.imwrite("view.png",q);print("seen %.0f s ago"%(time.time()-L["at"]),{k:L[k] for k in L if k!="at"});print("on this frame:",[(m["name"],len(m["keys"][f]),"-> "+str(m.get("link"))) for m in M.values() if f in m["keys"]]);print("all:",len(M),{m["name"]:(sorted(m["keys"]),m.get("link"),m.get("note")) for m in M.values()})
print("verdicts:",[(v["line"],v["view"],v["says"]) for v in W.values()])
print("shadow fits:",[(v["name"],v["frame"],v.get("lamp"),v.get("h"),v.get("up")) for v in H])
