"""clump_lines.json drawn on the raw middle frames: raw | lines with identity (number) in colour, without identity in grey"""
from gc_clump import *
d=json.load(open(OUT+"clump_lines.json")); S=3; F=[]; pal=[(80,80,255),(80,255,80),(255,160,60),(60,230,255),(255,80,255),(255,255,80),(160,160,255),(120,255,200),(0,160,255)]
for g,n in NAME.items():
    f=d["middle_frames"][n]; W=[(l,l["views"][n]) for l in d["lines"] if l["views"][n].get("xy")]; A=np.concatenate([v["xy"] for _,v in W]); c=(A.min(0)+A.max(0))/2; x0,y0=(c-[205,150]).astype(int); im=raw(GR[g][0],f)[max(y0,0):y0+300,x0:x0+410]; y0=max(y0,0); b=cv2.resize(cv2.cvtColor(np.clip((im-30)*1.6,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR),None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC); q=b.copy()
    for l,v in W:
        p=(np.array(v["xy"])-[x0,y0]+.5)*S; col=pal[l["line"]%9] if v["id"] is not None else (170,170,170); cv2.polylines(q,[np.round(p*16).astype(np.int32)],False,col,1,cv2.LINE_AA,4)
        if v["id"] is not None: cv2.putText(q,str(v["id"]),tuple(int(t) for t in p[len(p)//2]+[4,0]),0,.55,col,1,cv2.LINE_AA)
    cv2.putText(b,f"{n}, raw frame {f}",(8,24),0,.7,(80,255,255),2); F.append(np.hstack([b,q])); cv2.imwrite(OUT+f"REVIEW/clump_lines_{n}.png",F[-1])
h=min(a.shape[0] for a in F); cv2.imwrite(OUT+"REVIEW/clump_lines.png",np.vstack([a[:h] for a in F]))
