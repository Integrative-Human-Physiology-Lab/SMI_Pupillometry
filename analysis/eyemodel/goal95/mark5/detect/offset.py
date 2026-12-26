# is there one common shift between drawn lines and dark lashes? Best (dx,dy) per line in the frame where it was drawn; plus direct check: my crop vs the page's own PNG
from visible import *
def best(p,f):
    r=resp(f);q=rs(p,30);d=np.gradient(q,axis=0);a=(np.degrees(np.arctan2(d[:,1],d[:,0]))%180/10).round().astype(int)%len(TH);S={}
    for dx in range(-9,10):
        for dy in range(-9,10):S[dx,dy]=r[a,np.clip(q[:,1]+dy,2,1076).astype(int),np.clip(q[:,0]+dx,2,W-6).astype(int)].mean()
    return S
def rep(n,LS):
    T=None
    for p,f in LS:
        S=best(p,f);A=np.array([[S[x,y] for x in range(-9,10)] for y in range(-9,10)]);T=A if T is None else T+A
    i=np.unravel_index(T.argmax(),T.shape);print(n,len(LS),"lines: best common shift dx %d dy %d | score there %.3f, at zero %.3f"%(i[1]-9,i[0]-9,T.max()/len(LS),T[9,9]/len(LS)))
V5=[(np.array(v)-[900,0],int(k)) for q in m.values() if q["kind"]=="lash" for k,v in q["keys"].items()]
for p,f in V5:rep(" Valentin's, frame %d"%(f-42699),[(p,f)])
rep("Valentin's all",V5)
Ls=json.load(open("lines.json"))["lines"]
for v in sorted({t["view"] for t in Ls}):rep("mine "+v,[(np.array(t["pts"])-[900,0],t["frame"]) for t in Ls if t["view"]==v])
f=42711;P=cv2.imread(f"f/{f}.png",0);I_=im(f);print("page png",P.shape,"detector crop",I_.shape)
t=I_[500:760,250:600].astype(np.uint8);z=cv2.minMaxLoc(cv2.matchTemplate(P,t,cv2.TM_CCOEFF_NORMED));print("crop (250,500) found in page png at",z[3],"corr %.3f"%z[1])
