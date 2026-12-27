# Clump K from Valentin's 14 strands: every strand ends where it is seen, or joins another strand it points to. Joins are found by rule (gap, direction), in most frames; every on/off combination is a version. None joined = Valentin's K 1.
import json,numpy as np,itertools
R=json.load(open("detect/strands.json"));FR=list(R);G={f:[np.array(q["p"],float) for q in R[f]["g"]] for f in FR}
L5=json.load(open('detect/lash5.json'))
for f in FR:G[f][7]=np.array(L5[f],float)   # strand 8 is Lash 5: traced to its tip (Valentin, 2026-12-27)
O7=7;L66={f:np.array(next(q["p"] for q in R[f]["long"] if q["n"]==66),float) for f in FR}
LOW={p["f"]["42615"] is None or 0:0 for p in []};_P={p["n"]:p for p in json.load(open("detect/pairs_before54.json"))};ON={f:np.array(_P["?|one|on"]["f"][f]["K"],float) for f in FR}   # K's path running on below
u=lambda v:v/(np.hypot(*v)+1e-9)
def links(f):
    P=G[f];o={}
    for i,a in enumerate(P):
        for j,b in enumerate(P):
            if i==j:continue
            n=np.hypot(*(b-a[-1]).T);k=int(n.argmin())
            if k>=len(b)-3 or n[k]>28:continue
            t=u(a[-1]-a[-min(len(a),5)]);tb=u(b[min(k+3,len(b)-1)]-b[max(k-3,0)]);ang=np.degrees(np.arccos(np.clip(t@tb,-1,1)))
            if ang<48 and (n[k]<8 or u(b[k]-a[-1])@t>.5):o[i,j]=k
        for nm,b in(("tip",L66[f]),("below",ON[f])):
            n=np.hypot(*(b-a[-1]).T);k=int(n.argmin());t=u(a[-1]-a[-min(len(a),5)])
            if k<len(b)-2 and n[k]<10 and b[-1]@[1,0]>a[-1,0]+15 and t@u(b[min(k+3,len(b)-1)]-b[max(k-3,0)])>.75:o[i,nm]=k
    return o
LK={f:links(f) for f in FR};cnt={}
for f in FR:
    for k in LK[f]:cnt[k]=cnt.get(k,0)+1
ALL=sorted([k for k,c in cnt.items() if c>=5],key=str)   # joins are decided in frames 4-11 and then hold for the whole clip
X=json.load(open("detect/strands_all.json"));AF_=json.load(open("detect/allframes.json"));REST=[f for f in X if f not in FR];HAIR=("42609","42610","42611","42627")   # HAIR: only whole hairs seen
for f in REST:
    G[f]=[np.array(q,float) for q in X[f]["g"]];L66[f]=np.array(X[f]["H"]["h66"],float);w=np.array(X[f]["T"]["?"],float);d=np.hypot(*(w[None]-L66[f][:,None]).transpose(2,0,1));a,b=np.unravel_index(d.argmin(),d.shape);k=min(b+4,len(w)-2);ON[f]=np.vstack([L66[f][:a+1],w[k:]])
def hairs(f):r=AF_[f];return {str(q["n"]):np.array(q["p"],float) for q in r["long"] if q["n"] in(65,66,67,73,68,71,72)}
def bridge(a,b):
    d=np.hypot(*(b[0]-a[-1]))
    if d<3:return np.vstack([a,b[1:]])
    ta=u(a[-1]-a[-min(len(a),5)])*d;tb=u(b[min(4,len(b)-1)]-b[0])*d;s=np.linspace(0,1,8)[1:-1,None];return np.vstack([a,(2*s**3-3*s**2+1)*a[-1]+(s**3-2*s**2+s)*ta+(3*s**2-2*s**3)*b[0]+(s**3-s**2)*tb,b])
def form(f,on):            # on: dict strand -> where it goes
    P=G[f];used=set()
    def run(i,seen=()):
        a=P[i]
        if i not in on or i in seen:return a
        j=on[i];b=L66[f] if j=="tip" else ON[f] if j=="below" else run(j,seen+(i,))
        s=np.hypot(*(b[:len(b) if j in("tip","below") else len(P[j])]-a[-1]).T);k=int(s.argmin())
        if j not in("tip","below") and k<=1:used.add(j)
        k=min(k+(3 if s[k]<6 else 1),len(b)-2) if k>1 else k
        if j in("tip","below"):      # leave room for a smooth bend: go on along the target by at least 2.5 gaps
            d=np.r_[0,np.cumsum(np.hypot(*np.diff(b,axis=0).T))];k0=int(s.argmin());k=min(max(k,int(np.searchsorted(d,d[k0]+2.5*s[k0]))),len(b)-2)
        if len(b)-k>3 and j not in("tip","below"):   # never step backwards: start on the target ahead of the end of a
            t=u(a[-1]-a[-min(len(a),5)])
            while k<len(b)-3 and ((b[k]-a[-1])@t<1.2*abs(np.cross(t,b[k]-a[-1])) or np.hypot(*(b[k]-a[-1]))<3) and k>1:k+=1
        z=bridge(a,b[k:]);d=np.r_[0,np.cumsum(np.hypot(*np.diff(z,axis=0).T))];w=np.linspace(0,d[-1],max(int(d[-1]/5),12));z=np.c_[np.interp(w,d,z[:,0]),np.interp(w,d,z[:,1])]
        for _ in range(3):z[1:-1]=z[1:-1]*.5+(z[:-2]+z[2:])*.25
        return z
    H={i:run(i) for i in range(len(P))};return {("j" if i in on else "s")+str(i):np.round(q,1).tolist() for i,q in H.items() if i not in used}
name=lambda k:f"{k[0]+1} runs to K's tip" if k[1]=="tip" else f"{k[0]+1} runs on below K" if k[1]=="below" else f"{k[0]+1} joins {k[1]+1}"
opt={}
for a,b in ALL:opt.setdefault(a,[None]).append(b)
TOTAL=int(np.prod([len(v) for v in opt.values()]))
SHOW=[("nothing joined = your K 1",{})]+[(name(k),dict([k])) for k in ALL]
for a in(4,"tip","below"):
    for b in("tip","below"):SHOW.append((name((0,a))+", "+name((9,b)),{0:a,9:b}))
full={a:next((b for b in v[1:] if b not in("tip","below")),v[1]) for a,v in opt.items()};SHOW.append(("everything joined",full))
if __name__=="__main__":
    for i in range(14):
        c=[G[f][i][0]-G["42615"][i][0] for f in FR];print("strand",i+1,"start move over frames",np.round(np.ptp(c,0),0),end="; ")
    print("\njoins found:",[(name(k),cnt[k]) for k in sorted(cnt,key=str)]);print("versions:",TOTAL)
    f="42615";same=max(np.abs(np.array(form(f,{})["s%d"%i])-np.array(R[f]["g"][i]["p"])).max() for i in range(14) if i!=7);print("none joined against his K 1, largest difference px:",same)
