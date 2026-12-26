from trackall import *
import base64
from seeds import even
O={r[0]:r for r in pickle.load(open("maps.pkl","rb"))};S=json.load(open("seeds.json"));o=np.array([BX,BY]);col=[(94,224,94),(94,107,255),(255,184,92),(60,216,255),(240,124,255)]
def M(c,f):d=O[c][3][f];return Map(d["A"],d["c"],d["c2"],d["R"])
def data():
    A=[];q=[]
    for c in range(5):
        for f in range(CL[c][0],CL[c][1]+1):
            if f not in O[c][3]:A+=[np.zeros((ny,nx,2))]*2;q.append(0);continue
            m=M(c,f);A.append(m(NG)-NG);A.append(inv(m,None,NG)-NG);q.append(round(float(O[c][3][f]["q"]),2))
    a=np.round(np.array(A)*8).clip(-32767,32767).astype("<i2");json.dump(dict(nx=nx,ny=ny,sp=SP,x0=BX,y0=BY,k=8,q=q,data=base64.b64encode(a.tobytes()).decode()),open("../phone_trace/site/motion.json","w"));print("motion.json MB",os.path.getsize("../phone_trace/site/motion.json")/1e6)
def sheet(c,LS,fs,name,z=2):
    R=[];seed=O[c][1]
    for f in fs:
        im=np.minimum(full_raw(c,f),190);im=cv2.createCLAHE(2.5,(8,8)).apply(im);m=M(c,f);P=[m(np.array(even(np.array(p)-o,20))) for p in LS.values()];y0=int(np.clip(np.mean([p.mean(0)[1] for p in P])-120,0,BH-240));x0=int(np.clip(np.mean([p.mean(0)[0] for p in P])-190,0,BW-380));a=cv2.cvtColor(cv2.resize(im[y0:y0+240,x0:x0+380],None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);b=a.copy()
        for l,p in zip(LS,P):cv2.polylines(b,[((p-[x0,y0]+.5)*z).astype(int)],False,col[(int(l)-1)%5],2,16)
        cv2.putText(a,"%d  match %.2f"%(f,O[c][3][f]["q"]),(6,24),0,.7,(255,255,255),2);R.append(np.hstack([a,b]))
    if len(R)%2:R.append(R[-1]*0)
    n=len(R)//2;cv2.imwrite(name,cv2.resize(np.hstack([np.vstack(R[:n]),np.vstack(R[n:])]),None,fx=.62,fy=.62,interpolation=cv2.INTER_AREA))
def full_raw(c,f):
    full(c,f);a=CL[c][0]-OFF.get(CL[c][0],0);return band_v(c)[f-a][BY:BY+BH,BX:BX+BW]
def band_v(c):
    import band;return band._c[("v",c)]
if __name__=="__main__":
    for c in(0,1,2):
        LS={k.split("|")[2]:v for k,v in S.items() if k.startswith(f"{c}|")};fs=np.linspace(CL[c][0],CL[c][1],14).astype(int);sheet(c,LS,[f for f in fs if f in O[c][3]],f"trk{c}.png")
    data()
