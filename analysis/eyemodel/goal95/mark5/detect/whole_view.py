# measured pattern | model | left over, at 4 lid heights (gain .2, heights from all lid heights); ceiling = early against late halves
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/whole_pattern.py").read();exec(s[:s.index('RU=[("none"')].replace('if __name__!="__main__":raise SystemExit',""))
from wp_fit import fit
GG,BB=templates("gain",.2);ix,x,tr=fit(GG.sum(0),BB.sum(0));print("strength per lash",{k[6:]:(round(float(HT[i%nh]),1),round(float(v),3)) for k,i,v in zip(KS,ix,x)},"explained in fit %.3f"%(-tr/8))
def pat(A,i):
    A=A.astype(np.float32);bad=~np.isfinite(A);w=(~bad).astype(np.float32);g=np.where(bad,0,np.log(np.nan_to_num(A)+4)).astype(np.float32);bl=lambda q:cv2.GaussianBlur(g,(0,0),q)/np.maximum(cv2.GaussianBlur(w,(0,0),q),.05);d=np.clip(np.where(bad,0,100*(bl(16)-bl(2))),-15,15).astype(np.float32)[::2,::2];return blur(T(d)[None,None],1.)[0,0,::2,::2],T((cv2.dilate(bad.astype(np.uint8),np.ones((25,25)))[::4,::4]>0))
c=[]
for i in use:
    M=L.M[L.FR[i]]
    if "a" in M and "b" in M:
        a,ba=pat(M["a"],i);b,bb=pat(M["b"],i);m=MK[i]&(ba<.5)&(bb<.5);v=torch.corrcoef(torch.stack([a[m],b[m]]))[0,1];c.append(round(float(v),2))
print("early against late r on the same region",c)
im=[]
for i in(0,1,2,5):
    d=blur(T(np.nan_to_num(L.D[i]).astype(np.float32))[None,None],1.)[0,0,::2,::2][MK[i]];sc=(d-d.mean()).norm();h=T(HT.cpu().numpy());P=torch.zeros(len(Y[i]),device=dv);O=[]
    for q,k in enumerate(KS):
        p=L.P[k][i]
        if p is None:continue
        hh=PF[ix[q]%nh]+.2*z[i]*u;X=lift(T(p)[None],hh[None]);n_,f_=cast(X,LP["near"]),cast(X,LP["far"]);I=(render(n_)+render(f_))[0][MK[i]];P+=float(x[q])*(I-I.mean());O.append((k,p,n_[0].cpu().numpy(),x[q]))
    y=int(L.lid[i][380])//4-2;row=[]
    for V in(Y[i],P,Y[i]-P):
        g=np.full((270,197),np.nan,np.float32);g[MK[i].cpu().numpy()]=(V*sc).cpu().numpy();v=np.where(np.isfinite(g),np.clip(150-g*11,0,255),60).astype(np.uint8)[y:y+75,48:165];v=cv2.cvtColor(cv2.resize(v,None,fx=5.4,fy=5.4,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
        if V is P:
            for k,p,s_,st in O:
                if st>1e-4:cv2.polylines(v,[np.round((s_/4-[48,y])*5.4).astype(np.int32)],False,(0,200,255),1,16);cv2.putText(v,k[6:],tuple(int(a) for a in (s_[-1]/4-[48,y])*5.4),0,.5,(0,200,255),1,16)
        row.append(v)
    im.append(np.hstack(row))
cv2.imwrite("nets/whole_view.png",np.vstack(im))
