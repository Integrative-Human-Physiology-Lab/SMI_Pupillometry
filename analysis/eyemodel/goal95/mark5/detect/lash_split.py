# which lashes are really ONE hair? held-out error per lash and per place along it (plate + depth); and: do the root half and the tip half of a lash move together in what is left over?
import sys
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/lash_roots.py").read().split('\nif __name__=="__main__":')[0])
ue=np.unique(ep);p=np.random.default_rng(0).permutation(len(ue));F=[np.isin(ep,ue[p[i::7]]) for i in range(7)];XF,B=MODELS["plate (affine), depth"];E=np.zeros_like(O)
for te in F:
    tr,te=np.nonzero(~te)[0],np.nonzero(te)[0];b=fitr(tr,XF,B,seeds=2);z,s=b[1],b[2];X=np.concatenate([XF(te),N[te]*np.einsum("hpk,hk->hp",B,z)[None,...,None]],-1);y=O[te]-np.einsum("hpk,hk->hp",BZ,s)
    for h in range(L):w=np.arange(L)!=h;q=lstw(X[:,w].reshape(len(te),-1,8),y[:,w].reshape(len(te),-1),np.diag([.3]*6+[1.5]*2));E[te,h]=y[:,h]-np.einsum("tpk,tk->tp",X[:,h],q)
ag=np.array([OUT[h]["agree"] for h in H]);m=np.abs(E).mean((0,2));cr=[np.corrcoef(E[:,h,:3].mean(1),E[:,h,3:].mean(1))[0,1] for h in range(L)];dk=np.log1p(np.exp(D["ini"]["dp"])).mean(1);wd=np.exp(D["ini"]["sg"])
import strand_set as SS;A=SS.strands();o=np.argsort(m)
print("lash  source    length  held-out px  root..tip                      halves together r  two starts agree  darkness width")
for h in o:print("%3d  %-9s %4d   %.2f   %s   %5.2f   %.2f   %.2f  %.1f"%(h,A[h][0],2*len(C[h]),m[h],np.abs(E[:,h]).mean(0).round(1).tolist(),cr[h],np.median(ag[:,h]),dk[h],wd[h]))
print("error against length r %.2f, darkness r %.2f, agreement of starts r %.2f"%(np.corrcoef(m,[len(c) for c in C])[0,1],np.corrcoef(m,dk)[0,1],np.corrcoef(m,np.median(ag,0))[0,1]));print("the 13 best lashes: mean %.2f median %.2f | the 13 worst: %.2f %.2f"%(np.abs(E[:,o[:13]]).mean(),np.median(np.abs(E[:,o[:13]])),np.abs(E[:,o[13:]]).mean(),np.median(np.abs(E[:,o[13:]]))))
import cv2;cl=cv2.createCLAHE(3,(6,6));pick=[H[i] for i in np.argsort(l)[np.linspace(4,len(H)-5,4).astype(int)]];pic=[]
for f in pick:
    I=cl.apply(cv2.imread(f"fresh/{f}.png",0));X=OUT[f]["X"];P_=np.concatenate(X);y0=int(max(P_[:,1].min()-40,0));x0=int(max(P_[:,0].min()-40,0));g=cv2.cvtColor(cv2.resize(I[y0:y0+260,x0:x0+500],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);raw=g.copy()
    for h in range(L):
        t=np.clip((m[h]-.5)/1.5,0,1);col=(40,int(255*(1-t)),int(255*t));q=((X[h]-[x0,y0])*2);cv2.polylines(g,[(q*8).round().astype(np.int32)],False,col,1,cv2.LINE_AA,3);cv2.putText(g,str(h),tuple(int(v) for v in q[len(q)//2]+[3,0]),0,.4,(0,255,255),1,cv2.LINE_AA)
    cv2.putText(raw,f"frame {f}, video only",(8,18),0,.5,(255,255,255),1);cv2.putText(g,"placed lashes: green = predicted well, red = badly",(8,18),0,.5,(255,255,255),1);pic.append(np.hstack([raw,g]))
w=min(x.shape[1] for x in pic);hh=min(x.shape[0] for x in pic);cv2.imwrite("nets/lash3d_check.png",np.vstack([x[:hh,:w] for x in pic]))
