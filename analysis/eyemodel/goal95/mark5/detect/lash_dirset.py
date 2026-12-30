# lines from the finder's votes: which list covers the confirmed 42 best, and what is new. picture for looking
import sys,pickle
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/lash_pool.py").read().split('if __name__=="__main__":')[0];exec(s)
def rs(x,n=1.):x=np.asarray(x,float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];q=np.arange(0,d[-1],n);return np.c_[np.interp(q,d,x[:,0]),np.interp(q,d,x[:,1])]
Q=pickle.load(open("detect/lash_dirvote_%s.pkl"%sys.argv[1],"rb"));t=float(sys.argv[2]);HI=float(sys.argv[3]);LO=.8*HI;V=Q["V"][t];TR=trace(V);S=[rs(gf(x+lo,2.,axis=0,mode="nearest")) for x,_ in TR];S=[x for x in S if len(x)>=16];AL=np.concatenate(S);tk=cKDTree(AL);print("lines %d, total %d px"%(len(S),sum(map(len,S))));cv=np.array([(tk.query(c)[0]<2.5).mean() for c in al]);one=np.array([cover(c,S) for c in al]);print("42 confirmed: covered by any line %.2f, by one line %.2f, >= .8 by one: %d | poorly covered:"%(cv.mean(),one.mean(),(one>=.8).sum()),[(i if i<len(C) else "N%d"%(i-len(C)),round(float(v),2)) for i,v in enumerate(cv) if v<.5]);k=cKDTree(np.concatenate([rs(c) for c in al]));print("length not on any confirmed lash: %d px"%(k.query(AL)[0]>2.5).sum())
pickle.dump(S,open("detect/lash_dirset.pkl","wb"));rows=[]
for h in(62200,55637):
    X=np.concatenate(OUT[h]["X"]);c=np.linalg.lstsq(np.c_[A,np.ones(len(A))],X,rcond=None)[0];I=cv2.createCLAHE(3,(6,6)).apply(cv2.imread(("fresh2/" if h>=56000 else "fresh/")+f"{h}.png",0));x0,y0=(X.min(0)-40).astype(int).clip(0);Z=2.6;B=cv2.cvtColor(cv2.resize(I[y0:y0+300,x0:x0+560],None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);O=B.copy()
    for i,x in enumerate(S):col=cv2.cvtColor(np.uint8([[[int(i*67)%180,190,255]]]),cv2.COLOR_HSV2BGR)[0,0];cv2.polylines(O,[(((np.c_[x,np.ones(len(x))]@c)-[x0,y0])*Z*8).round().astype(np.int32)],False,tuple(int(v) for v in col),1,cv2.LINE_AA,3)
    rows+=[B,O]
cv2.imwrite("nets/lash_dirset.png",np.vstack(rows[:2]))
