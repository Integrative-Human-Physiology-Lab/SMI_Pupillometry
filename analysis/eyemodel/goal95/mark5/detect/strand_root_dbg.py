import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_root.py").read().split('\nif __name__=="__main__":')[0])
def dbg(a):
    cv2.setNumThreads(1);nm,fr,sd=a;G=S.motion(nm,fr);I=[cv2.imread(f"f/{f}.png",0) for f in G["F"]];J,Tr=S.plant(I,G,sd);kd=list(S.KIND);_,Q=S.run(J,G,.5);return a,G,J[::2],Tr,kd,Q
if __name__=="__main__":
    with Pool(8) as p:R=p.map(dbg,[(nm,fr,sd) for nm,fr in(("mt4a",50006),("mt4",50040)) for sd in range(40,45)],chunksize=1)
    assert all(sum(r[4])==12 for r in R);    pickle.dump(R,open("detect/strand_root_dbg.pkl","wb"));print("hairs",[len(r[3]) for r in R],"kinds",[len(r[4]) for r in R],R[0][4][-14:])
    for kw in(dict(),dict(maxa=12.,cone=12.),dict(reach=25.),dict(reach=25.,maxa=12.,cone=12.),dict(reach=12.),dict(reach=12.,maxa=30.,cone=30.)):
        A=dict(right=0,wrong_part=0,strand_bad_before=0,should_not=0);W=[0,0];gain=[]
        for a,G,J,Tr,kd,Q in R:
            T=[S.res(c) for c in Tr];hh=lambda p:p[1]-np.interp(p[0],S.X,G["lid"]);Z=share(Q,G,J,**kw);Qs=sorted(range(len(Q)),key=lambda i:hh(S.trim(Q[i][0])[0]));own=lambda z:max(((cKDTree(t).query(z)[0]<3).mean(),n) for n,t in enumerate(T))
            for i,z in zip(Qs,Z):
                b=own(S.trim(Q[i][0]))
                if z[2]:
                    f=own(z[0])[0]
                    if b[0]<.8:A["strand_bad_before"]+=1
                    elif f>=.85:A["right"]+=1
                    elif np.hypot(*(T[b[1]][0]-z[0][0]))>9:A["should_not"]+=1
                    else:A["wrong_part"]+=1
            c0,_=S.score(Q,Tr);c1,_=S.score([(z[0],z[1]) for z in Z],Tr);k=np.array(kd)==1;gain.append((c0[k].mean(),c1[k].mean(),(c0[k]>=.8).sum(),(c1[k]>=.8).sum(),c0[~k].mean(),c1[~k].mean(),k.sum()))
        q=np.array(gain);print(kw,A,"| shared-root hairs: length %.2f -> %.2f, whole %d -> %d of %d | others %.2f -> %.2f"%(q[:,0].mean(),q[:,1].mean(),q[:,2].sum(),q[:,3].sum(),q[:,6].sum(),q[:,4].mean(),q[:,5].mean()),flush=True)
