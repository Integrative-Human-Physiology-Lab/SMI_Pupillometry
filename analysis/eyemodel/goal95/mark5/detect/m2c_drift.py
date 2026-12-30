# is it measuring error or real drift inside an opening? alternate frames (same time span) against first/second half; and place against time in 4 parts
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/m2b_direct.py").read();exec(s.split('\nif __name__=="__main__":')[0])
def job3(e):
    AF=affs();T=dens(np.nonzero(ep==e)[0]);Uc,S_=cost(T,.012);z,m=solve(Uc,.02,.4);Yj=[list(moves(al[i]))[z[i]][1] for i in range(N)];st=strips(e,Yj,AF);n=len(st);h=n//2;av=lambda S,i:np.mean([q[i] for q in S],0);o=[]
    pair4=[k for k in range(n) if k%4 in(0,3)];rest=[k for k in range(n) if k%4 in(1,2)]
    for i in range(N):
        f=line(av(st,i));L=[line(av([st[k] for k in K_],i))[1] for K_ in(range(h),range(h,n),range(0,n,2),range(1,n,2),pair4,rest)];q=[line(av([st[k] for k in K_],i))[1] for K_ in np.array_split(np.arange(n),4)];o.append([f[0]]+L+q)
    return int(e),n,np.array(o),NO
if __name__=="__main__":
    with ProcessPoolExecutor(8) as ex:R=list(ex.map(job3,Lg))
    A=np.concatenate([r[2] for r in R]);st_=A[:,0]>=np.median(A[:,0])
    for nm,k in(("all",np.ones(len(A),bool)),("stronger half",st_)):
        for l,a,b in(("first / second half",1,2),("every other frame",3,4),("frames 0,3 / 1,2 of 4",5,6)):d=np.abs(A[k,a]-A[k,b]);print("%-14s %-22s differ mean/median %.2f/%.2f px, within .3 px %.2f"%(nm,l,d.mean(),np.median(d),(d<.3).mean()))
        q=A[k,7:];print("%-14s quarters 1-2 %.2f, 1-3 %.2f, 1-4 %.2f (median |difference|)"%(nm,*[np.median(np.abs(q[:,0]-q[:,j])) for j in(1,2,3)]))
    # shared drift: do neighbours drift alike?
    c=[]
    for e,n,o,_ in R:
        d=o[:,2]-o[:,1];M=np.array([x.mean(0) for x in al])
        for i in range(N):
            for j in range(i+1,N):
                g=np.hypot(*(M[i]-M[j]));s_=NO[i]@NO[j]
                if abs(s_)>.8:c.append((g,d[i]*np.sign(s_),d[j]))
    c=np.array(c);print("drift alike (r): pairs < 25 px %.2f, 25-60 %.2f, > 60 %.2f"%tuple(np.corrcoef(c[k,1],c[k,2])[0,1] for k in(c[:,0]<25,(c[:,0]>=25)&(c[:,0]<60),c[:,0]>=60)))
    pickle.dump(R,open("detect/m2c_drift.pkl","wb"));print("DRIFTDONE")
