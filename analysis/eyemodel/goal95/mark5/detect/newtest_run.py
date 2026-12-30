import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from newtest import *
if __name__=="__main__":
    ini2();import newtest;N=list(newtest.DN);NEW=[n for n in N if n[0]=="n"];J=[(n,"real",0) for n in N]+[(n,"slid pattern",s) for s in range(24) for n in N]+[(n,"scrambled lid",s) for s in range(12) for n in N]
    with Pool(3,ini2) as P:Z=P.map(match_,J,chunksize=3);Q=dict(P.map(predict_,N,chunksize=1))
    pickle.dump((Z,Q),open("detect/newtest_out.pkl","wb"));r=np.array(list(range(-48,49,4)));c0=[list(r).index(v) for v in SS];R={n:z for n,k,s,z in Z if k=="real"}
    def joint(kind,s,ns):
        M=[(R[n][np.ix_(c0,c0)] if kind=="real" else [z for a,k,t,z in Z if a==n and k==kind and t==s][0]) for n in ns];return float(np.nanmax(np.nanmean(M,0)))
    print("per clip: match in place | slid patterns mean | scrambled mean || unseen shadow prediction real / scrambled")
    for n in N:f=lambda k:np.nanmean([np.nanmax(z) for a,q,s,z in Z if a==n and q==k]);print("%-14s %+.2f | %+.2f | %+.2f || %+.2f / %+.2f"%(n,np.nanmax(R[n][np.ix_(c0,c0)]),f("slid pattern"),f("scrambled lid"),Q[n]["real"],Q[n]["scr"]))
    for lab,ns in(("NEW MOMENTS",NEW),("old clips",[n for n in N if n not in NEW])):
        z=joint("real",0,ns);a=[joint("slid pattern",s,ns) for s in range(24)];b=[joint("scrambled lid",s,ns) for s in range(12)];M=np.nanmean([R[n] for n in ns],0);xx,yy=np.meshgrid(r,r);v=M[np.hypot(xx,yy)>12];v=v[np.isfinite(v)];print("\n%s (%d): in place %.3f | slid patterns mean %.3f max %.3f, as good %d of 24 | scrambled mean %.3f max %.3f, as good %d of 12 | lash picture slid: as good %.0f%%"%(lab,len(ns),z,np.mean(a),max(a),sum(x>=z for x in a),np.mean(b),max(b),sum(x>=z for x in b),100*(v>=z).mean()))
        print("   shadow prediction on unseen frames: real mean %.3f, scrambled %.3f, better in %d of %d"%(np.nanmean([Q[n]["real"] for n in ns]),np.nanmean([Q[n]["scr"] for n in ns]),sum(Q[n]["real"]>Q[n]["scr"] for n in ns),len(ns)))
