import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from area_fit import *
import pickle
if __name__=="__main__":
    G=[("dir",(a,e)) for a in range(-70,1,10) for e in range(0,51,10)]
    with Pool(3) as P:R=P.map(one,[(g,m) for m in(2,3,4,5,9) for g in G],chunksize=2)
    pickle.dump(R,open("detect/area_ctrl.pkl","wb"));A=pickle.load(open("detect/area_fit.pkl","rb"))+R
    for m,n in((0,"REAL"),(9,"real, eye ball kept still"),(1,"mirrored"),(2,"moved +55 px"),(3,"moved -55 px"),(4,"moved +90 px"),(5,"moved -90 px")):
        Q=[r for r in A if r[1]==m and r[0] in G];v=np.array([[q[1] for q in r[2]] for r in Q]);k=np.argsort(-v.mean(1));inn=np.array([np.mean([q[0] for q in r[2]]) for r in Q]);j=int(inn.argmax())
        # honest pick: light chosen by the two FITTED frames only, then scored on the third
        fold=[v[int(np.argmax([r[2][t][0] for r in Q])),t] for t in range(3)];print("%-26s best light %s %.2f | mean of best 5: %.2f | light picked without the unseen frame: %.2f (%s)"%(n,Q[k[0]][0][1],v[k[0]].mean(),v[k[:5]].mean(),np.mean(fold)," ".join("%.2f"%x for x in fold)))
