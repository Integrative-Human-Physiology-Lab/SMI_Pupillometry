# are the carried lash positions really on lashes in the blink frames? line evidence on the line against the same line moved sideways
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):import kt5_3d as M
from kt5 import *
from scipy.ndimage import map_coordinates
I=[]
for f in sorted(M.O):
    E=M.ev(f);o=[]
    for P in M.O[f]:
        P=P-[900,0];v=lambda dx:map_coordinates(E,[P[:,1],P[:,0]+dx],order=1).mean();c=[v(d) for d in range(-60,61,3) if abs(d)>=12];o+=[v(0),np.mean(c),100*np.mean(v(0)>np.array(c))]
    print(f-42699,"K on %.2f moved %.2f beats %3.0f%% | trident on %.2f moved %.2f beats %3.0f%%"%tuple(o))
    if f-42699 in(1,5,10,18,27):
        g=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(np.minimum(cv2.imread(f"f/{f}.png",0),190)),8);h=g.copy()
        for q,c in[(q,(80,220,255)) for q in M.KL]+[(q,(217,122,255)) for q in M.TL]:
            z=Q.back(q,f)
            s=M.O[f][0 if c[0]==80 else 1][0]-[900,0]-(np.vstack([Q.back(q_,f) for q_ in (M.KL if c[0]==80 else M.TL)])[0]);cv2.polylines(h,[np.round((z+s)*16).astype(np.int32)],False,c,1,16,4)
        a=max(0,int(M.O[f][1][:,1].min())-140);a=min(a,1080-420);u=np.vstack([x[a:a+420,250:787] for x in(g,h)]);cv2.putText(u,str(f-42699),(10,40),0,1.2,(80,255,255),2);I.append(u)
cv2.imwrite("nets/chk.png",np.hstack(I))
