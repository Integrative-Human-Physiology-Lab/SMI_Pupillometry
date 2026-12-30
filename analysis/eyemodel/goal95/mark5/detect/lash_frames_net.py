# lines traced in SINGLE frames of the finder (crisp), then the same lash recognised over openings: whole-line match (not point by point), one vote per opening. usage: weights size
import sys,os,pickle;WT=sys.argv[1];ZZ=float(sys.argv[2])
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/lash_dirvote.py").read();s=s[s.index("s=open("):s.index("PR=np.roll(")].replace("mc2_gpu.release();","mc2_gpu.release();");exec(s)
from concurrent.futures import ProcessPoolExecutor
NMS=[]
np.savez("detect/_dir_tmp.npz",PR=(PR*255).astype(np.uint8),bd=bd,dkA=dkA,lo=lo,HG=HG,ep=ep);pickle.dump(al,open("detect/_al_tmp.pkl","wb"));print("SAVED")
