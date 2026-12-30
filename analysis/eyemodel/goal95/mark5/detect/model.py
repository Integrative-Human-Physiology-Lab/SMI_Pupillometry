# clump maker + shadow detector. Rule from the one human-confirmed frame (42716): both are dark; a clump is SHARP, a shadow is SOFT.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
def zone(f):
    p=np.load(D+f"nets/irisp/{f}.npy").astype(np.float32)/255;p=np.stack([cv2.resize(q,(960,1080)) for q in p]);eye=(p[0]>.5)|(p[1]>.5)|(p[2]>.5);eye=cv2.morphologyEx(eye.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((41,41)))>0
    return p,eye
def run(f):
    F,g,R=feats(f);p,eye=zone(f);X=np.stack([np.log(F["sharp"]+.003),np.log(F["texture"]+.001),F["wide"]*20,F["dark"]*3,F["left_minus_right"]*20,F["lean_left"]*20],0);return F,X,p,eye,g
