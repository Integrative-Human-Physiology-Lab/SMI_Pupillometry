# page view lashmix: exactly the lash mask the shadow detector uses (Lash network + Curve network + traced + simple rule), green on the picture
import sys,os;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import views as V,numpy as np,cv2
os.makedirs("v/lashmix",exist_ok=True)
for c,f in V.L:
    g=np.clip((cv2.imread(f"f/{f}.png",0).astype(float)-8)*1.7,0,255);m=np.zeros((1080,960),bool);m[:,:787]=np.load(f"detect/maps/sb_{f}.npz")["lash"];o=np.repeat((g*.85)[...,None],3,2);o[m]=o[m]*.45+np.array([60,220,60])*.55;o[:,787:]=0;cv2.imwrite(f"v/lashmix/{f}.png",o.astype(np.uint8))
