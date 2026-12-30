# EyelashNet on the page picture + on the brightened picture at two sizes, highest of the three -> v/lashnet2 (page's own v/lashnet is left alone)
import sys,os,json;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from lashnet_left import *
os.makedirs("v/lashnet2",exist_ok=True)
for c,f in json.load(open("frames.json")):
    g=cv2.imread(f"f/{f}.png",0)[:,:787];e=flat(g);a=np.maximum(cv2.imread(f"v/lashnet/{f}.png",0)[:,:787]/255.,np.maximum(net(e,.3),net(e,.45)));o=np.zeros((1080,960),np.uint8);o[:,:787]=(a*255).astype(np.uint8);cv2.imwrite(f"v/lashnet2/{f}.png",o)
print("DONE")
