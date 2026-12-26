# no picture right of the frame edge: blank the black margin in network views
import sys,os,json,cv2;D=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for k in sys.argv[1:]:
    for c,f in json.load(open(D+"/frames.json")):
        p=f"{D}/v/{k}/{f}.png";a=cv2.imread(p,-1);g=cv2.imread(f"{D}/f/{f}.png",0);w=int((g.max(0)>25).nonzero()[0].max())+1
        a[:,w-2:]=0;cv2.imwrite(p,a)
print("margin from x",w)
