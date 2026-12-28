# is the height at the top end of each K line (clip 5, frame 22) compatible with a root on the lid, 1.36 +- .3 mm above the eye? skin edge = strongest bright-to-dark step above each line's top end
import json,numpy as np,cv2
d=json.load(open("_test/k_42721.json"));g=cv2.GaussianBlur(cv2.imread("f/42721.png",0).astype(np.float32),(0,0),4);K={"near (Valentin)":(2.4,6,-1.2,.4),"far":(2.4,6.3,-1.4,.2)};PX=68.9
for q in d["g"]:
    p=np.array(q["p"]);u=np.array(q["uv"]);i=p[:,1].argmin();x,y=int(p[i,0]-900),p[i,1]
    if u[i,1]>.25:continue
    c=g[int(y)-110:int(y),x-6:x+7].mean(1);s=c[:-12]-c[12:];e=int(y)-110+int(s.argmax())+6;gap=(y-e)/PX;o=[]
    for n,k in K.items():h=k[0]+(k[1]-k[0])*u[i,1]+4*u[i,1]*(1-u[i,1])*k[2]+(u[i,0]-.5)*k[3];o.append("%s %.1f mm -> %.0f deg (%.0f..%.0f)"%(n,h,*[np.degrees(np.arctan2(h-r,max(gap,.05))) for r in(1.36,1.66,1.06)]))
    print("line top x %d y %.0f | skin edge y %d (step %.0f grey) | gap %.2f mm |"%(x,y,e,s.max()," | ".join([""])and gap)," ; ".join(o)) if 0 else print("line top (%d, %.0f), skin edge y %d, step %.0f grey, gap %.2f mm: "%(x,y,e,s.max(),gap)+" ; ".join(o))
