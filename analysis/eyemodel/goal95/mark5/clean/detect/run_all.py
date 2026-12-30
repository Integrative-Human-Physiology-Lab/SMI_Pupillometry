# one command for a clip: lash lines -> 3D heights (range) -> shadow test -> picture.  detect/run_all.py CLIP   (clip needs lines in lines.json: automatic or drawn in the page)
import sys,subprocess,os,pickle;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))+"/clean/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))+"/detect"]
c=int(sys.argv[1]);py=sys.executable
if not os.path.exists("clean/detect/fan_data.pkl") or "fresh" in sys.argv:subprocess.run([py,"-W","ignore","clean/detect/fan_data.py"],check=True)
if c-1 not in pickle.load(open("clean/detect/fan_data.pkl","rb")):sys.exit("clip %d has no lash lines yet: draw or detect some in the page first"%c)
if not os.path.exists(f"clean/detect/fan_eye_{c}.pkl") or "fresh" in sys.argv:subprocess.run([py,"-W","ignore","clean/detect/fan_eye.py",str(c)],check=True)
import numpy as np,cv2,fan_eye as E
z=pickle.load(open(f"clean/detect/fan_eye_{c}.pkl","rb"));E.BALL[:]=np.array(E.G["T"][c-1])+[-2.78,0,0];S=[s for s in z["sol"] if s[0]<1.1*z["sol"][0][0]];H=np.array([np.linalg.norm(s[1],axis=2)-12 for s in S]);C,P=S[0][1:];i=len(z["tr"])//2;f=z["tr"][i];g=cv2.imread(f"f/{f}.png",0)[:,:787];a=cv2.cvtColor(cv2.convertScaleAbs(g,alpha=1.5),8);a=cv2.resize(a,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC);M=E.curves(C,P[i:i+1])[0]
def col(h):return tuple(int(v) for v in cv2.applyColorMap(np.uint8([[np.clip(h/6,0,1)*255]]),cv2.COLORMAP_TURBO)[0,0])
for b,m in enumerate(M):
    h=np.interp(np.linspace(0,1,len(m)),np.linspace(0,1,E.K),H[0,b])
    for q in range(len(m)-1):cv2.line(a,tuple(int(v) for v in 2*m[q]),tuple(int(v) for v in 2*m[q+1]),col(h[q]),3,cv2.LINE_AA)
    lo,hi=H[:,b,-1].min(),H[:,b,-1].max();cv2.putText(a,"%.1f-%.1f"%(max(lo,0),max(hi,0)),tuple(int(v) for v in 2*m[-1]+[4,10]),0,.55,(0,0,0),4,cv2.LINE_AA);cv2.putText(a,"%.1f-%.1f"%(max(lo,0),max(hi,0)),tuple(int(v) for v in 2*m[-1]+[4,10]),0,.55,(255,255,255),1,cv2.LINE_AA)
y0=max(0,int(2*M[...,1].min())-120);y1=min(a.shape[0],int(2*M[...,1].max())+160);a=a[y0:y1];top=np.zeros((60,a.shape[1],3),np.uint8);cv2.putText(top,"Clip %d frame %d: lash height above the eye (mm), range of all good fits at each tip"%(c,f),(12,24),0,.72,(255,255,255),1,cv2.LINE_AA)
for x in range(300):top[36:52,12+x]=col(x/50)
cv2.putText(top,"colour: 0 mm (left) to 6 mm (right)",(335,50),0,.5,(255,255,255),1,cv2.LINE_AA);cv2.imwrite(f"nets/lash_heights_clean_clip{c}.png",np.vstack([top,a]));print("nets/lash_heights_clean_clip%d.png"%c,"| lashes",len(M),"| tip height median %.1f mm, usual width of range %.2f mm"%(np.median(H[0,:,-1]),np.median(np.ptp(H[:,:,-1],0))))
