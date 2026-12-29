# feather: the still-picture views of the marking page, for any grey picture. made from mark5/views.py, same formulas
import numpy as np,cv2
NAMES="raw local log flat hp mid ridge ridgew orient hat bright grad loggrad sharp deconv deep contour".split()
B=lambda a,s:cv2.GaussianBlur(a,(0,0),s)
def red_blue(a,s):
    v=np.clip(a/s,-1,1)[...,None];w=np.array([245.,245,245]);b=np.array([200.,90,20]);r=np.array([40.,40,215]);return np.clip(np.where(v<0,w*(1+v)-v*b,w*(1-v)+v*r),0,255).astype(np.uint8)
def lines(a):
    S=[1.2,2,3,4.5,6.5];o=[]
    for s in S:
        g=B(a,s);xx=cv2.Sobel(g,5,2,0,ksize=3)/4;yy=cv2.Sobel(g,5,0,2,ksize=3)/4;xy=cv2.Sobel(g,5,1,1,ksize=3)/4;o.append(np.maximum(0,(xx+yy)/2+np.sqrt(((xx-yy)/2)**2+xy**2))*s**2)
    o=np.array(o);return o.max(0),np.array(S)[o.argmax(0)]
def view(k,a,area=None):
    """one picture (2-D grey, any size) -> the view k. area=(y0,y1,x0,x1): where contrast limits are taken; default the whole picture"""
    a=np.asarray(a,np.float32);y0,y1,x0,x1=area or (0,a.shape[0],0,a.shape[1]);im0=lambda q:q[y0:y1,x0:x1]
    def grey(q,lo=None,hi=None):
        m=im0(q);lo=np.percentile(m,1) if lo is None else lo;hi=np.percentile(m,99.5) if hi is None else hi;return np.clip((q-lo)/(hi-lo+1e-6)*255,0,255).astype(np.uint8)
    if k=="raw":return a.astype(np.uint8)
    if k=="local":return cv2.createCLAHE(3.,(8,8)).apply(np.clip(np.minimum(a,190)/190*255,0,255).astype(np.uint8))
    if k=="log":return grey(np.log(a+12))
    if k=="flat":return grey(a/(B(np.minimum(a,190),45)+3))
    if k=="hp":return grey(np.minimum(a,190)-B(np.minimum(a,190),6),-22,22)
    if k=="mid":m=np.minimum(a,190);return grey(B(m,3)-B(m,12),-22,22)
    if k=="hat":g=np.minimum(B(a,.7),190);return grey(cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17))),0,45)
    if k in("ridge","ridgew"):
        r,w=lines(np.log(np.minimum(a,190)+12)*50);r=np.clip(r/np.percentile(im0(r),99),0,1)
        if k=="ridge":return (r*255).astype(np.uint8)
        c=cv2.applyColorMap(np.clip((w-1.2)/5.3*255,0,255).astype(np.uint8),cv2.COLORMAP_JET);return (c*r[...,None]).astype(np.uint8)
    if k=="orient":
        g=np.log(np.minimum(a,190)+12)*50;R=np.array([cv2.filter2D(g,5,-(q-q.mean())) for q in [cv2.getGaborKernel((25,25),4,np.pi*i/16,10,.6,0) for i in range(16)]]);m=R.max(0);i=R.argmax(0)
        m=np.clip(m/np.percentile(im0(m),99),0,1);return cv2.cvtColor(np.dstack([(i*180/16).astype(np.uint8),np.full(m.shape,210,np.uint8),(m*255).astype(np.uint8)]),cv2.COLOR_HSV2BGR)
    if k=="bright":return cv2.applyColorMap(grey(B(a,3),5,190),cv2.COLORMAP_JET)
    if k in("grad","loggrad"):
        g=B(np.minimum(a,190) if k=="grad" else 100*np.log(a+12),1.5);return grey(np.hypot(cv2.Sobel(g,5,1,0),cv2.Sobel(g,5,0,1)),0)
    if k=="sharp":return cv2.applyColorMap(grey(np.sqrt(B((a-B(a,1.5))**2,5))/(np.sqrt(B(a,5))+2),0),cv2.COLORMAP_INFERNO)
    if k=="deconv":
        d=np.minimum(a,200)+1;x=d.copy()
        for _ in range(30):x*=B(d/np.maximum(B(x,1.5),1e-3),1.5)
        return np.clip(x*1.25,0,255).astype(np.uint8)
    if k=="deep":m=np.minimum(a,190);return red_blue(np.log(B(m,14)+8)-np.log(B(m,60)+8),.5)
    if k=="contour":g=np.clip(np.log(B(np.minimum(a,190),2)+10),2.3,5.3);return cv2.applyColorMap((np.floor((g-2.3)/3*14)/14*255).clip(0,255).astype(np.uint8),cv2.COLORMAP_TURBO)
    raise KeyError(k)
