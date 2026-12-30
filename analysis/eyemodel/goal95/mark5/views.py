# every image-level transformation of the inventory that can be computed for ANY frame of the five clips; 960x1080, same pixels as the raw picture
import os,json,base64,numpy as np,cv2,threading
import os,sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))));import lashdata as LD
D=LD.MARK5.rstrip("/");FD=os.path.join(D,"f");L=json.load(open(os.path.join(D,"frames.json")));IX={f:i for i,(c,f) in enumerate(L)};LK=threading.Lock()
G=json.load(open(os.path.join(D,"..","phone_trace","site","motion.json")));MO=np.frombuffer(base64.b64decode(G["data"]),np.int16).reshape(-1,G["ny"],G["nx"],2).astype(np.float32)/G["k"]
LIST=[("raw","Raw","The camera picture, untouched"),("local","Local contrast","Contrast raised in each small area (CLAHE)"),("log","Log brightness","Opens up the dark areas"),("flat","Evened light","Slow light changes divided out, so shadows and lashes stand out"),
("hp","Fine detail","Everything wider than about 6 px removed: the view the closed-eye score uses"),("mid","Soft shadows","Only shapes 6 to 25 px wide: soft shadows and blurred lashes"),
("ridge","Dark lines","How line-like and dark each spot is, at several widths (Sato)"),("ridgew","Line width","Dark lines coloured by width: blue thin, red wide and blurred"),("orient","Line direction","Dark lines coloured by the way they run (Gabor)"),("hat","Dark on bright","Dark things narrower than about 15 px (black-hat)"),
("bright","Brightness map","Smoothed brightness in colour: blue dark, red bright"),("grad","Gradient (edges)","How fast the brightness changes"),("loggrad","Log gradient","Edge strength relative to local brightness: gradient of the log picture"),("sharp","Sharpness","Bright where there is fine detail in focus"),("deconv","Deblurred","Sharpened with a 1.5 px blur model; can add false ripples"),
("event","Change from last frame","Red got darker, green got brighter (event-camera view)"),("events","Recent change","The last 6 frames of change, newest brightest"),("still","What stayed still","Median of nearby frames, camera fixed"),("moved","What moved","This frame minus what stayed still: blue darker, red brighter"),
("lidmed","Lashes held still","Nearby frames shifted so the lashes line up, then the median: eye and shadows blur out"),("lidres","Not moving with the lashes","This frame minus the held-still lashes: shadows and the eye remain"),("who","Moves with the lashes?","Green moves with the lashes, blue stays with the eye, red fits neither. Only textured spots are coloured"),("flow","Motion direction","Colour is the direction each spot moves to the next frame, brightness is how far"),("rgb","Three frames at once","Last, this and next frame as red, green, blue: grey stayed still, coloured moved"),
("bgmax","Brightest nearby","Each spot at its brightest in nearby frames: lashes and shadows fade where the lid moves enough"),("dark","Darkening only","This frame divided by its brightest nearby: only what is darkened now, lash or shadow"),("dmin","Darkest nearby","Each spot at its darkest: the path swept by lashes and shadows"),
("deep","Wide shading","Broad light and dark over 25 px and more, such as the lid's shadow"),("contour","Brightness steps","Smoothed brightness in 14 steps, like a height map: soft shadows show as wide steps"),
("lidstd","Changes under the lashes","Bright where the picture changes although the lashes are held still")]
C={}
def im(f):
    with LK:
        if f not in C:
            if len(C)>90:C.pop(next(iter(C)))
            C[f]=cv2.imread(os.path.join(FD,f"{f}.png"),0).astype(np.float32)
        return C[f]
B=lambda a,s:cv2.GaussianBlur(a,(0,0),s)
def grey(a,lo=None,hi=None):
    m=im0(a);lo=np.percentile(m,1) if lo is None else lo;hi=np.percentile(m,99.5) if hi is None else hi;return np.clip((a-lo)/(hi-lo+1e-6)*255,0,255).astype(np.uint8)
im0=lambda a:a[200:900,60:780]      # contrast limits from the eye itself, not the black border
def red_blue(a,s):
    v=np.clip(a/s,-1,1)[...,None];w=np.array([245.,245,245]);b=np.array([200.,90,20]);r=np.array([40.,40,215]);return np.clip(np.where(v<0,w*(1+v)-v*b,w*(1-v)+v*r),0,255).astype(np.uint8)
def near(f,n):
    i=IX[f];return [L[j][1] for j in range(max(0,i-n),min(len(L),i+n+1)) if L[j][0]==L[i][0]]
def prev(f):
    i=IX[f];return L[i-1][1] if i and L[i-1][0]==L[i][0] else L[i+1][1]
def field(t,x,y):
    u=np.clip((x-G["x0"])/G["sp"],0,G["nx"]-1).astype(np.float32);v=np.clip((y-G["y0"])/G["sp"],0,G["ny"]-1).astype(np.float32);return x+cv2.remap(MO[t][...,0],u,v,1),y+cv2.remap(MO[t][...,1],u,v,1)
def held(f):
    if not G["state"][IX[f]]:return None
    y,x=np.mgrid[0:1080,0:960].astype(np.float32);hx,hy=field(2*IX[f]+1,x+900,y);o=[]
    for n in near(f,9):
        if G["state"][IX[n]]:a,b=field(2*IX[n],hx,hy);o.append(cv2.remap(im(n),(a-900).astype(np.float32),b.astype(np.float32),1,borderMode=cv2.BORDER_REPLICATE))
    return np.array(o)[:,:,:] if len(o)>3 else None
def lines(a):
    S=[1.2,2,3,4.5,6.5];o=[]
    for s in S:
        g=B(a,s);xx=cv2.Sobel(g,5,2,0,ksize=3)/4;yy=cv2.Sobel(g,5,0,2,ksize=3)/4;xy=cv2.Sobel(g,5,1,1,ksize=3)/4;o.append(np.maximum(0,(xx+yy)/2+np.sqrt(((xx-yy)/2)**2+xy**2))*s**2)
    o=np.array(o);return o.max(0),np.array(S)[o.argmax(0)]
def make(k,f):
    a=im(f)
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
    lg=lambda q:np.log(B(im(q),1)+12)
    if k=="event":
        p=prev(f);d=(lg(f)-lg(p))*(1 if IX[p]<IX[f] else -1);o=np.repeat((a*.35)[...,None],3,2);o[...,1]+=np.clip(d-.04,0,.25)/.25*220;o[...,2]+=np.clip(-d-.04,0,.25)/.25*220;return np.clip(o,0,255).astype(np.uint8)
    if k=="events":
        n=[q for q in near(f,6) if q<=f];n=n if len(n)>2 else near(f,6)[::-1];t=np.zeros_like(a)
        for i in range(1,len(n)):t=np.where(np.abs(lg(n[i])-lg(n[i-1]))>.08,(i+1)/len(n),t*.8)
        return cv2.applyColorMap((t*255).astype(np.uint8),cv2.COLORMAP_INFERNO)
    if k in("still","moved"):
        m=np.median(np.array([im(q) for q in near(f,9)]),0).astype(np.float32);return m.astype(np.uint8) if k=="still" else red_blue(B(a-m,1),40)
    N=lambda n:np.array([B(im(q),1) for q in near(f,n)])
    if k=="rgb":i=IX[f];c=near(f,1);z=[grey(B(im(q),.7),5,170) for q in (c if len(c)==3 else [f,f,c[1] if c[0]==f else c[0]])];return np.dstack([z[2],z[1],z[0]])
    if k=="bgmax":return grey(np.percentile(N(9),90,0),3,170)
    if k=="dmin":return grey(N(9).min(0),3,170)
    if k=="dark":r=B(a,1)/(np.percentile(N(9),90,0)+3);return grey(-np.log(np.clip(r,.2,1)),0,.8)
    if k=="deep":m=np.minimum(a,190);return red_blue(np.log(B(m,14)+8)-np.log(B(m,60)+8),.5)
    if k=="contour":g=np.clip(np.log(B(np.minimum(a,190),2)+10),2.3,5.3);return cv2.applyColorMap((np.floor((g-2.3)/3*14)/14*255).clip(0,255).astype(np.uint8),cv2.COLORMAP_TURBO)
    if k=="flow":
        i=IX[f];q=L[i+1][1] if i+1<len(L) and L[i+1][0]==L[i][0] else L[i-1][1];g=[cv2.createCLAHE(3.,(8,8)).apply(np.minimum(im(x),190).astype(np.uint8)) for x in(f,q)]
        d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g[0],g[1],None)*(1 if q>f else -1);r,t=cv2.cartToPolar(d[...,0],d[...,1],angleInDegrees=True);w=np.clip(r/max(np.percentile(im0(r),95),2),0,1);v=.35+.65*g[0]/255.
        return cv2.cvtColor(np.dstack([(t/2).astype(np.uint8),(w*255).astype(np.uint8),(v*255).astype(np.uint8)]),cv2.COLOR_HSV2BGR)
    if k=="who":
        if not G["state"][IX[f]]:return None
        y,x=np.mgrid[0:1080,0:960].astype(np.float32);hx,hy=field(2*IX[f]+1,x+900,y);hp=lambda z:B(np.minimum(z,190),1)-B(np.minimum(z,190),9);A=hp(a);el=[];es=[]
        for n in near(f,5):
            if n==f or not G["state"][IX[n]]:continue
            u,v=field(2*IX[n],hx,hy);far=np.hypot(u-x-900,v-y);Z=hp(im(n));W=cv2.remap(Z,(u-900).astype(np.float32),v.astype(np.float32),1,borderMode=cv2.BORDER_REPLICATE);ok=far>5
            el.append(np.where(ok,np.abs(W-A),np.nan));es.append(np.where(ok,np.abs(Z-A),np.nan))
        if not el:return None
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore");el=np.nan_to_num(np.nanmedian(el,0),nan=99);es=np.nan_to_num(np.nanmedian(es,0),nan=99)
        t=np.sqrt(B(A.astype(np.float32)**2,3))+1.5;el=B(el.astype(np.float32),3)/t;es=B(es.astype(np.float32),3)/t;s=np.clip((t-3.5)/4,0,1)*(np.minimum(el,es)<9)
        gl=np.clip((es-el)*2,0,1);gs=np.clip((el-es)*2,0,1);bad=np.clip((np.minimum(el,es)-.75)*3,0,1);o=np.repeat((a*.75)[...,None],3,2);c=np.dstack([gs*(1-bad),gl*(1-bad),bad])*255;w=(s*np.maximum(np.maximum(gl,gs),bad))[...,None]*.7
        return np.clip(o*(1-w)+c*w,0,255).astype(np.uint8)
    h=held(f)
    if h is None:return None
    m=np.median(h,0).astype(np.float32)
    return m.astype(np.uint8) if k=="lidmed" else red_blue(B(a-m,1),40) if k=="lidres" else grey(np.median(np.abs(h-m),0).astype(np.float32),0)
if os.path.exists(os.path.join(D,'v','lashnet',f'{L[-1][1]}.png')):LIST.append(('lashnet','Lash network','EyelashNet, trained on photos of lashes: white where it sees a lash'))
# results of networks, drawn on the picture; saved per frame by nets/*.py, listed once every frame is there
NETS=[("shadowbelow","Shadows below the clumps (new)","Blue = shadow, green = lash, yellow = dark that stands still when the lid moves. Shadows only on the white of the eye, not on the iris. Still wrong in the corner of the eye"),("faintshadow","Faint shadows","Dark blue = strong shadow, light blue = faint stripe, green = lash. Misses the faintest ones, and more in frames where the lid moves fast"),("shadowboost","Shadows, contrast boosted","No detection: the picture itself, averaged with neighbour frames only where the lid barely moved, contrast x8, lashes covered in dark grey. Dark = shadow. Folds and vessels also show"),("lashmix","Lash network + Curve network (UCS)","Green = lash: everything Lash network or Curve network sees, plus Claude's older hand-traced lashes (clip 5) and thin or very dark spots. The iris border is wrongly green"),("clumplines","Lash lines by clump","Every lash line found by rule, nothing placed by hand. Same colour = one clump: the lines run together. Thin grey = single lash. Same lashes and clumps through each tracked stretch. Red = K, yellow = 3+4, pink = trident (clip 5). Fast lid moves: grey lines from that frame only"),("clumpshadow","Clumps and shadows (mine)","Green = clump (dark and sharp), blue = shadow (dark and soft). Built from your two confirmed shadows; expect mistakes"),("lashnet",),("irisnet","Iris network (OpenIRIS)","What the network calls each part: lashes green, iris blue, pupil red"),("ourlash","Our lash network","Our own network: lashes green, shadow blue"),("lashfree","Lashes removed (our network)","Our network's guess of the eye without lashes or their shadows. Invented where lashes covered it"),
("ucs","Curve network (UCS)","Thin curves of any kind, brighter = surer"),("sam","SAM pieces","The picture cut into pieces by SAM; colours only tell pieces apart"),("trails","Point trails (CoTracker)","Dots followed through the video: blue is where each came from, orange where it goes next, 6 frames each way"),("shadownet","Shadow detector (SSIS)","Trained on photos: shadow blue, object green, with its confidence. Weak on our video")]
NETS.append(("dirchange","Line direction change","How a line turned over 4 frames, after following the lashes: orange one way, blue the other. Mostly noise so far"))
LIST+=[q for q in NETS if len(q)>1 and all(os.path.exists(os.path.join(D,"v",q[0],f"{f}.png")) for c,f in L)]
LIST.sort(key=lambda q:(['raw']+[n[0] for n in NETS]+['who','dark','lidres','ridgew','loggrad']+[q[0]]).index(q[0]))      # networks first, then most useful for lash or shadow
KEYS={q[0] for q in LIST};BUSY=threading.Semaphore(3)
def png(k,f):
    p=os.path.join(D,"v",k);q=os.path.join(p,f"{f}.png")
    if not os.path.exists(q):
        with BUSY:
            r=make(k,f);os.makedirs(p,exist_ok=True)
            if r is None:r=np.full((1080,960),40,np.uint8);cv2.putText(r,"The lashes are hidden in this frame",(150,600),0,1.1,230,2,16)
            t=q+".%d.tmp.png"%threading.get_ident();cv2.imwrite(t,r);os.replace(t,q)
    return open(q,"rb").read()
