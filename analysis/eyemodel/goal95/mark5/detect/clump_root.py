# clumps cut ALONG the lashes: every casting pixel is followed up its lash (local line direction, smoothed) to the lid; pixels grouped by where they are rooted; the root groups come from one lid height and are carried by optical flow of the lid edge. exec'd after clump_cast's setup part (needs WD, IM, L, use, CA)
def rootmap(i):
    im=cv2.GaussianBlur(WD[i],(0,0),1.);gx=cv2.Sobel(im,cv2.CV_32F,1,0);gy=cv2.Sobel(im,cv2.CV_32F,0,1);sm=lambda a:cv2.GaussianBlur(a,(0,0),3.5);J11,J22,J12=sm(gx*gx),sm(gy*gy),sm(gx*gy);th=.5*np.arctan2(2*J12,J11-J22)+np.pi/2;dx,dy=np.cos(th),np.sin(th);f=np.where(dy>0,-1,1);dx,dy=dx*f,dy*f   # along the line, pointing up
    coh=np.sqrt((J11-J22)**2+4*J12**2)/(J11+J22+1e-6);yy_,xx_=np.nonzero(WD[i]>.03);x,y=xx_.astype(float),yy_.astype(float);l=np.interp(np.arange(394)*2,np.arange(787),L.lid[i])/2;px,py=np.zeros(len(x)),-np.ones(len(x));done=np.zeros(len(x),bool)
    for s in range(220):
        a,b=np.clip(x,0,393).astype(int),np.clip(y,0,539).astype(int);u_,v_,c=dx[b,a],dy[b,a],coh[b,a]*(im[b,a]>.02);k=u_*px+v_*py;u_,v_=np.where(k<0,-u_,u_),np.where(k<0,-v_,v_);px,py=(1-.35*c)*px+.35*c*u_,(1-.35*c)*py+.35*c*v_;n_=np.hypot(px,py);px,py=px/n_,py/n_;py=np.minimum(py,-.15);done|=y<=l[a];x=np.where(done,x,x+px);y=np.where(done,y,y+py)
    M=np.full(WD[i].shape,np.nan,np.float32);M[yy_,xx_]=x;return M
def clumps_root(n_,ref=3):
    R=[rootmap(i) for i in use];w=WD[ref];m=np.isfinite(R[ref]);r=R[ref][m];ww=w[m];q=np.quantile(r,np.linspace(0,1,n_+1)[1:-1]);
    # move each border to the emptiest place nearby (gaps between clumps)
    h=np.convolve(np.bincount(np.clip(r,0,393).astype(int),weights=ww,minlength=394),np.ones(7)/7,"same");bd=[]
    for e in q:a=int(e);k=np.arange(max(a-9,0),min(a+10,394));bd.append(float(k[np.argmin(h[k])]))
    bd=np.array(sorted(set(bd)));LB=[None]*8;LB[ref]=np.where(m,np.digitize(np.nan_to_num(R[ref]),bd)+1,0)
    # small islands join the label around them, then labels are carried pixel by pixel to the neighbouring lid heights; bare pixels take the nearest label
    from scipy.ndimage import distance_transform_edt as edt
    def clean(l,mask):
        o=l.copy()
        for g_ in range(1,len(bd)+2):
            k,c,st,_=cv2.connectedComponentsWithStats((o==g_).astype(np.uint8))
            for q_ in range(1,k):
                if st[q_,4]<60:o[c==q_]=0
        ix=edt(o==0,return_distances=False,return_indices=True);return np.where(mask,o[tuple(ix)],0)
    LB[ref]=clean(LB[ref],m);dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for step in(1,-1):
        i=ref
        while 0<=i+step<8:j=i+step;fl=dis.calc(IM[j],IM[i],None);gy,gx=np.mgrid[:540,:394].astype(np.float32);LB[j]=clean(cv2.remap(LB[i].astype(np.float32),gx+fl[...,0],gy+fl[...,1],cv2.INTER_NEAREST).astype(int),WD[j]>.03);i=j
    return LB,len(bd)+1
