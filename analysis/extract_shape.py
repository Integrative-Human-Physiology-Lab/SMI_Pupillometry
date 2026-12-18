"""
extract_shape.py  -- identifiability probe for the Iris Micro Movements study.

For each sampled frame of a single-eye video it records, relative to the pupil
ELLIPSE centre (cv2.fitEllipse, robust to lid/lash occlusion):
  - ellipse geometry: centre, major/minor axis, tilt, axis_ratio (minor/major)
  - radius(angle) angular Fourier harmonics h0..h4 (h0=size, h2=ellipticity,
    h3+=localised muscle distortion), and the circular asymmetry of the margin
  - corneal glint centroid as a gaze proxy (bright-spot detection)
This lets us test whether ellipticity tracks gaze (foreshortening) or is
gaze-independent (real shape).  Headless, writes one CSV. No single-diameter reduction.
"""
import sys, cv2, numpy as np

INIT_THRESH = 50          # pupil = dark; same starting point as find_pupil.py
GLINT_THRESH = 220        # corneal reflection = very bright
PUPIL_MIN, PUPIL_MAX = 3000, 600000   # px^2 on the native frame
NHARM = 5

def remove_glints(gray):
    # inpaint bright corneal reflections so they don't break the dark-pupil contour
    _,bw=cv2.threshold(gray,GLINT_THRESH,255,cv2.THRESH_BINARY)
    bw=cv2.dilate(bw,np.ones((7,7),np.uint8))
    return cv2.inpaint(gray,bw,5,cv2.INPAINT_TELEA), bw

def best_pupil_contour(gray):
    for t in range(INIT_THRESH, INIT_THRESH+40, 5):
        _, th = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)  # dark -> white
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((5,5),np.uint8))
        cnts,_ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        best=None; bestscore=0
        for c in cnts:
            a=cv2.contourArea(c)
            if not (PUPIL_MIN<a<PUPIL_MAX): continue
            p=cv2.arcLength(c,True)
            if p==0: continue
            circ=4*np.pi*a/(p*p)
            if circ>0.6 and len(c)>=5 and a>bestscore:
                best=c; bestscore=a
        if best is not None:
            return best
    return None

def harmonics(cx,cy,contour):
    pts=contour.reshape(-1,2).astype(float)
    dx=pts[:,0]-cx; dy=pts[:,1]-cy
    r=np.hypot(dx,dy); ang=np.arctan2(dy,dx)
    order=np.argsort(ang); ang=ang[order]; r=r[order]
    # Fourier amplitudes of r(angle) on the non-uniform angle samples
    H=[]
    for k in range(NHARM):
        if k==0:
            H.append(np.mean(r))
        else:
            a=np.trapezoid(r*np.cos(k*ang),ang)/np.pi
            b=np.trapezoid(r*np.sin(k*ang),ang)/np.pi
            H.append(np.hypot(a,b))
    return H, float(np.std(r)/ (np.mean(r)+1e-9))  # relative roughness

def glint(gray, cx, cy, rad):
    # corneal reflection nearest the pupil centre, searched only within ~1.5*pupil radius
    _,bw=cv2.threshold(gray,GLINT_THRESH,255,cv2.THRESH_BINARY)
    cnts,_=cv2.findContours(bw,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    best=None;bd=1e9
    for c in cnts:
        a=cv2.contourArea(c)
        if not (1<a<1500): continue
        M=cv2.moments(c)
        if M['m00']<=0: continue
        gx,gy=M['m10']/M['m00'],M['m01']/M['m00']
        d=np.hypot(gx-cx,gy-cy)
        if d<1.5*rad and d<bd: best=(gx,gy); bd=d
    return best, len(cnts)

def main(path, step=15, maxframes=1500):
    cap=cv2.VideoCapture(path)
    fps=cap.get(cv2.CAP_PROP_FPS) or 30.0
    out=open(sys.argv[2] if len(sys.argv)>2 else "shape_out.csv","w")
    out.write("frame,t_s,found,cx,cy,major,minor,angle_deg,axis_ratio,"
              "h0,h1,h2,h3,h4,rough,glint_x,glint_y,glint_dx,glint_dy\n")
    i=0; done=0
    while done<maxframes:
        ok=cap.grab()
        if not ok: break
        if i%step==0:
            ok,frame=cap.retrieve()
            if not ok: break
            gray0=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            gray,_=remove_glints(gray0)
            c=best_pupil_contour(gray)
            t=i/fps
            if c is None or len(c)<5:
                out.write(f"{i},{t:.3f},0,,,,,,,,,,,,,,,\n")
            else:
                (ex,ey),(MA,ma),ang=cv2.fitEllipse(c)
                major,minor=max(MA,ma),min(MA,ma)
                H,rough=harmonics(ex,ey,c)
                g,ng=glint(gray0, ex, ey, major/2)
                gx,gy=(g if g else (np.nan,np.nan))
                gdx,gdy=(gx-ex,gy-ey) if g else (np.nan,np.nan)
                out.write(f"{i},{t:.3f},1,{ex:.2f},{ey:.2f},{major:.2f},{minor:.2f},"
                          f"{ang:.2f},{minor/major:.4f},{H[0]:.3f},{H[1]:.3f},{H[2]:.3f},"
                          f"{H[3]:.3f},{H[4]:.3f},{rough:.4f},{gx:.2f},{gy:.2f},{gdx:.2f},{gdy:.2f}\n")
            done+=1
        i+=1
    cap.release(); out.close()
    print(f"processed {done} frames (every {step}th), fps~{fps:.1f}")

if __name__=="__main__":
    main(sys.argv[1])
