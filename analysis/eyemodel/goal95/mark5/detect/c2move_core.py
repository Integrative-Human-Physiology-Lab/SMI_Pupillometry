# do the three lines ride the eye (vessels) or the lid/lashes (shadow)? find the 3-line pattern in every frame by its own picture; compare with the eye (glint-free limbus/sclera texture patch) and the lashes
from have import *
I2={h:i for i,(c,h) in enumerate(V.L)}
def flat(f,s=2,b=18):
    a=np.minimum(im(f),200);l=np.log(cv2.medianBlur(a,5).astype(np.float32)+10);return cv2.GaussianBlur(l,(0,0),s)-cv2.GaussianBlur(l,(0,0),b)
