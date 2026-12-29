# feather: read frames of a recording by exact number, using the file's own time stamps (plain seeking is one frame off late in Cloner files). read only
import subprocess,numpy as np,cv2
class Video:
    def __init__(s,path):
        s.path=path;t=subprocess.run(["ffprobe","-v","error","-select_streams","v","-show_entries","packet=pts_time","-of","csv=p=0",path],capture_output=True,text=True,check=True).stdout;s.pts=np.sort(np.array([float(x.split(",")[0]) for x in t.split() if x.strip(",")]));s.cap=cv2.VideoCapture(path)
    def __len__(s):return len(s.pts)
    def get(s,i):   # grey picture number i (0 = first in this file)
        for back in(3,65,130):
            s.cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,i-back));j=-1
            while j<i:
                ok,a=s.cap.read()
                if not ok:break
                j=int(np.abs(s.pts-s.cap.get(cv2.CAP_PROP_POS_MSEC)/1000).argmin())
                if j==i:return cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
        raise IndexError(i)
