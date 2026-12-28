# EyelashNet on CPU with the dark parts brightened (local contrast), to see the left lashes; test frames only
import sys,os;T="D:/Komisaruk_Lab/Iris Study/TOOLS/EyelashNet";sys.path.insert(0,T+"/src")
import torch;torch.cuda.is_available=lambda:False;torch.set_num_threads(6)
import numpy as np,cv2,toml,torch.nn.functional as F,utils,networks,time
from utils import CONFIG
torch.nn.Module.cuda=lambda s,*a,**k:s
utils.load_config(toml.load(T+"/src/config/EyelashNet.toml"));m=networks.get_generator(encoder=CONFIG.model.arch.encoder,decoder=CONFIG.model.arch.decoder)
m.load_state_dict(utils.remove_prefix_state_dict(torch.load(T+"/weights/EyelashNet/best_model.pth",map_location="cpu")["state_dict"]),strict=True);m.eval();M=torch.tensor([.485,.456,.406]).view(3,1,1);S=torch.tensor([.229,.224,.225]).view(3,1,1)
def net(g0,s):
    g=cv2.resize(g0,None,fx=s,fy=s,interpolation=cv2.INTER_AREA);h,w=g.shape;th,tw=32*((h-1)//32+1),32*((w-1)//32+1);x=np.pad(np.repeat(g[:,:,None],3,2),((32,th-h+32),(32,tw-w+32),(0,0)),mode="reflect");t=F.one_hot(torch.ones(x.shape[:2],dtype=torch.int64),3).permute(2,0,1).float()[None]
    with torch.no_grad():a=m(((torch.from_numpy(x.transpose(2,0,1).astype(np.float32)/255.)-M)/S)[None],t)[0][0,0].numpy()[32:h+32,32:w+32]
    return cv2.resize(a,(g0.shape[1],g0.shape[0])).clip(0,1)
def flat(g):               # divide by the local bright level: dark area becomes as light as the white of the eye
    q=np.minimum(cv2.medianBlur(g,3),190).astype(np.float32);b=cv2.GaussianBlur(cv2.dilate(cv2.resize(q,None,fx=.25,fy=.25,interpolation=3),np.ones((9,9))),(0,0),8);b=cv2.resize(b,(g.shape[1],g.shape[0]));return np.clip(q/np.maximum(b,18)*175,0,255).astype(np.uint8)
if __name__=="__main__":
    W=[]
    for f in(50010,42640,42709,42721):
        g=cv2.imread(f"f/{f}.png",0)[:,:787];e=flat(g);t=time.time();A=[cv2.imread(f"v/lashnet/{f}.png",0)[:,:787]/255.,net(e,.3),net(e,.45)];print(f,"%.1f s"%(time.time()-t),"left side area with lash (x<260):",[int((a[300:800,:260]>.24).sum()) for a in A],flush=True);h=[cv2.cvtColor(e,8)]
        for a,n in zip(A,("page","brightened .3","brightened .45")):o=cv2.cvtColor(e,8).astype(float);k=a>.24;o[k]=o[k]*.5+np.array([40,220,40])*.5;o=o.astype(np.uint8);cv2.putText(o,n,(8,790),0,1,(0,0,255),2);h.append(o)
        W.append(np.hstack(h)[330:800])
    cv2.imwrite("nets/chk.png",cv2.resize(np.vstack(W),None,fx=.55,fy=.55,interpolation=3))
