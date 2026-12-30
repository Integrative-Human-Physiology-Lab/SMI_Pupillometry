# EyelashNet on the graphics card for the new moments, same three passes as lashnet.py + detect/lashnet2.py
import sys,os,json;sys.path.insert(0,"C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2")
import mc2_gpu;mc2_gpu.acquire("EyelashNet new moments")
T="D:/Komisaruk_Lab/Iris Study/TOOLS/EyelashNet";sys.path.insert(0,T+"/src")
import numpy as np,cv2,toml,torch,torch.nn.functional as F,utils,networks
from utils import CONFIG
utils.load_config(toml.load(T+"/src/config/EyelashNet.toml"));m=networks.get_generator(encoder=CONFIG.model.arch.encoder,decoder=CONFIG.model.arch.decoder).cuda();m.load_state_dict(utils.remove_prefix_state_dict(torch.load(T+"/weights/EyelashNet/best_model.pth",map_location="cuda")["state_dict"]),strict=True);m.eval();M=torch.tensor([.485,.456,.406]).view(3,1,1);S=torch.tensor([.229,.224,.225]).view(3,1,1)
def net(g0,s):
    g=cv2.resize(g0,None,fx=s,fy=s,interpolation=cv2.INTER_AREA);h,w=g.shape;th,tw=32*((h-1)//32+1),32*((w-1)//32+1);x=np.pad(np.repeat(g[:,:,None],3,2),((32,th-h+32),(32,tw-w+32),(0,0)),mode="reflect");t=F.one_hot(torch.ones(x.shape[:2],dtype=torch.int64),3).permute(2,0,1).float()[None].cuda()
    with torch.no_grad():a=m(((torch.from_numpy(x.transpose(2,0,1).astype(np.float32)/255.)-M)/S)[None].cuda(),t)[0][0,0].cpu().numpy()[32:h+32,32:w+32]
    return cv2.resize(a,(g0.shape[1],g0.shape[0])).clip(0,1)
src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/lashnet_left.py").read();exec(src[src.index("def flat"):src.index('if __name__')])
os.makedirs("new2/net",exist_ok=True)
def one(p):
    w=cv2.imread(p,0);g=w[:,:787];e=flat(g);return np.maximum(net(w,.3)[:,:787],np.maximum(net(e,.3),net(e,.45)))
a=(one("f/42612.png")*255).astype(np.uint8);b=cv2.imread("v/lashnet2/42612.png",0)[:,:787];print("same as the old network picture: mean difference %.2f of 255"%np.abs(a.astype(float)-b).mean(),flush=True)
for c,f in json.load(open("new2/frames.json")):cv2.imwrite(f"new2/net/{f}.png",(one(f"new2/f/{f}.png")*255).astype(np.uint8))
mc2_gpu.release();print("DONE")
