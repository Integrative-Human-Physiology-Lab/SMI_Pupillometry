# the lash finder at several picture sizes on the same real frames: small picture = a clump looks like one lash
import sys,cv2,numpy as np
sys.path[:0]=["D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet","C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2"]
import mc2_gpu;mc2_gpu.acquire("clump scale");import torch,dirnet as dn
net=dn.Net(48).cuda().eval() if False else None
sd=torch.load("D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet/dirnet_60.pt",map_location="cuda")
import inspect;c=[v.shape[0] for k,v in sd.items() if v.dim()==4][0];net=dn.Net(c).cuda().eval();net.load_state_dict(sd);rows=[]
for h in(50043,55633,62241):
    import os;I=cv2.imread(next(q for q in (f"fresh2/{h}.png",f"fresh/{h}.png",f"f/{h}.png") if os.path.exists(q)),0)[:,:787];cell=[]
    Y=slice(250,760);a=cv2.cvtColor(np.clip(I[Y]*1.6,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR);cell.append(a)
    for z in(.6,.3,.2,.13):
        J=cv2.resize(I,None,fx=z,fy=z,interpolation=cv2.INTER_AREA);H,W=J.shape;x=np.pad(J,((0,(-H)%8),(0,(-W)%8)),mode="reflect").astype(np.float32)/255
        with torch.no_grad():p=net(dn.norm(torch.from_numpy(x)[None,None].cuda())).sigmoid().amax(1)[0].cpu().numpy()[:H,:W]
        p=cv2.resize(p,(787,I.shape[0]),interpolation=cv2.INTER_LINEAR)[Y];b=a.astype(float);b=b*(1-.75*p[...,None])+np.array([40,220,255])*.75*p[...,None];b=b.clip(0,255).astype(np.uint8);cv2.putText(b,"size %.2f"%z,(10,495),0,.9,(255,255,255),2);cell.append(b)
    rows.append(np.hstack(cell))
mc2_gpu.release();cv2.imwrite("nets/clump_scale.png",cv2.resize(np.vstack(rows),None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA))
