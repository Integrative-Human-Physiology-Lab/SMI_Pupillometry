from model import *;import torch
f=42716;B=[np.int32([[324,547],[302,580],[277,619]]),np.int32([[416,576],[410,600],[397,619],[374,640],[347,655]])];z=np.zeros((1080,960),np.uint8);cv2.polylines(z,B,False,1,15);F,X,p,eye,g=run(f);y,x=np.mgrid[:1080,:960]
near=cv2.dilate(z,np.ones((31,31)))>0;gr=p[3]>.5;S=(z>0)&~g&eye;C=gr&~near&(x>360)&(x<620)&(y>470)&(y<680)&~g;K=~gr&~near&eye&(y>560)&(y<800)&(x>130)&(x<700)&~g;print("px",S.sum(),C.sum(),K.sum())
out={}
for name,ix in(("nodir",[0,1,2,3]),("dir",[0,1,2,3,4,5])):
    A=[X[ix][:,m].T for m in(K,C,S)];mu=np.concatenate(A).mean(0);sd=np.concatenate(A).std(0);T=torch.tensor(np.concatenate([(a-mu)/sd for a in A]),dtype=torch.float32);Y=torch.tensor(np.concatenate([np.full(len(a),i) for i,a in enumerate(A)]));w=torch.tensor([1/len(a) for a in A],dtype=torch.float32);w=w/w.mean()
    M=torch.nn.Linear(len(ix),3);o=torch.optim.LBFGS(M.parameters(),max_iter=200)
    def cl():o.zero_grad();l=torch.nn.functional.cross_entropy(M(T),Y,weight=w)+1e-3*(M.weight**2).sum();l.backward();return l
    o.step(cl);P=M(T).argmax(1).numpy();print(name,"same-frame recall: eye %.2f clump %.2f shadow %.2f"%tuple((P[Y.numpy()==i]==i).mean() for i in range(3)));print(M.weight.detach().numpy().round(1).tolist());out[name]=dict(ix=ix,mu=mu.tolist(),sd=sd.tolist(),W=M.weight.detach().tolist(),b=M.bias.detach().tolist())
json.dump(out,open(D+"detect/model.json","w"))
