from clump3d import *
def P_of(c):return lambda uv:np.maximum(c["top"]+(c["bottom"]-c["top"])*uv[:,1]+4*uv[:,1]*(1-uv[:,1])*c["bulge"]+(uv[:,0]-.5)*c["tilt"],0)
def thrown(c,f):h=P_of(c);return[castH(mv(q,42716,f),h(uv),c["up"],c["lamp"]) for q,uv in zip(Q0,UV)]
if __name__=="__main__":
    c=json.load(open("live.json"))["cast"];R=[]
    for f in map(int,sys.argv[1:]):
        a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(f),170)),8);X=(170,470,620,760);a=cv2.resize(a[X[1]:X[3],X[0]:X[2]],None,fx=2,fy=2,interpolation=2);b=a.copy()
        for q in Q0:cv2.polylines(b,[((mv(q,42716,f)-X[:2]+.5)*2).astype(np.int32)],0,(60,216,255),1,16)
        for t in thrown(c,f):
            if np.isfinite(t).all():cv2.polylines(b,[((t-X[:2]+.5)*2).astype(np.int32)],0,(230,240,95),2,16)
        cv2.putText(a,str(f),(8,26),0,.8,(255,255,255),2);R.append(np.hstack([a,b]))
    cv2.imwrite("nets/chk.png",np.vstack(R))
