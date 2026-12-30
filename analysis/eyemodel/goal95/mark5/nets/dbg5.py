import sys; sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import memory_plant,lash_memory5
memory_plant.walk4=lash_memory5.walk4
from memory_plant import *
S_=plant(1,0.);r=np.random.default_rng(100);LN=lines_of("t1");LN={f:list(LN[f])+[x+r.normal(0,.7)*nrm_(x) for _,_,x,v,_ in S_.get(f,[]) if v] for f in good}
def get(f):
    E=evid("t1",f)
    for _,_,x,v,w in S_.get(f,[]):
        if v:E=draw(E,x,w)
    return E
fr=good[:120];B,R=walk4(fr,get,LN,keep=1,need=1);print("hairs",len(B));H={b[0]:b for b in B};C=Counter();per=defaultdict(list)
for f in fr:
    for k,y,x,v,w in S_.get(f,[]):
        if not v:continue
        c=max((((cKDTree(H[i][6][f][0]).query(x)[0]<2.5).mean(),i) for i in H if f in H[i][6] and H[i][6][f][1]),default=(0,None))
        if c[0]>=.5:per[k].append(c[1]);C["on a lash"]+=1
        else:
            per[k].append(None);s=("short line" if len(rs(x))<9 else "covered partly %s"%("yes" if c[0]>.15 else "no"));C[s]+=1
print(C)
for k,v in per.items():print(k,len(v),"numbers:",Counter(v).most_common(7),"lengths",[len(x) for f in fr for q,_,x,z,_ in S_.get(f,[]) if q==k and z][:10])
for i in list({i for v in per.values() for i in v if i is not None})[:25]:print(i,"seen",H[i][1],"tries",H[i][2],"first",H[i][3],"last",H[i][4],"len",len(list(H[i][6].values())[-1][0]))
