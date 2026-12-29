# lash lines per good frame for the viewer -> lines.json
import os,sys,json,pickle,numpy as np
M=os.path.abspath("../centreline/mark5");os.chdir(M);s=open("detect/m2b_direct.py").read();exec(s.split('\nif __name__=="__main__":')[0])
d=pickle.load(open("detect/clean_list.pkl","rb"));AF=affs();fr={}
for f in H:
    f=int(f)
    if f in AF:fr[f]=[(np.c_[np.asarray(l,float)[::2],np.ones(len(l[::2]))]@AF[f]).round(1).tolist() for l in d["L"]]
op={}
for f,e in zip(H,ep):op.setdefault(int(e),[]).append(int(f))
json.dump(dict(names=[d["nm"][i] for i in d["keep"]],kind=["open" if d["nm"][i]=="R20" else "two" if i in d["amb"] else "known" if d["known"][i] else "new" for i in d["keep"]],frames=fr,openings=[sorted(v) for v in op.values()]),open("../../lashview/lines.json","w"));print("frames",len(fr),"openings",len(op))
