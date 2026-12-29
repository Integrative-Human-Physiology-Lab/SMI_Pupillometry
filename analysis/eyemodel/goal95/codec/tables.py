# every code table must be prefix-free; Kraft sum shows how full it is
import re
s=open("wb264.cpp").read()
def arr(n):
    m=re.search(r"\b"+n+r"(?:\[\d+\])+=",s);i=k=m.end();d=0
    while True:
        d+=(s[k]=="{")-(s[k]=="}");k+=1
        if d==0:break
    return eval(s[i:k].replace("{","[").replace("}","]"))
def chk(nm,L,B):
    c=[(format(b,"0%db"%l),i) for i,(l,b) in enumerate(zip(L,B)) if l];bad=[(a,b) for a in c for b in c if a!=b and b[0].startswith(a[0])];over=[x for x,(l,b) in enumerate(zip(L,B)) if l and b>=2**l]
    print(nm,"codes",len(c),"kraft %.5f"%sum(2.**-len(x[0]) for x in c),"CLASH" if bad else "ok",bad[:4],over)
for a,b,n in(("ctL","ctB",4),("tzL","tzB",15),("czL","czB",3),("rbL","rbB",7)):
    A,B=arr(a),arr(b)
    for i in range(n):chk(a+str(i),A[i],B[i])
chk("cd",arr("cdL"),arr("cdB"));print(sorted(arr("cbI"))==list(range(48)),sorted(arr("cbP"))==list(range(48)))
