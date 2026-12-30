import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/hairs3.py").read();exec(s[:s.index("T0={30:")].replace("range(29,42)","range(28,42)"))
h=json.load(open("detect/hairs3.json"));T8={k:snap(Ms[28],np.array(v,float),7) for k,v in {"C":((636,688),(697,739)),"D":((682,704),(763,769)),"E":((667,638),(758,749))}.items()};print("28 support",{k:round(v[1],2) for k,v in T8.items()})
h["42636"]={k:(v[0]+[900,0]).round(1).tolist() for k,v in T8.items()}
NM={"C":"18","D":"?","E":"19","tail":"end"};D={f:{NM[k]:np.round(rs(q,24),1).tolist() for k,q in v.items()} for f,v in h.items()};json.dump(D,open("detect/trident.json","w"))
p=open("page.html",encoding="utf8").read()
def r(a,b):
    global p
    assert p.count(a)==1,(p.count(a),a);p=p.replace(a,b)
r("const TRI=[12,18,19];function group(){","const TRI=[12,18,19],T3="+json.dumps(D,separators=(",",":"))+";function group(){if(grp===2&&T3[fn()]){const t=['18','?','19'].map(k=>({n:k,p:T3[fn()][k]})),A=t.flatMap(q=>q.p),X=A.map(q=>q[0]),Y=A.map(q=>q[1]),a=Math.min(...X),b=Math.max(...X),c=Math.min(...Y),d=Math.max(...Y);return t.map(q=>({n:q.n,p:q.p,uv:q.p.map(z=>[(z[0]-a)/(b-a),(z[1]-c)/(d-c)])}))}")
r("if(g)r+=P(g,'#ff7ad9','Trident')","if(g){r+=P(g,'#ff7ad9','Trident');const w=T3[fn()];if(w){for(const q of g)r+=lab(q.p[23],q.n,'#ff7ad9');if(w.end)r+='<path d=\"M'+w.end.map(p=>un(p).join(' ')).join('L')+'\" stroke=\"#ff7ad9\" stroke-dasharray=\"'+6/s+' '+5/s+'\" stroke-width=\"'+2.5/s+'\" fill=\"none\"/>'}}")
open("page_new_tri3.html","w",encoding="utf8").write(p);open("detect/p.js","w",encoding="utf8").write(p[p.rindex("<script>")+8:p.rindex("</script>")])
open("_test/page.html","w",encoding="utf8").write(p.replace("function group(){","window.X={go:n=>go(ix(n))};function group(){",1).replace("lashes();if(h0","lashes();if(h0"))
