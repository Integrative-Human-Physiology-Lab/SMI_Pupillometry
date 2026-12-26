import re
s=open("page.html",encoding="utf8").read()
def r(a,b):
    global s;assert s.count(a)==1,(a[:70],s.count(a));s=s.replace(a,b)
r("function traced(){if(!$('kt').checked||!MO||!G.state[f])return[];if(CA.has(f))return CA.get(f);const a=TR.filter(q=>F[q.i][0]===cp()),","function traced(){if(!$('kt').checked||!MO)return[];if(CA.has(f))return CA.get(f);const mine=TR.filter(q=>q.only&&q.i===f&&!J[hid(q)]);if(mine.length){const r=mine.map(q=>({q,p:q.pts,own:true}));CA.set(f,r);return r}if(!G.state[f])return[];const a=TR.filter(q=>F[q.i][0]===cp()&&!q.only),")
open("page_new13.html","w",encoding="utf8").write(s);open("detect/p.js","w",encoding="utf8").write("\n".join(re.findall(r"<script[^>]*>(.*?)</script>",s,re.S)))
