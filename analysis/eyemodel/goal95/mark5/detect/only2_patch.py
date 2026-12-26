import re
s=open("page.html",encoding="utf8").read()
def r(a,b):
    global s;assert s.count(a)==1,(a[:70],s.count(a));s=s.replace(a,b)
r("function traced(){if(!$('kt').checked||!MO)return[];if(CA.has(f))return CA.get(f);const mine=TR.filter(q=>q.only&&q.i===f&&!J[hid(q)]);if(mine.length){","let OLD=false;function traced(){if(!$('kt').checked||!MO)return[];if(CA.has(f))return CA.get(f);const mine=OLD?[]:TR.filter(q=>q.only&&q.i===f&&!J[hid(q)]);if(mine.length){")
r("function group(){if(!hasG()||!MO||!G.state[f])return null;","function group(){if(!hasG()||!MO||!G.state[f]||(fn()>=42609&&fn()<=42611))return null;")
r("const t=traced().filter(t=>inG(t.q));$('kt').checked=k;","OLD=true;const t=traced().filter(t=>inG(t.q));OLD=false;$('kt').checked=k;")
open("page_new14.html","w",encoding="utf8").write(s);open("detect/p.js","w",encoding="utf8").write("\n".join(re.findall(r"<script[^>]*>(.*?)</script>",s,re.S)))
