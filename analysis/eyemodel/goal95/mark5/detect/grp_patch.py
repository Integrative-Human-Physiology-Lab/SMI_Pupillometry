import re
s=open("page.html",encoding="utf8").read()
def r(a,b):
    global s;assert s.count(a)==1,(a[:70],s.count(a));s=s.replace(a,b)
r("const drawPairs=()=>{let h='';","const GO=[65,66,67,73,70],drawGroup=()=>{if(!grp||fn()<42609||fn()>42611)return'';const g=TR.filter(q=>q.only&&q.i===f&&GO.includes(q.line));if(!g.length)return'';let h='';for(const q of g)h+='<path d=\"M'+q.pts.map(p=>un(p).join(' ')).join('L')+'\" stroke=\"#ffe04a\" stroke-width=\"'+2.6/s+'\" fill=\"none\"/>';return h+lab(g[0].pts[0],'Your group','#ffe04a')};\nconst drawPairs=()=>{let h=drawGroup();")
open("page_new15.html","w",encoding="utf8").write(s);open("detect/p.js","w",encoding="utf8").write("\n".join(re.findall(r"<script[^>]*>(.*?)</script>",s,re.S)))
