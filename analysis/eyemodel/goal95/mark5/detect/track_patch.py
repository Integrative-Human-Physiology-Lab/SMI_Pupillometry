import re
s=open("page.html",encoding="utf8").read()
def r(a,b):
    global s;assert s.count(a)==1,(a[:70],s.count(a));s=s.replace(a,b)
r("function ghost(m){if(!follow||!MO||m.kind==='shadow'||m.keys[fn()]||!G.state[f])return null;","let TK={};const tk=m=>{const id=Object.keys(I).find(k=>I[k]===m),t=TK[id];return t&&(t.s??=JSON.stringify(t.keys))===JSON.stringify(m.keys)&&fn() in t.f?t.f:null},gone=m=>{const t=tk(m);return !!t&&!t[fn()]};\nfunction ghost(m){if(follow&&m.kind==='lash'&&!m.keys[fn()]){const t=tk(m);if(t)return t[fn()]}if(!follow||!MO||m.kind==='shadow'||m.keys[fn()]||!G.state[f])return null;")
r("LID=l.lid;","LID=l.lid;TK=l.tracks||{};")
r("<small>'+(sh.length?","<small>'+(q.kind==='lash'&&gone(q)?'can\\'t see it here · ':'')+(sh.length?")
open("page_new7.html","w",encoding="utf8").write(s);open("detect/p.js","w",encoding="utf8").write("\n".join(re.findall(r"<script[^>]*>(.*?)</script>",s,re.S)))
