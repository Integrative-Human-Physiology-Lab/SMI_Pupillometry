import json,re
s=open("page.html",encoding="utf8").read()
def r(a,b):
    global s;assert s.count(a)==1,(a[:70],s.count(a));s=s.replace(a,b)
r("r=a.filter(q=>q.i===w||q.add).map(","r=a.filter(q=>(q.i===w||q.add)&&!J[hid(q)]).map(")
r("const CA=new Map();","const CA=new Map(),hid=q=>'h_'+q.line+'_'+q.view+'_'+fn();")
r('<button id="gout" hidden></button>','<button id="hw1">Wrong in this frame only</button><button id="gout" hidden></button>')
r("$('va').onclick=grid;","$('va').onclick=grid;$('hw1').onclick=()=>{if(!tl)return;const id=hid(tl);J[id]={kind:'verdict',line:tl.line,view:tl.view,traced:tl.frame,seen:fn(),says:'wrong here',t:Date.now()};CA.delete(f);phKey='';tl=null;dirty.add(id);flush();ui()};$('hb').onclick=()=>{for(const k in J)if(J[k].says==='wrong here'&&J[k].seen===fn()){delete J[k];dirty.add(k)}CA.delete(f);phKey='';flush();ui()};")
r('<label><input type="checkbox" id="kl">','<button id="hb" hidden>Bring back the lines hidden in this frame</button><label><input type="checkbox" id="kl">')
r("$('gc').setAttribute('aria-pressed',grp);","$('gc').setAttribute('aria-pressed',grp);$('hb').hidden=!Object.values(J).some(q=>q.says==='wrong here'&&q.seen===fn());")
open("page_new6.html","w",encoding="utf8").write(s);open("detect/p.js","w",encoding="utf8").write("\n".join(re.findall(r"<script[^>]*>(.*?)</script>",s,re.S)))
