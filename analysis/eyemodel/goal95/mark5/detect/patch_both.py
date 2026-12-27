import re
s=open("page.html",encoding="utf8").read()
def r(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a);s=s.replace(a,b)
r("let grp=false,","let grp=false,kOn=false,tOn=false,")
r("const setT=()=>{grp=grp===2?false:2;if(grp){sel=null;tl=null;if(cp()!==1)go(ix(42639));hide=false}ui()}","const setT=()=>{tOn=!tOn;grp=tOn?2:kOn;if(tOn){sel=null;tl=null;if(cp()!==1)go(ix(42639));hide=false}ui()}")
r("grp=grp!==true;if(grp){","kOn=!kOn;grp=kOn?true:tOn?2:false;if(kOn){")
r("setAttribute('aria-pressed',grp===true)","setAttribute('aria-pressed',kOn)");r("setAttribute('aria-pressed',grp===2)","setAttribute('aria-pressed',tOn)")
a=s.index("drawGroup=()=>{if(grp===2){");b=s.index("if(!grp||",a)
s=s[:a]+"""drawGroup=()=>{let r='';const g0=grp,P=(g,c,t)=>g.map(q=>'<path d="M'+q.p.map(p=>un(p).join(' ')).join('L')+'" stroke="'+c+'" stroke-width="'+3/s+'" fill="none"/>').join('')+lab(g[g.length-1].p[0],t,c);if(tOn){grp=2;const g=group();if(g)r+=P(g,'#ff7ad9','Trident')}if(kOn&&cp()===1&&fn()>=42628&&fn()!==42648){grp=true;const g=group();if(g)r+=P(g,'#ffe04a','Clump (K)')}grp=g0;return r+drawK()},drawK=()=>{if(!kOn||"""+s[b+len("if(!grp||"):]
# picking a single lash switches the clumps' shadow off but leaves the drawn lines as they are
open("page_new_both.html","w",encoding="utf8").write(s);open("detect/p.js","w",encoding="utf8").write(s[s.rindex("<script>")+8:s.rindex("</script>")])
open("_test/page.html","w",encoding="utf8").write(s.replace("function group(){","window.X={go:n=>go(ix(n))};function group(){",1))
