"""copy the lash code from the working folder on D: into this repo, same folder layout. CODE ONLY (.py, page .html/.mjs/.js, .md under 400 kB): no recordings, pictures, marks, json, pkl, weights, browser profiles, papers, third-party code. never deletes. run: python sync_code.py [--go]"""
import os,re,sys,shutil,filecmp
SRC="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/";DST=os.path.dirname(os.path.abspath(__file__))+"/"
DIRS=["idcard","blend","lashview","dashboard","quill","closed","codec","physics","centreline"]
SKIP=re.compile(r"(^|/)(_test|_prof\d*|Extensions|venv|\.venv|site-packages|node_modules|__pycache__|saved|refs?|papers?|tmp|raters|REVIEW|old|f|data|_live)(/|$)",re.I)
BAD=re.compile(rb"data:image/|base64,[A-Za-z0-9+/]{400}|hf_[A-Za-z0-9]{20}|api[_-]?key\s*[:=]\s*['\"][^'\"]{12}|KGAT_|siderskiy@",re.I)
new=chg=same=0;held=[]
for d in DIRS:
    for r,ds,fs in os.walk(SRC+d):
        rel=os.path.relpath(r,SRC).replace("\\","/");ds[:]=[x for x in ds if not SKIP.search(rel+"/"+x)]
        for f in fs:
            if not f.endswith((".py",".html",".mjs",".js",".md")):continue
            p=os.path.join(r,f);q=DST+(re.sub(r"^centreline/mark5","mark5",rel))+"/"+f;b=open(p,"rb").read()
            if len(b)>400_000 or BAD.search(b):held.append(rel+"/"+f);continue
            if os.path.exists(q) and filecmp.cmp(p,q,False):same+=1;continue
            if os.path.exists(q):chg+=1;print("differs from repo copy:",rel+"/"+f)
            else:new+=1
            if "--go" in sys.argv:os.makedirs(os.path.dirname(q),exist_ok=True);shutil.copyfile(p,q)
print("new",new,"changed",chg,"same",same,"held back",len(held));[print("  held:",h) for h in held]
