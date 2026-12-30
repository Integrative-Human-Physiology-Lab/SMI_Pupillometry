"""run any lash script FROM THE REPO, standing in its data folder:  python run.py idcard/rt4.py [args]
modules come from the repo, files are read and written in LASH_DATA (lashdata.py)."""
import os,sys,subprocess,lashdata as L
if __name__=="__main__":
    f=L.CODE+sys.argv[1].replace("\\","/");cwd=L.data_dir(f)
    if not os.path.isfile(f):sys.exit("no such script in the repo: "+f)
    if not os.path.isdir(cwd):sys.exit("data folder not found: "+cwd+" (set LASH_DATA)")
    e=dict(os.environ,LASH_DATA=L.DATA.rstrip("/"));e["PYTHONPATH"]=os.pathsep.join([L.CODE.rstrip("/")]+[x for x in [e.get("PYTHONPATH")] if x]);sys.exit(subprocess.call([sys.executable,"-W","ignore",f,*sys.argv[2:]],cwd=cwd,env=e))
