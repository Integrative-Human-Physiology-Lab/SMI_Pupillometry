"""where the lash DATA is. code lives and runs in this repo; data stays outside it. other computer or disk: set LASH_DATA."""
import os
CODE=os.path.dirname(os.path.abspath(__file__)).replace("\\","/")+"/"
DATA=os.environ.get("LASH_DATA","D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95").replace("\\","/").rstrip("/")+"/"
MARK5=DATA+"centreline/mark5/"          # recordings' frames, maps, saved marks
def data_dir(code_file):                # data folder that belongs to a code file
    r=os.path.relpath(os.path.abspath(code_file),CODE).replace("\\","/");d=os.path.dirname(r);return MARK5 if d.split("/")[0]=="mark5" else DATA+(d+"/" if d else "")
