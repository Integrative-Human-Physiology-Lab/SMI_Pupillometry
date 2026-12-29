import modal
app=modal.App("lash-dirnet2-synthetic");img=modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.5.1","numpy").add_local_file("dirnet2.py","/root/dirnet2.py");vol=modal.Volume.from_name("lash-dirnet",create_if_missing=True)
@app.function(image=img,gpu="A10G",timeout=60*125,volumes={"/out":vol})
def go(minutes):
    import sys;sys.path.insert(0,"/root");import dirnet2;r=dirnet2.train(minutes,"/out/dirnet2.pt",bs=32,log=lambda s:(print(s,flush=True),vol.commit()));vol.commit();return r
@app.local_entrypoint()
def main(minutes:float=90.):print("RESULT",go.remote(minutes))
