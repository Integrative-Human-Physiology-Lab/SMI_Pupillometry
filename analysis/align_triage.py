import os, glob, subprocess, numpy as np, adi
from scipy.io import wavfile
from scipy.signal import correlate
RAW="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
TMP="C:/Users/sider/AppData/Local/Temp/claude/C--Komisaruk-Lab-Projects-ClaudConversations-IrisStudy/f107418d-c643-457a-ba63-90961a822f97/scratchpad"
def main_left(folder):
    v=[f for f in glob.glob(folder+"/*.mp4") if os.path.basename(f).upper().startswith("LEFT")]
    if not v: v=glob.glob(folder+"/*.mp4")
    return max(v,key=os.path.getsize) if v else None
print(f"{'participant':<18}{'syncCh_std':>11}{'peak_sharp':>11}{'uniqueness':>11}  alignable")
for folder in sorted(glob.glob(RAW+"/*")):
    if not os.path.isdir(folder): continue
    name=os.path.basename(folder); vid=main_left(folder); ad=glob.glob(folder+"/*.adicht")
    if not vid or not ad: print(f"{name:<18}{'(missing vid/adicht)':>33}"); continue
    try:
        f=adi.read_file(max(ad,key=os.path.getsize)); names=[c.name for c in f.channels]
        if 'SYNC' not in names: print(f"{name:<18}{'(no SYNC ch)':>33}"); continue
        si=names.index('SYNC')
        # experimental record = most stimulus comments
        best_ri=max(range(f.n_records), key=lambda r: sum(1 for c in f.records[r].comments
                    if any(k in c.text for k in['Pupil','Scratch','Breath','Nipple','Harp','Horn'])))
        sync=np.asarray(f.channels[si].get_data(best_ri+1),float); sstd=sync.std(); sync=sync-sync.mean()
        wav=f"{TMP}/align_{name}.wav"
        subprocess.run(["ffmpeg","-y","-i",vid,"-map","0:a:0","-ac","1","-ar","1000",wav],
                       capture_output=True)
        sr,a=wavfile.read(wav); a=a.astype(float); a-=a.mean()
        xc=np.abs(correlate(a,sync,mode='full',method='fft'))
        lags=np.arange(-len(sync)+1,len(a)); m=(lags>=0)&(lags<=800000); xcm=xc[m]
        k=np.argmax(xcm); peak=xcm[k]; sharp=peak/np.median(xcm)
        # uniqueness: top peak vs 2nd peak outside +/-5s
        kk=lags[m][k]; far=np.abs(lags[m]-kk)>5000
        second=xcm[far].max() if far.any() else 0
        uniq=peak/(second+1e-9)
        os.remove(wav)
        align="YES" if (sharp>100 and uniq>1.5 and sstd>0.05) else ("MAYBE" if sharp>50 else "NO")
        print(f"{name:<18}{sstd:>11.2f}{sharp:>11.0f}{uniq:>11.2f}  {align}  (lag {kk/1000:.0f}s)")
    except Exception as e:
        print(f"{name:<18}  ERROR {str(e)[:40]}")
