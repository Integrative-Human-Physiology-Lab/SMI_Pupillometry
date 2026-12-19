"""task_clips.py -- one video file per protocol task, cut from RAW with the manifest (corrected) sync.
A task runs from its LabChart label (e.g. 'R Pupil') to its End Task, or to the next task label if that comes
first (CL: Start Baseline -> Slow Breathing has no End Task between). Cut by TIME (ffmpeg input seek, frame-exact
on the Cloner; time-based also on the frame-dropping RIGHT recorder). A task that crosses a 2 GB split is cut from
both parts and joined. Re-encoded (h264_nvenc, near-lossless) so the cut is exact; audio kept (the sync beeps).
Sidecar <clip>.json: LabChart record + times, video times, stimulus on/off in clip seconds.
usage: python task_clips.py <subject|ALL> [LEFT|RIGHT]"""
import sys, os, json, glob, subprocess, tempfile, shutil
MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"
RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
OUT = os.environ.get("CLIP_OUT", "D:/Komisaruk_Lab/Iris Study/TASK_CLIPS")
ENC = ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "16", "-b:v", "0", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k"]


def tasks(R):
    # order and 'next label' on the VIDEO clock: one recording can span several LabChart records (BN: rec1 + rec2),
    # whose own clocks restart. Only labels from the SAME record can end a task (different records = different clocks).
    bl = sorted([b for b in R['blocks'] if b['on_video']], key=lambda b: b['label_frame'])
    for b in bl:
        nxt = sorted(x['label_s'] for x in R['blocks'] if x['record'] == b['record'] and x['label_s'] > b['label_s']+1)
        end = min([b['end_s']]+nxt[:1]) if b['end_s'] is not None else (nxt[0] if nxt else None)
        yield b, end


def cut(R, sub, b, end, out):
    fps = R['fps']; v0 = b['label_frame']/fps; v1 = v0+(end-b['label_s'])
    tmp = tempfile.mkdtemp(dir=os.path.dirname(out)); segs = []
    try:
        for p in R['parts']:
            a, e = max(v0, p['first_frame']/fps), min(v1, (p['first_frame']+p['frames'])/fps)
            if e <= a: continue
            s = os.path.join(tmp, "s%d.mp4" % len(segs))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "%.6f" % (a-p['first_frame']/fps), "-t", "%.6f" % (e-a),
                            "-i", os.path.join(RAW, sub, p['file'])]+ENC+[s], check=True)
            segs.append(s)
        if len(segs) == 1: shutil.move(segs[0], out)
        else:
            L = os.path.join(tmp, "list.txt"); open(L, "w").write("".join("file '%s'\n" % s.replace("\\", "/") for s in segs))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", L, "-c", "copy", out], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return v0, v1


if __name__ == "__main__":
    subs = [os.path.basename(f)[:-5] for f in sorted(glob.glob(MAN+"/*.json"))] if sys.argv[1] == "ALL" else [sys.argv[1]]
    eye = sys.argv[2] if len(sys.argv) > 2 else "LEFT"
    for sub in subs:
        M = json.load(open(os.path.join(MAN, sub+".json")))
        for R in [r for r in M['recordings'] if r['eye'] == eye]:
            od = os.path.join(OUT, sub); os.makedirs(od, exist_ok=True)
            for k, (b, end) in enumerate(tasks(R)):
                if end is None: print(sub, b['name'], "no end - skipped", flush=True); continue
                name = "%s_%s_%s_%02d_%s" % (sub, eye, R['id'], k+1, b['name'].replace(' ', '_'))
                out = os.path.join(od, name+".mp4")
                if os.path.exists(out): continue
                v0, v1 = cut(R, sub, b, end, out)
                rel = lambda x: None if x is None else round(x-b['label_s'], 3)
                json.dump(dict(subject=sub, eye=eye, recording=R['id'], task=b['name'], labchart_record=b['record'],
                               labchart_start_s=b['label_s'], labchart_end_s=end, video_start_s=round(v0, 4), video_end_s=round(v1, 4),
                               stim_on_clip_s=rel(b['stim_on_s']), stim_off_clip_s=rel(b['stim_off_s']), fps=R['fps'],
                               starts_before_video=b['starts_before_video'], ends_after_video=b['ends_after_video'],
                               sync="manifest per-part fit, drift %.1f ppm" % R['timing']['drift_ppm'] if R.get('timing') else "manifest"),
                          open(out[:-4]+".json", "w"), indent=1)
                print(sub, name, "%.1f s" % (end-b['label_s']), flush=True)
