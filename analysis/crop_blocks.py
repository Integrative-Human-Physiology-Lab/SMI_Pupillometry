"""
crop_blocks.py -- cut every recording down to what is analysed: the protocol BLOCKS, cropped to the eye, LOSSLESS.

Driven by the reviewed recording manifests (recording_manifest.py -> WORKING/manifests/<subject>.json):
  - every recording (LEFT and RIGHT eye), every block that is on video (label - 15 s .. End Task; the manifest's
    per-part timing model already maps LabChart time -> frame in the JOINED recording, drift and split steps included)
  - each video PART is decoded ONCE, sequentially; ffmpeg's trim counts decoded frames from the part start, so
    cuts are frame-exact (no seeking; cv2 seeking is off by one on these files). Blocks spanning a 2-GB split are
    joined from their pieces (stream copy; FFV1 frames are all keyframes).
  - per block an eye box: dark-pupil centre range in a quick low-res pass over the block (2-98 %), + margins in
    estimated limbus radii (1.6 x the 95th-percentile pupil radius) for iris + lids; clamped to the picture area
    (black side bars dropped).
  - FFV1 lossless grey (a second lossy encode would add artefacts on the very edges we measure).
Output: <out>/<subject>/<EYE>_<recording id>/NN_<block>_f<first>-<last>.mkv + crops.json:
  clip frame i = joined-recording frame first+i; crop [x, y, w, h] in original pixels; LabChart record/times.
The RAW recordings are never modified.

Usage: python crop_blocks.py <out_root> [subject ...] [--eye LEFT|RIGHT] [--dry]
"""
import sys, os, json, subprocess, glob, numpy as np

MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"
RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
MX, MY_UP, MY_DN, R_PER_PUPIL = 1.55, 1.35, 1.30, 1.6


def lowres(path, t0, dur, step_s=1.0, W=480, H=270):
    """grey frames at W x H, one per step_s, from t0 for dur seconds (approximate seek is fine for a box)."""
    cmd = ["ffmpeg", "-v", "error", "-ss", "%.2f" % max(0, t0), "-t", "%.2f" % dur, "-i", path,
           "-vf", "fps=%g,scale=%d:%d,format=gray" % (1/step_s, W, H), "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def eye_box(rec, blk, src_w=1920, src_h=1080):
    """crop box [x, y, w, h] from the dark pupil over the block; None if no pupil found."""
    import cv2
    fps = rec['fps']; xs, ys, rs = [], [], []; sc = src_w/480.0
    for v in rec['parts']:
        a = max(blk['first'], v['first_frame']); b = min(blk['last'], v['first_frame']+v['frames']-1)
        if b <= a: continue
        F = lowres(os.path.join(RAW, rec['_subject'], v['file']), (a-v['first_frame'])/fps, (b-a)/fps)
        for g in F:
            m = (g < 40).astype(np.uint8); m[:, :int(0.05*g.shape[1])] = 0; m[:, int(0.95*g.shape[1]):] = 0
            n, lab, st, cen = cv2.connectedComponentsWithStats(m)
            if n < 2: continue
            k = 1+int(np.argmax(st[1:, cv2.CC_STAT_AREA])); area = st[k, cv2.CC_STAT_AREA]
            if area < 150: continue
            xs.append(cen[k][0]*sc); ys.append(cen[k][1]*sc); rs.append(np.sqrt(area/np.pi)*sc)
    if len(xs) < 5: return None
    R = R_PER_PUPIL*np.percentile(rs, 95)
    xl, xh = np.percentile(xs, [2, 98]); yl, yh = np.percentile(ys, [2, 98])
    x0, x1 = max(0, xl-MX*R), min(src_w, xh+MX*R); y0, y1 = max(0, yl-MY_UP*R), min(src_h, yh+MY_DN*R)
    return [int(x0)//2*2, int(y0)//2*2, (int(x1)-int(x0))//2*2, (int(y1)-int(y0))//2*2], float(R)


def picture_cols(path):
    g = lowres(path, 5, 1, W=1920, H=1080)
    if not len(g): return 0, 1920
    col = np.where(g[0].mean(0) > 8)[0]; return int(col[0]), int(col[-1])+1


def run(out_root, subjects, eyes=("LEFT", "RIGHT"), dry=False):
    for sub in subjects:
        m = json.load(open(os.path.join(MAN, sub+".json")))
        for R in m['recordings']:
            if R['eye'] not in eyes: continue
            blocks = [b for b in R['blocks'] if b['on_video']]
            if not blocks: continue
            R['_subject'] = sub; od = os.path.join(out_root, sub, "%s_%s" % (R['eye'], R['id'])); os.makedirs(od, exist_ok=True)
            pl, pr = picture_cols(os.path.join(RAW, sub, R['parts'][0]['file']))
            plan = []                                          # per block: crop, file, pieces per part
            for k, b in enumerate(blocks):
                eb = eye_box(R, b)
                if eb is None: b['skipped'] = 'no pupil found'; continue
                box, Rl = eb; x0 = max(box[0], pl); x1 = min(box[0]+box[2], pr); box = [x0, box[1], (x1-x0)//2*2, box[3]]
                name = "%02d_%s_f%06d-%06d" % (k+1, b['name'].replace(' ', '_'), b['first'], b['last'])
                pieces = []
                for pi, v in enumerate(R['parts']):
                    a = max(b['first'], v['first_frame']); e = min(b['last'], v['first_frame']+v['frames']-1)
                    if e >= a: pieces.append((pi, a-v['first_frame'], e-v['first_frame']))
                plan.append(dict(block=b, name=name, crop=box, limbus_R_est=round(Rl, 1), pieces=pieces))
            print(sub, R['eye'], R['id'], "%d blocks" % len(plan), flush=True)
            if dry: continue
            for pi, v in enumerate(R['parts']):               # ONE sequential decode per part, all its pieces
                outs = [(p, pc) for p in plan for pc in p['pieces'] if pc[0] == pi]
                if not outs: continue
                fc = "[0:v]split=%d%s;" % (len(outs), "".join("[s%d]" % j for j in range(len(outs))))
                fc += ";".join("[s%d]trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS,crop=%d:%d:%d:%d,format=gray[o%d]"
                               % (j, pc[1], pc[2]+1, p['crop'][2], p['crop'][3], p['crop'][0], p['crop'][1], j) for j, (p, pc) in enumerate(outs))
                maps = []
                for j, (p, pc) in enumerate(outs):
                    fn = os.path.join(od, p['name'] + ("" if len(p['pieces']) == 1 else "_part%d" % pi) + ".mkv")
                    maps += ["-map", "[o%d]" % j, "-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "4", "-an", fn]
                subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-threads", "0", "-i", os.path.join(RAW, sub, v['file']),
                                "-filter_complex", fc] + maps, check=True)
            for p in plan:                                     # join blocks that span a split
                if len(p['pieces']) > 1:
                    lst = os.path.join(od, "_concat.txt")
                    open(lst, "w").write("".join("file '%s'\n" % (p['name']+"_part%d.mkv" % pc[0]) for pc in p['pieces']))
                    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                                    os.path.join(od, p['name']+".mkv")], check=True)
                    for pc in p['pieces']: os.remove(os.path.join(od, p['name']+"_part%d.mkv" % pc[0]))
                    os.remove(lst)
                p['file'] = p['name']+".mkv"
            json.dump(dict(subject=sub, eye=R['eye'], recording=R['id'], fps=R['fps'], parts=[v['file'] for v in R['parts']],
                           timing=R.get('timing'), codec="ffv1 lossless grey, all keyframes",
                           note="clip frame i = joined-recording frame block.first + i; crop = [x, y, w, h] in original pixels",
                           blocks=[dict(file=p['file'], crop=p['crop'], limbus_R_est=p['limbus_R_est'],
                                        pieces=[dict(part=R['parts'][pc[0]]['file'], from_frame=pc[1], to_frame=pc[2]) for pc in p['pieces']],
                                        **{k: v for k, v in p['block'].items() if k != 'parts'}) for p in plan]),
                      open(os.path.join(od, "crops.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    a = sys.argv[1:]; out = a[0]; eyes = ("LEFT", "RIGHT"); dry = "--dry" in a
    if "--eye" in a: eyes = (a[a.index("--eye")+1],)
    subs = [x for x in a[1:] if not x.startswith("--") and x not in ("LEFT", "RIGHT")] or \
        sorted(os.path.basename(f)[:-5] for f in glob.glob(MAN+"/*.json"))
    run(out, subs, eyes, dry)
