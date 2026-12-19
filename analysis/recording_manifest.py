"""
recording_manifest.py -- per-subject inventory of what was recorded, for a HUMAN to review before cutting.

For each subject folder in RAW:
  videos   every .mp4, probed (frames, fps, duration, audio); eye from name/recorder (LEFT Cloner 30 fps,
           RIGHT recorder 60 fps 'REC_'); TEST files excluded; split parts ('..._1.mp4', '_2', ...) joined
           into one RECORDING in order (the Cloner splits at 2 GB).
  labchart the authoritative .adicht (corrected '- comments' / '_edits' version if present; never
           'TryingStuff'); flags whether the comments are hand-corrected; every record: start time,
           duration, comments.
  sync     per recording x per LabChart record: pulse-pattern voting between the SYNC channel's rising
           edges and the recording's audio bursts (video = record + offset; method of batch_all.align, but on
           ALL parts joined and EVERY record). Reports matched pulses, runner-up, slope.
  blocks   every protocol label in every record -> video frame range (label - lead .. End Task) and the
           part file it falls in; stimulus on/off.
  notes    *_notes / comments .txt verbatim, protocol sheets listed (sheet corrections are applied by hand).
Writes WORKING/manifests/<subject>.json and a markdown summary for review.

Usage: python recording_manifest.py [subject ...]   (default: all)
"""
import os, re, sys, glob, json, subprocess, datetime, numpy as np

RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
OUT = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"
LABELS = ['Start Baseline', 'Baseline', 'Slow Breathing', 'R Pupil', 'L Pupil', 'R Scratch', 'L Scratch', 'Deep Breath',
          'R Nipple', 'L Nipple', 'Harp', 'Horn', 'Meditation', 'Hand in ice water', 'Cold Pressor']
LEAD = 15.0


def probe(p):
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,nb_frames,r_frame_rate:format=duration",
                                   "-of", "json", p], capture_output=True, text=True).stdout)
    v = next(s for s in j['streams'] if s['codec_type'] == 'video'); a = any(s['codec_type'] == 'audio' for s in j['streams'])
    n, d = v['r_frame_rate'].split('/')
    return dict(frames=int(v.get('nb_frames', 0)), fps=float(n)/float(d), duration=float(j['format']['duration']), audio=a)


def classify(name, fps):
    u = name.upper()
    if 'TEST' in u: return 'TEST'
    if u.startswith('RIGHT') or ('REC_' in u and fps > 45): return 'RIGHT'
    if u.startswith('LEFT') or fps < 45: return 'LEFT'
    return '?'


def recordings(folder):
    vids = []
    for p in sorted(glob.glob(folder+"/*.mp4")):
        b = os.path.basename(p)[:-4]; pr = probe(p); eye = classify(b, pr['fps'])
        m = re.match(r"^(.*?)(?:_(\d))?$", b); part = int(m.group(2) or 0)
        # the recorder's own id is the reliable key (file names around it vary: 'BN_070622V0215' vs 'BN_070622_V0215')
        k = re.search(r"(V\d{4}_\d{8}_\d{6})", b) or re.search(r"(REC_?\d{4})", b, re.I)
        stem = k.group(1).upper().replace("REC0", "REC_0") if k else m.group(1)
        vids.append(dict(file=os.path.basename(p), eye=eye, stem=stem, part=part, **pr))
    groups = {}
    for v in vids:
        if v['eye'] == 'TEST': continue
        groups.setdefault((v['eye'], v['stem']), []).append(v)
    recs = []
    for (eye, stem), parts in groups.items():
        parts.sort(key=lambda v: v['part']); start = 0
        for v in parts: v['first_frame'] = start; start += v['frames']
        recs.append(dict(eye=eye, id=stem, parts=parts, frames=start, fps=parts[0]['fps'],
                         duration=sum(v['duration'] for v in parts)))
    return vids, recs


def pick_adicht(folder):
    ads = glob.glob(folder+"/*.adicht")
    if not ads: return None, None
    good = [a for a in ads if 'trying' not in a.lower()]
    corr = [a for a in good if re.search(r"comment|edit", os.path.basename(a), re.I)]
    if corr: return corr[0], True
    return (max(good, key=os.path.getsize) if good else None), False


def rising_edges(sig, fs=1000.0):
    sig = np.asarray(sig, float); rng = sig.max()-sig.min()
    if rng <= 0: return np.zeros(0)
    thr = sig.min()+0.5*rng; return np.where((sig[1:] > thr) & (sig[:-1] <= thr))[0]/fs


def audio_bursts(rec, folder):
    tmp = os.path.join(OUT, "_a.wav"); ins = []
    for v in rec['parts']: ins += ["-i", os.path.join(folder, v['file'])]
    n = len(rec['parts']); fc = "".join("[%d:a]" % k for k in range(n))+"concat=n=%d:v=0:a=1[a]" % n
    subprocess.run(["ffmpeg", "-y", "-v", "error"]+ins+["-filter_complex", fc, "-map", "[a]", "-ac", "1", "-ar", "1000", tmp], check=True)
    from scipy.io import wavfile
    sr, a = wavfile.read(tmp); os.remove(tmp); a = a.astype(float)
    e = np.sqrt(np.convolve(a**2, np.ones(200)/200, 'same')); et = e.mean()+3*e.std()
    return np.where((e[1:] > et) & (e[:-1] <= et))[0]/1000.0, len(a)/1000.0


def beep_audio(rec, folder, sr=8000):
    """|audio| at 8 kHz of all parts joined, for precise beep onsets (the 1 kHz-envelope edges fire ~0.1 s early)."""
    tmp = os.path.join(OUT, "_b.wav"); ins = []
    for v in rec['parts']: ins += ["-i", os.path.join(folder, v['file'])]
    n = len(rec['parts']); fc = "".join("[%d:a]" % k for k in range(n))+"concat=n=%d:v=0:a=1[a]" % n
    subprocess.run(["ffmpeg", "-y", "-v", "error"]+ins+["-filter_complex", fc, "-map", "[a]", "-ac", "1", "-ar", str(sr), tmp], check=True)
    from scipy.io import wavfile
    r, x = wavfile.read(tmp); os.remove(tmp); return np.abs(x.astype(np.float32)), r


def refine_onsets(absa, sr, se, off):
    """offset so the LabChart marker sits on the beep ONSET (first sample > 20 % of the beep peak, +-0.4 s)."""
    lags = []
    for u in se:
        v = u+off; i0 = int((v-0.4)*sr); i1 = int((v+0.4)*sr)
        if i0 < 0 or i1 > len(absa): continue
        s_ = absa[i0:i1]; pk = s_.max()
        if pk < 20*np.median(absa[max(0, i0-sr):i0]+1): continue
        lags.append((i0+int(np.argmax(s_ > 0.2*pk)))/sr-v)
    if len(lags) < 3: return off, None, 0
    lags = np.array(lags); return off+float(np.median(lags)), float(np.std(lags)), len(lags)


def vote(ae, se, tol=1.5):
    """best offsets (video = record + off) by matched-pulse count; returns top distinct candidates"""
    if len(ae) < 4 or len(se) < 4: return []
    diffs = np.unique(np.round(np.subtract.outer(ae, se).ravel(), 1)); sc = []
    sse = np.sort(se)
    for c in diffs:
        k = np.searchsorted(sse, ae-c); k = np.clip(k, 1, len(sse)-1)
        d = np.minimum(np.abs(sse[k]-(ae-c)), np.abs(sse[k-1]-(ae-c))); sc.append(((d < tol).sum(), c))
    sc.sort(reverse=True); out = []
    for m, c in sc:
        if m < 4: break
        if all(abs(c-o['offset']) > 5 for o in out):
            # REFINE (2026-12-18): many candidates tie within +-tol and the loose window pairs clicks with the
            # neighbouring pulse (BN: picked +1176.75, resid 0.96 s; true +1175.7, clicks 1.0 s before spikes).
            # Tighten the window and re-centre on the median of the true pairs.
            # fine scan: offset with the most TIGHT (+-0.15 s) matches within +-2 s of the coarse winner
            grid = np.arange(c-2.0, c+2.0, 0.01); cnt = []
            for g in grid:
                k = np.searchsorted(sse, ae-g); k = np.clip(k, 1, len(sse)-1)
                cnt.append((np.minimum(np.abs(sse[k]-(ae-g)), np.abs(sse[k-1]-(ae-g))) < 0.15).sum())
            cnt = np.array(cnt); best = grid[cnt == cnt.max()]; c = float(np.median(best))
            for _ in range(2):
                pr = [(x, se[np.argmin(np.abs(se+c-x))]) for x in ae if np.min(np.abs(se+c-x)) < 0.15]
                if len(pr) >= 4: c = float(np.median([p[0]-p[1] for p in pr]))
            pr = [(x, se[np.argmin(np.abs(se+c-x))]) for x in ae if np.min(np.abs(se+c-x)) < 0.15]
            if len(pr) < 4: continue
            m = len(pr)
            av = np.array([p[0] for p in pr]); sv = np.array([p[1] for p in pr])
            sl = float(np.polyfit(sv, av, 1)[0]) if len(pr) >= 3 else np.nan
            res = float(np.std(av-sv)) if len(pr) >= 3 else np.nan
            out.append(dict(offset=round(float(np.median(av-sv)), 3), matched=int(m), slope=round(sl, 5), resid_s=round(res, 3)))
        if len(out) >= 3: break
    return out


def part_audio(folder, part, sr=8000):
    tmp = os.path.join(OUT, "_p.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", os.path.join(folder, part['file']), "-map", "0:a:0", "-ac", "1", "-ar", str(sr), tmp], check=True)
    from scipy.io import wavfile
    r, x = wavfile.read(tmp); os.remove(tmp); return np.abs(x.astype(np.float32)), r


def part_fit(rec, folder, records_se, offsets):
    """Per video PART: time-in-part = c_part + b * labchart_time (shared slope b = clock-rate ratio, own intercept
    per part, per LabChart record). Measured on each part's OWN audio: joining the parts' audio shifts ~45 ms at
    every split (AAC padding), and LabChart vs recorder clocks differ 16-46 ppm (BN: 1-3 ms/min).
    records_se: {record: marker times}; offsets: {record: coarse offset in joined time}. Returns fit dict."""
    fps = rec['fps']; obs = []          # (record, part index, labchart t, onset time-in-part)
    for pi, v in enumerate(rec['parts']):
        ps = v['first_frame']/fps; dur = v['frames']/fps; absa, sr = part_audio(folder, v)
        for rk, se in records_se.items():
            for u in se:
                loc = u+offsets[rk]-ps
                if loc < 0.5 or loc > dur-0.5: continue
                i0 = int((loc-0.4)*sr); i1 = int((loc+0.4)*sr)
                if i0 < 0 or i1 > len(absa): continue
                x = absa[i0:i1]; pk = x.max()
                if pk < 20*np.median(absa[max(0, i0-sr):i0]+1): continue
                obs.append((rk, pi, float(u), (i0+int(np.argmax(x > 0.2*pk)))/sr))
        del absa
    if len(obs) < 4: return None
    O = np.array(obs); keys = sorted(set((int(r), int(q)) for r, q in O[:, :2]))
    A = np.zeros((len(O), 1+len(keys))); A[:, 0] = O[:, 2]
    for j, k in enumerate(keys): A[(O[:, 0] == k[0]) & (O[:, 1] == k[1]), 1+j] = 1
    sol, *_ = np.linalg.lstsq(A, O[:, 3], rcond=None); res = O[:, 3]-A@sol
    out = dict(slope=float(sol[0]), drift_ppm=round((sol[0]-1)*1e6, 1), resid_sd_ms=round(float(res.std())*1000, 1), n=len(O),
               intercepts=[dict(record=k[0], part=k[1], c=float(sol[1+j]), n=int(((O[:, 0] == k[0]) & (O[:, 1] == k[1])).sum()),
                                resid_ms=round(float(res[(O[:, 0] == k[0]) & (O[:, 1] == k[1])].std())*1000, 1)) for j, k in enumerate(keys)])
    return out


def to_frame(rec, fit, record, t, fallback_offset):
    """LabChart time t (record) -> (part index, frame in the JOINED recording), or None if not on video."""
    fps = rec['fps']; ics = {(d['record'], d['part']): d['c'] for d in fit['intercepts']} if fit else {}
    b = fit['slope'] if fit else 1.0
    for pi, v in enumerate(rec['parts']):
        c = ics.get((record, pi))
        if c is None:                                          # no events in this part for this record:
            ref = [(q, cc) for (r, q), cc in ics.items() if r == record]   # chain from a fitted part (contiguous)
            if ref:
                q, cc = ref[0]; c = cc - sum(rec['parts'][k]['frames'] for k in range(q, pi))/fps if pi > q else cc + sum(rec['parts'][k]['frames'] for k in range(pi, q))/fps
            else: c = fallback_offset - v['first_frame']/fps
        loc = c+b*t
        if 0 <= loc < v['frames']/fps: return pi, int(round(v['first_frame']+loc*fps))
    return None


def build(subject):
    os.makedirs(OUT, exist_ok=True)
    folder = os.path.join(RAW, subject); vids, recs = recordings(folder)
    adp, corrected = pick_adicht(folder)
    man = dict(subject=subject, built=datetime.datetime.now().isoformat(timespec='seconds'), videos=vids,
               excluded_videos=[v['file'] for v in vids if v['eye'] == 'TEST'], labchart=None, recordings=[],
               notes={}, protocol_sheets=[os.path.basename(p) for p in glob.glob(folder+"/*rotocol*")])
    for t in glob.glob(folder+"/*.txt"): man['notes'][os.path.basename(t)] = open(t, errors='replace').read()
    adi_f = None
    if adp:
        import adi
        adi_f = adi.read_file(adp); names = [c.name for c in adi_f.channels]
        recs_l = []
        for k, r in enumerate(adi_f.records):
            rt = getattr(r, 'record_time', None); rt = getattr(rt, 'rec_datetime', None)
            recs_l.append(dict(record=k, start=rt.isoformat() if rt else None, duration_s=round(r.n_ticks*r.tick_dt, 1),
                               comments=[(round(float(c.time), 2), c.text.strip()) for c in r.comments]))
        man['labchart'] = dict(file=os.path.basename(adp), hand_corrected=corrected,
                               all_files=[os.path.basename(a) for a in glob.glob(folder+"/*.adicht")],
                               has_sync='SYNC' in names, records=recs_l)
    for rec in recs:
        R = dict(rec); R['sync'] = []; R['blocks'] = []
        if adi_f is not None and 'SYNC' in [c.name for c in adi_f.channels] and all(v['audio'] for v in rec['parts']):
            ae, adur = audio_bursts(rec, folder); R['audio_bursts'] = len(ae)
            si = [c.name for c in adi_f.channels].index('SYNC')
            for k in range(adi_f.n_records):
                try: se = rising_edges(adi_f.channels[si].get_data(k+1))
                except Exception: se = np.zeros(0)
                c = vote(ae, se)
                R['sync'].append(dict(record=k, sync_pulses=len(se), candidates=c))
            absa, bsr = beep_audio(rec, folder)
            for s in R['sync']:
                if s['candidates']:
                    se = rising_edges(adi_f.channels[si].get_data(s['record']+1))
                    o2, sd, nb = refine_onsets(absa, bsr, se, s['candidates'][0]['offset'])
                    s['candidates'][0]['offset_coarse'] = s['candidates'][0]['offset']
                    s['candidates'][0]['offset'] = round(o2, 4); s['candidates'][0]['onset_sd_s'] = sd; s['candidates'][0]['onset_n'] = nb
            del absa
            # trust a record's offset if it is clear: >= 6 matched, slope ~1, and a clear margin to the runner-up
            for s in R['sync']:
                c = s['candidates']; s['ok'] = bool(c and c[0]['matched'] >= 6 and abs(c[0]['slope']-1) < 0.01 and
                                                     (len(c) < 2 or c[0]['matched'] >= 1.5*c[1]['matched']))
            # records without their own clear match: derive from a matched record via LabChart start times
            okr = [s for s in R['sync'] if s['ok']]; recl = man['labchart']['records']
            for s in R['sync']:
                s['offset'] = s['candidates'][0]['offset'] if s['ok'] else None; s['offset_source'] = 'sync' if s['ok'] else None
            for s in R['sync']:
                # off_k = rec_k start - video start, so off_k = off_j + (start_k - start_j)
                if not s['ok'] and okr and recl[s['record']]['start'] and recl[okr[0]['record']]['start']:
                    dt = (datetime.datetime.fromisoformat(recl[s['record']]['start'])-datetime.datetime.fromisoformat(recl[okr[0]['record']]['start'])).total_seconds()
                    s['offset'] = round(okr[0]['offset']+dt, 3); s['offset_source'] = 'derived from record %d start time' % okr[0]['record']
            fps = rec['fps']
            sync_recs = {s['record']: rising_edges(adi_f.channels[si].get_data(s['record']+1)) for s in R['sync'] if s['offset_source'] == 'sync'}
            R['timing'] = part_fit(rec, folder, sync_recs, {k: next(x['offset'] for x in R['sync'] if x['record'] == k) for k in sync_recs})
            for s in R['sync']:
                if s['offset'] is None: continue
                cms = man['labchart']['records'][s['record']]['comments']
                for i, (t, x) in enumerate(cms):
                    if x not in LABELS: continue
                    nxt = cms[i+1:i+10]
                    end = next((t2 for t2, x2 in nxt if 'End Task' in x2), None)
                    if end is not None: nxt = [(t2, x2) for t2, x2 in nxt if t2 <= end]     # this block's marks only
                    if end is None: end = t+(360 if 'Slow' in x else 300 if 'Baseline' in x else 60)
                    on = next((t2 for t2, x2 in nxt if 'Start Stim' in x2 or 'Stimulus Start' in x2), None); off = next((t2 for t2, x2 in nxt if 'Stop Stim' in x2 or 'Stimulus End' in x2), None)   # V3-5 wording; WT = protocol V2 wording
                    fit = R['timing'] if (R['timing'] and any(d['record'] == s['record'] for d in R['timing']['intercepts'])) else None
                    if fit is None and R['timing'] and s['offset_source'] != 'sync':   # derived record: shift the fitted intercepts
                        ref = R['timing']['intercepts'][0]; dsh = s['offset']-next(x['offset'] for x in R['sync'] if x['record'] == ref['record'])
                        fit = dict(slope=R['timing']['slope'], intercepts=[dict(d, record=s['record'], c=d['c']+dsh) for d in R['timing']['intercepts'] if d['record'] == ref['record']])
                    def F(tt):
                        r_ = to_frame(rec, fit, s['record'], tt, s['offset'])
                        return r_[1] if r_ else (tt+s['offset'])*fps
                    a = F(t-LEAD); b = F(end); lab_f = F(t)
                    inside = b > 0 and a < rec['frames']
                    blk = dict(name=x, record=s['record'], offset_source=s['offset_source'], label_s=t, end_s=end, stim_on_s=on, stim_off_s=off,
                               first=int(max(0, round(a))), last=int(min(rec['frames']-1, round(b))), label_frame=int(round(lab_f)),
                               on_video=bool(inside), starts_before_video=bool(a < 0), ends_after_video=bool(b > rec['frames']-1))
                    if inside:
                        blk['parts'] = [v['file'] for v in rec['parts'] if v['first_frame'] <= blk['last'] and v['first_frame']+v['frames'] > blk['first']]
                    R['blocks'].append(blk)
        man['recordings'].append(R)
    os.makedirs(OUT, exist_ok=True)
    json.dump(man, open(os.path.join(OUT, subject+".json"), "w"), indent=1, default=str)
    return man


def summary(man):
    L = ["## %s" % man['subject']]
    lc = man['labchart']
    if lc: L.append("LabChart: `%s` (%s), records: %s" % (lc['file'], "hand-corrected" if lc['hand_corrected'] else "**NOT hand-corrected**",
                    ", ".join("#%d %s (%.0f s, %d comments)" % (r['record'], (r['start'] or '?')[11:19], r['duration_s'], len(r['comments'])) for r in lc['records'])))
    else: L.append("LabChart: **none**")
    if man['protocol_sheets']: L.append("Protocol sheet(s): " + ", ".join(man['protocol_sheets']))
    for k, v in man['notes'].items(): L.append("Notes `%s`: %s" % (k, " / ".join(x.strip() for x in v.splitlines() if x.strip())))
    if man['excluded_videos']: L.append("Excluded (TEST): " + ", ".join(man['excluded_videos']))
    for R in man['recordings']:
        L.append("\n**%s recording `%s`**: %d part(s) %s, %d frames @ %g fps = %.1f min" % (R['eye'], R['id'], len(R['parts']),
                 "+".join(v['file'] for v in R['parts']), R['frames'], R['fps'], R['duration']/60))
        for s in R.get('sync', []):
            c = s['candidates']
            if c: L.append("- sync vs record #%d: offset %+.3f s (beep-onset sd %s ms), %d/%d pulses matched, slope %.4f, resid %.3f s%s; runner-up %s -> %s" % (
                s['record'], c[0]['offset'], ("%.0f" % (1000*c[0]['onset_sd_s'])) if c[0].get('onset_sd_s') is not None else "?", c[0]['matched'], s['sync_pulses'], c[0]['slope'], c[0]['resid_s'], "" if s['ok'] else " (**unclear**)",
                ("%+.1f s (%d)" % (c[1]['offset'], c[1]['matched'])) if len(c) > 1 else "none", s['offset_source']))
            else: L.append("- sync vs record #%d: no match (%d pulses) -> %s" % (s['record'], s['sync_pulses'], s['offset_source']))
        T = R.get('timing')
        if T: L.append("- timing model per video part: clock drift %+.1f ppm, residual sd %.1f ms over %d events; intercepts: %s" % (
            T['drift_ppm'], T['resid_sd_ms'], T['n'], ", ".join("rec%d/part%d (%d ev, %.0f ms)" % (d['record'], d['part'], d['n'], d['resid_ms']) for d in T['intercepts'])))
        on = [b for b in R['blocks'] if b['on_video']]
        if on:
            L.append("\n| block | record | video min | frames | stim on/off (s after label) | notes |\n|---|---|---|---|---|---|")
            for b in on:
                L.append("| %s | #%d | %.2f-%.2f | %d-%d | %s | %s |" % (b['name'], b['record'], b['first']/R['fps']/60, b['last']/R['fps']/60, b['first'], b['last'],
                         "%s / %s" % (("%.1f" % (b['stim_on_s']-b['label_s'])) if b['stim_on_s'] else "-", ("%.1f" % (b['stim_off_s']-b['label_s'])) if b['stim_off_s'] else "-"),
                         ", ".join(x for x in ["starts before video" if b['starts_before_video'] else "", "ends after video" if b['ends_after_video'] else "",
                                               "offset " + str(b["offset_source"]) if b['offset_source'] != 'sync' else "", "spans " + "+".join(b.get('parts', [])) if len(b.get('parts', [])) > 1 else ""] if x)))
        off = [b['name'] for b in R['blocks'] if not b['on_video']]
        if off: L.append("Not on this video: " + ", ".join(off))
    return "\n".join(L)


if __name__ == "__main__":
    subs = sys.argv[1:] or sorted(d for d in os.listdir(RAW) if os.path.isdir(os.path.join(RAW, d)))
    md = ["# Recording manifests (built %s) - REVIEW BEFORE CUTTING\n" % datetime.date.today()]
    for s in subs:
        try: md.append(summary(build(s))); print("ok", s)
        except Exception as e: md.append("## %s\n**ERROR** %s" % (s, e)); print("ERR", s, e)
    open(os.path.join(OUT, "MANIFESTS.md"), "w", encoding="utf-8").write("\n\n".join(md))
