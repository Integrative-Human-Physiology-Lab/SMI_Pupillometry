"""print the injection summary table of a window (validation/inj_<key>.json)"""
import sys, json
for key in sys.argv[1:]:
    J = json.load(open("D:/Komisaruk_Lab/Iris Study/PUPIL_POSTERIOR/validation/inj_%s.json" % key))
    print(key); print("%-12s %-16s %6s %6s %6s %6s %6s %6s %6s %6s %5s" % ("cfg", "zone", "gain", "bias", "rmsE", "sdFr", "postSD", "pairSD", "zSD", "cov95", "n"))
    for r in J['rows']:
        f = lambda k: ("%6.2f" % r[k]) if isinstance(r.get(k), float) and r.get(k) == r.get(k) else "     -"
        print("%-12s %-16s %s %s %s %s %s %s %s %s %5d" % (r['cfg'], r['zone'], f('gain'), f('bias'), f('rms_err'), f('sd_frame'), f('post_sd'), f('post_sd_pair'), f('z_sd'), f('cover95'), r['n_frames']))
