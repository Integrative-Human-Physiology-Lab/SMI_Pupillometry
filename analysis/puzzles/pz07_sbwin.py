"""Puzzle 7(d): pupil profiles of record for the SLOW BREATHING and START BASELINE blocks (not in FINALFIX).
Runs s90_final.py VERBATIM (as FINALFIX/code/run_fix.py does) with two text substitutions only:
  LABELS = the nine stimulus blocks  ->  ['Start Baseline', 'Slow Breathing']
  off rule  ->  End Task (s90 takes a 'Stop Stimulus' mark first; BN's sheet has stray ones at the Slow Breathing label)
  5 Hz      ->  2.5 Hz (STEP = fps / 2.5; breathing is 0.1-0.3 Hz)
  (window = label - 13 .. End Task + 1 s; both edge methods)
The current GUI already contains the bilinear edge fix that FINALFIX injected (commit aacaa26), so no patch is applied
(it also has 5ae54a4: bilinear glare/lid-mask lookups, i.e. marginally newer than FINALFIX). iris_inspect_qt.py is not edited.
env: EYE (LEFT), LID (margin), LOWER (sam: falls back to no lower lid where SAM masks do not exist, as in s90).
usage: python pz07_sbwin.py <subject> -> PUZZLES/p7/SB_<EYE>/<method>/<subject>_windows.npy"""
import sys, os
RES = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/analysis/results_2026-12-19_corrected_sync"
sub = sys.argv[1]; eye = os.environ.get("EYE", "LEFT"); out = "D:/Komisaruk_Lab/Iris Study/PUZZLES/p7/SB_%s" % eye
src_path = RES + "/s90_final.py"; src = open(src_path, encoding="utf-8").read()
old = "LABELS = ['R Pupil', 'L Pupil', 'R Scratch', 'L Scratch', 'Deep Breath', 'R Nipple', 'L Nipple', 'Harp', 'Horn']"
assert src.count(old) == 1; src = src.replace(old, "LABELS = ['Start Baseline', 'Slow Breathing']")
old2 = "off = b['stim_off_s'] if b['stim_off_s'] is not None else (b['end_s'] if b['end_s'] else on+20)"
assert src.count(old2) == 1; src = src.replace(old2, "off = b['end_s'] if b['end_s'] else on+300")   # stray 'Stop Stimulus' marks (BN) must not end the block
old3 = "fps = R['fps']; STEP = int(round(fps/5))"
assert src.count(old3) == 1; src = src.replace(old3, "fps = R['fps']; STEP = int(round(fps/2.5))")   # 2.5 Hz (breathing 0.1-0.3 Hz), half the CPU
os.makedirs(out, exist_ok=True); sys.argv = [src_path, sub, out]
exec(compile(src, src_path, "exec"), {"__name__": "__main__", "__file__": src_path})
