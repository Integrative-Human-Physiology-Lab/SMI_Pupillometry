"""Recordings used by the rig refit (all subjects, both eyes). Each entry = one continuous goggle wearing (one recording): parts in
order, each (video, limbus-calibration cache). Parts listed with cache=None are only counted for the time axis (frame offset).
Block split for validation = alternate 5-minute blocks of recording time (even = train, odd = held-out), as the BN refit.
RIGHT-eye videos are flipped horizontally (x_full -> 1919 - x_full) so every eye uses the LEFT-eye convention: nasal = image right,
temporal = image left, anatomical goggle frame (nasal -x). The right rig is fitted in that mirrored frame."""
RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/"
CAL = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/"
OUT = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/"
def _c(video, n): return CAL + "calib_" + video.replace(".mp4", "_mp4").replace(" ", "_") + "_%d.npz" % n
def _p(folder, video, n, use=True): return (RAW + folder + "/" + video, _c(video, n) if use else None, n)
REC = {
 # LEFT unit (Cloner V0215, 30 fps)
 "BN_070622_L": ("L", "BN", [_p("BN_070622", "LEFT_BN_070622V0215_20780207_165810.mp4", 49380), _p("BN_070622", "LEFT_BN_070622_V0215_20780207_165810_1.mp4", 24119)]),
 "BN_071622_L": ("L", "BN", [_p("BN_071622", "BN_071622_V0215_20780217_122251.mp4", 49380), _p("BN_071622", "BN_071622_V0215_20780217_122251_1.mp4", 24589)]),
 "CL_060122_L": ("L", "CL", [_p("CL_06012022", "LEFT_CL_060122_V0215_20780203_171829.mp4", 49380, use=False),   # part 0 cache is v5 (R 97 px): not used
                              _p("CL_06012022", "LEFT_CL_060122_V0215_20780203_171829_1.mp4", 49380), _p("CL_06012022", "LEFT_CL_060122_V0215_20780203_171829_2.mp4", 27840)]),
 "DB_070922_L": ("L", "DB", [_p("DB_070922", "LEFT_DB_070922_V0215_20780210_132450.mp4", 49380), _p("DB_070922", "LEFT_070922_V0215_20780210_132450_1.mp4", 28770)]),
 "KC_070222_L": ("L", "KC", [_p("KC_070222", "LEFT_KC_070222_V0215_20780203_171243.mp4", 49380), _p("KC_070222", "LEFT_KC_070222_V0215_20780203_171243_1.mp4", 17757)]),
 "LU_070622_L": ("L", "LU", [_p("LU_070622", "LEFT_LU_070622_V0215_20780207_180140.mp4", 49380), _p("LU_070622", "LEFT_ LU_070622_V0215_20780207_180140_1.mp4", 25362)]),
 "ML_070222_L": ("L", "ML", [_p("ML_070222", "LEFT_ML_070222_V0215_20780203_152953.mp4", 49380), _p("ML_070222", "LEFT_ML_070222_V0215_20780203_152953_1.mp4", 49380),
                              _p("ML_070222", "LEFT_ML_070222_V0215_20780203_152953_2.mp4", 49380)]),   # _3 (7332 fr) has no cache, at the end: dropped
 "NS_071322_L": ("L", "NS", [_p("NS_071322", "LEFT_NS_071322_V0215_20780214_132635.mp4", 49380), _p("NS_071322", "LEFT_NS_071322_V0215_20780214_132635_1.mp4", 49380),
                              _p("NS_071322", "LEFT_NS_071322_V0215_20780214_132635_2.mp4", 8137)]),
 "WT_051822a_L": ("L", "WT", [_p("WT_05182022", "LEFT_WT_051822_V0215_20780322_222607.mp4", 49380), _p("WT_05182022", "LEFT_WT_051822_V0215_20780322_222607_1.mp4", 49380),
                               _p("WT_05182022", "LEFT_WT_051822_V0215_20780322_222607_2.mp4", 27787)]),
 "WT_051822b_L": ("L", "WT", [_p("WT_05182022", "LEFT_WT_051822_V0215_20780322_233731.mp4", 49380)]),
 # RIGHT unit (REC, 60 fps)
 "BN_071622_R": ("R", "BN", [_p("BN_071622", "BN_071622_REC_0001.mp4", 147773)]),
 "CL_060122a_R": ("R", "CL", [_p("CL_06012022", "RIGHT_CL_060122_REC_0003.mp4", 191184)]),
 "CL_060122b_R": ("R", "CL", [_p("CL_06012022", "RIGHT_CL_060122_REC_0004.mp4", 61575)]),
 "DB_070922_R": ("R", "DB", [_p("DB_070922", "RIGHT_DB_070922_REC_0001.mp4", 154695)]),
 "LU_070622_R": ("R", "LU", [_p("LU_070622", "RIGHT_LU_070622_REC_0001.mp4", 149755)]),
 "ML_070222_R": ("R", "ML", [_p("ML_070222", "RIGHT_ML_070222_REC_0002.mp4", 191112)]),
 "NS_071322_R": ("R", "NS", [_p("NS_071322", "RIGHT_NS_071322REC_0001.mp4", 191645)]),
 "WT_051822a_R": ("R", "WT", [_p("WT_05182022", "RIGHT_WT_051822_REC_0004.mp4", 191081)]),
 "WT_051822b_R": ("R", "WT", [_p("WT_05182022", "RIGHT_WT_051822_REC_0006.mp4", 103989)]),
}
# not usable: RIGHT KC_070222 REC_0003 (limbus cache has 0 valid frames)
