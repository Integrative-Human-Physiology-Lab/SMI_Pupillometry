"""proof for every plan row: code, data, saved result, pictures. a file is listed only if it exists. run after an edit -> proof.json
key = start of the row's title. (code, data, result in words, [saved results and pictures]). result starting with '!' = number was only printed in the chat, not saved"""
import json,os,time
R="D:/Komisaruk_Lab/Iris Study/";D=R+"LASH_MATCH/goal95/centreline/mark5/";d=D+"detect/";n=D+"nets/";W=R+"WHISKERAS/";Q=R+"LASH_MATCH/goal95/quill/";B=R+"LASH_MATCH/goal95/blend/"
C1="BN_070622 left eye, clips 1 (from frame 50006)";GF="BN_070622 left eye, 238 half-closed frames in 55 openings"
G95="C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/goal95/";I=R+"LASH_MATCH/goal95/idcard/";NB=R+"LASH_MATCH/goal95/new_blinks/tracker/"
P={
"Line finding at several widths":([d+"strand_trace.py",W+"still.py",W+"wk.py",W+"wk_score.py"],"54 planted lashes; real clips mt4 (50040) and mt4a (50006); original WhiskEras: its own mouse video and BN blink clip 42609-42650","Planted: 0.78 and 0.80 of a lash's length found in one piece (one frame alone 0.74 and 0.73). Original WhiskEras on our blink clip: covers 0.17 of the traced lashes, luck 0.10; lash network alone 0.40. Tested together with joining, the line step alone was never scored",[n+"strand_trace.log",n+"strands_mt4.png",n+"strands_mt4a.png",n+"strands_mt4_plant.png",W+"mouse_default.png",W+"whiskeras_lines_1229.png"]),
"Arc distances that follow":([B+"arcs.py"],"277 frames of 5 clips, distances learnt from the other clips","next frame, lid jump 60+ px: fixed 0.24 to 0.28, following the reach 0.21 to 0.28, mirrored 0.18 and 0.19",[B+"arcs_fixed.png",B+"arcs.txt"]),
"Arc rows matched in lash order":([B+"arcs_order.py"],"same frames, 4 arcs matched together","lid jump 60+ px: fixed 0.46, following 0.42, mirrored 0.29 and 0.28; calm frames 90+ px apart: 0.28 and 0.30, mirrored 0.24 and 0.27",[B+"arcs_order.txt"]),
"Arcs through a blink":([B+"blink_slices.py",B+"top.py"],"blink clip 42609-42650 and clip 42943-43008","next frame agrees: calm 0.70 to 0.86, fast lid 0.27 to 0.33, mirrored control 0.03 to 0.20",[B+"blink_slices_1.png",B+"blink_slices_2.png",B+"blink_slices.txt"]),
"Time slices":([d+"slices.py",d+"motion_paths.py"],"clips mt4 (around 50040), mt4a (around 50006), mt5; arcs 35, 60, 85 and 110 px below the lid, single frames, lid movement taken out","by eye: lashes stay separate, unbroken dark lines through time. See the pictures; the slices themselves have no score",[n+"slices_mt4.png",n+"slices_mt4a.png",n+"slices_mt5.png",n+"motion_paths.png",n+"video_strands.png"]),
"Join pieces with a narrowing cone":([d+"strand_trace.py"],"same runs as line finding","Planted: 4 of 52 and 2 of 54 lashes wrong or switched. Tested together with line finding",[n+"strand_trace.log",n+"strands_mt4_plant.png",n+"strands_mt4a_plant.png"]),
"Follow a line over a short break":([d+"strand_trace.py",d+"lines_t2.py"],GF,"!own simpler tracer, no number of its own",[n+"lines_t2.png"]),
"Shared root":([d+"strand_root.py",d+"strand_root_real.py"],"planted lashes, then clip 1","!30 % of borrowed roots wrong on planted lashes",[d+"strand_root.pkl",n+"strand_root.png"]),
"Jump straight over a crossing":([d+"lash_jump.py"],GF,"!39 traces, 36 confirmed",[d+"lash_jump.pkl",n+"lash_jump.png"]),
"Freeze direction and bend":([d+"lash_jump.py"],"planted cuts","!0.52 of the joins found, straight 0.66",[]),
"Strong points pull weak ones in":([d+"lash_pool.py"],GF,"!no clear gain",[]),
"Remove used points only if nearly parallel":([d+"lash_set.py"],GF,"!used in one list, no number of its own",[d+"lash_set.pkl",n+"lash_set.png"]),
"Grow ends where 3 or more":([d+"strand_grow.py"],GF,"!73 to 84 % of a cut-off end found again",[d+"strand_grow.pkl",n+"strand_grow.log"]),
"Finder trained on artificial lashes, 12":([d+"lash_dirset.py",d+"lash_pool.py"],GF,"!covers 81 to 85 % of the 42",[d+"lash_dirset.pkl",n+"lash_dirset.png",n+"dirnet_real.png"]),
"All 17 still-picture views":([D+"views.py",Q+"views.py",Q+"rule.py",B+"blend.py",B+"exam.py"],"22 lashes of clip 1; tonight also about 148 lashes traced by Claude on 6 frames of 4 clips","0.96 against 0.78 for raw (points beside a lash, clip 1). Whole lines, clip left out: 0.65, raw 0.66. All views and networks together 0.71",[d+"view_scores.json",d+"page_vs_new.json",B+"exam.pkl",B+"look1.png"]),
"Surest lash first":([d+"lash_memory6.py",B+"recon.py"],GF+"; tonight 4 clips","Hidden frames, remembered from other frames: 0.79, 0.80, 0.50, 0.80, 0.78, 0.67 (6 frames, 8 px beside: 0.04 to 0.08)",[B+"recon_0_forward.pkl",B+"recon_1_forward.pkl",B+"recon_2_forward.pkl",B+"recon_4_forward.pkl",B+"recon_exam.txt"]),
"Predict from the movement of the group":([d+"carry_dense.py",B+"move.py",B+"move_test.py"],"clips 0 to 4","!lash line + movement: tracings land on tracings 0.51 instead of 0.18 for a 67 px lid move",[B+"top.png",B+"top.npz"]),
"Carry lashes through frames":([d+"strand_em.py"],GF,"no gain",[d+"strand_em.pkl",n+"strand_em.log"]),
"Depth from the motion of one camera":([d+"depth_from_motion.py",d+"lash3d_long3.py"],GF,"1.20 to 1.05 px on 28 Dec, not repeated on 29 Dec",[d+"depth_from_motion.pkl",d+"lash3d_long3.pkl",n+"strand_depth_two_eye.log",n+"strand_depth_far.log"]),
"Exact decoder":([Q+"codec.py",d+"codec_check.py",d+"full_decode.py"],"whole second BN file, 24,119 frames","!24,119 of 24,119 frames equal",[]),
"Planted lashes through your recorder":([d+"codec_replay.py"],"planted lashes through the recorder's copies","!0.25 px between halves for faint lashes, real 0.75",[d+"codec_replay.pkl"]),
"Lashes seen by change":([d+"change_plant.py",d+"change_real.py"],"planted and real clips","!planted 100 % against 26 %; real 27 to 44 % against 37 to 47 %",[d+"change_real.pkl"]),
"Lashes fade in and out":([d+"lash_pieces.py"],GF,"!coverage from 68 to 81-85 %",[d+"lash_pieces.pkl"]),
"Holes that keep their shape":([d+"holes_track.py"],GF,"!4 of 4 long openings, scrambled video: none",[d+"holes_track.pkl"]),
"Lashes and clumps cast as one cloud":([d+"cloud.py"],"shadow clip","first version not valid: found a cloud where there was none",[d+"cloud.pkl",n+"cloud.log"]),
"Kalman tracker, step by step":([G95+"idcard/rt3.py",G95+"idcard/homecheck.py"],"clip 4 (hidden lashes); 13 fresh blinks","see the number in the last column",[I+"rt3.txt",NB+"exam_ablation.txt",I+"rt3.pkl"]),
"Lashes fixed on the lid":([G95+"tracker/core.py",G95+"tracker/parts.py",G95+"tracker/exam.py",G95+"tracker/new_blinks.py"],"13 blinks of BN_070622 left eye drawn at random, never used before (3 of 16 left out before the test: lash line wrong)","better than step by step in 10 of 12 blinks, p 0.002; own picture beats the neighbour's for 0.81 of 498 lashes",[NB+"exam_ablation.txt",NB+"exam_all_vs_base.txt",NB+"../new_blinks.png"]),
"Lash number kept over many blinks":([G95+"tracker/inventory.py",G95+"tracker/inventory_show.py"],"same 13 blinks","loops 0.90 of 1404, shifted maps 0.50 of 121; own picture beats the neighbour's 0.67",[NB+"inventory.png",NB+"inventory.txt",NB+"inventory.pkl"]),
"Inventory pieces joined":([G95+"tracker/join.py",G95+"tracker/offset.py"],"13 fresh blinks","rule holds in other blinks 0.15; gap dark in 0.40 of joined pairs, 0.51 of refused",[NB+"join.png",NB+"join.txt",NB+"offset.txt"]),
"Whole lash from all its pieces":([G95+"tracker/pool.py"],"13 fresh blinks, 39 lashes tested in other blinks","darkness: added part 1.5, pushed aside -1.0, straight extension 1.3, known part 3.4",[NB+"pool.png",NB+"pool.txt"]),
"Stepping stones":([G95+"tracker/stones.py",G95+"tracker/stone_loop.py"],"13 fresh blinks","lid low: 0.20 of line points match another blink, mirrored 0.01",[NB+"stones.txt",NB+"stone_loop.txt"]),
"All frames solved together":([G95+"tracker/graph.py",G95+"tracker/graph_carry.py"],"253 frames of 13 fresh blinks, 2093 links","held-back links 0.6 to 11 px, shuffled 6.8 to 22.7; carried lashes 0.03 to 0.08, pushed aside 0.03 to 0.06",[NB+"graph.txt",NB+"graph_carry.txt",NB+"graph.pkl"]),
"ID card: position":([G95+"idcard/cards.py",G95+"idcard/follow.py"],"286 frames of 5 clips","back in place through a blink 0.05 to 0.10, random 0.04",[I+"cards.txt",I+"cards_42992.png",I+"follow.txt"]),
"Uncertainties from our own":([G95+"idcard/rt4.py",G95+"tracker/exam.py"],"13 fresh blinks","0.49 against 0.47 with guesses, p 0.21",[NB+"exam_ablation.txt",I+"rt4.txt"]),
"Shift with lid height, neighbours":([G95+"tracker/core.py",G95+"tracker/exam.py"],"4 old blinks, then 13 fresh ones","worse than the simple tracker in 9 of 12 fresh blinks, p 0.13",[NB+"exam_all_vs_base.txt",NB+"../../tracker/exam.txt"]),
"Lid movement learned from":([G95+"idcard/blinkmodel.py"],"4 blinks, one left out each time","see the number in the last column",[I+"blinkmodel.txt"]),
"Search of the lid movement":([G95+"idcard/gtrack.py"],"5 clips","about 10,000 moves tried per frame pair",[I+"gtrack.txt",I+"gtrack.pkl"]),
"Small own move per lash":([d+"lash_blink.py"],GF,"!followed through time: 8 of 8 openings better",[d+"lash_blink.pkl"]),
}
for k in "Raw:|Local contrast:|Log brightness:|Evened light:|Fine detail:|Soft shadows:|Dark lines:|Line width:|Line direction:|Dark on bright:|Brightness map:|Gradient (edges):|Log gradient:|Sharpness:|Deblurred:|Wide shading:|Brightness steps:".split("|"):P.setdefault(k,([Q+"views.py",d+"view_scores.py"],"22 lashes of clip 1, points beside a lash","see the number in the last column",[d+"view_scores.json"]))
def repo(x):
    y=x.replace(R+"LASH_MATCH/goal95/centreline/mark5/",G95+"mark5/").replace(R+"LASH_MATCH/goal95/",G95);return y if os.path.exists(y) else x
T=json.load(open("tricks.json",encoding="utf8"));O={};miss=[]
for t in T:
    k=next((k for k in P if t["t"].startswith(k)),None)
    if k:
        c,data,res,f=P[k];ex=lambda L:[p for p in L if os.path.exists(p)];gone=[p for p in c+f if not os.path.exists(p)];chat=res[0]=="!"
        if gone:print("file not there, not listed:",[os.path.basename(g) for g in gone])
        O[t["t"]]=dict(code=[repo(x) for x in ex(c)],data=data,res=res.lstrip("!"),files=ex(f),ok=bool(ex(f)) and not chat,chat=chat)
    elif t["s"] in "dbpfv":miss.append((t["s"],t["t"]))
json.dump(O,open("proof.json","w",encoding="utf8"),ensure_ascii=False,indent=1);print("rows with proof saved",sum(o["ok"] for o in O.values()),"| code found but number only in the chat",sum(o["chat"] for o in O.values()),"| tested rows with nothing linked",sum(s!="v" for s,_ in miss),"+ views",sum(s=="v" for s,_ in miss))
