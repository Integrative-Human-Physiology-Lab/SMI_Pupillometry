"""Lash and streak traces in partly closed frames (3-frame means). Guides placed by eye (Claude) on the x3 crops; trace = darkest smooth ridge within 8 px. K1-K3 clumps, N4-N5 long nasal
lashes, S* streaks on the sclera (a..d temporal -> nasal). -> data/partly.json, REVIEW/11a_partly_traces.png"""
import px_closing_view as V; from px_streaks3 import *
GD = {
 50009: dict(K1=[(1045, 575), (1062, 610), (1080, 650)], K2=[(1105, 580), (1135, 630), (1170, 662)], K3=[(1190, 640), (1222, 680), (1248, 715)], N4=[(1222, 600), (1255, 650), (1300, 705), (1360, 765)], N5=[(1300, 600), (1335, 650), (1372, 695)], Sa=[(1003, 690), (985, 735), (972, 785)], Sc=[(1074, 672), (1050, 720), (1030, 765)]),
 50041: dict(K1=[(1048, 550), (1062, 590), (1072, 612)], K2=[(1105, 555), (1130, 605), (1155, 632)], K3=[(1190, 600), (1212, 645), (1235, 680)], N4=[(1215, 565), (1255, 625), (1300, 690), (1355, 735)], N5=[(1300, 580), (1335, 635), (1365, 690)], Sa=[(990, 625), (982, 690), (970, 745)], Sc=[(1062, 635), (1042, 685), (1020, 730)]),
 42616: dict(K1=[(1050, 470), (1055, 510), (1068, 540)], K2=[(1078, 440), (1115, 510), (1135, 565)], K3=[(1185, 540), (1205, 585), (1225, 612)], N4=[(1205, 500), (1240, 570), (1290, 640), (1345, 700)], N5=[(1285, 555), (1320, 610), (1350, 655)], Sa=[(998, 530), (988, 590), (975, 645)], Sc=[(1055, 560), (1042, 605), (1022, 650)]),
 42955: dict(K1=[(1050, 460), (1060, 500), (1074, 522)], K2=[(1085, 425), (1120, 500), (1142, 548)], K3=[(1165, 520), (1190, 575), (1235, 600)], N4=[(1215, 500), (1250, 570), (1300, 630), (1360, 700)], N5=[(1290, 535), (1325, 590), (1350, 640)], Sa=[(998, 535), (986, 590), (976, 640)], Sc=[(1064, 545), (1045, 610), (1030, 645)])}
def dark(g): k = np.abs(V.G - g) <= 1; f = V.A[k].astype(np.float32).mean(0); L = -np.log(np.maximum(((f - 14).clip(.5) / 241) ** (1 / .45), 1e-4)).astype(np.float32); hot = (f - cv2.medianBlur(f.astype(np.uint8), 9).astype(np.float32)) > 18; L[cv2.dilate(hot.astype(np.uint8), np.ones((3, 3))) > 0] = np.nan; return nblur(L, 5)
def main():
    out, P = {}, []
    for g, q in GD.items():
        D = dark(g); T = {k: ridge(D, dens(v), half=8, lam=.03) for k, v in q.items()}; out[g] = {k: v.tolist() for k, v in T.items()}; print(g, {k: round(float(np.nanmean(contrast(D, p, gap=12))), 2) for k, p in T.items()}); x, y = 930, int(min(p[:, 1].min() for p in T.values())) - 25; c = V.crop(g, x, y, 460, 330, 3)
        for k, p in T.items(): col = (0, 0, 255) if k[0] == "S" else (0, 200, 0) if k[0] == "K" else (255, 160, 0); cv2.polylines(c, [np.int32((p - (x, y)) * 3)], False, col, 1); cv2.putText(c, k, tuple(int(v) for v in (p[-1] - (x, y)) * 3 + 4), 0, .6, col, 2)
        P.append(c)
    json.dump(out, open(DAT + "partly.json", "w")); cv2.imwrite(REV + "11a_partly_traces.png", np.concatenate([np.concatenate(P[:2], 1), np.concatenate(P[2:], 1)]))
if __name__ == "__main__": main()
