from px_streaks import *
D = clean(sample(raw_dark(), GXY)); D[SS_ > 58] = np.nan; H3 = [clean(sample(z["M"][j], GXY, x0, y0, 2)) for j in (2, 3, 4)]; Z = 7; bx = (935, 318, 160, 145); c = im[bx[1]:bx[1] + bx[3], bx[0]:bx[0] + bx[2]].astype(np.float32); f = lambda I: cv2.resize(I, None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC); lo, hi = np.percentile(c[40:110, 20:130], [1, 98]); A = cv2.cvtColor(u8(f((c - lo) / (hi - lo) * 235 + 5)), cv2.COLOR_GRAY2BGR); P_ = [A]
for sg in (7, 11):
    F = fine(D, sg); FH = [fine(h, sg) for h in H3]; e = cv2.warpAffine(F.astype(np.float32), np.float32([[1, 0, 0], [0, 1, 0]]), F.shape[::-1]); pr = np.nanmean(F[30:105], 0); ph = [np.nanmean(h[30:105], 0) for h in FH]; print("sg", sg, "across-streak profile (t: raw | hour -1.3, 0, +1.3 deg)"); [print("  %4d %6.3f | %s" % (t_[i], pr[i], " ".join("%6.3f" % q[i] for q in ph))) for i in range(0, len(t_), 5)]
    B = np.full(c.shape, np.nan, np.float32); yy, xx = np.mgrid[0:c.shape[0], 0:c.shape[1]]; r = np.stack([xx + bx[0], yy + bx[1]], -1) - O_; B = cv2.remap(np.nan_to_num(F).astype(np.float32), (r @ NRM - t_[0]).astype(np.float32), (r @ DIR - s_[0]).astype(np.float32), cv2.INTER_LINEAR); P_.append(cv2.cvtColor(u8(f(128 - 900 * B)), cv2.COLOR_GRAY2BGR))
for J in P_:
    for X in range(950, 1095, 25): cv2.putText(J, str(X), ((X - bx[0]) * Z, 12), 0, .4, (0, 255, 255), 1); cv2.line(J, ((X - bx[0]) * Z, 14), ((X - bx[0]) * Z, 20), (0, 255, 255), 1)
    for Y in range(325, 460, 25): cv2.putText(J, str(Y), (2, (Y - bx[1]) * Z + 4), 0, .4, (0, 255, 255), 1)
cv2.imwrite(REV + "9b_streaks_trace.png", np.concatenate(P_, 1))
