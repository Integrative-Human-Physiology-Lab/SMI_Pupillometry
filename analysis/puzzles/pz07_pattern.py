"""Puzzle 7: is the respiratory k>=2 deformation the SAME pattern (and phase) across subjects? Per session the complex first-harmonic
coefficients A = (k2c, k2s, k3c, k3s) (pz07_lock, LEFT eye, image coordinates). (1) phase-consistent group vector: Q = sum_c |sum_s A_sc /
|A_s||^2 vs a null rotating each session's vector by U(0, 2 pi) (also covers the uncertain inspiration polarity); (2) phase-free pattern
similarity: mean over session pairs of |<A_s, A_t>| / |A_s||A_t| vs sessions' vectors with randomly permuted coefficient phases.
-> printed + PUZZLES/p7/pattern.json"""
import json, numpy as np, pandas as pd
P = "D:/Komisaruk_Lab/Iris Study/PUZZLES/p7/"; rng = np.random.default_rng(5); out = {}
for m in ("gradient", "intensity"):
    L = pd.read_csv(P + "lock_LEFT_%s.csv" % m); d = L[L.channel == 'pupil_shape']
    A = np.array([[r['re_%d' % i] + 1j * r['im_%d' % i] for i in range(4)] for _, r in d.iterrows()]); U = A / np.linalg.norm(A, axis=1, keepdims=True)
    Q = lambda U: float(np.sum(np.abs(U.sum(0)) ** 2) / len(U))
    q0 = Q(U); qn = np.array([Q(U * np.exp(1j * rng.uniform(0, 2 * np.pi, (len(U), 1)))) for _ in range(20000)])
    def sim(U):
        s = [abs(np.vdot(U[i], U[j])) for i in range(len(U)) for j in range(i + 1, len(U))]; return float(np.mean(s))
    s0 = sim(U); sn = np.array([sim(np.abs(U) * np.exp(1j * rng.uniform(0, 2 * np.pi, U.shape))) for _ in range(5000)])
    mean_pat = U.sum(0) / len(U)
    out[m] = dict(n=len(U), Q=q0, p_phase_consistent=float((qn >= q0).mean()), pair_similarity=s0, p_pattern=float((sn >= s0).mean()),
                  mean_unit_vector_abs=np.abs(mean_pat).round(3).tolist(), dominant=[["k2c", "k2s", "k3c", "k3s"][int(np.argmax(np.abs(u)))] for u in U], subjects=d.subject.tolist())
    print(m, json.dumps(out[m]))
json.dump(out, open(P + "pattern.json", "w"), indent=1)
# (3) within session: do the two edge methods (same frames) measure the same complex deformation? cos = Re<Ag, Ai>/|Ag||Ai| (phase AND
# pattern must agree; random = 0) and the magnitude of the gradient-vs-intensity difference relative to their mean
G = pd.read_csv(P + "lock_LEFT_gradient.csv"); I = pd.read_csv(P + "lock_LEFT_intensity.csv"); rows = []
for sub in sorted(set(G.subject)):
    g = G[(G.subject == sub) & (G.channel == 'pupil_shape')]; i_ = I[(I.subject == sub) & (I.channel == 'pupil_shape')]
    if len(g) == 0 or len(i_) == 0: continue
    a = np.array([g.iloc[0]['re_%d' % k] + 1j * g.iloc[0]['im_%d' % k] for k in range(4)]); b = np.array([i_.iloc[0]['re_%d' % k] + 1j * i_.iloc[0]['im_%d' % k] for k in range(4)])
    rows.append(dict(subject=sub, cos=float(np.real(np.vdot(a, b)) / np.linalg.norm(a) / np.linalg.norm(b)), M_grad=float(g.iloc[0]['stat']), p_grad=float(g.iloc[0]['p']),
                     M_int=float(i_.iloc[0]['stat']), p_int=float(i_.iloc[0]['p'])))
R = pd.DataFrame(rows); print(R.round(3).to_string()); print("mean cos %.2f (random 0); sessions with both p < .05: %d" % (R.cos.mean(), int(((R.p_grad < .05) & (R.p_int < .05)).sum())))
out["methods"] = R.to_dict("records"); json.dump(out, open(P + "pattern.json", "w"), indent=1)

# (4) is the oscillation a modulation of each session's own resting ellipse (k2 direction)? oscillation direction in (k2c, k2s) =
# principal axis of [Re A, Im A]; |cos| with the resting k2 vector; random directions -> E|cos| = 2/pi = 0.64
al = []
for _, r in G[G.channel == 'pupil_shape'].iterrows():
    A2 = np.array([r['re_0'] + 1j * r['im_0'], r['re_1'] + 1j * r['im_1']]); X = np.c_[A2.real, A2.imag]; w, V = np.linalg.eigh(X @ X.T); d = V[:, -1]
    rv = np.array([r['rest_k2c'], r['rest_k2s']]); al.append(dict(subject=r['subject'], abs_cos=float(abs(d @ rv) / np.linalg.norm(rv)), linearity=float(w[-1] / w.sum()),
                                                                   rest_k2_pct=float(100 * np.linalg.norm(rv)), p=float(r['p'])))
Al = pd.DataFrame(al); print(Al.round(3).to_string()); print("mean |cos| %.2f (random 0.64)" % Al.abs_cos.mean())
out["alignment"] = Al.to_dict("records"); json.dump(out, open(P + "pattern.json", "w"), indent=1)
