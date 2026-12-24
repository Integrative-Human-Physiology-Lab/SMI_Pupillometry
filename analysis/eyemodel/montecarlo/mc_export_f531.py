"""Export the f531 view for the Obj.MPP comparison (CPU): half-res obs, background (linear), ROI mask, the anchors-only (detector
strands) transmission canvas, the projected root line (half px) and the third boundaries (half px columns)."""
import numpy as np, torch, mc_geom as MG, mc_render as MR, mc_views as MV
A = MG.anchors(); RL = MG.RootLine(A); v = MV.load_view("f531"); VS = MR.ViewSet([v])
P, wv, rho, ids = MG.anchor_polylines(A)
with torch.no_grad():
    VS.rebuild_geom(VS.geom_poly(P, wv, rho)); T = torch.exp(VS.S[0, MR.PAD:MR.PAD + MR.H2, MR.PAD:MR.PAD + MR.W2]).cpu().numpy()
    sv = torch.linspace(0, RL.length, 400); P0 = RL.torch_xyz(sv.to(MG.dev))[0]; q, _, _ = VS.transform(P0[:, None]); q = q[:, 0, 0, 0].cpu().numpy()
cols = (np.array([MG.CX531_FULL - 250, MG.CX531_FULL + 250]) - MG.OFF - 0.5) / 2
np.savez_compressed(MG.OUT + "objmpp/f531_canvas.npz", obs=v["obs"], bg=v["bg"], mask=v["mask"], T_anchor=T, root_line_half=q, root_s=sv.numpy(),
                    third_cols_half=cols, l_lash=VS.l_lash, note="half-res f531; T_anchor = transmission of the detector strands; root line half px (x, y)")
print("exported; anchors' T min %.2f; root line x %.0f..%.0f" % (T.min(), q[:, 0].min(), q[:, 0].max()))
