import mc_geom as MG, mc_views as MV
A = MG.anchors(); RL = MG.RootLine(A); v = MV.load_view("f531"); v["mask"] = MV.roi_mask(v, RL); v["pose_src"] = "identity (reference)"; MV.save(v); print("f531 ROI px", int(v["mask"].sum()))
