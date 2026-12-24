import mc_views as MV
for nm in ["C1_g62590", "C1_g62595"]:
    v = MV.load_view(nm); v["group"] = "X"; v["dropped"] = "no closure-agent margin; anchor pose fit inconsistent with the closure agent's lid angle"; MV.save(v)
print({g: len(MV.list_views(g)) for g in ("A", "B", "HO")}); print(MV.list_views("A"))
