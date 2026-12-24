"""Post-crash checks (path tracing is switched on only inside a locked batch) (each render batch under the GPU lock, released between batches): BN-cornea glints, mirror images off,
refracted-iris ratio (CPU), PT pupil with the refracting BN cornea vs the cornea hidden, pt_cornea off; ends with path tracing off."""
import shutil, time, gpu, live
L = "D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/_live/"; O = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/UNITY_CHECK/"
BN = "SMI_Head_Rig/Eye/CorneaBN/cornea_front"
def step(name, cmds, png=None, pt=None, lock=True):
    r = gpu.run(cmds) if lock else live.send(cmds); print("==", name, "ok" if r["ok"] else "FAILED"); print(r["message"][:1500], flush=True)
    if png: shutil.copy(L + "game.png", O + png)
    if pt: shutil.copy(L + "pt_shot.png", O + pt)
    time.sleep(1.0)
step("glints BN", [["screenshot", "game"]], png="unity_bn.png")
step("mirror images off", [["mirror_leds", "off"]], lock=False)
step("glints BN, mirror off", [["screenshot", "game"]], png="unity_bn_mirror_off.png")
step("mirror images on", [["mirror_leds", "on"]], lock=False)
step("refract_iris on (raster virtual image, BN conic)", [["refract_iris", "on"]], lock=False)
step("refract_iris off", [["refract_iris", "off"]], lock=False)
# path tracing only INSIDE a locked batch (the Editor views path-trace continuously while it is on)
step("PT refracting BN cornea", [["pt_cornea", "on"], ["pt_shot", "32"], ["pt_cornea", "off"]], pt="pt_bn_refract.png")
step("PT cornea hidden", [["set_component_field", BN, "MeshRenderer", "enabled", "false"], ["pt_cornea", "on"], ["pt_shot", "32"], ["pt_cornea", "off"],
                          ["set_component_field", BN, "MeshRenderer", "enabled", "true"]], pt="pt_bn_hidden.png")
step("final state", [["cornea", "info"], ["state"]], lock=False)
