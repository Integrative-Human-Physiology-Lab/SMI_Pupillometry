"""PERMANENT GATE: lid and lash shadows must land ON the eye, in every scene / renderer / eye-model variant.
The model exists for these shadows (they hide the pupil edge); in SMI_Head_Rig they silently vanished once.
Each case runs the render-server job "shadow_gate" (unity_eye/Assets/IrisModel/HeadRig/Editor/ShadowGateJob.cs):
  (a) the lid on vs hidden, lit by a test light above-front of the eye: the iris band within 1 mm below the lid
      margin must be >= 15 % darker with the lid (with the scene's eye-level rim LEDs the band is reported only);
  (b) a lash card half-way between the nasal LED and a point on the iris must darken that point (>= 15 %);
  (c) the same on the sclera.
Run from analysis/:  ../.venv/Scripts/python.exe -m pytest tests/test_shadow_gate.py -v"""
import pytest

from eyemodel import unity_render as ur

OUT = ur.RENDERS / "shadow_gate"
SCENES = ["Assets/Scenes/SMI_Rig.unity", "Assets/Scenes/SMI_Head_Rig.unity"]
VARIANTS = [("raytraced", "shader"), ("raytraced", "geometric"), ("pathtraced", "geometric"),
            pytest.param("pathtraced", "shader", marks=pytest.mark.xfail(
                strict=True, reason="HDRP's path tracer does not render the Eye shader (the eye comes out black); "
                                    "path tracing uses the geometric eye"))]
MIN_DROP = 0.15


@pytest.fixture(autouse=True)
def _not_in_editor():
    if ur.project_locked() and not ur.server_status():
        pytest.skip("unity_eye is open in the Unity Editor: close it to run render tests")


CAMERAS = ["rig", "default"]          # "default": HDRP's default frame settings, as in the Editor's Scene/Game views


@pytest.mark.parametrize("renderer,eye", VARIANTS)
@pytest.mark.parametrize("scene", SCENES)
@pytest.mark.parametrize("camera", CAMERAS)
def test_shadows_on_the_eye(scene, renderer, eye, camera):
    if camera == "default" and renderer == "pathtraced":
        pytest.skip("the path tracer is a volume setting, not a camera frame setting")
    r = ur.run_job("shadow_gate", {"scene": scene, "renderer": renderer, "eye": eye, "camera": camera,
                                   "outDir": str(OUT).replace("\\", "/"),
                                   # path tracing: 7 renders per case through the head; keep each short (the GPU is shared)
                                   "width": 480 if renderer == "pathtraced" else 720, "height": 360 if renderer == "pathtraced" else 540,
                                   "ptSamples": 256},
                   name=f"gate_{scene.split('/')[-1][:-6]}_{renderer}_{eye}_{camera}", timeout_s=1800)
    msg = (f"{scene} {renderer}/{eye}/{camera}: lid band {r['lidBandWithout']:.4f} -> {r['lidBandWith']:.4f} "
           f"(drop {r['lidDrop']:.0%}, {r['lidBandPixels']} px, margin row {r['marginRow']}; scene LEDs {r['sceneLedLidDrop']:.0%}); "
           f"lash iris {r['lashIrisWithout']:.4f} -> {r['lashIrisWith']:.4f} (drop {r['lashIrisDrop']:.0%}); "
           f"lash sclera {r['lashScleraWithout']:.4f} -> {r['lashScleraWith']:.4f} (drop {r['lashScleraDrop']:.0%})")
    print(msg)
    assert r["lidBandPixels"] >= 20, "no iris band below the lid margin found: " + msg
    assert r["lidDrop"] >= MIN_DROP, "lid shadow missing on the iris: " + msg
    assert r["lashIrisDrop"] >= MIN_DROP, "lash shadow missing on the iris: " + msg
    assert r["lashScleraDrop"] >= MIN_DROP, "lash shadow missing on the sclera: " + msg
