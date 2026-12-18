# Eyelid / lid-eyeball-contact detection — research findings (2026-12-17)

Deep-research dive (verified, 21 sources, 25 claims adversarially checked) on how to detect the eyelid
boundary / palpebral fissure in our **grayscale near-IR eye-tracker frames**, to mask the pupil arc the
lid occludes and locate eyelid shadow. Question framed around: must run inference in Python/PyTorch on
the RTX 3060 Ti, strongly prefer **downloadable pretrained weights + permissive license, no retraining**.

## Bottom line

**It is NOT a turnkey-solved problem.** No existing deep-learning model ships downloadable,
permissively-licensed pretrained weights that directly output an eyelid / eye-vs-skin boundary for this
modality. Every segmenter that *has* weights (EllSeg, EllSeg-Gen, RITnet, Iris-SAM, SAM variants) treats
the eyelid as an **occluder to ignore**, outputting pupil/iris (sometimes sclera), never an eyelid
contour. The methods that genuinely produce an eyelid boundary are the **classic geometric** ones
(parabolic/arcuate Hough + shape prior) — which need no weights but must be implemented from OpenCV
primitives. Our current `contact` mode is a crude member of exactly that family; the proven version adds
a parabola shape-prior and robust fitting.

## The three families (verified)

**1. DL eye-part segmentation — have weights, but no eyelid class.**
- **EllSeg / EllSeg-Gen** (github.com/RSKothari/EllSeg, arXiv 2007.09600, 2205.01947): regress the FULL
  pupil/iris ellipse *through* lid/lash occlusion. 3 classes (pupil, iris, background). No eyelid output.
- **RITnet** (github.com/AayushKrChaudhary/RITnet, arXiv 1910.00694): 4-class (background/skin, sclera,
  iris, pupil), OpenEDS-2019 winner, <1 MB, real-time, **same modality as ours** (NIR eye close-ups). Its
  eye-region-vs-background border *implicitly* traces where the lid covers the eye — but there is no
  eyelid class, and **downloadable pretrained weights were NOT confirmed** (the Bitbucket-availability
  claim was refuted; must verify before relying on no-retrain inference).
- **Iris-SAM / SAM / SAM2 / SAM3**: output iris or pupil masks; eyelid excluded as occlusion. SAM3 (2026)
  can segment eyelid-region tissue from a *text prompt* zero-shot, but unverified for our frames.

**2. Classic geometric — the only confirmed family that outputs an eyelid boundary.**
- Upper/lower lids from horizontal-edge info, modeled as **parabolic arcs** (Wildes/Masek) or via
  **Daugman's integro-differential operator** adjusted to an arcuate contour. An elliptic eyelid-contour
  model (spherical-eyeball, parameterized by eye openness) detected eyelids in **708/756 CASIA NIR
  images** (Waterloo MSc thesis).
- Reference code: **github.com/Qingbao/iris** (models two parabolas for upper/lower eyelids via Hough +
  builds an occlusion mask) — usable reference, re-implementable. Libor Masek's canonical MATLAB code is
  **private-study-only (non-permissive)** — reuse the *algorithm*, not his code. OSIRIS/USIT exist but
  model iris/pupil as circles and aren't PyTorch libraries.
- Integration effort: moderate (OpenCV edges + parabolic/arcuate fit in Python). No license/weight issues.

**3. Recent methods / datasets / landmarks.**
- **TEyeD** (arXiv 2102.02115): 20M+ real-world **NIR head-mounted eye-tracker** images with explicit
  **Pupil, Eyelid, AND Iris 2D/3D segmentations + landmarks** — exact modality match. It is a **dataset,
  not a detector**: the obvious training corpus if we build a learned eyelid detector (effort = high).
- MediaPipe Face Mesh/Iris eyelid landmarks: built for full-face RGB; likely degrades on cropped
  grayscale NIR close-ups (unverified).
- Ophthalmology palpebral-fissure/MRD tools: target color clinical photos of everted lids — poor fit.

## Ranked recommendation for our pipeline

1. **Now — do the classic parabolic-Hough eyelid fit properly** (family 2). It is the established,
   license-free method and directly produces the lid polyline we want. Upgrade `contact` mode from a raw
   per-column Sobel+RANSAC to parabola-Hough with an anatomical shape prior (reference: Qingbao/iris).
   Zero new dependencies, runs on CPU, integrates straight into the inspector as another selectable mode.
2. **If classic isn't robust enough on our recordings — train a small net on TEyeD** (families 1+3). TEyeD
   has real eyelid labels in our exact modality; a RITnet-style or U-Net segmenter trained on it would
   give a learned eyelid/eye-region mask. Uses the RTX 3060 Ti. Effort: high (download TEyeD, train).
3. **Opportunistic — RITnet eye-region border or SAM-with-prompt** as an implicit lid cue, only if weights
   are found/verified. Lower priority; neither gives a true eyelid contour out of the box.

## Open questions (carried forward)

- Are RITnet pretrained weights actually downloadable + runnable under our PyTorch/CUDA? (refuted claim —
  verify or treat as train-from-scratch on OpenEDS/TEyeD).
- Does MediaPipe give usable eyelid landmarks on cropped grayscale NIR? (unverified).
- Is a proper classic parabolic fit accurate enough on *this lab's* recordings (lashes/focus/contrast
  vary per subject), or does per-recording quality force the learned (TEyeD) route?

## Key links
- RITnet: https://github.com/AayushKrChaudhary/RITnet · https://arxiv.org/abs/1910.00694
- EllSeg: https://github.com/RSKothari/EllSeg · https://arxiv.org/abs/2007.09600
- Classic parabola-Hough eyelid ref: https://github.com/Qingbao/iris
- Masek (algorithm ref; license-restricted code): https://www.peterkovesi.com/studentprojects/libor/sourcecode.html
- TEyeD dataset (eyelid labels, our modality): https://arxiv.org/pdf/2102.02115
- SAM eye-features (ETRA 2024): https://arxiv.org/abs/2311.08077
