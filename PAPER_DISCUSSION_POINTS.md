# Iris Micro Movements — running DISCUSSION / LIMITATIONS points for the paper

Collected as the analysis proceeds (CC + Valentin, Dec 2026). Methods + limitations + design
recommendations to fold into the paper's Discussion. Not results; the honest caveats and the
measurement lessons.

## Measurement / identifiability
- **Gaze–asymmetry identifiability.** A single camera cannot separate a genuinely non-circular
  (muscle-distorted) pupil from a foreshortened (gaze-rotated) circular pupil — both are ellipses.
  Any gaze estimate inferred from the pupil (incl. ML, e.g. DeepVOG) is confounded and would
  de-distort the signal away. **Resolution:** estimate gaze from the **limbus** (iris/sclera outer
  boundary), which is anchored to the ciliary body and foreshortens only with gaze, never with
  sphincter/dilator action; de-distort the pupil by that gaze; residual non-circularity is the signal.
- **Limbus focus / depth of field.** Camera focused on central iris/pupil; the limbus is peripheral
  on the curved eye and often soft/out-of-focus, variably per subject. Gaze needs only the limbus
  ellipse (blur-tolerant to a point); a fully smeared limbus is unusable. **Design rec:** smaller
  aperture → more DOF so pupil + limbus are both sharp.
- **Iris texture isn't perfectly rigid** — it stretches with dilation (that stretch is itself the
  striation/strain signal), so iris-texture gaze is slightly self-contaminating; the limbus is the
  clean reference.

## Artifacts / confounds
- **Eye-movement artifact, esp. self-stimulation.** Scratch (and nipple) are self-administered;
  subjects move/flinch at onset. Iris-texture optical flow shows a large eye displacement locked to
  scratch onset; the "onset distortion" correlates with it (r≈0.54, motion leads). So the strongest
  onset effect (scratch) is substantially movement, not necessarily muscle. Needs motion rejection /
  gaze regression, or a chin-rest / non-self stimulus delivery.
- **Blinks & detection dropout** produce single-frame distortion spikes that masquerade as transients
  at the sampling used; a blink gate on the time series is required.
- **A recurring ~240–300° sector artifact** (corneal glint on the margin + occlusion) inflates
  localized-shape metrics; needs glint handling + a stable (limbus) center.

## Design limitations
- **One trial per stimulus.** Cannot separate a real individually-specific distortion pattern from a
  per-epoch gaze/state coincidence (high within-epoch reliability, zero cross-subject consistency is
  consistent with both). **Design rec:** repeat each stimulus 2–3× per subject → test pattern
  consistency across repetitions (gaze state won't repeat; muscle wiring will).
- **Hand-placed event marks.** The L/R-light (and some stimulus) comments were placed by hand →
  ballpark; precise timing comes from the electronic audio-sync (computer audio split into LabChart
  SYNC + the video audio track). Alignment must use the sync, not the comments.
- **Per-participant data quality varies physically** (lashes, focus, iris pigmentation, pupil size,
  lid occlusion) → not all subjects are usable; report a quality tier and usable-N, not a flat N.

## What validated the pipeline (controls that landed)
- **Pupillary light reflex** across subjects: light constricts, L-eye (direct) > R-eye (consensual).
- **Deep breath**: clean uniform constriction (vagotonic), flat localized profile — correct negative
  control for *shape* change.
- **Scratch & auditory**: dilation (sympathetic), as expected (scratch confounded by movement).

## Leads (not yet clean results)
- **Nipple** conditions show the largest *localized* shape change + a left–right lean — the one hint
  of the hypothesized differential/asymmetric response, but variable and movement-exposed.

## Why frame-dropping is insufficient (empirical, Dec 2026)
Dropping high-MOTION frames by frame-to-frame velocity does NOT clean the gaze confound: a self-
stimulation (scratch) makes the eye JUMP once and then SETTLE at a displaced position; the settled
frames have low velocity (kept by a velocity gate) but still carry foreshortening from the shifted
gaze. In the motion-gated onset analysis, dropping moving frames barely changed the onset distortion
(raw≈clean), and the apparent scratch onset effect did not survive as a clean, method-robust number
(it was also sensitive to the non-circularity definition). Conclusion: **velocity-based frame
rejection removes the transit, not the destination** — proper per-frame gaze **de-distortion**
(limbus-based) is required to correct displaced-but-still frames. Motivates the limbus-segmentation +
de-distortion pipeline over frame-dropping.

## Eyelid shadow obscures the superior pupil edge (measurement limitation)

The upper eyelid casts a soft **shadow** on the superior iris. Because the shadow darkens the iris to
near-pupil brightness, a dark-threshold boundary bleeds upward into the shadow, producing spurious
**superior "tabs"** on the contour (a connected dark blob above the true pupil). Quantified on BN LEFT,
frame 1710 (open eye, pupil radius ~242 px): the **non-superior arc sits within 2% of the best-fit
ellipse** (essentially circular), while the **superior arc bulges 13% (median) up to 68%** — i.e. the
entire superior excursion is shadow contamination, not pupil shape.

Consequence: for shadowed eyes the **true superior edge is genuinely unobservable** (shadow merges with
pupil), so superior non-circularity there is unreliable and the superior arc should be treated as
MISSING, not measured. A sharp **Sobel lid-margin fit is unstable** (locks on the lash line some frames,
lower others) and does not track the shadow boundary (a soft gradient with no sharp edge). We therefore
reject the superior contour by **deviation from the fitted pupil ellipse** (threshold tunable per
recording), which is stable frame-to-frame and cleanly separates shadow tabs (>10% out) from real shape
(<2% out). Inspector supports selectable, per-frame-tracked eyelid modes: off / edge (Sobel) / shadow
(ellipse-reject, tunable %). Implication for design: **control eyelid position/lighting** or accept that
the superior sector is unmeasurable for some subjects; report coverage per angular sector.

## Uneven illumination is the root cause; flat-field correction is the fix (methods)

Valentin's framing (2026-12-16): the **dark-offset threshold itself is correct** — the pupil is found by
how much darker it is than its surround. What breaks is that the surround brightness is **not uniform**:
the eyelid casts a **shadow** (one region reads too dark, so the threshold over-includes it as pupil) and
glare **brightens** everything around it (that region reads too light). A single global offset is therefore
right in some places and wrong in others.

Fix implemented in the inspector: **flat-field illumination correction** before detection. Estimate the
smooth lighting field L across the eye with the pupil (dilated ellipse) and glints masked out and
inpainted, then divide the frame by L and renormalize. Shadowed iris is **lifted** back to normal iris
brightness while the pupil stays dark (low reflectance survives the divide), and the glare halo is tamed.
The one dark-offset then reads evenly everywhere. On BN LEFT frame 1710 this **recovers the true rounded
superior pupil edge** that the shadow had replaced with flat "tabs." Runs ~35 ms/frame (illumination
estimated at 0.25x). Exposed as a toggle + strength slider; ON by default. This is illumination
normalization, not fabrication — nothing is painted onto the pupil.

## Headset design: IR LED placement drives the shadow (apparatus)

The upper-lid shadow almost certainly originates in the **IR illuminator geometry** of the current rig
(the shadow is cast because the LED sits where the lid occludes/rakes its light across the eye). For a
**new headset design**, treat LED placement as a first-class variable: position/aim the IR source(s) to
**avoid lid-cast shadow on the superior iris** (e.g., more on-axis or multiple diffuse emitters for even
flood), and co-design to **minimize corneal glints landing on the pupil margin**. Even illumination at
capture time removes the single biggest source of superior-edge loss and reduces reliance on the
software flat-field correction above. Add to hardware requirements for the next-gen rig.

## Confidence zones: absence of light is absence of information (analysis principle)

A key reviewer-facing point (Valentin, 2026-12-17): flat-field brightening of the eyelid-shadow band
*recovers a usable edge for detection, but the underlying signal was near-zero* — the superior pupil
boundary under the lid shadow is reconstructed, not observed. So every boundary point carries a
**confidence** scored on the RAW (pre-flatten) frame as the radial contrast across the edge (iris just
outside minus pupil just inside): high where the true edge is well-lit, low where shadow or glare killed
it. The inspector shows three zones — green = high-confidence (trust), amber = low-confidence
(reconstructed/uncertain, e.g. the shadowed superior arc), red = missing (glint/occluded) — and reports
a high-confidence coverage %. For the paper: report non-circularity with its high-confidence coverage,
and treat low-confidence arcs as a sensitivity flag, not equal-weight data. Flatten is offered two ways:
**global** (whole frame) and **slit-band** (lift ONLY the superior shadow band between the lash-base slit
and the pupil), so the correction can be localized to where the shadow actually is.

## Eyelid-cast shadow is a directional-light effect (physics model + apparatus)

The upper-lid shadow on the superior iris is a CAST shadow: the lid margin (and lashes) is a raised edge,
and the directional IR source projects its shadow onto the convex iris. Shadow length ~ edge-height /
tan(grazing angle), so it is SHORT where the light is head-on and LONG where it rakes across at a grazing
angle. Measured on BN LEFT frame 200: the corneal glint (the IR source's specular reflection) sits to the
RIGHT (+1.5 radii), and the shadow is correspondingly deep on the left/center and shallow on the right
(raw crescent brightness 58-62 on the left vs ~79 near the light, against ~89 unshadowed iris). This left-
right asymmetry is the light geometry, not noise. Because the pupil hides the shadow's lower end in the
central columns, the extent cannot be fully MEASURED there and must be MODELED (light direction from the
glint + lid edge + spherical eye). Inspector implements this as a model-based correction scope
("shadow-model"): read light direction from the glint, grow the modeled shadow depth toward the grazing
side, and lift brighten-only with a penumbra gradient (strongest at the lid, fading down). Apparatus
implication (adds to the IR-LED headset point): an off-axis single IR source GUARANTEES an asymmetric
lid shadow across the iris; a more on-axis or multi-emitter diffuse flood would minimize it. The glint
position is a free readout of the source direction for any rig.

## Sensor dead/hot-pixel correction (methods)

The capture sensor has a few stuck pixels (BN LEFT: 5 hot/stuck-bright at saturation, clustered). Hot
pixels exceed the glint threshold, so uncorrected they masquerade as corneal glints when the moving pupil
slides over them (false "missing" marks) and dead-dark pixels can notch the iris contour. We detect them
per recording by temporal statistics (a stuck pixel is a persistent spatial outlier with near-zero
temporal variance across sampled frames) and repair each by local-median replacement before detection.
This is standard sensor-defect correction with zero signal cost (a stuck pixel carries no information),
distinct from scene artifacts like shadow/glint which are FLAGGED, not filled. The map is cached per video
and the per-recording stuck-pixel count is reported (sensor-health QC).

## Video compression & glint ringing as confounds (methods/limitation)

The analysed stream is H.264 1080p30 at ~10 Mbps (Evolve Cloner, V0215). Two codec/sensor effects degrade
the pupil edge: (1) where a DARK eyelid shadow meets the DARK pupil, lossy quantization merges the two
low-contrast regions, measured edge gradient ~5 there vs ~11-13 on well-lit edges (roughly half), i.e.
the boundary data is partly destroyed; mild 8x8 blocking is present (grid/interior diff ratio ~1.2). (2)
Saturated corneal glints produce a dark UNDERSHOOT RING beside the bright core (~67 vs ~89 iris) from
compression/sensor ringing, which can notch the contour near the margin. Handling: the edge-destruction
is unrecoverable (lost information) and is captured honestly by the CONFIDENCE metric (contrast-based ->
compression-merged edges read low-confidence/amber, not fabricated); the glint ring is covered by widening
the glint MISSING mask (a +2px base plus the glare-mask slider). Dead/hot sensor pixels are separately
repaired (see sensor correction). Real fix is upstream: a less-compressed, glint-controlled capture (and a
higher-bitrate Night Owl source may exist for these sessions). Report per-recording: stuck-pixel count,
blockiness, and high-confidence coverage.

## Two data-integrity bugs in frame access & detection (must audit batch pipeline)

Found 2026-12-17 while inspecting: (1) cv2 VideoCapture SEEKING is unreliable on these Cloner H.264 files
(bad/sparse keyframe index): set(POS_FRAMES,i)+read returns wrong or failed frames intermittently, so
per-frame results flickered. Reliable access requires SEQUENTIAL decoding (or a one-time re-encode with
regular keyframes). (2) Pupil Labs Detector2D is STATEFUL: it locks onto the pupil over several
CONSECUTIVE frames; a COLD detect (or after a jump) returns confidence 0 on a perfectly good frame, and
needs ~8 consecutive frames to warm (measured: cold frame=0.00, after 8 preceding frames=0.76). The
inspector now reads sequentially and warms the detector 8 frames before any jump. ACTION: audit
batch_all.py (the analysis of record) for the same two issues — if it seeked frames and/or detected with a
cold/!warm detector, some per-frame pupil measurements may be invalid and should be recomputed with
sequential reads + detector warm-up. This could materially change which frames/recordings were usable.
