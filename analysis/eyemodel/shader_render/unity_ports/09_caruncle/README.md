# Port 09: the caruncle (checklist 13)

**Status.** Recipe only. Nothing on the caruncle was found in shader or graphics papers: RIT-Eyes includes its geometry
(Nair et al. 2020, https://arxiv.org/abs/2006.03642) with no appearance model. Check first whether it is in the f531 field at
all: it sits at the medial canthus, the nasal end of the fissure, image right for this left eye.

**Anatomy / optics.**
- A moist, pink nodule of modified skin, ~3–5 mm, in the medial canthus, with a few fine hairs and sebaceous glands. The
  plica semilunaris (a conjunctival fold) lies lateral to it.
- In NIR it is bright (low absorption, strong scattering) and glossy (tear film), so it is brighter than the lid skin, with
  sparse wet highlights.

**HDRP recipe.**
- **Geometry:** an ellipsoid 4 x 3 x 2 mm (h x v x depth) tucked into the nasal canthus, half buried in the head proxy, its
  surface touching the globe. The plica: a 1 mm-wide crescent ribbon on the globe just lateral to it.
- **Material:** Lit SSS with the skin profile of port 06 (scattering 2.5 mm, World Scale 0.001), albedo ~1.2 x lid skin,
  smoothness 0.85 (wet), F0 0.02.
- **Check:** caruncle-to-lid-skin grey ratio and its highlight count, if it is in the frame.
