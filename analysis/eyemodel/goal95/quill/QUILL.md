# QUILL: every tool as a feather, ready to be picked up again
Valentin, 2026-12-29: "either used or rejected with a number, and packaged to be reused or modified to be used in a different circumstance in our work. Like I said..these are al feathres in our quill, we will use them when appropriate."

**Rule.** A tool counts as finished only with: (1) a number on real video, (2) a file here that runs on ANY recording or picture, with no lash-specific paths inside, (3) a card below, (4) a line in `test_quill.py`. "Rejected" means rejected FOR ONE JOB; the card says for which, and what else it could do.

**Before building anything new: read the cards.** Full list of tools and their status: the dashboard table (`../dashboard/mk_tricks.py`).

| Feather | Gives | Proven | Not good for / limits | Could also serve |
|---|---|---|---|---|
| `views.py` view(name, picture) | 17 still views (line direction, line width, fine detail ...) | same pixels as the marking page; lash against beside: .96 together, .93 best single, .78 raw (22 lashes, 1 clip) | widths in pixels are set for ~57 px/mm; one clip, one eye | lash or shadow, skin lines, lid margin, iris edge under shadow |
| `rule.py` learn / score | which mix of features tells two kinds of points apart, scored on groups left out | planted .84 (expected .85), no difference .52 | needs confirmed labels; give whole lashes or people as groups, else it flatters itself | lash/shadow, one/two, reliable pupil edge |
| `frames.py` Video.get(i) | exact frame by number | agrees with the exact decoder on 4 recordings incl. late frames of BN | needs one read-through of time stamps at the start | GUI, sync with LabChart, any frame-based measure |
| `codec.py` decode / check | copy vectors, stored numbers, picture before smoothing, step size, bits | 24,119 of 24,119 frames of one file, 60 of 60 in three other recordings: no pixel differs | only lab Cloner format (H.264 Constrained Baseline 1080p); refuses others with a message (the 60 fps High profile file) | weight of a pupil edge measurement, frozen edges, motion for free, noise model |

## Still to be packaged
Finder (two nets) + tracer; short pieces; grow ends; charge for unexplained lines; one or two test; holes that keep shape; seen by change; joint placing (messages); following through time; planted-lash generator with the real recorder (codec_replay); lash-aligned mean picture; movement views; shadow and lamp tools. Each when its step is worked on, together with its real-video number.
