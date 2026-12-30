# every trick with status and step. d = built and kept, p = simpler version built, f = tried, no gain, n = not built yet, r = paper not read yet. edit here, run, reload the page
import json
T="""Find the lashes|Line finding at several widths|WhiskEras (Steger)|d|3|
Find the lashes|Join pieces with a narrowing cone|WhiskEras|d|3|
Find the lashes|Follow a line over a short break, mean angle of the last 15 points|WhiskEras|p|3|own simpler tracer
Find the lashes|Shared root: a loose piece borrows the lower part|WhiskEras|d|3|30 % of borrowed roots wrong on planted lashes
Find the lashes|Jump straight over a crossing|Whisk|d|3|
Find the lashes|Freeze direction and bend before a crossing|ours, on Whisk|f|3|planted cuts: 0.52 of the joins found, straight 0.66
Find the lashes|Strong points pull weak ones in|Meta strands|f|3|no clear gain
Find the lashes|Remove used points only if nearly parallel|Meta strands|p|3|
Find the lashes|Each lash claims its own pixels|Vid2Curve|p|6|
Find the lashes|Search depths for unexplained pieces|Vid2Curve|n|7|
Find the lashes|Grow ends where 3 or more openings show a line|Vid2Curve|d|3|73 to 84 % of a cut-off end found again, 20 % of the added part is off
Find the lashes|Cut a lash where support is weak|Meta strands|p|3|cuts 64 % of wrong turns, but also 21 % of good lines
Find the lashes|Link tips one to one|Meta TipLink|p|3|small gain, right in 57 to 66 %; only with support across the gap
Find the lashes|Charge for unexplained hair pixels|Vid2Curve|d|3|list explains 50 % of the traced lines, before 42 %
Find the lashes|Score: whole lash found by one line|Meta strands|d|3|now used beside coverage by pieces
Find the lashes|Finder trained on artificial lashes, 12 directions|ours|d|3|covers 81 to 85 % of the 42
Find the lashes|Finder trained with skin creases|ours|f|3|covers 13 to 19 %
Crossings and identity|Walk along two lines to find the shared stretch|Whisk|n|6|
Crossings and identity|One line against two, judged on unseen openings|ours|p|6|cannot decide half of the close pairs; wide dark band around real lashes
Crossings and identity|List every way through a crossing|KnotResolver|n|6|
Crossings and identity|Decide all arms together, allow "do not decide"|Vid2Curve|n|6|
Crossings and identity|Leave out the merged zone|Vid2Curve|n|6|
Crossings and identity|Add up clues: movement, direction, darkness, width|Whisk|p|6|movement alone so far
Crossings and identity|Surest lash first, then its neighbours|Whisk|n|6|
Crossings and identity|Predict from the movement of the group|WhiskEras|p|6|helped little: 5 % of the drift is shared
Crossings and identity|Reject impossible moves, rescue leftovers|WhiskEras|p|6|order kept, no shared line (today)
Crossings and identity|Match the whole lash at once|Vid2Curve|p|6|in the joint placing (today)
3D model|Error counted across the hair only|Vid2Curve|d|7|
3D model|Tips count fully along the hair|Vid2Curve|n|7|
3D model|Depth from the motion of one camera|Vid2Curve|p|7|gain of 28 Dec not repeated today
3D model|Carry lashes through frames and re-align|Xu 2014|f|7|one more try with the full set
3D model|Skip pixels covered by another lash|Vid2Curve|n|7|
3D model|Turn error from leaving out 40 % of the lashes|Vid2Curve|n|7|
3D model|Lash as a flat arc|Meta strands|n|7|
3D model|Guard against depth running away|Vid2Curve|n|7|
3D model|Roots on the lid, neighbours vote|Meta strands|n|7|
3D model|Even taper, thickness as a clue|Vid2Curve|n|7|
3D model|Small own move per lash|ours|p|7|followed through time: 8 of 8 openings better
3D model|Nearly closed lid as the side view|ours|n|7|
Video compression|Fit whole lash with its background|ours|p|7|whole-lash strips with background removed
Video compression|Rounding limits of the file|Segall 2004, Gunturk 2004|n|7|read; paper gains 6 to 16 % less squared error
Video compression|Count only blocks with new data|MetaBit 2022, Mulligan 1995|p|7|checked: frozen blocks are rare in your video (0.4 %)
Video compression|Shift ruler: how far off after compression|Mulligan and Beutter 1995|d|7|slow faint lashes lag up to about 0.15 px
Video compression|Recorder's own motion as a second estimate|ours|n|7|
Video compression|Join evidence across full frames (every 60)|ours|n|7|
Video compression|Finder trained on the recorder's compression|2608.28685|p|3|covers 78 to 90 %, now used as second finder; paper being read
Video compression|Remove the steady shift in the 4-pixel grid|ours|n|7|
Human vision and your ideas|Lashes seen by change, lighter and darker|you|d|3|planted: 100 % found, by darkness 26 %
Human vision and your ideas|Lashes fade in and out: short pieces|you|d|3|coverage from 68 to 81-85 %
Human vision and your ideas|Lash or shadow only from video|you|p|3|7-frame finder training on Kaggle
Human vision and your ideas|Dims or hides at a crossing|Huang and Zaidi 2022|n|8|read; needs many frames
Human vision and your ideas|Follow one lash, support spreads along it|Hess and Field; Roelfsema|n|3|read; average longer where a lash is alone
Human vision and your ideas|As rigid as possible, updated through a blink|human vision|n|7|
Human vision and your ideas|Lashes slide against each other|you|p|5|drift of about 1 px found; sliding not proven
Clumps and groups|Holes that keep their shape|you|d|5|scrambled video: none
Clumps and groups|Gaps inside against gaps between|you|p|5|one gap of each kind checked
Clumps and groups|Groups like the trident, not touching|you|p|5|first test: no fixed groups seen
Clumps and groups|Group lines whose whole course stays close|QuickBundles 2012|n|5|read; repeat in random orders and vote
Clumps and groups|How wisps join, which lies on which|Luo 2013|n|5|read; same-circle test across gaps
Clumps and groups|What clumps look like: centre line plus small sliding|Wang, Yu 2009|n|5|read; fits your soft clump
Clumps and groups|One finder for lashes, clumps and shadows|ours|n|5|
Clumps and groups|Clump as a soft body in 3D|you|n|7|
Shadows|Lashes and clumps cast as one cloud with holes|you|f|8|first version not valid; second version planned
Shadows|Shadows fade as the lash moves away|you|p|8|weak test, no verdict
Shadows|Check the fast program against Unity|ours|n|8|
Shadows|Cornea and gaze from the glints, per frame|ours|n|8|
Shadows|Find the cause of the drift with lid height|ours|n|8|
Shadows|Shadow softness from lamp size and height|ours|n|8|
Shadows|Target per opening, not averaged|ours|n|8|
Shadows|Lid edge as a caster|ours|n|8|
Shadows|200 swaps and planted fakes|ours|n|8|
Shadows|One lamp point for all lash and shadow pairs|Kersten 1997|n|8|read"""
json.dump([dict(zip("gtfsnc",l.split("|"))) for l in T.splitlines()],open("tricks.json","w",encoding="utf8"),ensure_ascii=False,indent=0)
import collections;print(collections.Counter(l.split("|")[3] for l in T.splitlines()),len(T.splitlines()))
