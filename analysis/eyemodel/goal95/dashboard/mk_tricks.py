# every trick with status and step. d = used in the lash list shown, b = built or tested but not used in it, p = simpler version built, f = tried, no gain, n = not built yet, r = paper not read yet, x = left out on purpose. edit here, run, reload the page
import json
T="""Find the lashes|Line finding at several widths|WhiskEras (Steger)|b|3|
Find the lashes|Time slices: cut along 4 arcs below the lid, stacked over time|Xu 2014|b|3|by eye each lash is one unbroken dark line through time
Find the lashes|Arcs through a blink: the 4 arcs ride on your lash line|you, on Xu 2014|p|6|calm part works; fast part only partly
Find the lashes|Arc distances that follow the lash reach|you|p|6|sensible placing, but no better match than fixed distances
Find the lashes|Arc rows matched in lash order, gaps may stretch|ours|p|6|helps between next frames, not across big lid changes
Find the lashes|Join pieces with a narrowing cone|WhiskEras|b|3|
Find the lashes|Follow a line over a short break, mean angle of the last 15 points|WhiskEras|p|3|own simpler tracer
Find the lashes|Shared root: a loose piece borrows the lower part|WhiskEras|b|3|30 % of borrowed roots wrong on planted lashes
Find the lashes|Jump straight over a crossing|Whisk|b|3|
Find the lashes|Freeze direction and bend before a crossing|ours, on Whisk|f|3|planted cuts: 0.52 of the joins found, straight 0.66
Find the lashes|Strong points pull weak ones in|Meta strands|f|3|no clear gain
Find the lashes|Remove used points only if nearly parallel|Meta strands|p|3|
Find the lashes|Each lash claims its own pixels|Vid2Curve|p|6|
Find the lashes|Search depths for unexplained pieces|Vid2Curve|n|7|
Find the lashes|Grow ends where 3 or more openings show a line|Vid2Curve|d|3|73 to 84 % of a cut-off end found again, 20 % of the added part is off
Find the lashes|Cut a lash where support is weak|Meta strands|p|3|cuts 64 % of wrong turns, but also 21 % of good lines
Find the lashes|Link tips one to one|Meta TipLink|p|3|small gain, right in 57 to 66 %; only with support across the gap
Find the lashes|Charge for unexplained hair pixels|Vid2Curve|d|3|list explains 50 % of the traced lines, before 42 %
Find the lashes|Score: whole lash found by one line|Meta strands|b|3|now used beside coverage by pieces
Find the lashes|Finder trained on artificial lashes, 12 directions|ours|d|3|covers 81 to 85 % of the 42
Find the lashes|Finder trained with skin creases|ours|f|3|covers 13 to 19 %
Views (up and down arrows)|All 17 still-picture views read together|ours, your idea 87|p|3|0.96, against 0.78 for raw and 0.93 for the best single view; not in the finder yet
Views (up and down arrows)|All 13 movement views together|ours|p|3|0.82; adds almost nothing for finding lashes, still to be tested for lash or shadow
Views (up and down arrows)|Line direction: Dark lines coloured by the way they run (Gabor)|picture|v|3|0.93 (raw is 0.78)
Views (up and down arrows)|Line width: Dark lines coloured by width: blue thin, red wide and blurred|picture|v|3|0.92 (raw is 0.78)
Views (up and down arrows)|Fine detail: Everything wider than about 6 px removed: the view the closed-eye score uses|picture|v|3|0.91 (raw is 0.78)
Views (up and down arrows)|Dark lines: How line-like and dark each spot is, at several widths (Sato)|picture|v|3|0.90 (raw is 0.78)
Views (up and down arrows)|Dark on bright: Dark things narrower than about 15 px (black-hat)|picture|v|3|0.90 (raw is 0.78)
Views (up and down arrows)|Lash lines by clump: Every lash line found by rule, nothing placed by hand|picture|v|3|not scored fairly: shows lines already drawn
Views (up and down arrows)|Soft shadows: Only shapes 6 to 25 px wide: soft shadows and blurred lashes|picture|v|3|0.88 (raw is 0.78)
Views (up and down arrows)|Our lash network: Our own network: lashes green, shadow blue|network|v|3|0.86 (raw is 0.78)
Views (up and down arrows)|Evened light: Slow light changes divided out, so shadows and lashes stand out|picture|v|3|0.82 (raw is 0.78)
Views (up and down arrows)|Gradient (edges): How fast the brightness changes|picture|v|3|0.81 (raw is 0.78)
Views (up and down arrows)|SAM pieces: The picture cut into pieces by SAM; colours only tell pieces apart|network|v|3|0.81 (raw is 0.78)
Views (up and down arrows)|Local contrast: Contrast raised in each small area (CLAHE)|picture|v|3|0.81 (raw is 0.78)
Views (up and down arrows)|Clumps and shadows (mine): Green = clump (dark and sharp), blue = shadow (dark and soft)|network|v|3|0.80 (raw is 0.78)
Views (up and down arrows)|Moves with the lashes?: Green moves with the lashes, blue stays with the eye, red fits neither|picture|v|3|0.80 (raw is 0.78)
Views (up and down arrows)|Log gradient: Edge strength relative to local brightness: gradient of the log picture|picture|v|3|0.80 (raw is 0.78)
Views (up and down arrows)|Lash network: EyelashNet, trained on photos of lashes: white where it sees a lash|network|v|3|0.79 (raw is 0.78); the raw picture shows through, so the network itself adds little here
Views (up and down arrows)|Deblurred: Sharpened with a 1.5 px blur model; can add false ripples|picture|v|3|0.79 (raw is 0.78)
Views (up and down arrows)|Iris network (OpenIRIS): What the network calls each part: lashes green, iris blue, pupil red|network|v|3|0.79 (raw is 0.78); the raw picture shows through, so the network itself adds little here
Views (up and down arrows)|Motion direction: Colour is the direction each spot moves to the next frame, brightness is how far|picture|v|3|0.79 (raw is 0.78)
Views (up and down arrows)|Lashes held still: Nearby frames shifted so the lashes line up, then the median: eye and shadows blur out|picture|v|3|0.79 (raw is 0.78)
Views (up and down arrows)|Faint shadows: Dark blue = strong shadow, light blue = faint stripe, green = lash|network|v|3|0.79 (raw is 0.78); the raw picture shows through, so the network itself adds little here
Views (up and down arrows)|Change from last frame: Red got darker, green got brighter (event-camera view)|picture|v|3|0.79 (raw is 0.78)
Views (up and down arrows)|Log brightness: Opens up the dark areas|picture|v|3|0.79 (raw is 0.78)
Views (up and down arrows)|Raw: The camera picture, untouched|picture|v|3|0.78
Views (up and down arrows)|Lash network + Curve network (UCS): Green = lash: everything Lash network or Curve network sees, plus Claude's older hand-traced lashes (clip 5) and thin or very dark spots|network|v|3|0.78 (raw is 0.78); the raw picture shows through, so the network itself adds little here
Views (up and down arrows)|Shadow detector (SSIS): Trained on photos: shadow blue, object green, with its confidence|network|v|3|0.78 (raw is 0.78); the raw picture shows through, so the network itself adds little here
Views (up and down arrows)|Shadows below the clumps (new): Blue = shadow, green = lash, yellow = dark that stands still when the lid moves|network|v|3|0.78 (raw is 0.78); the raw picture shows through, so the network itself adds little here
Views (up and down arrows)|Three frames at once: Last, this and next frame as red, green, blue: grey stayed still, coloured moved|picture|v|3|0.77 (raw is 0.78)
Views (up and down arrows)|Line direction change: How a line turned over 4 frames, after following the lashes: orange one way, blue the other|picture|v|3|0.75 (raw is 0.78)
Views (up and down arrows)|Curve network (UCS): Thin curves of any kind, brighter = surer|network|v|3|0.75 (raw is 0.78)
Views (up and down arrows)|Brightness map: Smoothed brightness in colour: blue dark, red bright|picture|v|3|0.72 (raw is 0.78)
Views (up and down arrows)|Point trails (CoTracker): Dots followed through the video: blue is where each came from, orange where it goes next, 6 frames each way|network|v|3|0.68 (raw is 0.78)
Views (up and down arrows)|What moved: This frame minus what stayed still: blue darker, red brighter|picture|v|3|0.66 (raw is 0.78)
Views (up and down arrows)|What stayed still: Median of nearby frames, camera fixed|picture|v|3|0.65 (raw is 0.78)
Views (up and down arrows)|Darkening only: This frame divided by its brightest nearby: only what is darkened now, lash or shadow|picture|v|3|0.64 (raw is 0.78)
Views (up and down arrows)|Changes under the lashes: Bright where the picture changes although the lashes are held still|picture|v|3|0.60 (raw is 0.78)
Views (up and down arrows)|Brightness steps: Smoothed brightness in 14 steps, like a height map: soft shadows show as wide steps|picture|v|3|0.58 (raw is 0.78)
Views (up and down arrows)|Darkest nearby: Each spot at its darkest: the path swept by lashes and shadows|picture|v|3|0.57 (raw is 0.78)
Views (up and down arrows)|Lashes removed (our network): Our network's guess of the eye without lashes or their shadows|network|v|3|0.56 (raw is 0.78)
Views (up and down arrows)|Not moving with the lashes: This frame minus the held-still lashes: shadows and the eye remain|picture|v|3|0.56 (raw is 0.78)
Views (up and down arrows)|Sharpness: Bright where there is fine detail in focus|picture|v|3|0.55 (raw is 0.78)
Views (up and down arrows)|Brightest nearby: Each spot at its brightest in nearby frames: lashes and shadows fade where the lid moves enough|picture|v|3|0.55 (raw is 0.78)
Views (up and down arrows)|Recent change: The last 6 frames of change, newest brightest|picture|v|3|0.52 (raw is 0.78)
Views (up and down arrows)|Wide shading: Broad light and dark over 25 px and more, such as the lid's shadow|picture|v|3|0.52 (raw is 0.78)
Views (up and down arrows)|Shadows, contrast boosted: No detection: the picture itself, averaged with neighbour frames only where the lid barely moved, contrast x8, lashes covered in dark grey|picture|v|3|made for shadows; lash score not valid
Views (up and down arrows)|NEW: Finder map: where the lash finder sees a lash|ours|n|3|map exists, not in the page
Views (up and down arrows)|NEW: Finder directions: the 12 directions in colour|ours|n|3|map exists, not in the page
Views (up and down arrows)|NEW: Repeat count: how many openings show this line|ours|n|3|numbers exist, not in the page
Views (up and down arrows)|NEW: Gaps: inside a structure or between two|ours|n|3|tested on K and one gap, not in the page
Views (up and down arrows)|NEW: Recorder's copy arrows: where each block came from|ours|n|3|from the exact decoder, not in the page
Views (up and down arrows)|NEW: Recorder's news map: where something new was stored|ours|n|3|from the exact decoder, not in the page
Views (up and down arrows)|NEW: Picture before the recorder's edge smoothing|ours|n|3|from the exact decoder, not in the page
Follow lashes through time|Kalman tracker, step by step, lost lashes stay estimated|you|p|6|no blink, hidden 20 frames: 0.90 get their number back; on 13 fresh blinks beaten by the next row
Follow lashes through time|Lashes fixed on the lid, only the lid moves|you|d|6|13 fresh blinks: hidden lines covered 0.49, step by step 0.39, chance 0.12
Follow lashes through time|Lash number kept over many blinks (inventory)|you|p|6|loops of three blinks agree 0.90, shifted maps 0.50; 19 lashes seen in 6 or more of 13 blinks
Follow lashes through time|Inventory pieces joined end to end|WhiskEras|f|6|5 pairs only, the gaps are not dark: pieces overlap instead
Follow lashes through time|Whole lash from all its pieces over time|you|p|6|added parts are really dark in other blinks, but no better than extending the line straight
Follow lashes through time|Stepping stones: same lid height in other blinks|you|p|6|single steps work at every lid height; a chain of steps drifts 21 to 101 px
Follow lashes through time|All frames solved together|robotics (pose graph)|p|6|lid slide right to 0.6 px open, 3 px half closed, 9 to 11 px low; open lashes carried into the blink still at chance
Follow lashes through time|ID card: position, angle, bend, length|WhiskEras|b|6|cards redraw their line to 0.5 px; alone they do not carry a lash through a blink
Follow lashes through time|Uncertainties from our own measurements|you|p|6|no difference on fresh blinks
Follow lashes through time|Shift with lid height, neighbours, both ways vote together|ours|f|6|best on 4 old blinks, slightly worse on 13 fresh ones
Follow lashes through time|Lid movement learned from other blinks|ours|f|6|fast frames 0.05, without it 0.08, chance 0.06
Follow lashes through time|Search of the lid movement in the picture (GPU)|ours|f|6|slow, and loses the lashes in the fast part
Crossings and identity|Walk along two lines to find the shared stretch|Whisk|n|6|
Crossings and identity|One line against two, judged on unseen openings|ours|p|6|cannot decide half of the close pairs; wide dark band around real lashes
Crossings and identity|List every way through a crossing|KnotResolver|n|6|
Crossings and identity|Decide all arms together, allow "do not decide"|Vid2Curve|n|6|
Crossings and identity|Leave out the merged zone|Vid2Curve|n|6|
Crossings and identity|Add up clues: movement, direction, darkness, width|Whisk|p|6|movement alone so far
Crossings and identity|Surest lash first, then its neighbours|Whisk|p|6|in the lash memory, being tested; read earlier, not built until 12:47
Crossings and identity|Predict from the movement of the group|WhiskEras|p|6|helped little for the drift; again in the lash memory, being tested
Crossings and identity|Reject impossible moves, rescue leftovers|WhiskEras|p|6|order kept, no shared line (today)
Crossings and identity|Match the whole lash at once|Vid2Curve|p|6|in the joint placing (today)
3D model|Error counted across the hair only|Vid2Curve|b|7|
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
Video compression|Shift ruler: move a known lash in 0.1 px steps, measure the error|Mulligan and Beutter 1995|p|7|slow drift done: faint lashes lag up to about 0.15 px; full 0 to 4 px ruler still missing
Video compression|Count a frame only where the recorder stored something new|Segall 2004, ours|p|7|71 % of blocks under a lash are pure copies; not yet used as a weight
Video compression|Do lashes jump at each full frame (every 60)?|ours, on Segall 2004|n|7|shows whether places are old copies
Video compression|Compare the drawn lash with the numbers the recorder stored|Gunturk 2004, Segall 2004|n|7|in the paper 6 to 16 % less squared error
Video compression|"Too small to store" as a limit: the change was below x|ours, on Segall 2004|n|7|
Video compression|Trust each block by its compression strength|Segall 2004, MetaBit 2022|n|7|
Video compression|Full frames as the best evidence, weighted by quality|MetaBit 2022|n|7|
Video compression|Join evidence across full frames|ours|n|7|
Video compression|Recorder's own motion as a first guess, with a trust number|Segall 2004, MetaBit 2022|p|7|follows the lash within 0.5 px in about half to two thirds of points
Video compression|Remove the steady shift in the 4-pixel grid|ours|n|7|needs the shift ruler first
Video compression|Many frames together, each moved into place|Segall 2004, Gunturk 2004|p|7|averages along the lash; the lash's own drift is not in it yet
Video compression|Fit the whole lash together with its background|ours|p|7|background removed first, not fitted together yet
Video compression|Finder trained on H.264-like loss instead of JPEG|Aliyev and Rustamov 2026|d|3|covers 78 to 90 % of the 42; equal to the first finder
Video compression|Finder trained on several real compression strengths|Aliyev and Rustamov 2026|p|3|training now against a plain run; real video score still to come
Video compression|Training from easy to hard by mixing in the clean picture|CRDS 2024|p|3|training now against a plain run; real video score still to come
Video compression|Extra training weight for fine lines|MetaBit 2022|p|3|training now against a plain run; real video score still to come
Video compression|Restore the picture with a network first|CRDS, MetaBit|x|-|not for measuring: a network can move or invent faint lines
How your recorder works|Exact decoder that shows every hidden step|H.264 standard, ours|b|7|whole recording, 24,119 frames: none differs from the normal decoder
How your recorder works|Planted lashes through your recorder's real copies and rounding: does it cause the 1 px drift?|ours|b|7|only a part: 0.25 px between halves for faint lashes, real lashes 0.75
How your recorder works|Edge smoothing is always on: apply the same smoothing to the drawn lash|ours, from the file|n|7|hits faint lashes, spares dark ones
How your recorder works|Fading by grid position: is a lash fainter at some places of the 4-pixel grid?|ours; you: lashes fade in and out|b|3|yes, but only about 7 %; does not explain the fading
How your recorder works|Stored changes as lash detector: lighter and darker side by side|ours; you: seen by change|f|3|right sign in only 49 % of points: too little is stored
How your recorder works|Where the recorder spends bits: map of real news|ours|p|3|71 % of blocks under a lash store nothing new
How your recorder works|Quarter-pixel copying: a lash is carried in blocks that can move differently|ours|p|7|39 % of neighbouring points copied from places 0.5 px or more apart
How your recorder works|False streaks: full frames predict along 8 fixed directions|ours|n|3|check the finder for lines at these angles
How your recorder works|Picture gets better after each full frame: weight by place in the 60|ours|p|7|hint: faint lashes 13 % weaker in the first 10 frames; few frames
How your recorder works|Same lash through a copy of the recorder: what survives?|ours|p|7|H.264 copy built with stand-in settings; now the real ones are known
How your recorder works|Picture is soft before compression: measure the blur, put it in the fit|ours|n|7|fine detail ends near 3 pixels
Human vision and your ideas|Lashes seen by change, lighter and darker|you|b|3|planted: 100 % against 26 % by darkness; real video: 27 to 44 % against 37 to 47 %
Human vision and your ideas|Lashes fade in and out: short pieces|you|d|3|coverage from 68 to 81-85 %
Human vision and your ideas|Lash or shadow only from video|you|b|3|real video, 90 % of lashes found: 0 to 2 % of your shadows A, B, C called lash, old finder 11 to 18 %. But one frame does as well: the gain is from training with shadows, not from movement. Only 3 wide shadows, 1 clip
Human vision and your ideas|Dims or hides at a crossing|Huang and Zaidi 2022|n|8|read; needs many frames
Human vision and your ideas|Look along a longer stretch where a lash is alone, shorter beside a neighbour|Hess and Field; Roelfsema; Jeurissen|n|3|next in the tracker
Human vision and your ideas|As rigid as possible, updated through a blink|human vision|n|7|
Human vision and your ideas|Lashes slide against each other|you|p|5|drift of about 1 px found; sliding not proven
Human vision and your ideas|Start at the sure part; support does not fade along the lash|Mollard 2026|n|3|next in the tracker
Human vision and your ideas|Direction as a third coordinate, so crossing lashes stay apart|May and Hess 2008|p|6|finder gives 12 directions; not linked in 3 coordinates yet
Human vision and your ideas|Link pieces by shape, not by darkness|Geisler 2001, Hess review|n|6|
Human vision and your ideas|The iris pattern stays visible under a shadow, not under a lash|Huang and Zaidi 2022|n|8|read
Clumps and groups|Holes that keep their shape|you|b|5|scrambled video: none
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
# packaged for reuse in ../quill (see QUILL.md): start of the trick -> file
PACK={"All 17 still":"views.py, rule.py","Exact decoder":"codec.py","Quarter-pixel copying":"codec.py","Where the recorder spends":"codec.py","NEW: Recorder's":"codec.py","NEW: Picture before":"codec.py"}
STILL="Raw:|Local contrast:|Log brightness:|Evened light:|Fine detail:|Soft shadows:|Dark lines:|Line width:|Line direction:|Dark on bright:|Brightness map:|Gradient (edges):|Log gradient:|Sharpness:|Deblurred:|Wide shading:|Brightness steps:".split("|");PACK.update({k:"views.py" for k in STILL})
def pk(l):
    p=l.split("|")
    for k,v in PACK.items():
        if p[1].startswith(k):p[5]=(p[5]+". " if p[5] else "")+"Packaged: "+v;break
    return "|".join(p)
T="\n".join(pk(l) for l in T.splitlines())
json.dump([dict(zip("gtfsnc",l.split("|"))) for l in T.splitlines()],open("tricks.json","w",encoding="utf8"),ensure_ascii=False,indent=0)
import collections;print(collections.Counter(l.split("|")[3] for l in T.splitlines()),len(T.splitlines()))
