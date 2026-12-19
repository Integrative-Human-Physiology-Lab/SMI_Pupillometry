# Cloner video recorders: timing facts and how to sync them to LabChart

Measured 2026-12-18 on 9 sessions of the Iris Micro-Movements study (2022). Every number below reproduced
across sessions recorded on different days. These recorders are used in many lab studies, so this applies
beyond the iris study.

## Clock drift (the recorders drift; LabChart does not)
| Recorder | Files | Frame rate | Clock rate vs LabChart/PowerLab |
|---|---|---|---|
| LEFT Cloner | `..._V0215_YYYYMMDD_HHMMSS.mp4` | 30 fps | **-16.1 to -17.1 ppm** (about -1 ms per minute) |
| RIGHT recorder | `..._REC_000x.mp4` | 60 fps | **+72.2 to +74.1 ppm** (about +4.4 ms per minute) |

LabChart is the reference. Each recorder's own crystal runs at a fixed, device-specific rate, so its nominal
"30 fps" is really 30 x (1 - 16.6e-6). Over a 40-min session that is ~40 ms (left) and ~180 ms, about 11 frames
at 60 fps (right). A recorder's video and audio share one clock (video and audio durations agree).

## File splits
- Recordings split at **2 GB**: `X.mp4` continues as `X_1.mp4`, `X_2.mp4`, ... Join parts by the recorder id
  and timestamp (`V0215_20780207_165810`, `REC_0001`), not by file name: the name spelling varies between parts.
- **Do not map times through concatenated audio.** Joining the parts' audio shifts ~27-45 ms at every split
  (AAC padding). Fit each part separately.
- `*_TEST_*` files are the pre-session sync check.
- The filename timestamp is wrong (year 2078, clock ~1 h off). Never use it as time.

## Video decoding
- H.264, a keyframe every 60 frames, no B-frames.
- OpenCV `CAP_PROP_POS_FRAMES` seeking is exact up to ~frame 25,000, then lands ONE FRAME EARLY. Decode
  sequentially, or verify seeks with a per-frame fingerprint. ffmpeg frame counting from the stream start is exact.

## Sync recipe (residual < 0.1 ms)
1. Hardware: LabChart Stimulator Output 1 = 1 kHz sine, 10 cycles, sent to the recorder's audio input.
   Stimulator **Marker Channel** = the SYNC channel. Start/End delay 0, so the marker is the beep onset.
2. Per recording (all parts) and per LabChart record: match the beep pattern on the audio to the marker
   pattern. Use a fine 10 ms offset scan with tight +-0.15 s matching; a loose +-1.5 s window mis-pairs
   neighbouring pulses (residual ~1 s).
3. Refine on beep onsets: the first audio sample above 20 % of the beep peak, at 8 kHz.
4. Fit `time_in_part = c_part + b * labchart_time`, with a shared slope b (recorder clock rate) and one
   intercept per part, using each part's own audio.
5. Check: pulse counts per stimulator group match the protocol ("Stimulator x2/x3..."), and stimulus effects
   (e.g. pupil light reflex) land in the right windows.

Implementation: `analysis/recording_manifest.py` (`vote`, `refine_onsets`, `part_fit`, `to_frame`).

## The RIGHT recorder (Night Owl, `REC_000x`, 60 fps) DROPS FRAMES
Measured 2026-12-18: LU REC_0001 is missing 13 frames in 9 gaps (gaps up to 0.10 s); KC REC_0003 is missing
11 frames in 8 gaps. That is about one drop every 4-5 minutes. The timestamps (pts) stay true; the frame
COUNT does not. Frame n is NOT at n/60 s, and the error grows to ~10+ frames late in a session.
- **Always address RIGHT-recorder video by timestamp, never by frame count.** ffmpeg input seek (`-ss t`)
  is exact by time. Log each extracted frame's pts (`showinfo`).
- The LEFT Cloner has no gaps (frames = n/30 exactly, and ffmpeg seek is frame-exact there).
