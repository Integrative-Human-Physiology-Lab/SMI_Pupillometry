"""Eye-openness blink detection of Nystrom, Andersson, Niehorster, Hessels & Hooge (2024), "What is a blink? Classifying and
characterizing blinks in eye openness signals", Behav Res Methods 56:3280-3299, doi 10.3758/s13428-023-02333-9
(section "Proposed algorithm for blink classification using eye openness signals", steps 1-8, and Table 2).

Vendored from the authors' repository https://github.com/marcus-nystrom/BlinkDetector (blink.py, BlinkDetector.blink_detector_eo
and _merge_blinks; preprocessing.interpolate_nans / nearest_odd_integer), HEAD 27184ea. The README names a2d8cae as the version
used in the paper; HEAD differs from it only by bug fixes (_binary2bounds edge handling, an odd filter length, the no-blink case),
checked with git diff. Original code: Copyright (c) 2023 Marcus Nystrom, MIT License (full text in LICENSE_BlinkDetector.txt
next to this file). The logic is kept line for line; every change is marked '# CHANGED:' with its reason:

  C1 Filter length. Table 2 / step 2 and 4: Savitzky-Golay, 2nd order, 25 ms. At our 30 fps (LEFT Cloner) and 60 fps (RIGHT
     recorder) 25 ms is < 2 samples, so the window is max(3, nearest odd(25 ms * Fs)) = 3 samples. A 3-point quadratic SG does
     not smooth; its derivative is the central difference. (The authors' 120 Hz Fusion example already ran at 3 samples.)
  C2 'Fully open'. Table 2: 'the median value of the eye openness signal represents when the eyelids are considered to be
     fully open', computed per 60-s trial in the paper. Our recordings are ~1 h with slow lid changes, so the median is taken
     over a running 60-s window (the paper's trial length) of the OPEN-ish samples (EO > 0.3 x the recording median; a long
     closure would otherwise pull the median to 0, BN 28-s closure), evaluated at each peak.
  C3 Velocity threshold floor. Step 5: T_vel = 3 MAD(v). Our EO is clipped at the open-lid border (b2_signals.py), so most
     samples have v = 0 and MAD(v) can be 0. T_vel is floored at 10 mm/s, so the 2 x T_vel peak-velocity criterion (Table 2)
     rejects lid drifts slower than 20 mm/s: the post-blink lid settling (BN f48247: ~18 mm/s, the 'oscillatory up-phase' of
     Cruz et al. 2011 quoted in the paper) was otherwise accepted and merged into the blink; the slowest partial blinks
     checked by eye peaked at >= 25 mm/s.
  C4 Units. t in ms (as the original), EO in full-frame px; the original's 0.1 (mm) onset-to-peak-velocity distance guard is
     converted with the recording's px/mm. min blink duration = 30 ms (Table 2; the original passed the 15 ms width in
     samples to _merge_blinks).
  C6 Onset at low frame rate: the onset is at the latest one sample before the fastest-closing sample (see the code).
  C7 Min amplitude 15 % of fully open instead of 10 % (set by the caller, b3_detect.py MIN_AMP): the open-state lid row of
     this signal toggles by ~11 % of the aperture (lash line vs border), measured on BN.
  C5 Data loss. Step 1 interpolates gaps < 40 ms; longer gaps (no-image / no-eye frames) split the signal and each valid
     segment is detected separately (the original would propagate NaN through the filter)."""
import numpy as np
from scipy import stats
from scipy.signal import savgol_filter, find_peaks
from scipy.ndimage import median_filter


def nearest_odd_integer(x):
    return int(2 * np.floor(x / 2) + 1)


def interpolate_nans(t, y, gap_dur=np.inf):
    """preprocessing.interpolate_nans (verbatim logic): fill NaN islands shorter than gap_dur (ms) linearly."""
    y = y.copy(); d = np.isnan(y)
    if not np.any(d): return y
    d = np.diff(np.concatenate((np.array([0]), d * 1, np.array([0]))))
    onsets = np.where(d == 1)[0]; offsets = np.where(d == -1)[0]
    if np.any(offsets >= len(y)):
        idx = np.where(offsets >= len(y))[0][0]; offsets[idx] = offsets[idx] - 1
    dur = t[offsets] - t[onsets]
    for i, on in enumerate(onsets):
        if dur[i] > gap_dur: y[onsets[i]:offsets[i]] = -1000
    nans = np.isnan(y); x = lambda z: z.nonzero()[0]
    if (~nans).sum() >= 2: y[nans] = np.interp(x(nans), x(~nans), y[~nans])
    y[y == -1000] = np.nan
    return y


def merge_blinks(blink_onsets, blink_offsets, min_dur, min_separation, additional_params=[]):
    """BlinkDetector._merge_blinks (verbatim logic): merge blinks closer than min_separation, drop those shorter than min_dur."""
    new_onsets, new_offsets, new_parameters = [], [], []; change_onset = True
    for i, onset in enumerate(blink_onsets):
        if change_onset: temp_onset = blink_onsets[i]
        if i < len(blink_onsets) - 1:
            if (blink_onsets[i + 1] - blink_offsets[i]) < min_separation:
                change_onset = False
            else:
                change_onset = True
                if (blink_offsets[i] - temp_onset) < min_dur: continue
                new_onsets.append(temp_onset); new_offsets.append(blink_offsets[i])
                if len(additional_params) > 0: new_parameters.append(additional_params[i, :])
        else:
            if (blink_offsets[i] - temp_onset) < min_dur: continue
            new_onsets.append(temp_onset); new_offsets.append(blink_offsets[i])
            if len(additional_params) > 0: new_parameters.append(additional_params[i, :])
    out = []
    for i in range(len(new_onsets)):
        dur = new_offsets[i] - new_onsets[i]
        out.append([new_onsets[i], new_offsets[i], dur] + (list(new_parameters[i]) if len(additional_params) > 0 else []))
    return out


COLS = ['onset', 'offset', 'duration', 'time_peak', 'openness_at_onset', 'openness_at_offset', 'openness_at_peak',
        'time_peak_opening_velocity', 'time_peak_closing_velocity', 'peak_opening_velocity', 'peak_closing_velocity',
        'opening_amplitude', 'closing_amplitude']


def blink_detector_eo(t, eo, Fs, px_per_mm, gap_dur=40, filter_length=25, width_of_blink=15, min_separation=100,
                      min_amplitude=0.1, min_blink_dur=30, fully_open_window_s=60.0, T_vel=None, fully_open=None):
    """BlinkDetector.blink_detector_eo on ONE valid segment (t ms, eo px). Returns (list of rows in COLS order, velocity px/s,
    filtered eo, T_vel). Settings = Table 2 defaults."""
    ms_to_sample = Fs / 1000; sample_to_ms = 1000 / Fs
    # CHANGED C2: running 60-s median instead of one per-trial median
    w = nearest_odd_integer(fully_open_window_s * Fs)
    if fully_open is not None: fully_open_run = fully_open
    else: fully_open_run = median_filter(np.nan_to_num(eo, nan=np.nanmedian(eo)), size=min(w, nearest_odd_integer(len(eo)) if len(eo) > 2 else 1), mode='nearest')
    distance_between_blinks = 1
    width_of_blink = width_of_blink * ms_to_sample
    filter_length = max(3, nearest_odd_integer(filter_length * ms_to_sample))          # CHANGED C1
    eo = interpolate_nans(t, eo, gap_dur=int(gap_dur))
    eo_f = savgol_filter(eo, filter_length, 2, mode='nearest')
    v = savgol_filter(eo, filter_length, 2, deriv=1, mode='nearest') * Fs
    if T_vel is None:                                                                    # CHANGED C3 (floor; may be given)
        T_vel = max(stats.median_abs_deviation(v, nan_policy='omit') * 3, 8.0 * Fs)
    inv = (eo_f - np.nanmax(eo_f)) * -1
    peaks, properties = find_peaks(inv, height=None, distance=distance_between_blinks, width=width_of_blink)
    idx = properties['prominences'] > min_amplitude * fully_open_run[peaks]              # CHANGED C2 (per peak)
    peaks = peaks[idx]
    for key in properties.keys(): properties[key] = properties[key][idx]
    rows = []
    for i, peak_idx in enumerate(peaks):
        width = properties['widths'][i]
        hi = int(min(peak_idx + max(width, 1), len(v)))
        peak_right_idx = np.nanargmax(v[peak_idx:hi]) if hi > peak_idx else 0
        idx_max_opening_vel = int(peak_idx + peak_right_idx); time_max_opening_vel = t[idx_max_opening_vel]
        opening_velocity = np.nanmax(v[peak_idx:hi]) if hi > peak_idx else np.nan
        lo = np.max([0, int(peak_idx - width)])
        if lo >= peak_idx: continue
        peak_left_idx = width - np.nanargmin(v[lo:peak_idx]) + 1
        peak_left_idx = np.nanmax([peak_left_idx, 0])
        idx_max_closing_vel = int(np.clip(peak_idx - peak_left_idx + 1, 0, len(v) - 1)); time_max_closing_vel = t[idx_max_closing_vel]
        closing_velocity = np.nanmin(v[lo:peak_idx])
        temp = v[idx_max_opening_vel:]
        offset = np.where(temp <= (T_vel / 3))[0][0] if np.any(temp <= (T_vel / 3)) else len(temp)
        if np.any(np.isnan(temp)): offset = np.min([offset, np.where(np.isnan(temp))[0][0]])
        offset_idx = int(np.clip(idx_max_opening_vel + offset - 1, 0, len(v) - 1))
        temp = np.flip(v[:idx_max_closing_vel])
        onset = np.where(temp >= -T_vel)[0][0] if np.any(temp >= -T_vel) else 0
        if np.any(np.isnan(temp)): onset = np.min([onset, np.where(np.isnan(temp))[0][0]])
        onset_idx = int(idx_max_closing_vel - onset)
        # CHANGED C6: at 30/60 fps a blink can close within one frame interval, so the backward search can stop ON the
        # fastest-closing sample and the 10 ms onset-to-peak-velocity guard below rejects a clear blink (BN L Scratch f48469:
        # v of the previous sample -658 vs -T_vel -660 px/s). The onset is at the latest the sample before it.
        onset_idx = min(onset_idx, max(0, idx_max_closing_vel - 1))
        openness_at_onset = eo_f[onset_idx]; openness_at_offset = eo_f[offset_idx]; openness_at_peak = eo_f[peak_idx]
        closing_amplitude = np.abs(openness_at_onset - openness_at_peak); opening_amplitude = np.abs(openness_at_offset - openness_at_peak)
        distance_onset_peak_vel = np.abs(eo_f[onset_idx] - eo_f[idx_max_closing_vel])
        timediff_onset_peak_vel = np.abs(onset_idx - idx_max_closing_vel) * sample_to_ms
        # CHANGED C4: 0.1 mm in px. (The 10 ms guard is kept; at 30/60 fps one sample is already 33/17 ms.)
        if (distance_onset_peak_vel < 0.1 * px_per_mm) or (timediff_onset_peak_vel < 10): continue
        if np.min([opening_velocity, np.abs(closing_velocity)]) < (T_vel * 2): continue
        rows.append([t[onset_idx], t[offset_idx], t[offset_idx] - t[onset_idx], t[peak_idx], openness_at_onset, openness_at_offset,
                     openness_at_peak, time_max_opening_vel, time_max_closing_vel, opening_velocity, closing_velocity,
                     opening_amplitude, closing_amplitude])
    if len(rows) == 0: return [], v, eo_f, T_vel
    bt = np.array(rows)
    bp = merge_blinks(bt[:, 0], bt[:, 1], min_blink_dur, min_separation, additional_params=bt[:, 3:])   # CHANGED C4: 30 ms
    for r in bp:
        if r[6] < 0: r[6] = 0                                                            # openness_at_peak < 0 -> 0 (original)
    return bp, v, eo_f, T_vel
