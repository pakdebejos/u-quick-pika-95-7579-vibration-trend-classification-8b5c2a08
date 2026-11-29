#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (variant C).

Rolling-baseline / sustained-elevation detector on log amplitudes.
Pipeline: log transform -> inactive-floor separation (largest log gap in
a tight low cluster at a genuinely low floor level) -> median filter
(window 5, kills isolated glitches) -> rules A/B on active readings ->
robust baseline + residual noise scale -> rolling trimmed-mean baseline
(window 13, stable across recurring operating levels) -> earliest
sustained run of the rolling baseline above baseline+threshold ->
onset by extrapolating the transition ramp back to the baseline ->
classify post-onset shape (rising slope -> sustained_rise; mostly
recovered from peak -> spike; else step) -> dedicated short-bump spike
path -> rule C tail check -> no_change. Pure standard library,
deterministic, O(n log n).
"""
import json
import math
import os
import statistics

MIN_SHIFT = 0.15      # minimum log median shift for a confirmed change
SIGMA_FLOOR = 0.03    # floor on the robust noise scale
DEBUG = os.environ.get("MAKEFUN_DEBUG", "") == "1"


def log(*a):
    if DEBUG:
        print(*a)


def med(xs):
    return statistics.median(xs)


def mad_sigma(xs, center):
    devs = sorted(abs(x - center) for x in xs)
    n = len(devs)
    m = devs[n // 2] if n % 2 == 1 else 0.5 * (devs[n // 2 - 1] + devs[n // 2])
    return 1.4826 * m


def percentile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def median_filter(vals, w=5):
    n = len(vals)
    half = w // 2
    out = [0.0] * n
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        seg = sorted(vals[lo:hi])
        m = len(seg)
        out[i] = seg[m // 2] if m % 2 == 1 else 0.5 * (seg[m // 2 - 1] + seg[m // 2])
    return out


def rolling_trimmed_mean(vals, w=13, trim=0.25):
    """Rolling baseline: trimmed mean over a window of readings.

    A median would flip between two recurring operating levels with the
    window parity; a trimmed mean stays near the mixture level while
    still discarding glitches and heavy-tail outliers at the edges."""
    n = len(vals)
    half = w // 2
    out = [0.0] * n
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        seg = sorted(vals[lo:hi])
        m = len(seg)
        k = int(m * trim)
        core = seg[k:m - k] if m - 2 * k > 0 else seg
        out[i] = sum(core) / len(core)
    return out


def find_floor(lv, ts):
    """Log threshold separating inactive floor readings, or None.

    The floor is a tight low cluster split from the active levels by a
    clear log gap, at a genuinely low floor level. It must be surrounded
    in time by higher readings, span most of the series, or form one
    contiguous block at an end. A low cluster at a higher level may be a
    real pre-change baseline, not the floor.
    """
    n = len(lv)
    if n < 8:
        return None
    s = sorted(lv)
    overall_med = med(s)
    total_span = ts[-1] - ts[0]
    best = None  # (gap, threshold)
    min_low = max(3, (3 * n + 99) // 100)
    for i in range(n - 1):
        gap = s[i + 1] - s[i]
        if gap < 0.35:
            continue
        low_n = i + 1
        if low_n < min_low:
            continue
        # a floor may dominate the series (a rule-B case has few active
        # readings); allow a large low fraction only on a very clear gap
        cap = int(0.9 * n) if gap >= 1.5 else int(0.7 * n)
        if low_n > cap:
            continue
        low = s[:low_n]
        low_med = med(low)
        if overall_med - low_med < 0.8:
            continue
        # the floor level itself is genuinely low (active baselines sit
        # well above it); this also stops a low active operating level
        # from being mistaken for the floor
        if math.exp(low_med) > 0.15:
            continue
        if mad_sigma(low, low_med) > 0.4:
            continue
        thr = 0.5 * (s[i] + s[i + 1])
        low_t = [ts[k] for k in range(n) if lv[k] < thr]
        high_t = [ts[k] for k in range(n) if lv[k] >= thr]
        if not low_t or not high_t:
            continue
        surrounded = min(high_t) < min(low_t) and max(high_t) > max(low_t)
        wide = (max(low_t) - min(low_t)) >= 0.5 * total_span
        # one contiguous block at an end: no high reading inside the
        # low block's time span, and the low level is a true floor value
        block = False
        if math.exp(low_med) <= 0.12:
            lo_t, hi_t = min(low_t), max(low_t)
            if not any(lo_t < t < hi_t for t in high_t):
                block = True
        # a wide low cluster is a floor when the gap is large, or when
        # its level is a genuinely low floor value (active baselines
        # sit well above it); a small-gap wide cluster at a higher level
        # may be a real pre-change baseline instead
        wide_ok = wide and (gap >= 1.5 or math.exp(low_med) <= 0.12)
        if not (surrounded or wide_ok or block):
            continue
        if best is None or gap > best[0]:
            best = (gap, thr)
    return best[1] if best else None


def extrapolate_onset(ta, r, i, j, base, shift):
    """Onset by extrapolating the transition ramp back to the baseline.

    Fit a line to the rolling baseline over the steep part of the rise
    (between base+0.25*shift and base+0.6*shift) and return where that
    line crosses the baseline itself. A level threshold alone cannot
    place the start of a gradual rise (the early ramp sits inside the
    baseline noise band), but the ramp's slope extrapolates back to it.
    The fit is done in log space and in linear space and the later
    crossing is taken: a rise that is linear in value is concave in log
    space (its log fit extrapolates early) while an accelerating rise is
    convex in value (its linear fit extrapolates early), so the later
    of the two hedges both shapes. Returns None when the transition is
    too abrupt to fit (under 3 points in the band)."""
    lo = base + 0.25 * shift
    hi = base + 0.6 * shift
    xs, ys = [], []
    for k in range(i, j):
        if lo < r[k] < hi:
            xs.append(ta[k])
            ys.append(r[k])
    if len(xs) < 3:
        return None
    target_log = base
    target_lin = math.exp(target_log)
    cross = []
    for vals, target in ((ys, target_log),
                         ([math.exp(y) for y in ys], target_lin)):
        mx = sum(xs) / len(xs)
        my = sum(vals) / len(vals)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, vals))
        den = sum((x - mx) ** 2 for x in xs)
        if den <= 0:
            continue
        slope = num / den
        if slope <= 0:
            continue
        cross.append(mx + (target - my) / slope)
    if not cross:
        return None
    return max(cross)


def abrupt_onset(ta, la, i, na):
    """Onset of an abrupt step: the index near the run start whose
    6-reading post-window median most exceeds its 6-reading pre-window
    median (even windows, so alternating operating levels give their
    stable mixture level on both sides instead of a parity flip).
    Returns the midpoint between the last pre-step and first post-step
    reading, or None when no clear local jump exists."""
    best = None  # (diff, k)
    lo = i - 6
    if lo < 6:
        lo = 6
    hi = i + 25
    if hi > na - 6:
        hi = na - 6
    for k in range(lo, hi + 1):
        pre = med(la[k - 6:k])
        post = med(la[k:k + 6])
        d = post - pre
        if best is None or d > best[0]:
            best = (d, k)
    if best is None or best[0] < 0.15:
        return None
    k = best[1]
    return 0.5 * (ta[k - 1] + ta[k]) if k > 0 else ta[0]


def first_above(ta, r, i, j, thr):
    """First index in [i, j) whose rolling median exceeds thr."""
    for k in range(i, j):
        if r[k] > thr:
            return k
    return j - 1 if j > i else i


def walk_back_r(ta, r, i, thr, cap=30):
    """Onset from the rolling median: midpoint between the last index at
    or below the onset threshold and the first above it, walking back
    from index i. One dip is tolerated; two in a row stop the walk."""
    j = i
    dips = 0
    k = i - 1
    steps = 0
    while k >= 0 and steps < cap:
        steps += 1
        if r[k] > thr:
            j = k
            dips = 0
        else:
            dips += 1
            if dips >= 2:
                break
        k -= 1
    if j <= 0:
        return ta[0], j
    return 0.5 * (ta[j - 1] + ta[j]), j


def post_slope(ta, r, j):
    """Least-squares slope (log/day) of time-binned medians of the
    rolling baseline over the post-onset period after discarding the
    first quarter of its time span (settling / ramp). The rolling
    baseline (not the per-reading values) is used so that alternating
    operating levels do not fake a slope through bin parity. Returns
    (slope, span_days)."""
    n = len(ta)
    if n - j < 8:
        return 0.0, 0.0
    t0, t1 = ta[j], ta[-1]
    span = t1 - t0
    if span <= 0:
        return 0.0, 0.0
    cut = t0 + 0.25 * span
    bins = {}
    for k in range(j, n):
        if ta[k] < cut:
            continue
        b = int((ta[k] - cut) / max(span * 0.75 / 8.0, 1e-9))
        bins.setdefault(b, []).append(r[k])
    xs, ys = [], []
    for b in sorted(bins):
        xs.append(cut + (b + 0.5) * span * 0.75 / 8.0)
        ys.append(med(bins[b]))
    if len(xs) < 3:
        return 0.0, span
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0, span
    return num / den, span * 0.75


def classify_post(ta, f, r, j, base):
    """sustained_rise / step_stable / spike_recovery from post-onset shape."""
    post = f[j:]
    m = len(post)
    third = max(3, m // 3)
    late = med(post[-third:])
    peak = percentile(post, 0.90)
    log("  post: peak=%.3f late=%.3f base=%.3f" % (peak, late, base))
    # spike: peaked well above baseline, then recovered most of the way
    if peak - late >= 0.25 and late - base <= 0.60 * (peak - base):
        return "spike_recovery"
    slope, span = post_slope(ta, r, j)
    log("  post slope=%.4f/day over %.1fd -> %.3f" % (slope, span, slope * span))
    if slope > 0 and slope * span >= 0.15:
        return "sustained_rise"
    return "step_stable"


def find_spike(ta, f, r, glitch, base, sig, sig_r, na):
    """Short-bump spike: multi-reading elevation that later recovers.
    Returns (onset, j) or None."""
    n = len(f)
    if sig < SIGMA_FLOOR:
        sig = SIGMA_FLOOR
    thr = base + max(0.15, 3.0 * sig)
    i = 0
    while i < n:
        if f[i] > thr:
            j = i
            while j < n and f[j] > thr:
                j += 1
            run = j - i
            if run >= 3 and ta[j - 1] - ta[i] >= 1.0:
                # confirmed-change preconditions on the bump start
                if i >= 6 and ta[i - 1] - ta[0] >= 10.0:
                    peak = max(f[i:j])
                    if peak - base >= 0.25:
                        # recovery: >=5 non-glitch readings after the bump
                        # spanning >=5d, median close to baseline
                        after = [f[k] for k in range(j, n) if not glitch[k]]
                        after_t = [ta[k] for k in range(j, n) if not glitch[k]]
                        if (len(after) >= 5 and after_t
                                and after_t[-1] - after_t[0] >= 5.0
                                and n - i >= 7 and ta[-1] - ta[i] >= 14.0):
                            late = med(after)
                            if late - base <= 0.45 * (peak - base):
                                thr_on = base + max(0.15 * (peak - base),
                                                    sig_r)
                                onset, jj = walk_back_r(ta, r, i, thr_on)
                                return onset, jj
            i = j
        else:
            i += 1
    return None


def rule_c(ta, la, f, glitch, base, sig):
    """Rule C: 2-5 elevated active readings only at the very end, with
    the window from the midpoint between the last pre-departure active
    timestamp and the first elevated tail timestamp to the last active
    timestamp under 7 days. Elevation and decay are judged on the raw
    active log values (the median filter smears a decaying tail
    forward, which would hide that it is a transient)."""
    n = len(f)
    if sig < SIGMA_FLOOR:
        sig = SIGMA_FLOOR
    thr = base + max(0.2, 3.0 * sig)
    j = None
    for i in range(n - 1, -1, -1):
        if f[i] <= thr:
            j = i
            break
    if j is None:
        return False
    tail = list(range(j + 1, n))
    if not tail:
        return False
    if med([la[k] for k in tail]) - base < 0.2:
        return False
    # a restart transient decays instead of holding its elevation, so
    # a tail whose second half sits clearly below its first half is
    # not a departure at all
    half = len(tail) // 2
    if half >= 1:
        first = med([la[k] for k in tail[:half]])
        second = med([la[k] for k in tail[half:]])
        if second < first - 0.15:
            return False
    cnt = sum(1 for k in tail if la[k] > thr and not glitch[k])
    if cnt < 2 or cnt > 5:
        return False
    window = ta[-1] - 0.5 * (ta[j] + ta[tail[0]])
    log("  rule C: tail=%d window=%.2f" % (cnt, window))
    return window < 7.0


def classify(ts, vs):
    n = len(ts)
    lv = [math.log(v) for v in vs]

    # a whole series sitting at floor level has no active readings at all
    if med(vs) <= 0.08:
        return "insufficient_data", None

    # --- 1. separate inactive floor readings -------------------------------
    thr = find_floor(lv, ts)
    if thr is None:
        active_idx = list(range(n))
    else:
        active_idx = [k for k in range(n) if lv[k] >= thr]
    ta = [ts[k] for k in active_idx]
    la = [lv[k] for k in active_idx]
    na = len(ta)
    log("floor thr=%s na=%d span=%.1f" % (
        ("%.3f" % thr) if thr is not None else None, na,
        ta[-1] - ta[0] if na else 0.0))

    # --- 2. rules A / B (raw active timestamps, glitches included) ---------
    if na < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    # --- 3. de-glitch via median filter ------------------------------------
    f = median_filter(la, 5)
    glitch = [abs(la[k] - f[k]) > 0.6 for k in range(na)]

    # --- 4. baseline + noise scale ------------------------------------------
    # Baseline: the lower of the medians of the rolling baseline over
    # the first quarter and the first 40% of readings. The rolling
    # baseline (not the per-reading values) is used so that alternating
    # recurring operating levels give their stable mixture level instead
    # of whichever level the window parity favours; the longer window
    # dilutes a brief restart transient at the start, and taking the
    # lower guards against a transient inflating the baseline (which
    # would shrink real shifts).
    # Noise scale: the MAD of the residuals of the raw active log values
    # against the median filter. Unlike successive differences or an
    # early-portion MAD, residuals stay small when the series alternates
    # between recurring operating levels, and stay robust across steps.
    r = rolling_trimmed_mean(f, 13)
    k25 = min(20, max(8, na // 4))
    k40 = min(40, max(12, int(0.4 * na)))
    base = med(r[:k25])
    b40 = med(r[:k40])
    if b40 < base:
        base = b40
    resid = [la[k] - f[k] for k in range(na)]
    sig = mad_sigma(resid, med(resid))
    if sig < SIGMA_FLOOR:
        sig = SIGMA_FLOOR
    sig_r = 0.45 * sig  # rolling baseline (window 13) has a smaller scale
    log("base=%.3f sig=%.3f sig_r=%.3f k25=%d k40=%d" % (
        base, sig, sig_r, k25, k40))

    # --- 5. rolling baseline + sustained-elevation search -------------------
    thr_det = base + max(3.0 * sig_r, 0.12)
    log("thr_det=%.3f" % thr_det)
    i = 0
    while i < na:
        if r[i] > thr_det:
            # a sustained run: extend while the baseline stays above
            # the threshold, bridging brief dips (under 7 days) that
            # noise or a sparse patch leaves in the rolling baseline
            j = i
            last_above = i
            while j < na:
                if r[j] > thr_det:
                    last_above = j
                if ta[j] - ta[last_above] > 7.0:
                    break
                j += 1
            run_end = last_above + 1
            above = 0
            for k in range(i, run_end):
                if r[k] > thr_det:
                    above += 1
            j = run_end
            run = above
            log("  run at %d (t=%.1f) above=%d span=%.1f" % (
                i, ta[i], run, ta[run_end - 1] - ta[i] if run_end > i else 0.0))
            # four consecutive baseline crossings already imply a
            # sustained elevation: the 13-reading trimmed mean only
            # moves when most of its window is elevated
            if run >= 4:
                run_med = med(f[i:j])
                if run_med - base >= MIN_SHIFT:
                    shift = run_med - base
                    # If the data itself jumps (a single adjacent step
                    # of at least half the shift near the run start),
                    # the transition is abrupt: the rolling baseline's
                    # centred window smears it into a fake ramp, so do
                    # not extrapolate that smear -- take the midpoint
                    # of the first step across the mid-level instead.
                    # Otherwise extrapolate the real ramp back to base.
                    lo_k = i - 5
                    if lo_k < 0:
                        lo_k = 0
                    hi_k = i + 20
                    if hi_k > na - 1:
                        hi_k = na - 1
                    jump = 0.0
                    for k in range(lo_k, hi_k):
                        d = f[k + 1] - f[k]
                        if d > jump:
                            jump = d
                    if jump >= 0.5 * shift:
                        onset = abrupt_onset(ta, la, i, na)
                    else:
                        onset = extrapolate_onset(ta, r, i, j, base, shift)
                    span_all = ta[-1] - ta[0]
                    if onset is None or onset < ta[i] - 0.3 * span_all \
                            or onset > ta[i] + 0.3 * span_all:
                        a = first_above(ta, r, i, j, base + 0.5 * shift)
                        onset = ta[a] if a <= 0 else 0.5 * (ta[a - 1] + ta[a])
                    # index of the first reading at/after the onset,
                    # for the confirmed-change preconditions
                    def onset_index(on):
                        jj = i
                        while jj < na and ta[jj] < on:
                            jj += 1
                        return na - 1 if jj >= na else jj

                    def preconditions_ok(c):
                        return (c >= 6 and ta[c - 1] - ta[0] >= 10.0
                                and na - c >= 7 and ta[-1] - ta[c] >= 14.0)

                    jj = onset_index(onset)
                    # confirmed-change preconditions, on the onset
                    # index. If the extrapolated onset lands too early
                    # for the post-onset span, retry with the midpoint
                    # of the first step across the mid-level, which
                    # sits later; fall back to the run start if both
                    # overshot
                    cand = None
                    if preconditions_ok(jj):
                        cand = jj
                    else:
                        a = first_above(ta, r, i, j, base + 0.5 * shift)
                        onset2 = (ta[a] if a <= 0
                                  else 0.5 * (ta[a - 1] + ta[a]))
                        jj2 = onset_index(onset2)
                        if preconditions_ok(jj2):
                            onset, jj, cand = onset2, jj2, jj2
                        elif preconditions_ok(i):
                            cand = i
                    if cand is not None:
                        if cand != jj:
                            onset = ta[cand]
                        log("  ACCEPT run onset=%.2f jj=%d" % (onset, cand))
                        label = classify_post(ta, f, r, cand, base)
                        return label, onset
                    log("  reject run: pre/post preconditions fail")
                else:
                    log("  reject run: shift %.3f < %.2f" % (
                        run_med - base, MIN_SHIFT))
            i = j
        else:
            i += 1

    # --- 6. dedicated short-bump spike path ---------------------------------
    spike = find_spike(ta, f, r, glitch, base, sig, sig_r, na)
    if spike is not None:
        onset, jj = spike
        log("  spike onset=%.2f" % onset)
        return "spike_recovery", onset

    # --- 7. rule C -----------------------------------------------------------
    if rule_c(ta, la, f, glitch, base, sig):
        return "insufficient_data", None

    return "no_change", None


def solve_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ts = [float(t) for t in data["timestamps"]]
    vs = [float(v) for v in data["values"]]
    label, onset = classify(ts, vs)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = 0.5 * (ts[0] + ts[-1])
        if onset < ts[0]:
            onset = ts[0]
        if onset > ts[-1]:
            onset = ts[-1]
        onset = round(float(onset), 4)
    else:
        onset = None
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        solve_file(os.path.join(in_dir, name),
                   os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
