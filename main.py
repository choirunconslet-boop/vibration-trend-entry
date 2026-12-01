"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to MAKEFUN_OUTPUT_DIR (default /output).

Method (all in log space, standard library only):
  1. Drop inactive floor readings: the low cluster separated from the
     active readings by the largest log-gap in the sorted values.
  2. Drop isolated single-reading glitches (deviate from both neighbours).
  3. Rules A/B: <15 active readings or <14 days of active span ->
     insufficient_data.
  4. A windowed-median level curve L(t). Baseline = 75th percentile of
     L over the first quarter of the span; end level = median of L over
     the last fifth; peak = max of L.
  5. Persistent change (end well above baseline and near the peak):
     step_stable vs sustained_rise by whether the level keeps climbing
     after onset. Onset = last time the level sat at baseline before the
     final departure (midpoint crossing).
  6. Otherwise a bump that peaks and recovers -> spike_recovery.
  7. Otherwise a level shift that ends below its peak -> step_stable.
  8. Otherwise a departure only in the last few readings -> rule C,
     insufficient_data; else no_change.
"""

import bisect
import json
import math
import os
import statistics
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

LOG15 = math.log(1.5)
LOG110 = math.log(1.10)


def median(xs):
    return statistics.median(xs)


def pct(xs, p):
    s = sorted(xs)
    return s[min(len(s) - 1, int(p * len(s)))]


def floor_split(ts, vs):
    """Split off inactive floor readings. The floor cluster sits far below
    the active readings in log space; try the log-gaps from largest down
    and take the first that (a) is a real gap, (b) has the low group's
    median far below the high group's median, and (c) reappears after
    active readings (a step's low level never comes back once the high
    level starts). A lone high glitch, or a step to a higher plateau,
    must not be mistaken for the floor."""
    sv = sorted(vs)
    gaps = []
    for i in range(len(sv) - 1):
        gaps.append((math.log(sv[i + 1] / sv[i]), i))
    gaps.sort(reverse=True)
    n = len(sv)
    # time-ordered readings, sorted once: the reappearance test below
    # runs per gap and must not re-sort the whole series each time
    ordered = sorted((t, v) for t, v in zip(ts, vs))
    for gap, i in gaps:
        if gap <= LOG15:
            break
        lo = sv[:i + 1]
        hi = sv[i + 1:]
        # A lone high glitch leaves a one-reading high group whose
        # median is barely above the low group's: demand either several
        # high readings or a very large low/high ratio.
        if len(hi) >= 3 or median(lo) < 0.1 * median(hi):
            if median(lo) < 0.3 * median(hi):
                # A step's low level never comes back once the high
                # level starts; a floor's readings reappear after active
                # readings. Only split when at least 4 low readings
                # occur after the first high reading (a stray high
                # reading among floor readings must not hide them).
                cut = sv[i]
                seen_high = False
                after = 0
                for _, v in ordered:
                    if v > cut:
                        seen_high = True
                    elif seen_high:
                        after += 1
                if after < 4:
                    continue  # low level never returns: a step, not floor
                kept = [(t, v) for t, v in zip(ts, vs) if v > cut]
                return kept, n - len(kept)
    return list(zip(ts, vs)), 0


def deglitch(pts):
    """Drop isolated single readings that deviate from both neighbours."""
    y = [p[1] for p in pts]
    n = len(y)
    out = []
    for i in range(n):
        left = [y[j] for j in range(max(0, i - 3), i)]
        right = [y[j] for j in range(i + 1, min(n, i + 4))]
        if left and right:
            lm = median(left)
            rm = median(right)
            med = median(left + right)
            if abs(y[i] - med) > 0.7 and abs(lm - rm) < 0.35:
                continue
        out.append(pts[i])
    return out


def level_at(ts, ys, t, halfwin=5.0):
    """Median of log values within +-halfwin days of t (min 5 readings)."""
    a = bisect.bisect_left(ts, t - halfwin)
    b = bisect.bisect_right(ts, t + halfwin)
    seg = ys[a:b]
    if len(seg) < 5:
        i = bisect.bisect_left(ts, t)
        a = max(0, i - 5)
        b = min(len(ys), i + 6)
        seg = ys[a:b]
    return median(seg)


def level_curve(pts, step=1):
    """Level curve sampled at every `step`-th reading: [(t, L)]."""
    ts = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [(ts[i], level_at(ts, ys, ts[i])) for i in range(0, len(pts), step)]


def best_split_const(pts):
    """Best two-constant split (by SSE in log space); returns split time."""
    y = [p[1] for p in pts]
    n = len(y)
    if n < 13:
        return None
    s = [0.0]
    s2 = [0.0]
    for v in y:
        s.append(s[-1] + v)
        s2.append(s2[-1] + v * v)

    def sse(a, b):
        m = b - a
        if m <= 0:
            return 0.0
        ss = s[b] - s[a]
        ss2 = s2[b] - s2[a]
        return ss2 - ss * ss / m

    best_e = float("inf")
    best_k = None
    for k in range(6, n - 6):
        e = sse(0, k) + sse(k, n)
        if e < best_e:
            best_e = e
            best_k = k
    return pts[best_k][0] if best_k is not None else None


def rollmed3(pts):
    """3-reading rolling median of log values (kills single dips, no
    time smear)."""
    y = [p[1] for p in pts]
    n = len(y)
    return [(pts[i][0], median(y[max(0, i - 1):min(n, i + 2)]))
            for i in range(n)]


def onset_last_return(series, b0, peak, t_peak, t_from=None):
    """Onset = first reading after the level last sat at baseline before
    the level reached the geometric midpoint between baseline and peak.
    `series` is the lightly smoothed (3-reading median) log series, so a
    transition is not smeared backwards the way a time window would.
    The midpoint crossing is searched from `t_from` (the change-point
    split) so an early transient that also crosses the midpoint cannot
    pull the onset back to the start of the series."""
    mid_log = 0.5 * (b0 + peak)
    t_mid = None
    for t, v in series:
        if t_from is not None and t < t_from:
            continue
        if v >= mid_log:
            t_mid = t
            break
    if t_mid is None:
        for t, v in series:
            if v >= mid_log:
                t_mid = t
                break
    if t_mid is None:
        t_mid = t_peak
    # A return to baseline counts only when the level stays at baseline
    # for a while (a cycle trough dipping below the threshold for a
    # reading or two during the early rise is not a return). A single
    # reading above the threshold flanked by baseline readings is a
    # noise blip, not the departure: it does not break a below-run.
    # And a short bump above the threshold (a couple of readings) does
    # not end the baseline either: the level returns to baseline after
    # it. Only a sustained departure -- at least 3 readings spanning at
    # least 2 days and peaking >0.20 log above the threshold -- makes a
    # later dip a trough during the change rather than a return.
    thr = b0 + LOG110
    seg = [(t, v) for t, v in series if t <= t_mid]
    below = []
    for i, (t, v) in enumerate(seg):
        if v <= thr:
            below.append(True)
        elif (0 < i < len(seg) - 1 and seg[i - 1][1] <= thr
                and seg[i + 1][1] <= thr):
            below.append(True)  # blip: flanked by baseline readings
        else:
            below.append(False)
    last_base = None
    run_start = None
    run_last = None
    run_len = 0
    above_start = None
    above_len = 0
    above_max = None
    departed = False
    after_bump = False

    def _qualifies(t_end):
        # a below-run is a return when it is sustained, or when it
        # follows a mere bump; a long run after a real departure is a
        # return only if it lasts long enough to be a transient, not a
        # cycle trough
        if run_len >= 8 or (run_len >= 2 and t_end - run_start >= 1.0) \
                or after_bump:
            return (not departed
                    or (run_len >= 8 and t_end - run_start >= 5.0))
        return False

    for i, (t, v) in enumerate(seg):
        if below[i]:
            if above_start is not None:
                if (above_len >= 3 and t - above_start >= 2.0
                        and above_max - thr > 0.20):
                    departed = True
                elif above_len >= 1:
                    after_bump = True
                above_start = None
                above_len = 0
                above_max = None
            if run_start is None:
                run_start = t
            if v <= thr:
                run_last = t
            run_len += 1
        else:
            if above_start is None:
                above_start = t
            above_len += 1
            above_max = v if above_max is None else max(above_max, v)
            if run_start is not None:
                if _qualifies(t):
                    last_base = run_last
                run_start = None
                run_last = None
                run_len = 0
                after_bump = False
    if run_start is not None and _qualifies(t_mid):
        last_base = run_last
    if last_base is None:
        return t_mid
    for t, v in series:
        if t > last_base:
            return t
    return last_base


def classify(ts, vs):
    kept, _ = floor_split(ts, vs)
    # Rules A/B use active readings (floor removed, glitches kept).
    active = kept
    n_active = len(active)
    if n_active == 0:
        return "insufficient_data", None
    span = active[-1][0] - active[0][0]
    if n_active < 15 or span < 14.0:
        return "insufficient_data", None

    pts = [(t, math.log(v)) for t, v in active]
    clean = deglitch(pts)
    if len(clean) < 15:
        return "insufficient_data", None

    # Level curve, subsampled for speed on very long series.
    step = 1 if len(clean) <= 2000 else max(1, len(clean) // 1500)
    curve = level_curve(clean, step)
    t0 = clean[0][0]
    t1 = clean[-1][0]
    total_span = t1 - t0

    # Baseline: 75th percentile of the level over the first quarter of
    # the span (the upper operating level when the series cycles between
    # levels); if the best two-constant split falls early, use the
    # pre-split stretch instead.
    split_t = best_split_const(clean)
    if split_t is not None and split_t < t0 + 0.25 * total_span:
        early = [l for t, l in curve if t < split_t - 2.0]
        b0 = pct(early, 0.75) if len(early) >= 3 else pct(
            [l for _, l in curve[:6]], 0.65)
    else:
        early = [l for t, l in curve if t <= t0 + 0.25 * total_span]
        b0 = pct(early, 0.75) if early else curve[0][1]

    late = [l for t, l in curve if t >= t1 - 0.20 * total_span]
    end_level = median(late) if late else curve[-1][1]
    series = rollmed3(clean)
    # Raw peak (3-reading median: a lone glitch cannot inflate it). A
    # short spike barely moves the +-5-day level curve, so spike hunting
    # below uses the lightly smoothed series; the level curve's peak is
    # used for the persistent test, where a brief overshoot must not
    # count as the post-change level.
    lpeak = max(l for _, l in curve)
    end_raw = median([v for t, v in series
                      if t >= t1 - 0.15 * total_span]) if series else end_level

    # Level change across the best two-constant split (robust to a brief
    # transient inflating the early level, unlike end-vs-baseline alone).
    split_diff = 0.0
    if split_t is not None:
        pre = [y for t, y in clean if t < split_t]
        post = [y for t, y in clean if t >= split_t]
        if pre and post:
            split_diff = median(post) - median(pre)

    def step_or_rise(seg, b0s, peak_s, t_peak_s, split_s):
        """step_stable vs sustained_rise for a segment, with its onset.
        Returns None when the post-onset group is too small or too short
        to be a confirmed change (fewer than 7 readings or under 14 days
        of span): such a tail departure is rule C territory, not a step."""
        ser = rollmed3(seg)
        onset = onset_last_return(ser, b0s, peak_s, t_peak_s, split_s)
        # The change must actually depart near the onset: the level must
        # reach the midpoint between baseline and peak with at least 7
        # readings spanning at least 14 days after it. A tail-only
        # departure (level jumps in the last few days) is rule C, not a
        # confirmed step/rise, however early the last-return onset lands
        # when the baseline drifts.
        mid_log = 0.5 * (b0s + peak_s)
        t_dep = None
        for i, (t, v) in enumerate(ser):
            if v >= mid_log:
                # the crossing may fall inside a data gap: the departure
                # is the last reading still below the midpoint, not the
                # first reading observed above it after the gap
                t_dep = ser[i - 1][0] if i > 0 else t
                break
        if t_dep is not None:
            dep_post = [t for t, _ in seg if t >= t_dep]
            if (len(dep_post) < 7
                    or dep_post[-1] - dep_post[0] < 14.0):
                return None
        # Does the level keep climbing after onset? Fit a log-linear
        # trend over the post-onset series: a step's plateau has ~zero
        # slope, a rise keeps a positive slope whatever its shape.
        post = [(t, v) for t, v in ser if t >= onset]
        label = "step_stable"
        if len(post) >= 5:
            mt = statistics.mean([t for t, _ in post])
            mv = statistics.mean([v for _, v in post])
            den = sum((t - mt) ** 2 for t, _ in post)
            slope = (sum((t - mt) * (v - mv) for t, v in post) / den
                     if den > 0 else 0.0)
            if slope * (seg[-1][0] - onset) > 0.25:
                label = "sustained_rise"
        if label == "sustained_rise" and len(post) >= 8:
            # Refine a slow rise's onset: the level crosses the 15%
            # threshold late when the rise starts slowly, but a
            # log-linear fit back to baseline recovers it -- only when
            # the rise is not decelerating (early slope at or below
            # late slope); for a decelerating rise the fit overshoots
            # early, so the last-return onset stands. The fit's crossing
            # is taken halfway to the last-return onset: the crossing
            # overshoots early for concave rises and late for convex
            # ones, and the midpoint of the two estimates is the most
            # robust single value.
            mid_t = onset + (seg[-1][0] - onset) / 2.0

            def _slope(ps):
                if len(ps) < 4:
                    return 0.0
                a = statistics.mean([t for t, _ in ps])
                b = statistics.mean([v for _, v in ps])
                d = sum((t - a) ** 2 for t, _ in ps)
                return (sum((t - a) * (v - b) for t, v in ps) / d
                        if d > 0 else 0.0)

            s_early = _slope([(t, v) for t, v in post if t <= mid_t])
            s_late = _slope([(t, v) for t, v in post if t > mid_t])
            if s_late > 1e-9:
                ratio = s_early / s_late
                # blend weight: full half-step for a log-linear or
                # accelerating rise, a quarter-step for a mildly
                # concave one (its crossing overshoots early), none for
                # a strongly decelerating rise (its last-return onset
                # already stands)
                w = 0.5 if ratio < 1.3 else (0.25 if ratio < 2.0 else 0.0)
                if w > 0.0:
                    mt = statistics.mean([t for t, _ in post])
                    mv = statistics.mean([v for _, v in post])
                    den = sum((t - mt) ** 2 for t, _ in post)
                    sl = (sum((t - mt) * (v - mv) for t, v in post) / den
                          if den > 0 else 0.0)
                    if sl > 1e-9:
                        inter = mv - sl * mt
                        cross = (b0s - inter) / sl
                        if onset - 30.0 <= cross < onset:
                            pre = [t for t, _ in seg if t < cross]
                            if len(pre) >= 6:
                                onset = (1.0 - w) * onset + w * cross
        # confirmation: at least 7 readings at/after onset spanning
        # at least 14 days, else the change is not confirmed
        post_seg = [t for t, _ in seg if t >= onset]
        if len(post_seg) < 7 or post_seg[-1] - post_seg[0] < 14.0:
            return None
        return label, onset

    # --- spike first: a run of elevated readings that peaks and recovers.
    # Runs of consecutive lightly-smoothed readings above baseline+0.15
    # (a weak spike's shoulders sit below +0.25; the peak and recovery
    # tests below are what keep noise bumps out).
    runs = []
    run = []
    for t, v in series:
        if v > b0 + 0.15:
            run.append((t, v))
        else:
            if run:
                runs.append(run)
            run = []
    if run:
        runs.append(run)
    for run in runs:
        rpeak = max(v for _, v in run)
        rt_peak = next(t for t, v in run if v == rpeak)
        if (rpeak - b0 > 0.30 and len(run) >= 3
                and (run[-1][0] - run[0][0] >= 1.5
                     or (len(run) >= 6 and run[-1][0] - run[0][0] >= 1.0))
                and rt_peak < t1 - 0.15 * total_span):
            after = [v for t, v in series if t >= run[-1][0] + 2.0]
            rec = median(after) if len(after) >= 4 else end_raw
            # the peak must stand well above the recovered level: a small
            # step's noisy readings can form a run, but they never peak
            # far above the level the series settles at
            if rec - b0 < 0.30 and rpeak - rec > 0.30:
                onset = onset_last_return(series, b0, rpeak, rt_peak,
                                          split_t)
                # confirmation gates: >=6 readings before onset spanning
                # >=10 days, and >=7 at/after onset spanning >=14 days
                pre = [t for t, _ in clean if t < onset]
                post = [t for t, _ in clean if t >= onset]
                if (len(pre) >= 6 and pre and onset - pre[0] >= 10.0
                        and len(post) >= 7
                        and post[-1] - post[0] >= 14.0):
                    # An earlier confirmed change wins over the spike:
                    # look for a persistent shift in the pre-spike segment.
                    seg = [(t, y) for t, y in clean if t < onset]
                    if len(seg) >= 13:
                        s_t = best_split_const(seg)
                        if s_t is not None:
                            sp = [y for t, y in seg if t < s_t]
                            sq = [y for t, y in seg if t >= s_t]
                            if sp and sq and median(sq) - median(sp) > 0.15:
                                seg_span = seg[-1][0] - seg[0][0]
                                lastm = median(
                                    [y for t, y in seg
                                     if t >= seg[-1][0] - 0.20 * seg_span])
                                if abs(lastm - median(sq)) < 0.12:
                                    scurve = level_curve(seg)
                                    searly = [l for t, l in scurve
                                            if t <= seg[0][0] + 0.25 * seg_span]
                                    sb0 = pct(searly, 0.75) if searly \
                                        else scurve[0][1]
                                    res = step_or_rise(
                                        seg, sb0, median(sq),
                                        next(t for t, y in seg
                                             if y == max(y for _, y in seg)),
                                        s_t)
                                    if res is not None:
                                        return res
                    return "spike_recovery", onset

    # --- persistent change: end well above baseline and near the peak ---
    if (end_level - b0 > 0.15 or split_diff > 0.15) and end_level - lpeak > -0.25:
        # the post-change level is the end level, not a transient peak
        t_peak_l = next(t for t, l in curve if l == lpeak)
        res = step_or_rise(clean, b0, end_raw, t_peak_l, split_t)
        if res is not None:
            return res

    # --- level shift that ends below its peak (overshoot / step+spike) ---
    if end_level - b0 > 0.15:
        t_peak_l = next(t for t, l in curve if l == lpeak)
        res = step_or_rise(clean, b0, end_raw, t_peak_l, split_t)
        if res is not None:
            return res

    # --- rule C: departure only in the last few readings ---
    # (on the lightly smoothed series: a 2-5 reading tail never moves
    # the +-5-day level curve). The departure is found by scanning back
    # from the end: the last time the level sat at least 30% below the
    # end level. A forward scan from baseline would mistake a slow
    # baseline drift for a departure.
    dep = None
    # the end level for this scan is the tail's peak, not its median: a
    # 2-5 reading tail never moves the median, so the median stays at
    # baseline and nothing would read as "below" it. Use indices, not
    # times: several readings can share one timestamp, and the order
    # among them is what separates the tail from the baseline.
    tail_peak = max(v for t, v in series if t >= t1 - 0.20 * total_span)
    below_idx = [i for i, (t, v) in enumerate(series)
                 if v <= tail_peak - math.log(1.3)]
    if below_idx:
        j = below_idx[-1] + 1
        if j < len(series):
            dep = series[j][0]
    if dep is not None:
        # elevated readings (glitches excluded) at/after dep
        elev = [t for t, y in clean if t >= dep and y > b0 + math.log(1.3)]
        if 2 <= len(elev) <= 5:
            # time calc on full active timestamps (glitches kept)
            pre_t = [t for t, _ in active if t < dep]
            first_elev = elev[0]
            if pre_t:
                mid = 0.5 * (pre_t[-1] + first_elev)
                if active[-1][0] - mid < 7.0:
                    return "insufficient_data", None
        # departure with too few / too short a post group: not confirmable
        # (but a single elevated reading is a glitch, not a departure)
        post = [t for t, _ in clean if t >= dep]
        if len(elev) >= 2 and (len(post) < 7
                               or (post and post[-1] - post[0] < 14.0)):
            return "insufficient_data", None

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        ts = data["timestamps"]
        vs = data["values"]
        try:
            label, onset = classify(ts, vs)
        except Exception:
            label, onset = "no_change", None
        if label not in ("sustained_rise", "step_stable", "spike_recovery"):
            onset = None
        if onset is not None:
            onset = min(max(onset, ts[0]), ts[-1])
            onset = round(float(onset), 4)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
