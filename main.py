#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation (make.fun bounty).

Reads each .in file (one JSON line: {"timestamps": [...], "values": [...]})
from MAKEFUN_INPUT_DIR (default /input) and writes the matching .out file
(one JSON line: {"label": ..., "onset_time": ...}) to MAKEFUN_OUTPUT_DIR
(default /output).

Method: separate low inactive (floor) readings from active ones by the
largest gap in log-value space; apply the insufficient-data rules A/B;
remove isolated glitches; search for a single upward departure with
piecewise models (step / sustained rise) and an excursion detector
(spike-with-recovery) on binned upper/lower level tracks; verify
candidates with robust segment medians on the raw readings; check the
tail-departure rule C; refine the onset on the raw readings. Pure
standard library, deterministic.
"""
import json
import math
import os
from bisect import bisect_left, bisect_right

TH = 0.14          # minimum genuine departure, in log units (~15%)
FLOOR_GAP = 1.3    # log gap that separates floor readings from active ones


def median(xs):
    s = sorted(xs)
    m = len(s)
    if m == 0:
        return 0.0
    return s[m // 2] if m % 2 else 0.5 * (s[m // 2 - 1] + s[m // 2])


def quantile_sorted(s, q):
    if not s:
        return 0.0
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def quantile(xs, q):
    return quantile_sorted(sorted(xs), q)


def solve(t, v):
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    y = [math.log(x) if x > 0 else -30.0 for x in v]

    # ---- floor / inactive separation (largest gap in sorted log values) ----
    ys = sorted(y)
    best_gap, best_k = 0.0, -1
    for k in range(n - 1):
        g = ys[k + 1] - ys[k]
        if g > best_gap:
            best_gap, best_k = g, k
    low = [False] * n
    if best_gap > FLOOR_GAP and best_k >= 0:
        thr = 0.5 * (ys[best_k] + ys[best_k + 1])
        low = [yi < thr for yi in y]
    inactive = [False] * n
    i = 0
    while i < n:
        if low[i]:
            j = i
            while j < n and low[j]:
                j += 1
            if j - i >= 2:  # sustained low stretch = inactive period
                for k in range(i, j):
                    inactive[k] = True
            i = j
        else:
            i += 1
    active = [i for i in range(n) if not inactive[i]]
    # ---- rules A and B ----
    if len(active) < 15:
        return "insufficient_data", None
    ta = [t[i] for i in active]
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    # ---- glitch removal (working set) ----
    ya = [y[i] for i in active]
    na = len(active)
    diffs = [abs(ya[i + 1] - ya[i]) for i in range(na - 1)]
    sig = 1.4826 * median(diffs) / math.sqrt(2.0) if diffs else 0.05
    sig = max(sig, 0.01)
    gthr = max(0.9, 6.0 * sig)
    glitch = [False] * na
    for i in range(na):
        if low[active[i]]:
            glitch[i] = True  # isolated low reading during active period
            continue
        neigh = [ya[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < na]
        if len(neigh) >= 2 and abs(ya[i] - median(neigh)) > gthr:
            glitch[i] = True
    W = [active[i] for i in range(na) if not glitch[i]]
    if len(W) < 15:
        W = active
    tw = [t[i] for i in W]
    yw = [y[i] for i in W]
    nw = len(W)

    # ---- binning into level tracks ----
    span = tw[-1] - tw[0]
    nbins = max(20, min(160, nw // 3)) if nw >= 60 else max(10, nw // 2)
    binw = span / nbins if span > 0 else 1.0
    bins = {}
    for tt, yy in zip(tw, yw):
        b = int((tt - tw[0]) / binw) if binw > 0 else 0
        bins.setdefault(b, []).append(yy)
    keys = sorted(bins)
    bt, bhi, blo, bw = [], [], [], []
    for b in keys:
        vals = sorted(bins[b])
        bt.append(tw[0] + (b + 0.5) * binw)
        bhi.append(quantile_sorted(vals, 0.75))
        blo.append(quantile_sorted(vals, 0.25))
        bw.append(float(len(vals)))
    m = len(bt)

    # confirmed-change constraints for a candidate onset time tau
    def pre_ok(tau):
        c = bisect_left(ta, tau)
        return c >= 6 and ta[c - 1] - ta[0] >= 10.0

    def post_ok(tau):
        c = bisect_left(ta, tau)
        return len(ta) - c >= 7 and ta[-1] - ta[c] >= 14.0

    def search_track(x):
        pw = [0.0] * (m + 1)
        px = [0.0] * (m + 1)
        pxx = [0.0] * (m + 1)
        pt = [0.0] * (m + 1)
        ptt = [0.0] * (m + 1)
        ptx = [0.0] * (m + 1)
        pv = [0.0] * (m + 1)
        ptv = [0.0] * (m + 1)
        pt3 = [0.0] * (m + 1)
        pt4 = [0.0] * (m + 1)
        pt2x = [0.0] * (m + 1)
        for j in range(m):
            w = bw[j]
            val = math.exp(x[j])
            pw[j + 1] = pw[j] + w
            px[j + 1] = px[j] + w * x[j]
            pxx[j + 1] = pxx[j] + w * x[j] * x[j]
            pt[j + 1] = pt[j] + w * bt[j]
            ptt[j + 1] = ptt[j] + w * bt[j] * bt[j]
            ptx[j + 1] = ptx[j] + w * bt[j] * x[j]
            pv[j + 1] = pv[j] + w * val
            ptv[j + 1] = ptv[j] + w * bt[j] * val
            pt3[j + 1] = pt3[j] + w * bt[j] ** 3
            pt4[j + 1] = pt4[j] + w * bt[j] ** 4
            pt2x[j + 1] = pt2x[j] + w * bt[j] * bt[j] * x[j]

        def sse_const(a, b):
            w = pw[b] - pw[a]
            if w <= 0:
                return 0.0
            s = px[b] - px[a]
            return (pxx[b] - pxx[a]) - s * s / w

        def sse_rise_log(s):
            tau = bt[s]
            W_ = pw[m]
            Sx = px[m]
            Sxx = pxx[m]
            wr = pw[m] - pw[s]
            Su = (pt[m] - pt[s]) - tau * wr
            Suu = (ptt[m] - ptt[s]) - 2 * tau * (pt[m] - pt[s]) + tau * tau * wr
            Sux = (ptx[m] - ptx[s]) - tau * (px[m] - px[s])
            den = W_ * Suu - Su * Su
            if den <= 1e-12:
                return float("inf")
            slope = (W_ * Sux - Su * Sx) / den
            if slope <= 0:
                return float("inf")
            L = (Sx - slope * Su) / W_
            sse = Sxx - 2 * L * Sx - 2 * slope * Sux + W_ * L * L \
                + 2 * L * slope * Su + slope * slope * Suu
            return max(sse, 0.0)

        def sse_rise_val(s):
            # continuous value-linear rise: baseline A from pre bins
            # (value space), slope B on post bins
            tau = bt[s]
            wr = pw[m] - pw[s]
            if wr <= 0 or pw[s] <= 0:
                return float("inf")
            A = pv[s] / pw[s]
            st = pt[m] - pt[s]
            stt = ptt[m] - ptt[s]
            sv = pv[m] - pv[s]
            Su = st - tau * wr
            Suu = stt - 2 * tau * st + tau * tau * wr
            Suv = (ptv[m] - ptv[s]) - tau * sv - A * Su
            if Suu <= 1e-12:
                return float("inf")
            B = Suv / Suu
            if B <= 0:
                return float("inf")
            cost = sse_const(0, s)
            for j in range(s, m):
                pred = A + B * (bt[j] - tau)
                if pred <= 1e-9:
                    return float("inf")
                d = x[j] - math.log(pred)
                cost += bw[j] * d * d
            return cost

        def sse_rise_quad(s):
            # continuous accelerating rise in log space: a + c*u^2
            tau = bt[s]
            wr = pw[m] - pw[s]
            if wr <= 0 or pw[s] <= 0:
                return float("inf")
            a = px[s] / pw[s]
            # post sums of u^2, u^4, u^2*x with u = t - tau
            st = pt[m] - pt[s]
            stt = ptt[m] - ptt[s]
            st3 = pt3[m] - pt3[s]
            st4 = pt4[m] - pt4[s]
            sx = px[m] - px[s]
            stx = ptx[m] - ptx[s]
            st2x = pt2x[m] - pt2x[s]
            su2 = stt - 2 * tau * st + tau * tau * wr
            su4 = st4 - 4 * tau * st3 + 6 * tau * tau * stt \
                - 4 * tau ** 3 * st + tau ** 4 * wr
            su2x = st2x - 2 * tau * stx + tau * tau * sx
            if su4 <= 1e-12:
                return float("inf")
            c = (su2x - a * su2) / su4
            if c <= 0:
                return float("inf")
            sxx = (pxx[m] - pxx[s]) - 2 * a * sx + a * a * wr
            sse = sxx - 2 * c * (su2x - a * su2) + c * c * su4
            return sse_const(0, s) + max(sse, 0.0)

        sse0 = sse_const(0, m)
        best_step = (float("inf"), None)
        best_rise = (float("inf"), None)
        for s in range(1, m):
            tau = bt[s]
            if not (pre_ok(tau) and post_ok(tau)):
                continue
            c = sse_const(0, s) + sse_const(s, m)
            if c < best_step[0]:
                best_step = (c, s)
            cbest = min(sse_rise_log(s), sse_rise_val(s), sse_rise_quad(s))
            if cbest < best_rise[0]:
                best_rise = (cbest, s)
        best_spike = (float("inf"), None, None)
        for s1 in range(1, m - 1):
            tau1 = bt[s1]
            if not (pre_ok(tau1) and post_ok(tau1)):
                continue
            base = sse_const(0, s1)
            c1 = bisect_left(ta, tau1)
            for s2 in range(s1 + 1, m):
                if bt[s2] - bt[s1] < 1.5:
                    continue
                c2 = bisect_left(ta, bt[s2])
                if c2 - c1 < 4 or len(ta) - c2 < 3:
                    continue
                c = base + sse_const(s1, s2) + sse_const(s2, m)
                if c < best_spike[0]:
                    best_spike = (c, s1, s2)
        return sse0, best_step, best_rise, best_spike

    # raw-data segment helpers (on working set W)
    def seg(t0, t1):
        a = bisect_left(tw, t0)
        b = bisect_left(tw, t1)
        return yw[a:b]

    diffs_w = [abs(yw[i + 1] - yw[i]) for i in range(nw - 1)]
    # noise scale from the lower quartile of consecutive differences:
    # robust when readings jump between operating levels
    sig_w = max(quantile(diffs_w, 0.25) / 0.45, 0.01) if diffs_w else 0.05

    def sig_gate(n1, n2):
        return 3.0 * sig_w * math.sqrt(1.0 / max(n1, 1) + 1.0 / max(n2, 1))

    # ---- rule C (checked before the change search): a clear upward
    # departure confined to the last 2-5 active readings, with no earlier
    # sustained elevation or level shift (an earlier confirmed change
    # would win), inside the 7-day window -> insufficient_data ----
    if nw >= 10:
        base_c = median(yw[:-5])
        tail_thr = base_c + TH
        k = 0
        for i in range(nw - 1, -1, -1):
            if yw[i] > tail_thr:
                k += 1
            else:
                break
        if 2 <= k <= 5:
            tail = yw[nw - k:]
            pre_tail = yw[: nw - k]
            clear = median(tail) > base_c + max(0.2, 2.5 * sig_w)
            pre_last_ok = pre_tail[-1] <= base_c + 0.5 * TH
            decay = tail[-1] < tail[0] - 0.5 * (tail[0] - base_c)
            earlier_high = False
            run = 0
            for yy in pre_tail:
                run = run + 1 if yy > tail_thr else 0
                if run >= 3:
                    earlier_high = True
                    break
            half = len(pre_tail) // 2
            level_shift = (median(pre_tail[half:]) - median(pre_tail[:half])
                           > TH) if half >= 3 else False
            if clear and pre_last_ok and not decay and not earlier_high \
                    and not level_shift:
                first_elev_t = tw[nw - k]
                cidx = bisect_left(ta, first_elev_t)
                last_pre_t = ta[cidx - 1] if cidx > 0 else ta[0]
                if ta[-1] - 0.5 * (last_pre_t + first_elev_t) < 7.0:
                    return "insufficient_data", None

    def bseg(x, t0, t1):
        a = bisect_left(bt, t0)
        b = bisect_left(bt, t1)
        return x[a:b], bt[a:b], bw[a:b]

    def bmed(x, t0, t1):
        s, _, _ = bseg(x, t0, t1)
        return median(s) if s else None

    def wlin_fit(ts, ys_, ws):
        sw = sum(ws)
        if sw <= 0 or len(ts) < 2:
            return 0.0, (ys_[0] if ys_ else 0.0)
        mt = sum(w * a for a, w in zip(ts, ws)) / sw
        my = sum(w * b for b, w in zip(ys_, ws)) / sw
        den = sum(w * (a - mt) ** 2 for a, w in zip(ts, ws))
        if den <= 1e-12:
            return 0.0, my
        slope = sum(w * (a - mt) * (b - my) for a, b, w in zip(ts, ys_, ws)) / den
        return slope, my - slope * mt

    def eval_spike(tau1, tau2, x, sse_spike, sse_step, sse_rise):
        """Return departure if (tau1, tau2) is a qualified spike, else None.
        Levels are measured on the generating track's bins."""
        if not (pre_ok(tau1) and post_ok(tau1)):
            return None
        a = bmed(x, bt[0] - 1, tau1)
        b = bmed(x, tau1, tau2)
        c = bmed(x, tau2, bt[-1] + 1)
        mid, _, _ = bseg(x, tau1, tau2)
        pre, _, _ = bseg(x, bt[0] - 1, tau1)
        mid_raw = seg(tau1, tau2)
        pre_raw_n = len(seg(tw[0] - 1, tau1))
        if a is None or b is None or c is None or len(mid) < 1 or len(pre) < 2:
            return None
        if len(mid_raw) < 4 or tau2 - tau1 < 1.5:
            return None
        d_up = b - a
        if d_up <= 0.18 or d_up <= sig_gate(pre_raw_n, len(mid_raw)):
            return None
        rec = 1.0 - (c - a) / d_up
        if rec < 0.5:
            return None
        # decay / sustained tests on the raw middle readings (sharper
        # against restart transients than bin medians); trim misaligned
        # ends first (tau1/tau2 come from coarse bins)
        a_raw = median(seg(tw[0] - 1, tau1)) if pre_raw_n else a
        mid = list(mid_raw)
        thr_mid = a_raw + 0.5 * d_up
        while len(mid) > 4 and mid[0] < thr_mid:
            mid.pop(0)
        while len(mid) > 4 and mid[-1] < thr_mid:
            mid.pop()
        k = max(1, len(mid) // 3)
        if median(mid[:k]) > median(mid[k:2 * k]) + 0.25 * d_up:
            return None  # decays from the start: transient, not a spike
        frac = sum(1 for yy in mid if yy > thr_mid) / len(mid)
        if frac < 0.65:
            return None  # elevation not sustained through the segment
        if pre_reach(x, tau1) >= b - 0.25 * d_up:
            return None  # pre segment already reaches this level (cycle/mix)
        # no comparable elevation elsewhere (cycles repeat)
        outside = [x[j] for j in range(m)
                   if bt[j] < tau1 - 3.0 or bt[j] > tau2 + 3.0]
        if outside and max(outside) >= a + 0.65 * d_up:
            return None
        if sse_spike >= 0.95 * min(sse_step, sse_rise):
            return None
        return d_up

    def pre_reach(x, tau):
        """Highest sustained level in the pre segment on this track:
        max of 3-bin rolling medians (robust to single noisy bins)."""
        pre, _, _ = bseg(x, bt[0] - 1, tau)
        if len(pre) < 3:
            return max(pre) if pre else -1e18
        return max(median(pre[j:j + 3]) for j in range(len(pre) - 2))

    def quant_shift_ok(pre_raw, post_raw):
        """A genuine level shift moves the whole raw distribution; an
        operating-level mix-ratio change moves only some quantiles."""
        if len(pre_raw) < 6 or len(post_raw) < 6:
            return True
        shifts = [quantile(post_raw, q) - quantile(pre_raw, q)
                  for q in (0.25, 0.5, 0.75)]
        if shifts[1] <= 0:
            return False
        return sum(1 for s in shifts if s > 0.4 * shifts[1]) >= 2

    spike_cands = []
    other_cands = []
    for x in (bhi, blo):
        sse0, bstep, brise, bspike = search_track(x)
        # --- spike candidates: 3-segment search + excursion detector ---
        spike_pairs = []
        if bspike[1] is not None:
            spike_pairs.append((bt[bspike[1]], bt[bspike[2]], bspike[0]))
        # excursion detector on this track
        B = quantile(x, 0.35)
        P = max(x)
        if P - B > TH:
            thr_e = B + 0.5 * (P - B)
            ipk = max(range(m), key=lambda j: x[j])
            a_i = ipk
            while a_i > 0 and x[a_i - 1] > thr_e:
                a_i -= 1
            b_i = ipk
            while b_i < m - 1 and x[b_i + 1] > thr_e:
                b_i += 1
            tau1e = bt[a_i] - 0.5 * binw
            tau2e = bt[b_i] + 0.5 * binw
            # 3-segment SSE for the excursion pair on this track
            s1 = bisect_left(bt, tau1e)
            s2 = bisect_left(bt, tau2e)
            if 0 < s1 < s2 < m:
                # reuse a light SSE computation via search_track internals is
                # not possible here; approximate with bin means
                def seg_sse(aa, bb):
                    if bb <= aa:
                        return 0.0
                    wsum = sum(bw[aa:bb])
                    mean = sum(bw[j] * x[j] for j in range(aa, bb)) / wsum
                    return sum(bw[j] * (x[j] - mean) ** 2 for j in range(aa, bb))
                sse_e = seg_sse(0, s1) + seg_sse(s1, s2) + seg_sse(s2, m)
                spike_pairs.append((tau1e, tau2e, sse_e))
        for tau1, tau2, sse_sp in spike_pairs:
            d = eval_spike(tau1, tau2, x, sse_sp, bstep[0], brise[0])
            if d is not None:
                spike_cands.append((d, tau1, tau2))
        # --- rise (levels measured on this track's bins) ---
        if brise[1] is not None:
            tau = bt[brise[1]]
            a = bmed(x, bt[0] - 1, tau)
            pre_b, _, _ = bseg(x, bt[0] - 1, tau)
            post_y, post_t, post_w = bseg(x, tau, bt[-1] + 1)
            post_raw_n = len(seg(tau, tw[-1] + 1))
            pre_raw_n = len(seg(tw[0] - 1, tau))
            if a is not None and len(post_y) >= 4 and len(pre_b) >= 2:
                slope, inter = wlin_fit(post_t, post_y, post_w)
                n_end = max(3, int(0.25 * len(post_y)))
                end_level = median(post_y[-n_end:])
                d_end = end_level - a
                k40 = max(3, int(0.4 * len(post_y)))
                lt, ly, lw = post_t[-k40:], post_y[-k40:], post_w[-k40:]
                lslope, _ = wlin_fit(lt, ly, lw)
                rise_late = lslope * (lt[-1] - lt[0]) if len(lt) >= 2 else 0.0
                nn = len(post_y)
                m1 = median(post_y[: nn // 3])
                m2 = median(post_y[nn // 3: 2 * nn // 3])
                m3 = median(post_y[2 * nn // 3:])
                mtol = max(0.08, 0.3 * d_end)
                monotone = m1 <= m2 + mtol and m2 <= m3 + mtol
                # jump test on bins: a single fast jump that then stays flat
                i0 = bisect_left(bt, tau)
                max_jump, jump_at = 0.0, None
                jwin = max(3.0, 2.5 * binw)
                for i2 in range(i0, m):
                    j2 = bisect_right(bt, bt[i2] + jwin) - 1
                    if j2 > i2 and x[j2] - x[i2] > max_jump:
                        max_jump, jump_at = x[j2] - x[i2], j2
                jump_ok = True
                if d_end > 0 and max_jump > 0.6 * d_end and jump_at is not None:
                    at = bt[jump_at:]
                    ay = x[jump_at:]
                    aw = bw[jump_at:]
                    if len(ay) >= 3:
                        jslope, _ = wlin_fit(at, ay, aw)
                        if jslope * (at[-1] - at[0]) < 0.05:
                            jump_ok = False
                post_raw = seg(tau, tw[-1] + 1)
                pre_raw = seg(tw[0] - 1, tau)
                late_raw = post_raw[-max(6, int(0.4 * len(post_raw))):] \
                    if post_raw else []
                if (slope > 0 and d_end > TH and d_end > sig_gate(pre_raw_n, post_raw_n)
                        and rise_late > -0.05 and monotone and jump_ok
                        and pre_reach(x, tau) < end_level - 0.25 * d_end
                        and quant_shift_ok(pre_raw, late_raw)
                        and brise[0] <= bstep[0] * 0.98):
                    other_cands.append((d_end, "sustained_rise", tau, x))
        # --- step (levels measured on this track's bins) ---
        if bstep[1] is not None:
            tau = bt[bstep[1]]
            a = bmed(x, bt[0] - 1, tau)
            pre_b, _, _ = bseg(x, bt[0] - 1, tau)
            post_y, _, _ = bseg(x, tau, bt[-1] + 1)
            post_raw_n = len(seg(tau, tw[-1] + 1))
            pre_raw_n = len(seg(tw[0] - 1, tau))
            if a is not None and len(post_y) >= 3 and len(pre_b) >= 2:
                b = median(post_y)
                d = b - a
                first_bins = median(post_y[:3])
                if (d > TH and d > sig_gate(pre_raw_n, post_raw_n)
                        and first_bins >= a + 0.6 * d
                        and pre_reach(x, tau) < b - 0.25 * d
                        and quant_shift_ok(seg(tw[0] - 1, tau),
                                           seg(tau, tw[-1] + 1))):
                    other_cands.append((d, "step_stable", tau, None))

    if spike_cands:
        spike_cands.sort(key=lambda z: -z[0])
        _, tau1, tau2 = spike_cands[0]
        onset = refine_onset(tw, yw, "spike_recovery", tau1, tau2)
        return "spike_recovery", min(max(onset, t[0]), t[-1])
    if other_cands:
        other_cands.sort(key=lambda z: -z[0])
        _, label, tau1, track = other_cands[0]
        if label == "sustained_rise":
            onset = rise_onset(bt, track, bw, tau1, sig_w)
        else:
            onset = refine_onset(tw, yw, label, tau1, track)
        return label, min(max(onset, t[0]), t[-1])
    return "no_change", None


def solve3(S, r):
    """Solve a 3x3 linear system by Gaussian elimination; None if singular."""
    A = [row[:] + [r[i]] for i, row in enumerate(S)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda i: abs(A[i][col]))
        if abs(A[piv][col]) < 1e-12:
            return None
        A[col], A[piv] = A[piv], A[col]
        for i in range(col + 1, 3):
            f = A[i][col] / A[col][col]
            for j in range(col, 4):
                A[i][j] -= f * A[col][j]
    out = [0.0] * 3
    for i in (2, 1, 0):
        s = A[i][3] - sum(A[i][j] * out[j] for j in range(i + 1, 3))
        out[i] = s / A[i][i]
    return out


def rise_onset(bt, x, bw, tau_coarse, sig_w):
    """Onset of a sustained rise: continuous two-segment linear kink
    fit (free slope on both sides) on the candidate's binned level
    track, in a window around the 10%-crossing. The free pre-slope
    absorbs baseline drift/cycles that pull fixed-baseline fits
    early, while the kink still localizes the slope change."""
    m = len(bt)
    base = median(x[:max(4, m // 4)])
    end_level = median(x[-max(3, m // 10):])
    total = end_level - base
    if total <= 0:
        return tau_coarse
    thr = base + max(0.10 * total, 0.8 * sig_w)
    t_cross = tau_coarse
    for j in range(m):
        if x[j] > thr and (j + 1 >= m or x[j + 1] > thr):
            if j > 0 and x[j] > x[j - 1]:
                frac = min(max((thr - x[j - 1]) / (x[j] - x[j - 1]), 0.0), 1.0)
                t_cross = bt[j - 1] + frac * (bt[j] - bt[j - 1])
            else:
                t_cross = bt[j]
            break
    lo, hi = t_cross - 25.0, t_cross + 20.0
    idx = [j for j in range(m) if lo <= bt[j] <= hi]
    if len(idx) < 6:
        return t_cross
    best = (float("inf"), t_cross)
    for j in idx:
        tau = bt[j]
        S = [[0.0] * 3 for _ in range(3)]
        r = [0.0] * 3
        for k in idx:
            u = bt[k] - tau
            basis = (1.0, min(u, 0.0), max(u, 0.0))
            w = bw[k]
            for a_ in range(3):
                r[a_] += w * basis[a_] * x[k]
                for b_ in range(3):
                    S[a_][b_] += w * basis[a_] * basis[b_]
        coef = solve3(S, r)
        if coef is None:
            continue
        _, b1, b2 = coef
        if b2 <= 0 or b2 <= b1 or b1 < -0.25 * b2:
            continue
        sse = 0.0
        for k in idx:
            u = bt[k] - tau
            pred = coef[0] + b1 * min(u, 0.0) + b2 * max(u, 0.0)
            sse += bw[k] * (x[k] - pred) ** 2
        if sse < best[0]:
            best = (sse, tau)
    onset = min(max(best[1], tau_coarse - 35.0), tau_coarse + 30.0)
    return max(onset, bt[0] + 10.0)


def refine_onset(tw, yw, label, tau1, tau2):
    """Refine step/spike onset on raw readings with prefix-sum L2 costs."""
    n = len(tw)
    px = [0.0] * (n + 1)
    pxx = [0.0] * (n + 1)
    for i in range(n):
        px[i + 1] = px[i] + yw[i]
        pxx[i + 1] = pxx[i] + yw[i] * yw[i]

    def sse_c(a, b):
        w = b - a
        if w <= 0:
            return 0.0
        s = px[b] - px[a]
        return (pxx[b] - pxx[a]) - s * s / w

    def window_idx(tau, half=12.0):
        a = bisect_left(tw, tau - half)
        b = bisect_right(tw, tau + half)
        return max(a, 1), min(b, n - 1)

    if label == "spike_recovery" and tau2 is not None:
        # 2-segment split on readings from tau1-20d up to tau2
        hi = bisect_left(tw, tau2)
        lo = max(1, bisect_left(tw, tau1 - 20.0))
        best, bi = float("inf"), min(max(bisect_left(tw, tau1), lo), hi - 1)
        for i in range(lo, hi):
            c = sse_c(lo, i) + sse_c(i, hi)
            if c < best:
                best, bi = c, i
        return 0.5 * (tw[bi - 1] + tw[bi]) if 0 < bi < n else tw[min(bi, n - 1)]
    a, b = window_idx(tau1)
    best, bi = float("inf"), bisect_left(tw, tau1)
    for i in range(a, b + 1):
        c = sse_c(0, i) + sse_c(i, n)
        if c < best:
            best, bi = c, i
    return 0.5 * (tw[bi - 1] + tw[bi]) if 0 < bi < n else tw[min(bi, n - 1)]


def process_file(in_path, out_path):
    label, onset = "insufficient_data", None
    try:
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        t = [float(x) for x in data["timestamps"]]
        v = [float(x) for x in data["values"]]
        if len(t) == len(v) and len(t) > 0:
            pairs = sorted(zip(t, v))
            t = [p[0] for p in pairs]
            v = [p[1] for p in pairs]
            label, onset = solve(t, v)
    except Exception:
        label, onset = "insufficient_data", None
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None or not math.isfinite(onset):
            onset = 0.0
        out = {"label": label, "onset_time": onset}
    else:
        out = {"label": label, "onset_time": None}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            stem = name[:-3]
            process_file(os.path.join(in_dir, name),
                         os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
