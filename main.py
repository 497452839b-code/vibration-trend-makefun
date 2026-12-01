import json, math, os
from bisect import bisect_left, bisect_right
TH, FLOOR_GAP = 0.12, 1.3
def median(xs):
    s = sorted(xs)
    m = len(s)
    return s[m // 2] if m % 2 else (s[m // 2 - 1] + s[m // 2]) * 0.5 if m else 0.0
def quantile_sorted(s, q):
    if not s: return 0.0
    if len(s) == 1: return s[0]
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)
def quantile(xs, q):
    return quantile_sorted(sorted(xs), q)
def solve(t, v):
    n = len(t)
    if n == 0: return "insufficient_data", None
    y = [math.log(x) if x > 0 else -30.0 for x in v]
    ys = sorted(y)
    best_gap, best_k = 0.0, -1
    for k in range(n - 1):
        g = ys[k + 1] - ys[k]
        if g > best_gap: best_gap, best_k = g, k
    low = [False] * n
    if best_gap > FLOOR_GAP and best_k >= 0:
        thr = 0.5 * (ys[best_k] + ys[best_k + 1])
        low = [yi < thr for yi in y]
    inactive = [False] * n
    i = 0
    while i < n:
        if low[i]:
            j = i
            while j < n and low[j]: j += 1
            if j - i >= 2:
                for k in range(i, j): inactive[k] = True
            i = j
        else: i += 1
    active = [i for i in range(n) if not inactive[i]]
    if len(active) < 15: return "insufficient_data", None
    ta = [t[i] for i in active]
    if ta[-1] - ta[0] < 14.0: return "insufficient_data", None
    ya = [y[i] for i in active]
    na = len(active)
    diffs = [abs(ya[i + 1] - ya[i]) for i in range(na - 1)]
    sig = 1.4826 * median(diffs) / math.sqrt(2.0) if diffs else 0.05
    sig = max(sig, 0.01)
    gthr = max(0.9, 6.0 * sig)
    glitch = [False] * na
    for i in range(na):
        if low[active[i]]: glitch[i] = True
        else:
            neigh = [ya[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < na]
            if len(neigh) >= 2 and abs(ya[i] - median(neigh)) > gthr: glitch[i] = True
    W = [active[i] for i in range(na) if not glitch[i]]
    if len(W) < 15: W = active
    tw, yw, nw = [t[i] for i in W], [y[i] for i in W], len(W)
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
    def pre_ok(tau):
        c = bisect_left(ta, tau)
        return c >= 6 and ta[c - 1] - ta[0] >= 10.0
    def post_ok(tau):
        c = bisect_left(ta, tau)
        return len(ta) - c >= 7 and ta[-1] - ta[c] >= 14.0
    def search_track(x):
        pw, px, pxx = [0.0] * (m + 1), [0.0] * (m + 1), [0.0] * (m + 1)
        pt, ptt, ptx = [0.0] * (m + 1), [0.0] * (m + 1), [0.0] * (m + 1)
        pv, ptv, pt3 = [0.0] * (m + 1), [0.0] * (m + 1), [0.0] * (m + 1)
        pt4, pt2x = [0.0] * (m + 1), [0.0] * (m + 1)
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
            if w <= 0: return 0.0
            s = px[b] - px[a]
            return (pxx[b] - pxx[a]) - s * s / w
        def sse_rise_log(s):
            tau = bt[s]
            W_, Sx = pw[m], px[m]
            Sxx, wr = pxx[m], pw[m] - pw[s]
            Su = (pt[m] - pt[s]) - tau * wr
            Suu = (ptt[m] - ptt[s]) - 2 * tau * (pt[m] - pt[s]) + tau * tau * wr
            Sux = (ptx[m] - ptx[s]) - tau * (px[m] - px[s])
            den = W_ * Suu - Su * Su
            if den <= 1e-12: return float("inf")
            slope = (W_ * Sux - Su * Sx) / den
            if slope <= 0: return float("inf")
            L = (Sx - slope * Su) / W_
            sse = Sxx - 2 * L * Sx - 2 * slope * Sux + W_ * L * L + 2 * L * slope * Su + slope * slope * Suu
            return max(sse, 0.0)
        def sse_rise_val(s):
            tau = bt[s]
            wr = pw[m] - pw[s]
            if wr <= 0 or pw[s] <= 0: return float("inf")
            A = pv[s] / pw[s]
            st, stt = pt[m] - pt[s], ptt[m] - ptt[s]
            sv = pv[m] - pv[s]
            Su = st - tau * wr
            Suu = stt - 2 * tau * st + tau * tau * wr
            Suv = (ptv[m] - ptv[s]) - tau * sv - A * Su
            if Suu <= 1e-12: return float("inf")
            B = Suv / Suu
            if B <= 0: return float("inf")
            cost = sse_const(0, s)
            for j in range(s, m):
                pred = A + B * (bt[j] - tau)
                if pred <= 1e-9: return float("inf")
                d = x[j] - math.log(pred)
                cost += bw[j] * d * d
            return cost
        def sse_rise_quad(s):
            tau = bt[s]
            wr = pw[m] - pw[s]
            if wr <= 0 or pw[s] <= 0: return float("inf")
            a = px[s] / pw[s]
            st, stt = pt[m] - pt[s], ptt[m] - ptt[s]
            st3, st4 = pt3[m] - pt3[s], pt4[m] - pt4[s]
            sx, stx = px[m] - px[s], ptx[m] - ptx[s]
            st2x = pt2x[m] - pt2x[s]
            su2 = stt - 2 * tau * st + tau * tau * wr
            su4 = st4 - 4 * tau * st3 + 6 * tau * tau * stt - 4 * tau ** 3 * st + tau ** 4 * wr
            su2x = st2x - 2 * tau * stx + tau * tau * sx
            if su4 <= 1e-12: return float("inf")
            c = (su2x - a * su2) / su4
            if c <= 0: return float("inf")
            sxx = (pxx[m] - pxx[s]) - 2 * a * sx + a * a * wr
            sse = sxx - 2 * c * (su2x - a * su2) + c * c * su4
            return sse_const(0, s) + max(sse, 0.0)
        sse0 = sse_const(0, m)
        best_step = (float("inf"), None)
        best_rise = (float("inf"), None, None)
        for s in range(1, m):
            tau = bt[s]
            if not (pre_ok(tau) and post_ok(tau)): continue
            c = sse_const(0, s) + sse_const(s, m)
            if c < best_step[0]: best_step = (c, s)
            sl, sv, sq = sse_rise_log(s), sse_rise_val(s), sse_rise_quad(s)
            cbest = min(sl, sv, sq)
            if cbest < best_rise[0]:
                model = 'lin' if cbest == sl else ('qv' if cbest == sv else 'q2')
                best_rise = (cbest, s, model)
        best_spike = (float("inf"), None, None)
        for s1 in range(1, m - 1):
            tau1 = bt[s1]
            if not (pre_ok(tau1) and post_ok(tau1)): continue
            base = sse_const(0, s1)
            c1 = bisect_left(ta, tau1)
            for s2 in range(s1 + 1, m):
                if bt[s2] - bt[s1] < 1.5: continue
                c2 = bisect_left(ta, bt[s2])
                if c2 - c1 < 4 or len(ta) - c2 < 3: continue
                c = base + sse_const(s1, s2) + sse_const(s2, m)
                if c < best_spike[0]: best_spike = (c, s1, s2)
        return sse0, best_step, best_rise, best_spike
    def seg(t0, t1):
        a = bisect_left(tw, t0)
        b = bisect_left(tw, t1)
        return yw[a:b]
    diffs_w = [abs(yw[i + 1] - yw[i]) for i in range(nw - 1)]
    sig_w = max(quantile(diffs_w, 0.25) / 0.45, 0.01) if diffs_w else 0.05
    def sig_gate(n1, n2):
        return 2.3 * sig_w * math.sqrt(1.0 / max(n1, 1) + 1.0 / max(n2, 1))
    if nw >= 10:
        base_c = median(yw[:-5])
        count_thr = base_c + max(0.08, 1.2 * sig_w)
        k = 0
        for i in range(nw - 1, -1, -1):
            if yw[i] > count_thr: k += 1
            else: break
        if k > 5:
            tail_cand = yw[nw - k:]
            tail_med = median(tail_cand)
            trim_thr = base_c + 0.6 * (tail_med - base_c)
            j = nw - k
            while j < nw and yw[j] < trim_thr: j += 1
            k = nw - j
        if 2 <= k <= 5:
            tail = yw[nw - k:]
            pre_tail = yw[: nw - k]
            tail_med = median(tail)
            clear = tail_med > base_c + max(0.2, 2.5 * sig_w)
            pre_last_ok = median(pre_tail[max(0, len(pre_tail) - 3):]) <= base_c + 0.5 * TH
            decay = tail[-1] < base_c + 0.35 * (tail_med - base_c)
            earlier_high = False
            run = []
            for yy in pre_tail:
                if yy > count_thr:
                    run.append(yy)
                else:
                    if len(run) >= 3:
                        run_med = median(run)
                        if run_med > base_c + 0.7 * (tail_med - base_c):
                            earlier_high = True
                            break
                    run = []
            if len(run) >= 3:
                run_med = median(run)
                if run_med > base_c + 0.7 * (tail_med - base_c): earlier_high = True
            half = len(pre_tail) // 2
            level_shift = (median(pre_tail[half:]) - median(pre_tail[:half]) > TH) if half >= 3 else False
            if clear and pre_last_ok and not decay and not earlier_high and not level_shift:
                first_elev_t = tw[nw - k]
                cidx = bisect_left(ta, first_elev_t)
                last_pre_t = ta[cidx - 1] if cidx > 0 else ta[0]
                if ta[-1] - 0.5 * (last_pre_t + first_elev_t) < 7.0: return "insufficient_data", None
    def bseg(x, t0, t1):
        a, b = bisect_left(bt, t0), bisect_left(bt, t1)
        return x[a:b], bt[a:b], bw[a:b]
    def bmed(x, t0, t1):
        s, _, _ = bseg(x, t0, t1)
        return median(s) if s else None
    def wlin_fit(ts, ys_, ws):
        sw = sum(ws)
        if sw <= 0 or len(ts) < 2: return 0.0, (ys_[0] if ys_ else 0.0)
        mt = sum(w * a for a, w in zip(ts, ws)) / sw
        my = sum(w * b for b, w in zip(ys_, ws)) / sw
        den = sum(w * (a - mt) ** 2 for a, w in zip(ts, ws))
        if den <= 1e-12: return 0.0, my
        slope = sum(w * (a - mt) * (b - my) for a, b, w in zip(ts, ys_, ws)) / den
        return slope, my - slope * mt
    def eval_spike(tau1, tau2, x, sse_spike, sse_step, sse_rise):
        if not (pre_ok(tau1) and post_ok(tau1)): return None
        a = bmed(x, bt[0] - 1, tau1)
        b = bmed(x, tau1, tau2)
        c = bmed(x, tau2, bt[-1] + 1)
        mid, _, _ = bseg(x, tau1, tau2)
        pre, _, _ = bseg(x, bt[0] - 1, tau1)
        mid_raw = seg(tau1, tau2)
        pre_raw_n = len(seg(tw[0] - 1, tau1))
        if a is None or b is None or c is None or len(mid) < 1 or len(pre) < 2: return None
        if len(mid_raw) < 5 or tau2 - tau1 < 1.5: return None
        d_up = b - a
        if d_up <= 0.18 or d_up <= sig_gate(pre_raw_n, len(mid_raw)): return None
        rec = 1.0 - (c - a) / d_up
        if rec < 0.5: return None
        a_raw = median(seg(tw[0] - 1, tau1)) if pre_raw_n else a
        mid = list(mid_raw)
        thr_mid = a_raw + 0.5 * d_up
        while len(mid) > 4 and mid[0] < thr_mid: mid.pop(0)
        while len(mid) > 4 and mid[-1] < thr_mid: mid.pop()
        k = max(1, len(mid) // 3)
        if median(mid[:k]) > median(mid[k:2 * k]) + 0.25 * d_up: return None
        frac = sum(1 for yy in mid if yy > thr_mid) / len(mid)
        if frac < 0.65: return None
        pre_reach_thr = b - 0.3 * d_up if d_up < 0.22 else b - 0.2 * d_up
        if pre_reach(x, tau1) >= pre_reach_thr: return None
        outside = [x[j] for j in range(m) if bt[j] < tau1 - 3.0 or bt[j] > tau2 + 3.0]
        if outside and quantile(outside, 0.8) >= a + 0.65 * d_up: return None
        if sse_spike >= 0.95 * min(sse_step, sse_rise): return None
        return d_up
    def pre_reach(x, tau):
        pre, _, _ = bseg(x, bt[0] - 1, tau)
        if len(pre) < 3: return max(pre) if pre else -1e18
        return max(median(pre[j:j + 3]) for j in range(len(pre) - 2))
    def quant_shift_ok(pre_raw, post_raw):
        if len(pre_raw) < 6 or len(post_raw) < 6: return True
        shifts = [quantile(post_raw, q) - quantile(pre_raw, q) for q in (0.25, 0.5, 0.75)]
        if shifts[1] <= 0: return False
        return sum(1 for s in shifts if s > 0.4 * shifts[1]) >= 2
    def raw_spike_detector():
        B = quantile(yw, 0.35)
        thr_r = B + max(0.12, 1.5 * sig_w)
        runs, i = [], 0
        while i < nw:
            if yw[i] > thr_r:
                run_start = i
                while i < nw and yw[i] > thr_r: i += 1
                runs.append((run_start, i - 1))
            else: i += 1
        merged_runs = []
        for start, end in runs:
            if merged_runs and start - merged_runs[-1][1] <= 3 and tw[start] - tw[merged_runs[-1][1]] < 4.0:
                merged_runs[-1] = (merged_runs[-1][0], end)
            else:
                merged_runs.append((start, end))
        raw_spikes = []
        for run_start, run_end in merged_runs:
            span, run_len = tw[run_end] - tw[run_start], run_end - run_start + 1
            if span >= 4.0 and run_len >= 3:
                tau1 = tw[run_start - 1] if run_start > 0 else (tw[run_start] - 0.5 * (tw[run_start + 1] - tw[run_start]) if run_start + 1 < nw else tw[run_start])
                tau2 = tw[run_end + 1] if run_end < nw - 1 else (tw[run_end] + 0.5 * (tw[run_end] - tw[run_end - 1]) if run_end > 0 else tw[run_end])
                if validate_raw_spike(tau1, tau2, B):
                    pre_raw, mid_raw, post_raw = seg(tw[0] - 1, tau1), seg(tau1, tau2), seg(tau2, tw[-1] + 1)
                    if pre_raw and mid_raw and post_raw:
                        d_up_raw = median(mid_raw) - median(pre_raw)
                        raw_spikes.append((d_up_raw, tau1, tau2))
        return raw_spikes
    def validate_raw_spike(tau1, tau2, B):
        if not (pre_ok(tau1) and post_ok(tau1)): return False
        pre_raw, mid_raw, post_raw = seg(tw[0] - 1, tau1), seg(tau1, tau2), seg(tau2, tw[-1] + 1)
        if len(pre_raw) < 3 or len(mid_raw) < 3 or len(post_raw) < 3: return False
        pre_med, mid_med, post_med = median(pre_raw), median(mid_raw), median(post_raw)
        d_up_raw = mid_med - pre_med
        if d_up_raw <= max(0.18, sig_gate(len(pre_raw), len(mid_raw))): return False
        rec_raw = 1.0 - (post_med - pre_med) / d_up_raw if d_up_raw > 0 else 0.0
        if rec_raw < 0.5: return False
        if len(mid_raw) >= 2:
            mid_times = [tw[i] for i in range(len(tw)) if tau1 <= tw[i] < tau2]
            if mid_times:
                split_time = mid_times[len(mid_times) // 2]
                mid_first_half = [yw[i] for i in range(len(tw)) if tau1 <= tw[i] < split_time]
                mid_second_half = [yw[i] for i in range(len(tw)) if split_time <= tw[i] < tau2]
                if mid_first_half and mid_second_half:
                    first_med, second_med = median(mid_first_half), median(mid_second_half)
                    if second_med < first_med - 0.35 * d_up_raw: return False
        hold_thr = pre_med + 0.5 * d_up_raw
        hold_indices = [i for i in range(len(tw)) if tau1 <= tw[i] < tau2 and yw[i] > hold_thr]
        if len(hold_indices) < 2: return False
        hold_times = [tw[i] for i in hold_indices]
        if hold_times[-1] - hold_times[0] < 3.0: return False
        frac = sum(1 for y in mid_raw if y > pre_med + 0.4 * d_up_raw) / len(mid_raw)
        if frac < 0.6: return False
        outside_readings = [yw[i] for i in range(len(tw)) if tw[i] < tau1 - 3.0 or tw[i] > tau2 + 3.0]
        if outside_readings and quantile(outside_readings, 0.8) >= pre_med + 0.65 * d_up_raw: return False
        return True
    spike_cands, other_cands = [], []
    for x in (bhi, blo):
        sse0, bstep, brise, bspike = search_track(x)
        spike_pairs = []
        if bspike[1] is not None: spike_pairs.append((bt[bspike[1]], bt[bspike[2]], bspike[0]))
        B = quantile(x, 0.35)
        P = max(x)
        excur_thr = TH if len(blo) > 0 else 0.09
        if P - B > excur_thr:
            thr_e = B + 0.5 * (P - B)
            ipk = max(range(m), key=lambda j: x[j])
            a_i = ipk
            while a_i > 0 and x[a_i - 1] > thr_e: a_i -= 1
            b_i = ipk
            while b_i < m - 1 and x[b_i + 1] > thr_e: b_i += 1
            tau1e, tau2e = bt[a_i] - 0.5 * binw, bt[b_i] + 0.5 * binw
            s1, s2 = bisect_left(bt, tau1e), bisect_left(bt, tau2e)
            if 0 < s1 < s2 < m:
                def seg_sse(aa, bb):
                    if bb <= aa: return 0.0
                    wsum = sum(bw[aa:bb])
                    mean = sum(bw[j] * x[j] for j in range(aa, bb)) / wsum
                    return sum(bw[j] * (x[j] - mean) ** 2 for j in range(aa, bb))
                sse_e = seg_sse(0, s1) + seg_sse(s1, s2) + seg_sse(s2, m)
                spike_pairs.append((tau1e, tau2e, sse_e))
        for tau1, tau2, sse_sp in spike_pairs:
            d = eval_spike(tau1, tau2, x, sse_sp, bstep[0], brise[0])
            if d is not None: spike_cands.append((d, tau1, tau2))
        raw_spikes = raw_spike_detector()
        for d_up_raw, tau1, tau2 in raw_spikes: spike_cands.append((d_up_raw, tau1, tau2))
        if brise[1] is not None:
            tau = bt[brise[1]]
            rise_model = brise[2]
            a = bmed(x, bt[0] - 1, tau)
            pre_b, _, _ = bseg(x, bt[0] - 1, tau)
            post_y, post_t, post_w = bseg(x, tau, bt[-1] + 1)
            post_raw_n, pre_raw_n = len(seg(tau, tw[-1] + 1)), len(seg(tw[0] - 1, tau))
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
                m1, m2, m3 = median(post_y[: nn // 3]), median(post_y[nn // 3: 2 * nn // 3]), median(post_y[2 * nn // 3:])
                mtol = max(0.08, 0.3 * d_end)
                monotone = m1 <= m2 + mtol and m2 <= m3 + mtol
                i0 = bisect_left(bt, tau)
                max_jump, jump_at = 0.0, None
                jwin = max(3.0, 2.5 * binw)
                for i2 in range(i0, m):
                    j2 = bisect_right(bt, bt[i2] + jwin) - 1
                    if j2 > i2 and x[j2] - x[i2] > max_jump: max_jump, jump_at = x[j2] - x[i2], j2
                jump_ok = True
                if d_end > 0 and max_jump > 0.6 * d_end and jump_at is not None:
                    at, ay, aw = bt[jump_at:], x[jump_at:], bw[jump_at:]
                    if len(ay) >= 3:
                        jslope, _ = wlin_fit(at, ay, aw)
                        if jslope * (at[-1] - at[0]) < 0.05: jump_ok = False
                post_raw, pre_raw = seg(tau, tw[-1] + 1), seg(tw[0] - 1, tau)
                late_raw = post_raw[-max(6, int(0.4 * len(post_raw))):] if post_raw else []
                sse_ok = (brise[0] <= bstep[0] * 0.98) or (brise[0] <= bstep[0] * 1.3 and (m3 - m2 > 0.12 * d_end))
                late_ok = (rise_late > -0.2 * d_end) or (m3 >= m2 - 0.1 * d_end)
                if (slope > 0 and d_end > TH and d_end > sig_gate(pre_raw_n, post_raw_n) and late_ok and monotone and jump_ok
                        and pre_reach(x, tau) < end_level - 0.25 * d_end and quant_shift_ok(pre_raw, late_raw) and sse_ok):
                    other_cands.append((d_end, "sustained_rise", tau, x, rise_model, (m3 - m2) / d_end if d_end > 0 else 0.0))
        if bstep[1] is not None:
            tau = bt[bstep[1]]
            a = bmed(x, bt[0] - 1, tau)
            pre_b, _, _ = bseg(x, bt[0] - 1, tau)
            post_y, _, _ = bseg(x, tau, bt[-1] + 1)
            post_raw_n, pre_raw_n = len(seg(tau, tw[-1] + 1)), len(seg(tw[0] - 1, tau))
            if a is not None and len(post_y) >= 3 and len(pre_b) >= 2:
                b = median(post_y)
                d = b - a
                first_bins = median(post_y[:3])
                last_third_post = median(post_y[-max(1, len(post_y) // 3):])
                post_decline = max(0.0, (median(post_y[:max(2,len(post_y)//4)]) - last_third_post))
                if (d > TH and d > sig_gate(pre_raw_n, post_raw_n) and first_bins >= a + 0.6 * d
                        and pre_reach(x, tau) < b - 0.25 * d and quant_shift_ok(seg(tw[0] - 1, tau), seg(tau, tw[-1] + 1))
                        and last_third_post >= b - 0.3 * d and post_decline < 0.35 * d):
                    other_cands.append((d, "step_stable", tau, None, None, None))
    if spike_cands:
        spike_cands.sort(key=lambda z: -z[0])
        _, tau1, tau2 = spike_cands[0]
        if tau2 - tau1 > 20.0 and len(seg(tau2, tw[-1] + 1)) < 5:
            onset = refine_onset(tw, yw, "step_stable", tau1, tau2)
            return "step_stable", min(max(onset, t[0]), t[-1])
        onset = refine_onset(tw, yw, "spike_recovery", tau1, tau2)
        return "spike_recovery", min(max(onset, t[0]), t[-1])
    if other_cands:
        rises = [c for c in other_cands if c[1] == "sustained_rise"]
        steps = [c for c in other_cands if c[1] == "step_stable"]
        if rises and steps:
            rb, sb = max(rises, key=lambda z: z[0]), max(steps, key=lambda z: z[0])
            chosen = rb if (rb[5] is not None and rb[5] > 0.12) else sb
        else:
            chosen = max(other_cands, key=lambda z: z[0])
        _, label, tau1, track, rise_model = chosen[:5]
        if label == "sustained_rise":
            onset = rise_onset(bt, track, bw, tau1, sig_w, rise_model)
        else:
            onset = refine_onset(tw, yw, label, tau1, track)
        return label, min(max(onset, t[0]), t[-1])
    return "no_change", None
def solve3(S, r):
    A = [row[:] + [r[i]] for i, row in enumerate(S)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda i: abs(A[i][col]))
        if abs(A[piv][col]) < 1e-12: return None
        A[col], A[piv] = A[piv], A[col]
        for i in range(col + 1, 3):
            f = A[i][col] / A[col][col]
            for j in range(col, 4): A[i][j] -= f * A[col][j]
    out = [0.0] * 3
    for i in (2, 1, 0):
        s = A[i][3] - sum(A[i][j] * out[j] for j in range(i + 1, 3))
        out[i] = s / A[i][i]
    return out
def rise_onset(bt, x, bw, tau_coarse, sig_w, model='lin'):
    m = len(bt)
    def _old(fam):
        if fam == 'lin':
            base = median(x[:max(4, m // 4)])
            end_level = median(x[-max(3, m // 10):])
            total = end_level - base
            if total <= 0: return tau_coarse
            thr = base + max(0.10 * total, 0.8 * sig_w)
            t_cross = tau_coarse
            for j in range(m):
                if x[j] > thr and (j + 1 >= m or x[j + 1] > thr):
                    if j > 0 and x[j] > x[j - 1]:
                        frac = min(max((thr - x[j - 1]) / (x[j] - x[j - 1]), 0.0), 1.0)
                        t_cross = bt[j - 1] + frac * (bt[j] - bt[j - 1])
                    else: t_cross = bt[j]
                    break
            win_size = 20.0 if total > 0.3 else 30.0
            lo, hi = t_cross - win_size, t_cross + 15.0
            idx = [j for j in range(m) if lo <= bt[j] <= hi]
            if len(idx) < 6: return min(max(t_cross, tau_coarse - 15.0), tau_coarse + 10.0)
            best = (float("inf"), t_cross)
            for j in idx:
                tau = bt[j]
                S, r = [[0.0] * 3 for _ in range(3)], [0.0] * 3
                for k in idx:
                    u = bt[k] - tau
                    basis = (1.0, min(u, 0.0), max(u, 0.0))
                    w = bw[k]
                    for a_ in range(3):
                        r[a_] += w * basis[a_] * x[k]
                        for b_ in range(3): S[a_][b_] += w * basis[a_] * basis[b_]
                coef = solve3(S, r)
                if coef is None: continue
                _, b1, b2 = coef
                if b2 <= 0 or b2 <= b1 or b1 < -0.1 * b2 or abs(b1) > 0.5 * b2: continue
                sse = sum(bw[k] * (x[k] - coef[0] - b1 * min(bt[k] - tau, 0.0) - b2 * max(bt[k] - tau, 0.0)) ** 2 for k in idx)
                if sse < best[0]: best = (sse, tau)
            if len(idx) >= 2:
                boundary_lo = bt[idx[0]] + (bt[idx[1]] - bt[idx[0]])
                boundary_hi = bt[idx[-1]] - (bt[idx[-1]] - bt[idx[-2]])
                if best[1] <= boundary_lo or best[1] >= boundary_hi: return min(max(t_cross, tau_coarse - 15.0), tau_coarse + 10.0)
            onset = min(max(best[1], tau_coarse - 15.0), tau_coarse + 10.0)
            return max(onset, bt[0] + 10.0)
        elif fam == 'qv':
            v = [math.exp(xj) for xj in x]
            base_v = median(v[:max(4, m // 4)])
            end_v = median(v[-max(3, m // 10):])
            total_v = end_v - base_v
            if total_v <= 0: return tau_coarse
            thr_v = base_v + 0.10 * total_v
            t_cross_v = tau_coarse
            for j in range(m):
                if v[j] > thr_v and (j + 1 >= m or v[j + 1] > thr_v):
                    if j > 0 and v[j] > v[j - 1]:
                        frac = min(max((thr_v - v[j - 1]) / (v[j] - v[j - 1]), 0.0), 1.0)
                        t_cross_v = bt[j - 1] + frac * (bt[j] - bt[j - 1])
                    else: t_cross_v = bt[j]
                    break
            win_size = 20.0 if total_v / max(base_v, 1e-9) > 0.3 else 30.0
            lo_v, hi_v = t_cross_v - win_size, t_cross_v + 15.0
            idx_v = [j for j in range(m) if lo_v <= bt[j] <= hi_v]
            if len(idx_v) < 6: return min(max(t_cross_v, tau_coarse - 15.0), tau_coarse + 10.0)
            best_v = (float("inf"), t_cross_v)
            for j in idx_v:
                tau = bt[j]
                S, r = [[0.0] * 3 for _ in range(3)], [0.0] * 3
                for k in idx_v:
                    u = bt[k] - tau
                    basis = (1.0, min(u, 0.0), max(u, 0.0))
                    w = bw[k]
                    for a_ in range(3):
                        r[a_] += w * basis[a_] * v[k]
                        for b_ in range(3): S[a_][b_] += w * basis[a_] * basis[b_]
                coef = solve3(S, r)
                if coef is None: continue
                _, b1, b2 = coef
                if b2 <= 0 or b2 <= b1 or b1 < -0.1 * b2 or abs(b1) > 0.5 * b2: continue
                sse = sum(bw[k] * (v[k] - coef[0] - b1 * min(bt[k] - tau, 0.0) - b2 * max(bt[k] - tau, 0.0)) ** 2 for k in idx_v)
                if sse < best_v[0]: best_v = (sse, tau)
            boundary_lo = lo_v + (bt[idx_v[1]] - bt[idx_v[0]]) if len(idx_v) >= 2 else lo_v
            boundary_hi = hi_v - (bt[idx_v[-1]] - bt[idx_v[-2]]) if len(idx_v) >= 2 else hi_v
            at_boundary = (best_v[1] <= boundary_lo or best_v[1] >= boundary_hi)
            if best_v[0] == float("inf") or at_boundary: return min(max(t_cross_v, tau_coarse - 15.0), tau_coarse + 10.0)
            return min(max(best_v[1], tau_coarse - 15.0), tau_coarse + 10.0)
        else:
            base = median(x[:max(4, m // 4)])
            end_level = median(x[-max(3, m // 10):])
            total = end_level - base
            if total <= 0: return tau_coarse
            thr = base + max(0.10 * total, 0.8 * sig_w)
            t_cross = tau_coarse
            for j in range(m):
                if x[j] > thr and (j + 1 >= m or x[j + 1] > thr):
                    if j > 0 and x[j] > x[j - 1]:
                        frac = min(max((thr - x[j - 1]) / (x[j] - x[j - 1]), 0.0), 1.0)
                        t_cross = bt[j - 1] + frac * (bt[j] - bt[j - 1])
                    else: t_cross = bt[j]
                    break
            tau_kink = t_cross
            search_lo, search_hi = tau_coarse - 40.0, tau_coarse + 10.0
            best_sse, best_tau = float("inf"), tau_kink
            pw, px, pxx = [0.0] * (m + 1), [0.0] * (m + 1), [0.0] * (m + 1)
            for j in range(m):
                pw[j + 1] = pw[j] + bw[j]
                px[j + 1] = px[j] + bw[j] * x[j]
                pxx[j + 1] = pxx[j] + bw[j] * x[j] * x[j]
            candidates = [bt[j] for j in range(m) if search_lo <= bt[j] <= search_hi]
            span_s = search_hi - search_lo
            step_s = span_s / 60.0 if span_s > 0 else 1.0
            g = search_lo
            while g <= search_hi + 1e-9:
                candidates.append(g)
                g += step_s
            candidates_set = sorted(set(round(c, 6) for c in candidates))
            for tau in candidates_set:
                s_idx = bisect_left(bt, tau)
                if s_idx == 0 or s_idx >= m: continue
                win_start = bisect_left(bt, tau - 30.0)
                post_bins = [(bt[j], x[j], bw[j]) for j in range(s_idx, m)]
                if len(post_bins) < 3: continue
                pre_w = sum(bw[j] for j in range(win_start, s_idx))
                if pre_w <= 0:
                    pre_w = pw[s_idx]
                    if pre_w <= 0: continue
                    a_val = px[s_idx] / pre_w
                else:
                    a_val = sum(bw[j] * x[j] for j in range(win_start, s_idx)) / pre_w
                su2x, su4 = 0.0, 0.0
                for tj, xj, wj in post_bins:
                    u = tj - tau
                    u2 = u * u
                    su2x += wj * u2 * (xj - a_val)
                    su4 += wj * u2 * u2
                if su4 <= 1e-12: continue
                c_val = su2x / su4
                if c_val <= 0: continue
                sse = sum(bw[j] * (x[j] - a_val) ** 2 for j in range(win_start, s_idx))
                for tj, xj, wj in post_bins:
                    u = tj - tau
                    pred = a_val + c_val * u * u
                    res = xj - pred
                    sse += wj * res * res
                if sse < best_sse:
                    best_sse, best_tau = sse, tau
            result = min(max(best_tau, tau_coarse - 35.0), tau_coarse + 10.0)
            if best_sse == float("inf"): result = tau_kink
            return result
    old_onset = _old(model)
    W0 = max(bt[0], tau_coarse - 45.0)
    w0_idx = bisect_left(bt, W0)
    win_m = m - w0_idx
    if win_m < 4: return old_onset
    g_lo, g_hi = tau_coarse - 45.0, tau_coarse + 15.0
    candidates = [bt[j] for j in range(m) if g_lo <= bt[j] <= g_hi]
    span_g = g_hi - g_lo
    step_g = span_g / 80.0 if span_g > 0 else 1.0
    g = g_lo
    while g <= g_hi + 1e-9:
        candidates.append(g)
        g += step_g
    candidates = sorted(set(round(c, 6) for c in candidates))
    best_grid_sse, best_grid_tau = float("inf"), None
    for tau in candidates:
        s_idx = bisect_left(bt, tau)
        n_pre, n_post = s_idx - w0_idx, m - s_idx
        if n_pre < 2 or n_post < 2: continue
        pre_w = sum(bw[j] for j in range(w0_idx, s_idx))
        if pre_w <= 0: continue
        pre_wx = sum(bw[j] * x[j] for j in range(w0_idx, s_idx))
        a_val = pre_wx / pre_w
        sse_pre = sum(bw[j] * (x[j] - a_val) ** 2 for j in range(w0_idx, s_idx))
        post_bt, post_x, post_bw = [bt[j] for j in range(s_idx, m)], [x[j] for j in range(s_idx, m)], [bw[j] for j in range(s_idx, m)]
        sum_wu2 = sum(bw_ * (tj - tau) ** 2 for tj, bw_ in zip(post_bt, post_bw))
        sum_wux = sum(bw_ * (tj - tau) * (xj - a_val) for tj, xj, bw_ in zip(post_bt, post_x, post_bw))
        if sum_wu2 > 1e-12:
            s_lin = sum_wux / sum_wu2
            if s_lin > 0:
                sse_lin = sse_pre + sum(bw_ * (xj - a_val - s_lin * (tj - tau)) ** 2 for tj, xj, bw_ in zip(post_bt, post_x, post_bw))
                if sse_lin < best_grid_sse:
                    best_grid_sse, best_grid_tau = sse_lin, tau
        sum_wq2 = sum(bw_ * (math.sqrt(max(tj - tau, 0.0))) ** 2 for tj, bw_ in zip(post_bt, post_bw))
        sum_wqx = sum(bw_ * math.sqrt(max(tj - tau, 0.0)) * (xj - a_val) for tj, xj, bw_ in zip(post_bt, post_x, post_bw))
        if sum_wq2 > 1e-12:
            s_sqrt = sum_wqx / sum_wq2
            if s_sqrt > 0:
                sse_sqrt = sse_pre + sum(bw_ * (xj - a_val - s_sqrt * math.sqrt(max(tj - tau, 0.0))) ** 2 for tj, xj, bw_ in zip(post_bt, post_x, post_bw))
                if sse_sqrt < best_grid_sse:
                    best_grid_sse, best_grid_tau = sse_sqrt, tau
        sum_wu4 = sum(bw_ * (tj - tau) ** 4 for tj, bw_ in zip(post_bt, post_bw))
        sum_wu2x = sum(bw_ * (tj - tau) ** 2 * (xj - a_val) for tj, xj, bw_ in zip(post_bt, post_x, post_bw))
        if sum_wu4 > 1e-12:
            c_quad = sum_wu2x / sum_wu4
            if c_quad > 0:
                sse_quad = sse_pre + sum(bw_ * (xj - a_val - c_quad * (tj - tau) ** 2) ** 2 for tj, xj, bw_ in zip(post_bt, post_x, post_bw))
                if sse_quad < best_grid_sse:
                    best_grid_sse, best_grid_tau = sse_quad, tau
        exp_a = math.exp(a_val)
        sum_wvl_u2 = sum(bw_ * (tj - tau) ** 2 for tj, bw_ in zip(post_bt, post_bw))
        sum_wvl_ux = sum(bw_ * (tj - tau) * (math.exp(xj) - exp_a) for tj, xj, bw_ in zip(post_bt, post_x, post_bw))
        if sum_wvl_u2 > 1e-12:
            s_vl = sum_wvl_ux / sum_wvl_u2
            if s_vl > 0:
                sse_vl, valid_vl = sse_pre, True
                for tj, xj, bw_ in zip(post_bt, post_x, post_bw):
                    u = tj - tau
                    pred_v = exp_a + s_vl * u
                    if pred_v <= 0.0:
                        valid_vl = False
                        break
                    res = xj - math.log(pred_v)
                    sse_vl += bw_ * res * res
                if valid_vl and sse_vl < best_grid_sse:
                    best_grid_sse, best_grid_tau = sse_vl, tau
    if best_grid_tau is None or best_grid_sse == float("inf"): return old_onset
    grid_onset = min(max(best_grid_tau, g_lo), g_hi)
    grid_onset = max(grid_onset, bt[0] + 10.0)
    if grid_onset < old_onset - 8.0: return old_onset
    if abs(grid_onset - old_onset) > 30.0:
        old_tau = old_onset
        old_s_idx = bisect_left(bt, old_tau)
        old_n_pre, old_n_post = old_s_idx - w0_idx, m - old_s_idx
        old_sse = float("inf")
        if old_n_pre >= 2 and old_n_post >= 2:
            opw = sum(bw[j] for j in range(w0_idx, old_s_idx))
            if opw > 0:
                opwx = sum(bw[j] * x[j] for j in range(w0_idx, old_s_idx))
                oa = opwx / opw
                o_sse_pre = sum(bw[j] * (x[j] - oa) ** 2 for j in range(w0_idx, old_s_idx))
                opost_bt, opost_x, opost_bw = [bt[j] for j in range(old_s_idx, m)], [x[j] for j in range(old_s_idx, m)], [bw[j] for j in range(old_s_idx, m)]
                s2 = sum(bw_ * (tj - old_tau) ** 2 for tj, bw_ in zip(opost_bt, opost_bw))
                sx = sum(bw_ * (tj - old_tau) * (xj - oa) for tj, xj, bw_ in zip(opost_bt, opost_x, opost_bw))
                if s2 > 1e-12:
                    sl = sx / s2
                    if sl > 0:
                        c_ = o_sse_pre + sum(bw_ * (xj - oa - sl * (tj - old_tau)) ** 2 for tj, xj, bw_ in zip(opost_bt, opost_x, opost_bw))
                        old_sse = min(old_sse, c_)
                sq_su2 = sum(bw_ * max(tj - old_tau, 0.0) for tj, bw_ in zip(opost_bt, opost_bw))
                sq_sumx = sum(bw_ * math.sqrt(max(tj - old_tau, 0.0)) * (xj - oa) for tj, xj, bw_ in zip(opost_bt, opost_x, opost_bw))
                if sq_su2 > 1e-12:
                    ss = sq_sumx / sq_su2
                    if ss > 0:
                        c_ = o_sse_pre + sum(bw_ * (xj - oa - ss * math.sqrt(max(tj - old_tau, 0.0))) ** 2 for tj, xj, bw_ in zip(opost_bt, opost_x, opost_bw))
                        old_sse = min(old_sse, c_)
                su4_ = sum(bw_ * (tj - old_tau) ** 4 for tj, bw_ in zip(opost_bt, opost_bw))
                su2x_ = sum(bw_ * (tj - old_tau) ** 2 * (xj - oa) for tj, xj, bw_ in zip(opost_bt, opost_x, opost_bw))
                if su4_ > 1e-12:
                    cq = su2x_ / su4_
                    if cq > 0:
                        c_ = o_sse_pre + sum(bw_ * (xj - oa - cq * (tj - old_tau) ** 2) ** 2 for tj, xj, bw_ in zip(opost_bt, opost_x, opost_bw))
                        old_sse = min(old_sse, c_)
        if old_sse < best_grid_sse: return max(old_onset, bt[0] + 10.0)
    return grid_onset
def refine_onset(tw, yw, label, tau1, tau2):
    n = len(tw)
    px, pxx = [0.0] * (n + 1), [0.0] * (n + 1)
    for i in range(n):
        px[i + 1] = px[i] + yw[i]
        pxx[i + 1] = pxx[i] + yw[i] * yw[i]
    def sse_c(a, b):
        w = b - a
        if w <= 0: return 0.0
        s = px[b] - px[a]
        return (pxx[b] - pxx[a]) - s * s / w
    if label == "spike_recovery" and tau2 is not None:
        hi = bisect_left(tw, tau2)
        lo = max(1, bisect_left(tw, tau1 - 20.0))
        best, bi = float("inf"), min(max(bisect_left(tw, tau1), lo), hi - 1)
        for i in range(lo, hi):
            c = sse_c(lo, i) + sse_c(i, hi)
            if c < best: best, bi = c, i
        return 0.5 * (tw[bi - 1] + tw[bi]) if 0 < bi < n else tw[min(bi, n - 1)]
    a, b = bisect_left(tw, tau1 - 18.0), bisect_right(tw, tau1 + 18.0)
    best, bi = float("inf"), bisect_left(tw, tau1)
    for i in range(a, b + 1):
        c = sse_c(0, i) + sse_c(i, n)
        if c < best: best, bi = c, i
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
            t, v = [p[0] for p in pairs], [p[1] for p in pairs]
            label, onset = solve(t, v)
    except: pass
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None or not math.isfinite(onset): onset = 0.0
        out = {"label": label, "onset_time": onset}
    else:
        out = {"label": label, "onset_time": None}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")
def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try: names = sorted(os.listdir(in_dir))
    except: names = []
    for name in names:
        if name.endswith(".in"):
            stem = name[:-3]
            process_file(os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out"))
if __name__ == "__main__": main()
