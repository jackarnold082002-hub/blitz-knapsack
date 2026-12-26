#!/usr/bin/env python3
"""Exact 0/1 Knapsack, optimised for speed with exact integer arithmetic.

Per instance:
 - drop items heavier than C; zero-weight positive-value items are
   always taken; non-positive-value positive-weight items never taken.
 - all-fit shortcut.
 - constant value/weight ratio (incl. subset-sum v == w): the problem is
   maximising total weight, solved with a bitset DP over capacities
   (prefix bitsets give exact reconstruction).
 - small capacity and small n*C: DP over capacities with the decision
   rows kept as bytearrays.
 - n <= 36: meet in the middle with iteratively built subset lists.
 - otherwise (the reference shape): sort by v/w descending with exact
   cross-multiplication, incumbent = max(greedy fill, best single item),
   Dembo-Hammer fixing in pure integer arithmetic (an item whose flip
   penalty, cross-multiplied by the break item's weight, exceeds the
   likewise-scaled LP gap is fixed to its fractional-greedy decision),
   then an iterative depth-first branch and bound over the remaining
   core.  Its fractional bound uses precomputed prefix sums plus a
   binary search, so a node costs one bisect and a few integer ops --
   no per-node fraction objects anywhere.  When an item is excluded,
   the identical (w, v) items after it are excluded as a group (sound
   by symmetry: some optimal solution takes a prefix of each group).
"""
import sys, os, glob
from bisect import bisect_right
from functools import cmp_to_key


def _read_input():
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'rb') as f:
            return f.read(), None
    ins = sorted(glob.glob('/input/*.in'))
    if len(ins) == 1:
        path = ins[0]
        with open(path, 'rb') as f:
            data = f.read()
        stem = os.path.splitext(os.path.basename(path))[0]
        return data, '/output/' + stem + '.out'
    return sys.stdin.buffer.read(), None


def _emit(text, out_path):
    if out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, 'wb') as f:
            f.write(text)
    else:
        sys.stdout.buffer.write(text)


# ---------- exact sub-solvers (parallel lists ws, vs, idxs) ----------

def solve_bitset(ws, idxs, C):
    """All items share one v/w ratio: maximise total weight <= C.
    Prefix reachable-bitsets, then walk back to reconstruct one optimum."""
    mask = (1 << (C + 1)) - 1
    prefs = [1]
    R = 1
    for w in ws:
        R = (R | (R << w)) & mask
        prefs.append(R)
    W = R.bit_length() - 1
    chosen = []
    for k in range(len(ws) - 1, -1, -1):
        if (prefs[k] >> W) & 1:
            continue
        chosen.append(idxs[k])
        W -= ws[k]
    return chosen


def solve_dp(ws, vs, idxs, C):
    """DP over capacity; used only when C and n*C are small."""
    dp = [-1] * (C + 1)
    dp[0] = 0
    keep = []
    for w, v, _ix in zip(ws, vs, idxs):
        cand = [x + v if x >= 0 else -1 for x in dp[:C + 1 - w]]
        cur = dp[w:]
        keep.append(bytearray(b'\x00' * w +
                              bytes(1 if b > a else 0
                                    for a, b in zip(cur, cand))))
        dp[w:] = [a if a >= b else b for a, b in zip(cur, cand)]
    best_c = dp.index(max(dp))
    chosen = []
    c = best_c
    for i in range(len(ws) - 1, -1, -1):
        if keep[i][c]:
            chosen.append(idxs[i])
            c -= ws[i]
    return chosen


def solve_mitm(ws, vs, idxs, C):
    """Meet in the middle, n <= 36."""
    n = len(ws)
    n1 = n // 2

    def enum(lo, hi):
        subs = [(0, 0, ())]
        for k in range(lo, hi):
            w = ws[k]
            v = vs[k]
            ix = idxs[k]
            subs += [(a + w, b + v, t + (ix,))
                     for (a, b, t) in subs if a + w <= C]
        return subs

    L = enum(0, n1)
    R = enum(n1, n)
    R = sorted(R, key=lambda x: (x[0], -x[1]))
    pruned = []
    best_v = -1
    for w, v, t in R:
        if v > best_v:
            pruned.append((w, v, t))
            best_v = v
    rw = [p[0] for p in pruned]
    best_val = 0
    best_set = ()
    for w, v, t in L:
        i = bisect_right(rw, C - w) - 1
        if i >= 0:
            tot = v + pruned[i][1]
            if tot > best_val:
                best_val = tot
                best_set = t + pruned[i][2]
        elif v > best_val:
            best_val = v
            best_set = t
    return list(best_set)


def solve_bnb(ws, vs, idxs, C, best_val, best_chosen):
    """Iterative DFS branch and bound; items sorted by v/w descending.
    Returns (best_val, chosen_orig_indices) for this subproblem."""
    n = len(ws)
    if n == 0:
        return best_val, best_chosen
    PW = [0] * (n + 1)
    PV = [0] * (n + 1)
    for i in range(n):
        PW[i + 1] = PW[i] + ws[i]
        PV[i + 1] = PV[i] + vs[i]
    # group_end[i] = first index after i's run of identical (w, v)
    group_end = [0] * n
    j = 0
    while j < n:
        k = j + 1
        wj = ws[j]
        vj = vs[j]
        while k < n and ws[k] == wj and vs[k] == vj:
            k += 1
        for t in range(j, k):
            group_end[t] = k
        j = k
    best = [best_val, list(best_chosen)]
    chosen = []  # positions (into ws/vs) taken on the current path
    # stack frames: [i, rem, val, stage]  stage 0 enter, 1 took, 2 skip-only
    stack = [[0, C, 0, 0]]
    while stack:
        fr = stack[-1]
        i = fr[0]
        rem = fr[1]
        val = fr[2]
        stage = fr[3]
        if stage == 0:
            if val > best[0]:
                best[0] = val
                best[1] = [idxs[p] for p in chosen]
            if i >= n:
                stack.pop()
                continue
            # fractional bound via prefix sums + bisect (integer only):
            # items i..j-1 fill wholly, item j fractionally.
            jj = bisect_right(PW, PW[i] + rem, i + 1, n + 1) - 1
            full = val + (PV[jj] - PV[i])
            if jj >= n:
                if full <= best[0]:
                    stack.pop()
                    continue
            else:
                rem2 = rem - (PW[jj] - PW[i])
                if (full - best[0]) * ws[jj] + rem2 * vs[jj] <= 0:
                    stack.pop()
                    continue
            if ws[i] <= rem:
                fr[3] = 1
                chosen.append(i)
                stack.append([i + 1, rem - ws[i], val + vs[i], 0])
            else:
                fr[3] = 2
                stack.append([group_end[i], rem, val, 0])
            continue
        if stage == 1:
            # take child finished: undo the take, run the exclude child
            chosen.pop()
            fr[3] = 2
            stack.append([group_end[i], rem, val, 0])
            continue
        # stage 2: exclude child finished, this frame is done
        stack.pop()
    return best[0], best[1]


# ---------- per-instance driver ----------

def solve_instance(ws, vs, C):
    """ws, vs: parallel lists in original order. Returns sorted orig indices."""
    forced = []
    iw = []
    iv = []
    ii = []
    for idx in range(len(ws)):
        w = ws[idx]
        v = vs[idx]
        if w == 0:
            if v > 0:
                forced.append(idx)
            continue
        if v <= 0 or w > C:
            continue
        iw.append(w)
        iv.append(v)
        ii.append(idx)
    n = len(iw)
    if n == 0:
        return sorted(forced)
    if sum(iw) <= C:
        return sorted(forced + ii)

    # constant ratio (incl. subset-sum): bitset on weights
    w0 = iw[0]
    v0 = iv[0]
    const_ratio = True
    for k in range(1, n):
        if iv[k] * w0 != v0 * iw[k]:
            const_ratio = False
            break
    if const_ratio and C <= 2000000 and n * (C + 1) <= 400000000:
        return sorted(forced + solve_bitset(iw, ii, C))
    # small-capacity DP (kept small: branch and bound below beats it
    # on most small-C instances, DP is the safety net for tiny work)
    if C <= 200000 and n * (C + 1) <= 2000000:
        return sorted(forced + solve_dp(iw, iv, ii, C))
    # meet in the middle for small n
    if n <= 36:
        return sorted(forced + solve_mitm(iw, iv, ii, C))

    # sort by v/w descending, exact cross-multiplication
    def cmp(a, b):
        lhs = a[1] * b[0]
        rhs = b[1] * a[0]
        if lhs != rhs:
            return -1 if lhs > rhs else 1
        return 0

    items = sorted(zip(iw, iv, ii), key=cmp_to_key(cmp))
    sw = [x[0] for x in items]
    sv = [x[1] for x in items]
    si = [x[2] for x in items]

    # greedy fill incumbent + best single
    rem = C
    greedy_val = 0
    greedy_chosen = []
    for i in range(n):
        if sw[i] <= rem:
            rem -= sw[i]
            greedy_val += sv[i]
            greedy_chosen.append(si[i])
    single_i = 0
    for i in range(1, n):
        if sv[i] > sv[single_i]:
            single_i = i
    if sv[single_i] > greedy_val:
        best_val, best_chosen = sv[single_i], [si[single_i]]
    else:
        best_val, best_chosen = greedy_val, greedy_chosen

    # fractional break item
    rem = C
    b = n
    v_before = 0
    for i in range(n):
        if sw[i] <= rem:
            rem -= sw[i]
            v_before += sv[i]
        else:
            b = i
            break
    if b == n:  # cannot happen (total weight > C), safety net
        return sorted(forced + ii)
    # Dembo-Hammer fixing, all integer:
    # gap * w_b = G ; penalty_i * w_b = |v_i*w_b - w_i*v_b| ; fix iff pen > G
    wb = sw[b]
    vb = sv[b]
    G = v_before * wb + rem * vb - best_val * wb
    fixed_taken = []
    fixed_val = 0
    fixed_weight = 0
    core_pos = []
    for i in range(n):
        if i == b:
            core_pos.append(i)
            continue
        pen = sv[i] * wb - sw[i] * vb
        if pen < 0:
            pen = -pen
        if pen > G:
            if i < b:
                fixed_taken.append(i)
                fixed_val += sv[i]
                fixed_weight += sw[i]
            # i > b: fixed excluded -> dropped
        else:
            core_pos.append(i)

    cw = [sw[i] for i in core_pos]
    cv = [sv[i] for i in core_pos]
    ci = [si[i] for i in core_pos]
    core_C = C - fixed_weight
    # core warm start: greedy on the core + best single core item
    crem = core_C
    cval = 0
    cchosen = []
    for k in range(len(cw)):
        if cw[k] <= crem:
            crem -= cw[k]
            cval += cv[k]
            cchosen.append(ci[k])
    for k in range(len(cw)):
        if cw[k] <= core_C and cv[k] > cval:
            cval, cchosen = cv[k], [ci[k]]
    core_val, core_chosen = solve_bnb(cw, cv, ci, core_C, cval, cchosen)
    result = forced + [si[i] for i in fixed_taken] + core_chosen
    return sorted(result)


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b''
    p = 0
    t = nums[p]
    p += 1
    out = []
    for _ in range(t):
        n = nums[p]
        C = nums[p + 1]
        p += 2
        ws = nums[p:p + 2 * n:2]
        vs = nums[p + 1:p + 2 * n:2]
        p += 2 * n
        chosen = solve_instance(ws, vs, C)
        if chosen:
            out.append(str(len(chosen)) + ' ' + ' '.join(map(str, chosen)))
        else:
            out.append('0')
    return ('\n'.join(out) + ('\n' if out else '')).encode()


def main():
    data, out_path = _read_input()
    _emit(solve(data), out_path)


if __name__ == '__main__':
    main()
