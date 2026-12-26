#!/usr/bin/env python3
"""Exact 0/1 Knapsack.

Approach (per brief):
 - drop items heavier than C; zero-weight positive-value items always taken;
   non-positive-value positive-weight items never taken.
 - all-fit shortcut.
 - sort by v/w descending using exact integer cross-multiplication
   (functools.cmp_to_key).
 - incumbent = max(greedy fill, best single item).
 - Dembo-Hammer style fixing: with break item b (efficiency e_b = v_b/w_b)
   and fractional (LP) upper bound UB, an item whose flip penalty
   |v_i - w_i*e_b| exceeds UB - incumbent cannot be flipped in any solution
   beating the incumbent, so it is fixed to its fractional-greedy decision.
   All arithmetic is exact (fractions.Fraction).
 - the remaining free "core" is solved exactly by, in order:
   small-C DP (when C <= ~200000 and n*C feasible),
   meet-in-the-middle (n <= 34),
   otherwise DFS branch-and-bound with a fractional (LP) upper bound,
   take-branch first; when excluding an item, all following identical
   (w, v) items are skipped as a group (sound by symmetry: any optimal
   solution can be rearranged to take a prefix of an identical group,
   and the take-branch explores every prefix length).
"""
import sys, os, glob
from functools import cmp_to_key
from fractions import Fraction
sys.setrecursionlimit(1000000)

def _read_input():
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'r') as f:
            return f.read(), None
    ins = sorted(glob.glob('/input/*.in'))
    if len(ins) == 1:
        path = ins[0]
        with open(path, 'r') as f:
            data = f.read()
        stem = os.path.splitext(os.path.basename(path))[0]
        return data, '/output/' + stem + '.out'
    return sys.stdin.read(), None

def _emit(text, out_path):
    if out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, 'w') as f:
            f.write(text)
    else:
        sys.stdout.write(text)

# ---------- exact sub-solvers (items: list of (w, v, orig_idx)) ----------

def solve_dp(items, C):
    """DP over capacity; used only when C small and n*C feasible."""
    n = len(items)
    dp = [-1] * (C + 1)
    dp[0] = 0
    keep = []  # keep[i] = bytearray(C+1)
    for (w, v, _idx) in items:
        row = bytearray(C + 1)
        if w == 0:
            for c in range(C + 1):
                if dp[c] >= 0:
                    dp[c] += v; row[c] = 1
        else:
            for c in range(C, w - 1, -1):
                if dp[c - w] >= 0 and dp[c - w] + v > dp[c]:
                    dp[c] = dp[c - w] + v; row[c] = 1
        keep.append(row)
    best_c = max(range(C + 1), key=lambda c: dp[c])
    chosen = []
    c = best_c
    for i in range(n - 1, -1, -1):
        if keep[i][c]:
            chosen.append(items[i][2])
            c -= items[i][0]
    return chosen

def solve_mitm(items, C):
    """Meet-in-the-middle, n <= 34."""
    n = len(items)
    n1 = n // 2
    left, right = items[:n1], items[n1:]
    def enum(part, offset):
        res = []
        m = len(part)
        for mask in range(1 << m):
            w = v = 0; idxs = []
            for j in range(m):
                if mask >> j & 1:
                    w += part[j][0]; v += part[j][1]; idxs.append(part[j][2])
                    if w > C:
                        break
            else:
                res.append((w, v, idxs))
                continue
        return res
    L = enum(left, 0)
    R = enum(right, 0)
    # prune right: sort by weight, keep Pareto-optimal (strictly increasing v)
    R.sort(key=lambda x: (x[0], -x[1]))
    pruned = []
    best_v = -1
    for w, v, idxs in R:
        if v > best_v:
            pruned.append((w, v, idxs)); best_v = v
    import bisect
    rw = [p[0] for p in pruned]
    best = (0, [])
    for w, v, idxs in L:
        rem = C - w
        i = bisect.bisect_right(rw, rem) - 1
        if i >= 0:
            tot = v + pruned[i][1]
            if tot > best[0]:
                best = (tot, idxs + pruned[i][2])
        elif v > best[0]:
            best = (v, list(idxs))
    return best[1]

def solve_bnb(items, C, init_best_val, init_best):
    """DFS branch-and-bound, items sorted by v/w descending.
    Returns (best_val, chosen_orig_indices)."""
    n = len(items)
    ws = [it[0] for it in items]; vs = [it[1] for it in items]
    best = [init_best_val, list(init_best)]
    chosen = []

    def lp_bound(i, rem, val):
        # fractional fill from i
        b = val
        r = rem
        for j in range(i, n):
            if ws[j] <= r:
                r -= ws[j]; b += vs[j]
            else:
                # fractional part: b + r * vs[j]/ws[j]  (compare as Fraction via cross mult later)
                return Fraction(b) + Fraction(r * vs[j], ws[j])
        return Fraction(b)

    def dfs(i, rem, val):
        if val > best[0]:
            best[0] = val; best[1] = list(chosen)
        if i >= n:
            return
        if lp_bound(i, rem, val) <= best[0]:
            return
        # take branch first
        if ws[i] <= rem:
            chosen.append(items[i][2])
            dfs(i + 1, rem - ws[i], val + vs[i])
            chosen.pop()
        # exclude branch: skip following identical (w, v) items as a group
        j = i + 1
        while j < n and ws[j] == ws[i] and vs[j] == vs[i]:
            j += 1
        dfs(j, rem, val)

    dfs(0, C, 0)
    return best[0], best[1]

def solve_core(items, C, init_val, init_chosen):
    if not items:
        return init_val, init_chosen
    if C <= 200000 and len(items) * (C + 1) <= 20_000_000:
        ch = solve_dp(items, C)
        val = sum(v for (w, v, idx) in items if idx in set(ch))
        # dp returns some optimal set for the core; trust its value
        return val, ch
    if len(items) <= 34:
        ch = solve_mitm(items, C)
        val = sum(v for (w, v, idx) in items if idx in set(ch))
        return val, ch
    return solve_bnb(items, C, init_val, init_chosen)

# ---------- per-instance driver ----------

def solve_instance(raw_items, C):
    """raw_items: list of (w, v) in original order. Returns sorted list of orig indices."""
    forced = []   # always taken
    items = []    # (w, v, orig_idx)
    for idx, (w, v) in enumerate(raw_items):
        if w == 0:
            if v > 0:
                forced.append(idx)
            continue
        if v <= 0 or w > C:
            continue
        items.append((w, v, idx))
    if not items:
        return sorted(forced)
    if sum(w for w, v, _ in items) <= C:
        return sorted(forced + [idx for _, _, idx in items])

    # small-C DP shortcut on the whole instance
    if C <= 200000 and len(items) * (C + 1) <= 20_000_000:
        return sorted(forced + solve_dp(items, C))
    # meet-in-the-middle for small n
    if len(items) <= 34:
        return sorted(forced + solve_mitm(items, C))

    # sort by v/w descending, exact cross-multiplication
    def cmp(a, b):
        lhs = a[1] * b[0]; rhs = b[1] * a[0]
        if lhs != rhs:
            return -1 if lhs > rhs else 1
        return 0
    items.sort(key=cmp_to_key(cmp))
    n = len(items)
    ws = [x[0] for x in items]; vs = [x[1] for x in items]

    # greedy fill incumbent + best single
    rem = C; greedy_val = 0; greedy_chosen = []
    for i in range(n):
        if ws[i] <= rem:
            rem -= ws[i]; greedy_val += vs[i]; greedy_chosen.append(items[i][2])
    single_i = max(range(n), key=lambda i: vs[i])
    if vs[single_i] > greedy_val:
        incumbent_val, incumbent_chosen = vs[single_i], [items[single_i][2]]
    else:
        incumbent_val, incumbent_chosen = greedy_val, greedy_chosen

    # fractional break item
    rem = C; b = n; v_before = 0
    for i in range(n):
        if ws[i] <= rem:
            rem -= ws[i]; v_before += vs[i]
        else:
            b = i; break
    if b == n:  # all fit in fractional sense == all fit (handled above, safety)
        return sorted(forced + [idx for _, _, idx in items])
    ub = Fraction(v_before) + Fraction(rem * vs[b], ws[b])  # rem = leftover at break
    gap = ub - incumbent_val
    e_b_num, e_b_den = vs[b], ws[b]  # e_b = v_b / w_b

    # Dembo-Hammer style fixing with exact arithmetic:
    # penalty_i = |v_i - w_i*e_b| ; flip UB = ub - penalty_i.
    # Fix i if penalty_i > gap  (then any flipped solution has value < incumbent).
    fixed_taken = []; free = []
    fixed_weight = 0
    for i in range(n):
        if i == b:
            free.append(items[i]); continue
        penalty = abs(Fraction(vs[i]) - Fraction(ws[i] * e_b_num, e_b_den))
        if penalty > gap:
            if i < b:
                fixed_taken.append(items[i]); fixed_weight += ws[i]
            # i > b: fixed excluded -> drop it
        else:
            free.append(items[i])

    core_C = C - fixed_weight
    # incumbent restricted to the core (for B&B warm start): greedy on core
    crem = core_C; cval = 0; cchosen = []
    for (w, v, idx) in free:
        if w <= crem:
            crem -= w; cval += v; cchosen.append(idx)
    if free:
        s_i = max(range(len(free)), key=lambda i: free[i][1])
        if free[s_i][1] > cval:
            cval, cchosen = free[s_i][1], [free[s_i][2]]
    core_val, core_chosen = solve_core(free, core_C, cval, cchosen)
    result = forced + [idx for _, _, idx in fixed_taken] + core_chosen
    return sorted(result)

def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ''
    p = 0
    t = nums[p]; p += 1
    out = []
    for _ in range(t):
        n = nums[p]; C = nums[p + 1]; p += 2
        raw = []
        for _ in range(n):
            raw.append((nums[p], nums[p + 1])); p += 2
        chosen = solve_instance(raw, C)
        if chosen:
            out.append(str(len(chosen)) + ' ' + ' '.join(map(str, chosen)))
        else:
            out.append('0')
    return '\n'.join(out) + ('\n' if out else '')

def main():
    data, out_path = _read_input()
    _emit(solve(data), out_path)

if __name__ == '__main__':
    main()
