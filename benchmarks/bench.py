"""Benchmark tables for pastree-lab.  Run: python3 -m benchmarks.bench"""
from fractions import Fraction as F
import itertools
import random
import time

from pastree.core import (
    family, marginals, marginal_score_fn, pairwise_score_fn, blend_pairwise,
    permute_rows, greedy_tree, chain_tree, expected_accepted,
    accepted_distribution, optimal_value, optimal_value_cost,
    throughput, tree_verify_cost,
)


def fmt(x, nd=4):
    return f"{float(x):.{nd}f}"


def table1_families():
    print("== 1. E[accepted] by family and node budget B (V=3, L=5) ==")
    print("family      B   marginal  pairwise   optimal  chain-marg chain-pair")
    for name in ["sticky", "alt", "peaky", "indep", "skew_sticky", "uniform"]:
        q0, P = family(name)
        ms = marginal_score_fn(q0, P, 5)
        ps = pairwise_score_fn(q0, P)
        cm = expected_accepted(chain_tree(5, ms, 3), q0, P)
        cp = expected_accepted(chain_tree(5, ps, 3), q0, P)
        for B in [5, 10, 15, 20, 30, 60]:
            gm = expected_accepted(greedy_tree(B, 5, ms, 3), q0, P)
            gp = expected_accepted(greedy_tree(B, 5, ps, 3), q0, P)
            ov = optimal_value(B, 5, q0, P)
            print(f"{name:11s} {B:3d}  {fmt(gm)}    {fmt(gp)}    {fmt(ov)}"
                  f"   {fmt(cm)}     {fmt(cp)}")


def table2_pairwise_quality():
    print("\n== 2. Pairwise scorer quality (sticky, B=20, L=5) ==")
    q0, P = family("sticky")
    ms = marginal_score_fn(q0, P, 5)
    print("marginal greedy:", fmt(expected_accepted(greedy_tree(20, 5, ms, 3), q0, P)))
    for alpha in [F(0), F(1, 4), F(1, 2), F(3, 4), F(1)]:
        S = blend_pairwise(P, q0, alpha)
        e = expected_accepted(greedy_tree(20, 5, pairwise_score_fn(q0, S), 3), q0, P)
        print(f"blend alpha={float(alpha):.2f}  E={fmt(e)}")
    # scorer that confuses contexts (rows rotated): believes alt, truth sticky
    for label, S in [("rows rotated +1", permute_rows(P, (1, 2, 0))),
                     ("rows rotated +2", permute_rows(P, (2, 0, 1)))]:
        e = expected_accepted(greedy_tree(20, 5, pairwise_score_fn(q0, S), 3), q0, P)
        print(f"{label}: E={fmt(e)}")
    q0a, Pa = family("alt")
    S = permute_rows(Pa, (1, 2, 0))
    e = expected_accepted(greedy_tree(20, 5, pairwise_score_fn(q0a, S), 3), q0a, Pa)
    print(f"alt truth, rows rotated: E={fmt(e)}")


def table3_verify_cost():
    print("\n== 3. Throughput vs per-node verify cost (sticky, L=5, draft=1/5) ==")
    print("cost/node  bestB-pair  thr-pair  bestB-marg  thr-marg  thr-chain-pair  thr-nospec")
    q0, P = family("sticky")
    ms = marginal_score_fn(q0, P, 5)
    ps = pairwise_score_fn(q0, P)
    e_chain = expected_accepted(chain_tree(5, ps, 3), q0, P)
    e_by_b = [{B: expected_accepted(greedy_tree(B, 5, score, 3), q0, P)
               for B in range(1, 61)} for score in (ps, ms)]
    for c in [F(0), F(1, 100), F(1, 50), F(1, 20), F(1, 10), F(1, 5), F(1, 2), F(1)]:
        rows = []
        for es in e_by_b:
            best = max(((throughput(es[B], F(1, 5), c * B), B)
                        for B in range(1, 61)), key=lambda t: t[0])
            rows.append(best)
        thr_chain = throughput(e_chain, F(1, 5), c * 5)
        print(f"{float(c):.3f}      {rows[0][1]:3d}       {fmt(rows[0][0])}"
              f"    {rows[1][1]:3d}       {fmt(rows[1][0])}   {fmt(thr_chain)}"
              f"        {fmt(F(1))}")


def table4_topology_cost():
    print("\n== 4. Topology verify cost: flat/node vs sum-of-depths attention ==")
    print("sticky L=5; budget in cost units; E[accepted] of exact DP optimum")
    q0, P = family("sticky")
    for B in [10, 20, 30, 45, 60, 90]:
        flat = optimal_value(B, 5, q0, P)
        attn = optimal_value_cost(B, 5, q0, P, lambda d: d)
        print(f"budget={B:3d}  flat={fmt(flat)}  attention-depth={fmt(attn)}")
    # greedy pairwise tree evaluated under both cost shapes at equal nodes
    ps = pairwise_score_fn(q0, P)
    for B in [10, 20, 30]:
        t = greedy_tree(B, 5, ps, 3)
        print(f"greedy-pair B={B}: nodes={len(t)} sum-depth="
              f"{sum(len(p) for p in t)} max-depth={max(len(p) for p in t)}"
              f" E={fmt(expected_accepted(t, q0, P))}")


def table5_census_random():
    print("\n== 5. Census of random rational chains (V=3, L=4, B=12) ==")
    rng = random.Random(20261226)
    n = 300
    gaps_m, gaps_p, pair_opt, marg_opt, pair_better = [], [], 0, 0, 0
    for _ in range(n):
        def row():
            # positive weights summing to 10: fixed denominator 10
            a = rng.randint(1, 8)
            b = rng.randint(1, 9 - a)
            w = [a, b, 10 - a - b]
            rng.shuffle(w)
            return tuple(F(x, 10) for x in w)
        q0 = row()
        P = tuple(row() for _ in range(3))
        ms = marginal_score_fn(q0, P, 4)
        ps = pairwise_score_fn(q0, P)
        em = expected_accepted(greedy_tree(12, 4, ms, 3), q0, P)
        ep = expected_accepted(greedy_tree(12, 4, ps, 3), q0, P)
        ov = optimal_value(12, 4, q0, P)
        gaps_m.append(ov - em)
        gaps_p.append(ov - ep)
        pair_opt += ep == ov
        marg_opt += em == ov
        pair_better += ep > em
    print(f"chains={n} pairwise=optimal {pair_opt}/{n}, marginal=optimal "
          f"{marg_opt}/{n}, pairwise>marginal {pair_better}/{n}")
    print(f"mean gap marginal={fmt(sum(gaps_m) / n)} max={fmt(max(gaps_m))}; "
          f"mean gap pairwise={fmt(sum(gaps_p) / n)} max={fmt(max(gaps_p))}")


def table6_draft_cost():
    print("\n== 6. Draft cost shape: block-parallel fixed vs AR per-depth ==")
    print("sticky B=20 pairwise tree; verify 1/20 per node")
    q0, P = family("sticky")
    ps = pairwise_score_fn(q0, P)
    t = greedy_tree(20, 5, ps, 3)
    e = expected_accepted(t, q0, P)
    verify = F(1, 20) * 20
    for label, draft in [("block fixed 1/5", F(1, 5)),
                         ("AR 1/5 per depth (x5)", F(1)),
                         ("AR 1/5 per node (x20)", F(4))]:
        print(f"{label}: E={fmt(e)} throughput={fmt(throughput(e, draft, verify))}")
    e_chain = expected_accepted(chain_tree(5, ps, 3), q0, P)
    print(f"chain block fixed: E={fmt(e_chain)} "
          f"throughput={fmt(throughput(e_chain, F(1, 5), F(1, 20) * 5))}")


def table7_depth_vocab():
    print("\n== 7. Depth and vocab scaling (sticky-like P(stay)=3/5) ==")
    for V in [2, 3, 4, 6]:
        P = tuple(tuple(F(3, 5) if a == b else F(2, 5) / (V - 1)
                        for b in range(V)) for a in range(V))
        q0 = tuple(F(1, V) for _ in range(V))
        for L, B in [(4, 15), (6, 30), (8, 60)]:
            ms = marginal_score_fn(q0, P, L)
            ps = pairwise_score_fn(q0, P)
            em = expected_accepted(greedy_tree(B, L, ms, V), q0, P)
            ep = expected_accepted(greedy_tree(B, L, ps, V), q0, P)
            print(f"V={V} L={L} B={B}: marginal={fmt(em)} pairwise={fmt(ep)}")


def table8_distribution():
    print("\n== 8. Accepted-length distribution (sticky, B=20, L=5) ==")
    q0, P = family("sticky")
    for label, score in [("marginal", marginal_score_fn(q0, P, 5)),
                         ("pairwise", pairwise_score_fn(q0, P))]:
        t = greedy_tree(20, 5, score, 3)
        d = accepted_distribution(t, q0, P, 5)
        print(label, [fmt(x) for x in d],
              "P(0)=", fmt(d[0]), "P(full)=", fmt(d[5]))


def table9_marginal_ties():
    print("\n== 9. Marginal tie-breaking (uniform marginals: every score ties) ==")
    print("sticky B=20: E over all 6 token relabellings of lexicographic greedy")
    q0, P = family("sticky")
    vals = []
    for perm in itertools.permutations(range(3)):
        # relabel tokens: marginal scores are unchanged (uniform), but the
        # lexicographic tie-break builds a differently shaped tree
        Pp = tuple(tuple(P[perm[a]][perm[b]] for b in range(3)) for a in range(3))
        ms = marginal_score_fn(q0, Pp, 5)
        vals.append(expected_accepted(greedy_tree(20, 5, ms, 3), q0, Pp))
    print("values:", [fmt(v) for v in vals])
    # random tie-breaking, seeded estimate
    rng = random.Random(7)
    tot = F(0)
    trials = 200
    ms = marginal_score_fn(q0, P, 5)
    for _ in range(trials):
        jitter = {}
        def score(p, jitter=jitter):
            if p not in jitter:
                jitter[p] = rng.random()
            return ms(p) + F(jitter[p]).limit_denominator(10 ** 6) / 10 ** 6
        tot += expected_accepted(greedy_tree(20, 5, score, 3), q0, P)
    print(f"random tie-break mean E over {trials} seeded trees: "
          f"{fmt(tot / trials)} (estimate)")


def table10_bonus_and_saturation():
    print("\n== 10. Saturation: E[accepted] as B grows to full tree (sticky L=5) ==")
    q0, P = family("sticky")
    ps = pairwise_score_fn(q0, P)
    full = sum(3 ** d for d in range(1, 6))
    print("full tree nodes:", full)
    for B in [5, 10, 20, 40, 80, 160, full]:
        e = expected_accepted(greedy_tree(B, 5, ps, 3), q0, P)
        print(f"B={B:3d} E={fmt(e)} tokens/round={fmt(e + 1)} "
              f"marginal node value~{fmt(e / B)}")


def main():
    t0 = time.time()
    table1_families()
    table2_pairwise_quality()
    table3_verify_cost()
    table4_topology_cost()
    table5_census_random()
    table6_draft_cost()
    table7_depth_vocab()
    table8_distribution()
    table9_marginal_ties()
    table10_bonus_and_saturation()
    print(f"\n({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
