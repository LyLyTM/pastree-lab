import random
import unittest
from fractions import Fraction as F

from pastree.core import (
    family, marginals, marginal_score_fn, pairwise_score_fn, blend_pairwise,
    permute_rows, greedy_tree, chain_tree, expected_accepted,
    accepted_distribution, optimal_value, optimal_value_cost,
    brute_optimal_value, throughput,
)


class TestPastree(unittest.TestCase):
    def test_marginals_sum_to_one(self):
        for name in ["sticky", "alt", "peaky", "indep", "skew_sticky"]:
            q0, P = family(name)
            for row in marginals(q0, P, 6):
                self.assertEqual(sum(row), 1)

    def test_uniform_marginals_hide_conditioning(self):
        # sticky/alt/peaky: every marginal is uniform, yet P is far from it
        for name in ["sticky", "alt", "peaky"]:
            q0, P = family(name)
            for row in marginals(q0, P, 5):
                self.assertEqual(row, (F(1, 3),) * 3)
            self.assertNotEqual(P[0], (F(1, 3),) * 3)

    def test_dp_matches_brute_force(self):
        q0, P = family("skew_sticky")
        for B in range(0, 9):
            self.assertEqual(optimal_value(B, 3, q0, P),
                             brute_optimal_value(B, 3, q0, P))

    def test_pairwise_greedy_is_optimal_families(self):
        for name in ["sticky", "alt", "peaky", "indep", "skew_sticky", "uniform"]:
            q0, P = family(name)
            ps = pairwise_score_fn(q0, P)
            for B in [1, 5, 10, 20, 30]:
                e = expected_accepted(greedy_tree(B, 5, ps, 3), q0, P)
                self.assertEqual(e, optimal_value(B, 5, q0, P), (name, B))

    def test_pairwise_greedy_is_optimal_census(self):
        rng = random.Random(20261226)
        for _ in range(60):
            def row():
                a = rng.randint(1, 8)
                b = rng.randint(1, 9 - a)
                w = [a, b, 10 - a - b]
                rng.shuffle(w)
                return tuple(F(x, 10) for x in w)
            q0, P = row(), tuple(row() for _ in range(3))
            ps = pairwise_score_fn(q0, P)
            e = expected_accepted(greedy_tree(12, 4, ps, 3), q0, P)
            self.assertEqual(e, optimal_value(12, 4, q0, P))

    def test_marginal_strictly_worse_when_conditioning_exists(self):
        for name in ["sticky", "alt", "peaky", "skew_sticky"]:
            q0, P = family(name)
            em = expected_accepted(
                greedy_tree(20, 5, marginal_score_fn(q0, P, 5), 3), q0, P)
            ep = expected_accepted(
                greedy_tree(20, 5, pairwise_score_fn(q0, P), 3), q0, P)
            self.assertLess(em, ep, name)

    def test_no_conditioning_no_gap(self):
        for name in ["indep", "uniform"]:
            q0, P = family(name)
            em = expected_accepted(
                greedy_tree(20, 5, marginal_score_fn(q0, P, 5), 3), q0, P)
            ep = expected_accepted(
                greedy_tree(20, 5, pairwise_score_fn(q0, P), 3), q0, P)
            self.assertEqual(em, ep, name)

    def test_marginal_tree_is_breadth_first_under_uniform_marginals(self):
        # marginal score depends only on depth -> shallow nodes first,
        # so with B=20 the tree never reaches depth 4
        q0, P = family("sticky")
        t = greedy_tree(20, 5, marginal_score_fn(q0, P, 5), 3)
        self.assertEqual(max(len(p) for p in t), 3)
        d = accepted_distribution(t, q0, P, 5)
        self.assertEqual(d[4], 0)
        self.assertEqual(d[5], 0)
        tp = greedy_tree(20, 5, pairwise_score_fn(q0, P), 3)
        self.assertEqual(max(len(p) for p in tp), 5)
        self.assertGreater(accepted_distribution(tp, q0, P, 5)[5], 0)

    def test_distribution_consistent(self):
        q0, P = family("peaky")
        t = greedy_tree(20, 5, pairwise_score_fn(q0, P), 3)
        d = accepted_distribution(t, q0, P, 5)
        self.assertEqual(sum(d), 1)
        self.assertEqual(sum(i * d[i] for i in range(6)),
                         expected_accepted(t, q0, P))

    def test_wrong_pairwise_worse_than_marginal(self):
        q0, P = family("sticky")
        em = expected_accepted(
            greedy_tree(20, 5, marginal_score_fn(q0, P, 5), 3), q0, P)
        S = permute_rows(P, (1, 2, 0))
        ew = expected_accepted(
            greedy_tree(20, 5, pairwise_score_fn(q0, S), 3), q0, P)
        self.assertLess(ew, em)

    def test_blend_recovers_most_of_gap_early(self):
        q0, P = family("sticky")
        vals = []
        for alpha in [F(0), F(1, 4), F(1, 2), F(3, 4), F(1)]:
            S = blend_pairwise(P, q0, alpha)
            vals.append(expected_accepted(
                greedy_tree(20, 5, pairwise_score_fn(q0, S), 3), q0, P))
        self.assertEqual(vals, sorted(vals))          # non-decreasing here
        gap = vals[-1] - vals[0]
        self.assertGreater(vals[1] - vals[0], gap * F(2, 3))

    def test_chain_marginal_blind_to_direction(self):
        # alt chain: marginal chain repeats one token, pairwise follows cycle
        q0, P = family("alt")
        em = expected_accepted(chain_tree(5, marginal_score_fn(q0, P, 5), 3), q0, P)
        ep = expected_accepted(chain_tree(5, pairwise_score_fn(q0, P), 3), q0, P)
        self.assertLess(em, ep / 2 + F(1, 20))
        self.assertGreater(ep, em)

    def test_full_tree_accepts_everything(self):
        q0, P = family("sticky")
        full = sum(3 ** d for d in range(1, 6))
        e = expected_accepted(
            greedy_tree(full, 5, pairwise_score_fn(q0, P), 3), q0, P)
        self.assertEqual(e, 5)

    def test_acceptance_is_not_speedup(self):
        # verify 1/20 per node: B=20 pairwise tree loses throughput to chain
        q0, P = family("sticky")
        ps = pairwise_score_fn(q0, P)
        e_tree = expected_accepted(greedy_tree(20, 5, ps, 3), q0, P)
        e_chain = expected_accepted(chain_tree(5, ps, 3), q0, P)
        self.assertGreater(e_tree, e_chain)
        self.assertLess(throughput(e_tree, F(1, 5), F(1, 20) * 20),
                        throughput(e_chain, F(1, 5), F(1, 20) * 5))

    def test_optimal_budget_shrinks_with_verify_cost(self):
        q0, P = family("sticky")
        ps = pairwise_score_fn(q0, P)
        es = {B: expected_accepted(greedy_tree(B, 5, ps, 3), q0, P)
              for B in range(1, 61)}
        best = []
        for c in [F(1, 100), F(1, 50), F(1, 20), F(1, 10), F(1, 2)]:
            best.append(max(range(1, 61),
                            key=lambda B: throughput(es[B], F(1, 5), c * B)))
        self.assertEqual(best, sorted(best, reverse=True))
        self.assertEqual(best[-1], 1)

    def test_attention_cost_buys_less_than_flat(self):
        q0, P = family("sticky")
        for B in [10, 20, 30, 60]:
            self.assertLess(optimal_value_cost(B, 5, q0, P, lambda d: d),
                            optimal_value(B, 5, q0, P))

    def test_tree_prefix_closed_and_budget(self):
        q0, P = family("skew_sticky")
        t = greedy_tree(17, 5, pairwise_score_fn(q0, P), 3)
        self.assertEqual(len(t), 17)
        for p in t:
            if len(p) > 1:
                self.assertIn(p[:-1], t)


if __name__ == "__main__":
    unittest.main()
