"""Exact finite model of pairwise-scored tree speculative decoding.

Self-formalised from the abstract of PASTree (arXiv:2612.38485).
Only the abstract was read; the SGLang implementation, kernels and the
1.17x / 1.14x speedups of the paper are NOT reproduced here.

Model
-----
- Target: a first-order Markov chain over a vocabulary of size V.
  q0 = distribution of the first token, P[a][b] = P(next=b | prev=a).
  All probabilities are exact ``Fraction`` objects.
- A draft *tree* is a prefix-closed set of token paths of length <= L
  with at most B nodes (root excluded).  Verification accepts the
  longest draft path that matches the target's sampled continuation,
  so the expected accepted length is

      E[accepted] = sum_{node in tree} Prob(target path = node path)

  and one bonus token is always produced, giving E[accepted] + 1
  tokens per round.
- Block-parallel drafter: knows the exact per-position *marginals*
  m_d(token) but its ranking at a position does not depend on the
  preceding token.  Marginal node score = prod_d m_d(path[d]).
- Pairwise scorer: an approximate conditional s(a, b); pairwise node
  score = q0[path[0]] * prod s(path[d-1], path[d]).  With s = P the
  score equals the true path probability.
- Builders: greedy frontier expansion by score (marginal / pairwise),
  single chain, and an exact DP optimum under a node budget or a
  topology-weighted cost budget.
"""
from fractions import Fraction
from functools import lru_cache
import math

F = Fraction


# ---------------------------------------------------------------- chains
def marginals(q0, P, L):
    """Exact per-position marginal distributions, depth 1..L."""
    V = len(q0)
    m = [tuple(q0)]
    for _ in range(1, L):
        prev = m[-1]
        m.append(tuple(sum(prev[a] * P[a][b] for a in range(V))
                       for b in range(V)))
    return m


def path_prob(path, q0, P):
    p = q0[path[0]]
    for a, b in zip(path, path[1:]):
        p *= P[a][b]
    return p


def expected_accepted(tree, q0, P):
    return sum((path_prob(p, q0, P) for p in tree), F(0))


def accepted_distribution(tree, q0, P, L):
    """Exact distribution of accepted length 0..L (bonus excluded)."""
    V = len(q0)
    dist = [F(0)] * (L + 1)

    def rec(path, prob):
        # prob = Prob(target prefix == path); path may be () (root)
        depth = len(path)
        if depth == L:
            dist[L] += prob
            return
        row = q0 if depth == 0 else P[path[-1]]
        for t in range(V):
            child = path + (t,)
            if child in tree:
                rec(child, prob * row[t])
            else:
                dist[depth] += prob * row[t]

    rec((), F(1))
    return dist


# ---------------------------------------------------------------- scores
def marginal_score_fn(q0, P, L):
    m = marginals(q0, P, L)
    return lambda path: math.prod(m[d][path[d]] for d in range(len(path)))


def pairwise_score_fn(q0, S):
    def score(path):
        p = q0[path[0]]
        for a, b in zip(path, path[1:]):
            p *= S[a][b]
        return p
    return score


def blend_pairwise(P, q0, alpha):
    """s(a,b) = alpha*P(b|a) + (1-alpha)*q0[b]: alpha=1 exact, 0 = marginal-like."""
    V = len(q0)
    return tuple(tuple(alpha * P[a][b] + (1 - alpha) * q0[b]
                       for b in range(V)) for a in range(V))


def permute_rows(P, perm):
    """Pairwise scorer that confuses contexts: row a replaced by row perm[a]."""
    return tuple(P[perm[a]] for a in range(len(P)))


# ---------------------------------------------------------------- builders
def greedy_tree(B, L, score, V):
    """Expand the highest-score frontier node until B nodes are placed."""
    tree = set()
    frontier = [(t,) for t in range(V)]
    while len(tree) < B and frontier:
        frontier.sort(key=lambda p: (-score(p), p))
        node = frontier.pop(0)
        tree.add(node)
        if len(node) < L:
            frontier.extend(node + (t,) for t in range(V))
    return frozenset(tree)


def chain_tree(L, score, V):
    """Single path: at each depth take the child with the best score."""
    path = ()
    tree = set()
    for _ in range(L):
        best = max(range(V), key=lambda t: (score(path + (t,)), -t))
        path = path + (best,)
        tree.add(path)
    return frozenset(tree)


def _dp_value(B, L, q0, P, node_cost):
    """Exact max E[accepted] over prefix-closed trees with total
    node_cost(depth) <= B.  node_cost(depth) is a positive int.

    Integer-scaled DP: with P = A/D (integer A) and q0 = a0/D0,
    G(last, depth, budget) = f(last, depth, budget) * D**(L-depth)
    is an integer, where f is the max conditional reach-probability
    sum strictly below that node.  All arithmetic stays exact.
    """
    V = len(q0)
    D = 1
    for row in P:
        for x in row:
            D = D * x.denominator // math.gcd(D, x.denominator)
    A = [[int(P[a][b] * D) for b in range(V)] for a in range(V)]
    D0 = 1
    for x in q0:
        D0 = D0 * x.denominator // math.gcd(D0, x.denominator)
    a0 = [int(x * D0) for x in q0]
    powD = [D ** k for k in range(L + 1)]

    @lru_cache(maxsize=None)
    def G(last, depth, budget):
        if budget <= 0 or depth == L:
            return 0
        best = [-1] * (budget + 1)
        best[0] = 0
        c = node_cost(depth + 1)
        scale = powD[L - depth - 1]
        for i in range(V):
            nb = [-1] * (budget + 1)
            ai = A[last][i]
            for used in range(budget + 1):
                if best[used] < 0:
                    continue
                if best[used] > nb[used]:
                    nb[used] = best[used]
                k = c
                while used + k <= budget:
                    v = best[used] + ai * (scale + G(i, depth + 1, k - c))
                    if v > nb[used + k]:
                        nb[used + k] = v
                    k += 1
            best = nb
        return max(best)

    best = [-1] * (B + 1)
    best[0] = 0
    c = node_cost(1)
    scale = powD[L - 1]
    for i in range(V):
        nb = [-1] * (B + 1)
        for used in range(B + 1):
            if best[used] < 0:
                continue
            if best[used] > nb[used]:
                nb[used] = best[used]
            k = c
            while used + k <= B:
                v = best[used] + a0[i] * (scale + G(i, 1, k - c))
                if v > nb[used + k]:
                    nb[used + k] = v
                k += 1
        best = nb
    return F(max(best), D0 * powD[L - 1] if L >= 1 else D0)


def optimal_value(B, L, q0, P):
    """Exact optimum E[accepted] with at most B nodes."""
    return _dp_value(B, L, q0, P, lambda depth: 1)


def optimal_value_cost(B, L, q0, P, node_cost):
    """Exact optimum E[accepted] with sum of node_cost(depth) <= B."""
    return _dp_value(B, L, q0, P, node_cost)


def brute_optimal_value(B, L, q0, P):
    """Exhaustive optimum over prefix-closed sets (small sizes only).

    Enumerates prefix-closed sets of size <= B by recursion over nodes
    ordered by depth; excluding a node excludes its whole subtree.
    """
    V = len(q0)
    nodes = []

    def gen(path):
        if len(path) == L:
            return
        for t in range(V):
            nodes.append(path + (t,))
            gen(path + (t,))

    gen(())
    nodes.sort(key=lambda p: (len(p), p))
    best = [F(0)]
    tree = set()

    def rec(i):
        if i == len(nodes):
            v = expected_accepted(tree, q0, P)
            if v > best[0]:
                best[0] = v
            return
        node = nodes[i]
        if len(node) > 1 and node[:-1] not in tree:
            rec(i + 1)          # subtree excluded with its parent
            return
        rec(i + 1)              # exclude node (and hence its subtree)
        if len(tree) < B:
            tree.add(node)
            rec(i + 1)
            tree.discard(node)

    rec(0)
    return best[0]


# ---------------------------------------------------------------- cost model
def throughput(e_accepted, draft_cost, verify_cost):
    """Tokens per unit cost; one bonus token per round is included."""
    return (e_accepted + 1) / (draft_cost + verify_cost)


def tree_verify_cost(tree, per_node, per_depth= F(0)):
    """Flat per-node cost plus optional attention-like sum-of-depths cost."""
    return per_node * len(tree) + per_depth * sum(len(p) for p in tree)


# ---------------------------------------------------------------- families
def family(name, V=3):
    """Named exact chains.  Returns (q0, P)."""
    if name == "sticky":          # P(stay)=3/5, uniform marginals
        P = tuple(tuple(F(3, 5) if a == b else F(1, 5)
                        for b in range(V)) for a in range(V))
        q0 = tuple(F(1, V) for _ in range(V))
    elif name == "alt":           # P(next cyclic)=3/5, uniform marginals
        P = tuple(tuple(F(3, 5) if b == (a + 1) % V else F(1, 5)
                        for b in range(V)) for a in range(V))
        q0 = tuple(F(1, V) for _ in range(V))
    elif name == "peaky":         # P(stay)=4/5, uniform marginals
        P = tuple(tuple(F(4, 5) if a == b else F(1, 10)
                        for b in range(V)) for a in range(V))
        q0 = tuple(F(1, V) for _ in range(V))
    elif name == "indep":         # no conditioning to learn
        q0 = (F(1, 2), F(1, 3), F(1, 6))
        P = tuple(q0 for _ in range(V))
    elif name == "skew_sticky":   # skewed start, sticky transitions
        q0 = (F(3, 5), F(1, 5), F(1, 5))
        P = tuple(tuple(F(3, 5) if a == b else F(1, 5)
                        for b in range(V)) for a in range(V))
    elif name == "uniform":
        q0 = tuple(F(1, V) for _ in range(V))
        P = tuple(q0 for _ in range(V))
    else:
        raise ValueError(name)
    return q0, P
