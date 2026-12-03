import math


def alpha_beta(values, branching, alpha, beta, maximizing):
    if not branching:
        return values[0]
    size = len(values) // branching[0]
    best = -math.inf if maximizing else math.inf
    for start in range(0, len(values), size):
        score = alpha_beta(values[start:start + size], branching[1:], alpha, beta, not maximizing)
        if maximizing:
            best, alpha = max(best, score), max(alpha, score)
        else:
            best, beta = min(best, score), min(beta, score)
        if beta <= alpha and start + size < len(values):
            print(f'Pruned {values[start + size:]}: alpha={alpha} >= beta={beta}')
            break
    return best


branching = [int(v) for v in input('Branching factor at each level, top to bottom (e.g. 3 2): ').split()]
leaves = [int(v) for v in input('Leaf values, left to right: ').split()]

if any(b < 1 for b in branching):
    print('Invalid input: every branching factor must be at least 1.')
elif len(leaves) != math.prod(branching):
    print(f'Invalid input: you need exactly {math.prod(branching)} leaves.')
else:
    print('Best value:', alpha_beta(leaves, branching, -math.inf, math.inf, True))
