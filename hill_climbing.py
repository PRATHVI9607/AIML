from math import *


def hill_climb(f, x, step, iters):
    for i in range(iters):
        best = max((x - step, x + step), key=f)
        if f(best) <= f(x):
            return x, f(x), i
        x = best
    return x, f(x), iters


expr = input('Enter f(x), e.g. -(x-3)**2 + 5 or sin(x) + x/5: ')
start = float(input('Start x: '))
step = float(input('Step size: '))
if step <= 0:
    print('Invalid input: step size must be greater than 0.')
    exit()
iters = 1000

f = lambda x: eval(expr.replace('^', '**'))

try:
    x, fx, steps = hill_climb(f, start, step, iters)
except Exception as e:
    print(f'Could not evaluate f(x) = {expr}: {e}')
else:
    print(f'Max found at x = {x:.4f}, f(x) = {fx:.4f} after {steps} steps')
    if steps == iters:
        print(f'Warning: stopped after {iters} moves. f may keep rising, so this is not a peak.')
