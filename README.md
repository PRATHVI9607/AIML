# AI / ML Algorithms from Scratch

Classic Artificial Intelligence and Machine Learning algorithms written from scratch in plain Python and NumPy, with no ML libraries. Every program is short enough to read in one sitting. This README explains each algorithm from first principles, then walks through every program line by line.

**Author:** PRATHVI9607

---

## Contents

| # | Program | Topic | Type |
|---|---------|-------|------|
| 1 | [tictactoe.py](tictactoe.py) | Minimax game search (play against the computer) | Adversarial search |
| 2 | [alpha_beta.py](alpha_beta.py) | Minimax with Alpha-Beta pruning on a fixed tree | Adversarial search |
| 3 | [hill_climbing.py](hill_climbing.py) | Hill climbing to maximize a single-variable function $f(x)$ | Local search / optimization |
| 4 | [knn.py](knn.py) | k-Nearest Neighbours classifier | Supervised learning |
| 5 | [kmeans.py](kmeans.py) | K-Means clustering with k-means++ initialization | Unsupervised learning |
| 6 | [logistic_regression.py](logistic_regression.py) | Logistic regression trained by gradient descent | Supervised learning |
| 7 | [naive_bayes.py](naive_bayes.py) | Gaussian Naive Bayes classifier | Supervised / probabilistic |
| 8 | [eight_puzzle.py](eight_puzzle.py) | 8-puzzle solver using A* search | Informed (heuristic) search |
| 9 | [working/](working/) | Programs 4-7 run on the real **Iris** dataset | Real-data versions |
| 10 | [evaluation/](evaluation/) | Programs 4-7 on Iris with confusion matrices, precision/recall/F1, ROC curve and graphs | Model evaluation |

## Requirements and how to run

- Python 3.8 or newer (tested on Python 3.14)
- NumPy (`pip install numpy`). Only programs 4-7, 9 and 10 need it. Programs 1-3 and 8 use only the standard library.
- Matplotlib (`pip install matplotlib`). Only program 10 needs it, for the graphs.

```bash
python3 tictactoe.py          # interactive game, type a cell number 0-8
python3 alpha_beta.py
python3 hill_climbing.py
python3 knn.py
python3 kmeans.py
python3 logistic_regression.py
python3 naive_bayes.py
python3 eight_puzzle.py       # type a board, e.g. 8 6 7 2 5 4 3 0 1

cd working
python3 knn_iris.py
python3 kmeans_iris.py
python3 logistic_regression_iris.py
python3 naive_bayes_iris.py

cd ../evaluation
python3 knn.py                # asks for test size and k
python3 naive_bayes.py        # asks for test size
python3 logistic_regression.py  # asks for test size, learning rate, iterations
python3 kmeans.py             # asks for k
```

---

# 1. Tic Tac Toe with Minimax — [tictactoe.py](tictactoe.py)

## The algorithm from scratch

### Games as trees

Tic Tac Toe is a **two-player, zero-sum, perfect-information** game:

- **Two-player:** you (O) and the computer (X) take turns.
- **Zero-sum:** a win for one player is a loss for the other. One number, the *score*, describes how good a position is for X. Whatever is good for X is equally bad for O.
- **Perfect information:** both players see the whole board. There is no hidden information and no dice.

Every such game can be drawn as a **game tree**:

- The **root** is the current board.
- Each **branch** is one legal move.
- Each **child** is the board after that move.
- The **leaves** are finished games (a win or a draw).

```
                 current board  (X to move)
              /        |         \
         X in 1     X in 2   ...  X in 8        <- X picks one
         /   \       /   \
     O in 2  O in 3 ...               ...       <- O replies
       ...
     leaves: X wins (+), O wins (-), draw (0)
```

### Scoring the leaves

A finished game gets a score from X's point of view:

| Result | Score |
|--------|-------|
| X (computer) wins | positive (`10 - depth`) |
| O (you) win | negative (`depth - 10`) |
| Draw | `0` |

### The Minimax rule

X wants the score as **high** as possible, so X is the **MAX** player. O wants it as **low** as possible, so O is the **MIN** player. Assume both players play perfectly. Then the value of any position is:

- **Leaf:** its score.
- **X to move:** the **maximum** of its children's values. X picks the best move for X.
- **O to move:** the **minimum** of its children's values. O picks the best move for O.

The definition is **recursive**: to know a position's value you need its children's values, and so on down to the leaves. When the recursion returns to the root, the computer plays the move whose child has the best value. That move is optimal: no opponent strategy can do better against it. Tic Tac Toe played perfectly by both sides is a draw, so you can at best draw against this program.

### Why subtract the depth?

`depth` counts how many moves have been made since the search started. Without it, a win in 1 move and a win in 5 moves would both score `+10`, and the computer might wander around before winning.

- **Win:** `10 - depth`. Winning sooner (smaller depth) scores higher, so the computer takes the quickest win.
- **Loss:** `depth - 10`. Losing later (bigger depth) is less negative, so if a loss can't be avoided, the computer delays it as long as possible.

### Backtracking

Instead of copying the board for every child, the program **places a symbol, recurses, then removes the symbol**. One list is reused for the whole search. This technique is called *backtracking*.

### Cost

There are at most 9! = 362,880 move orders, and fewer real games because many end early (255,168 complete games). After your first move, at most 8! = 40,320 orders remain, so a full search is instant. For bigger games like chess, full Minimax is impossible, which is why Alpha-Beta pruning (program 2) and depth limits exist.

## Line by line

The board `b` is a list of 9 strings. Each cell holds `' '` (empty), `'X'` or `'O'`. Indexes map to the grid like this:

```
0 | 1 | 2
3 | 4 | 5
6 | 7 | 8
```

**Winning lines**

- **L1** `WINS = [(0, 1, 2), ...]`: all 8 ways to win: 3 rows `(0,1,2) (3,4,5) (6,7,8)`, 3 columns `(0,3,6) (1,4,7) (2,5,8)` and 2 diagonals `(0,4,8) (2,4,6)`.

**`winner(b)`: who has won?**

- **L3** Defines the function. It takes the board.
- **L4** `for x, y, z in WINS:` loops over every winning line and unpacks the three cell indexes.
- **L5** `if b[x] != ' ' and b[x] == b[y] == b[z]:` The first cell must not be empty, otherwise three empty cells would count as a "win". Python's chained comparison `b[x] == b[y] == b[z]` means all three cells are equal.
- **L6** `return b[x]` returns the winning symbol, `'X'` or `'O'`.
- If the loop finishes without a match, the function ends and Python returns `None` automatically, meaning nobody has won.

**`minimax(b, depth, computer)`: the search**

- **L8** Takes the board, the current depth (moves since the search began) and `computer`, which is `True` when it is X's turn. It returns a pair `(score, best_move)`.
- **L9** `w = winner(b)` checks whether the game has already been won.
- **L10-11** If someone won, return the depth-adjusted score: `10 - depth` for X, `depth - 10` for O. The move is `None` because the game is over.
- **L12-13** `if ' ' not in b:` If no empty cell is left and nobody won, it is a draw: return `0, None`.
- **L14** `best = (-100 if computer else 100), None` starts with an impossible worst score. For MAX (X), any real score beats `-100`. For MIN (O), any real score beats `100`.
- **L15** `for i in range(9):` tries every cell.
- **L16** `if b[i] == ' ':` only empty cells are legal moves.
- **L17** `b[i] = 'X' if computer else 'O'` makes the move for whoever's turn it is.
- **L18** `score = minimax(b, depth + 1, not computer)[0]` recurses. The other player moves next (`not computer`), one move deeper (`depth + 1`). `[0]` keeps only the score, because only the top level needs the move.
- **L19** `b[i] = ' '` **undoes the move** (backtracking), so the board is unchanged for the next trial.
- **L20** `if score > best[0] if computer else score < best[0]:` This is a conditional expression and reads as `(score > best[0]) if computer else (score < best[0])`. MAX keeps a higher score. MIN keeps a lower one.
- **L21** `best = score, i` remembers the new best score and the cell that produced it.
- **L22** `return best` returns `(best_score, best_cell)`.

**`show(b)`: print the board**

- **L25** `for r in (0, 3, 6):` the starting index of each row.
- **L26** For the 3 cells of the row (`range(r, r + 3)`), show the symbol, or the cell's number if it is empty, so you know what to type. `' | '.join(...)` puts separators between them.
- **L27** `print()` adds a blank line after the board.

**`game_over(b)`: has the game ended?**

- **L30** Builds the end message in one expression.
  - `{'X': 'Computer wins!', 'O': 'You win!'}.get(winner(b))` looks up the winner. `.get` returns `None` if there is no winner.
  - `or (' ' not in b and 'Draw!')` runs only when the first part is `None`. If the board is full, `and` gives `'Draw!'`. Otherwise it gives `False`.
  - So `msg` is a message string, or a falsy value if the game continues.
- **L31-32** Print the message if there is one.
- **L33** `return bool(msg)` returns `True` if the game is over.

**Main game loop**

- **L35** `b = [' '] * 9` creates an empty board.
- **L36-37** Prints the title and the empty, numbered board.
- **L38** `while True:` repeats until a `break`.
- **L39** `move = input(...).strip()` reads your move and removes stray spaces.
- **L40** The list `[str(i) for i in range(9) if b[i] == ' ']` contains the numbers of the empty cells, as strings. If your input isn't one of them (a taken cell, a letter, `9`, ...)...
- **L41-42** ...print an error and `continue` back to the top of the loop to ask again.
- **L43** `b[int(move)] = 'O'` places your O.
- **L44** Shows the board.
- **L45-46** Stops if your move ended the game.
- **L47** `cell = minimax(b, 0, True)[1]` searches from the current board, at depth 0, with X to move, and takes the best move (`[1]`).
- **L48** `b[cell] = 'X'` plays the computer's move.
- **L49-50** Announces and shows it.
- **L51-52** Stops if the computer's move ended the game.

Sample session:

```
Your move (0-8): 4          <- you take the centre
Computer plays 0            <- computer takes a corner (the best reply)
X | 1 | 2
3 | O | 5
6 | 7 | 8
```

---

# 2. Alpha-Beta Pruning — [alpha_beta.py](alpha_beta.py)

## The algorithm from scratch

### The problem with plain Minimax

Minimax visits **every** node of the game tree. A tree with branching factor $b$ (moves per position) and depth $d$ has $b^d$ leaves. That number explodes quickly: chess has $b \approx 35$, so looking 10 moves ahead means about $35^{10} \approx 2.7 \times 10^{15}$ leaves.

### The key insight

Often part of the tree **cannot change the final answer**, so there is no need to look at it. Alpha-Beta pruning returns **exactly the same value as Minimax** while skipping those parts.

The algorithm carries two numbers down the tree:

- **α (alpha):** the best score the **MAX** player is already guaranteed somewhere on the path from the root. It starts at $-\infty$ and only goes up.
- **β (beta):** the best score the **MIN** player is already guaranteed somewhere on the path from the root. It starts at $+\infty$ and only goes down.

The real value of the game is always somewhere in the window $[\alpha, \beta]$.

**Pruning rule:** as soon as $\beta \le \alpha$ at a node, stop exploring its remaining children.

**Why that is safe, with an example:** suppose MAX already has a move worth 5 (α = 5). MAX now looks at a second move, where MIN replies. MIN's first reply there is worth 2, so MIN can force a value of **at most 2** in this branch (β = 2). MAX would never choose this branch, because 5 beats anything ≤ 2. Whatever the other replies are worth, they cannot matter, so they are skipped.

### How much does it save?

- **Worst case:** if the best moves happen to be checked last, nothing is pruned and the cost stays $O(b^d)$.
- **Best case:** if the best moves are checked first, the cost drops to about $O(b^{d/2})$. That means you can search **twice as deep** in the same time.

## The tree used in the program

The tree is a full binary tree of depth 3 with **heap numbering**: the root is node 1, and the children of node `n` are `2n` and `2n+1`. With this numbering, no tree structure has to be stored.

```
Level 0 (MAX)                    1
                          /             \
Level 1 (MIN)            2               3
                      /     \         /     \
Level 2 (MAX)        4       5       6       7
                    / \     / \     / \     / \
Level 3 (leaves)   8   9  10  11  12  13  14  15
values:            3   5   6   9   1   2   0  -1
```

### Step-by-step trace

1. Node 4 (MAX) = max(3, 5) = **5**. Node 2 (MIN) now knows it can force ≤ 5, so β = 5.
2. Node 5 (MAX, with α = −∞ and β = 5) sees leaf 10 = **6**, so α = 6. Now α = 6 ≥ β = 5: **prune leaf 11 (value 9)**. MIN at node 2 already has 5, so it would never allow a node worth ≥ 6.
3. Node 2 = min(5, 6) = **5**. The root (MAX) now has α = 5.
4. Node 6 (MAX, with α = 5 and β = +∞) = max(1, 2) = **2**. Node 3 (MIN) sets β = 2. Now β = 2 ≤ α = 5: **prune node 7 (leaves 0 and −1)**. MAX at the root already has 5, so a branch worth ≤ 2 is useless.
5. Root = max(5, 2) = **5**.

Three of the 8 leaves were never looked at, and the answer is still exactly what full Minimax gives.

Output:

```
At node 5: alpha=6 >= beta=5, pruned branch 5->11 (leaves [9])
At node 3: alpha=5 >= beta=2, pruned branch 3->7 (leaves [0, -1])
Best value: 5
```

## Line by line

- **L1** `import math` is needed for `math.inf` (infinity).
- **L2** `leaves = [...]` holds the values of the 8 leaves, nodes 8 to 15, from left to right.
- **L4** `alpha_beta(node, depth, alpha, beta, maximizing)` takes:
  - `node`: the heap number.
  - `depth`: how many levels remain below this node.
  - `alpha` and `beta`: the current window.
  - `maximizing`: `True` for a MAX node.
- **L5-6** `if depth == 0:` means this is a leaf. Leaves are nodes 8 to 15, so `node - len(leaves)` (`node - 8`) turns the node number into a list index from 0 to 7.
- **L7** `best` starts at the worst possible value: $-\infty$ for MAX and $+\infty$ for MIN.
- **L8** `for child in (node * 2, node * 2 + 1):` visits the left child, then the right child.
- **L9** Recurses into the child with one fewer level, the same window, and the other player.
- **L10-11** **MAX node:** `best` becomes the larger value, and `alpha` is raised, because MAX is now guaranteed at least this score.
- **L12-13** **MIN node:** `best` becomes the smaller value, and `beta` is lowered, because MIN can now force at most this score.
- **L14** `if beta <= alpha and child == node * 2:` is the pruning condition.
  - `beta <= alpha` means the rest of this node cannot matter.
  - `child == node * 2` checks that we have only seen the **left** child, so there is still a right child to skip. After the right child the loop ends anyway, so there would be nothing to prune.
- **L15** `cut = node * 2 + 1` is the right child, the subtree being skipped.
- **L16** `first = cut * 2 ** (depth - 1) - len(leaves)` finds the index of the first leaf under `cut`. Going down one level doubles the node number, and `cut` sits `depth - 1` levels above the leaves. Its leftmost leaf is therefore `cut * 2^(depth-1)`, and subtracting 8 gives the list index.
- **L17-18** Prints which node pruned which branch, and the leaf values that were skipped. A subtree of height `depth - 1` has `2 ** (depth - 1)` leaves, so that slice is printed.
- **L19** `break` skips the remaining child. **This is the actual pruning.**
- **L20** Returns the node's value.
- **L22** Starts at the root: node 1, 3 levels to the leaves, window $(-\infty, +\infty)$, MAX to move. Prints the result.

`alpha` and `beta` are plain numbers passed **by value**. Each call has its own copy, so a tightened window only affects that node's own children, never its siblings. That is exactly how the algorithm is defined.

---

# 3. Hill Climbing — [hill_climbing.py](hill_climbing.py)

## The algorithm from scratch

### Optimization as a landscape

We want the $x$ that makes $f(x)$ as large as possible. Picture the graph of $f$ as a landscape: $x$ is your position, and $f(x)$ is your height. Hill climbing is what a hiker does in thick fog: **you can't see the peak, only the ground right next to you, so you keep stepping uphill.**

### The procedure

1. Start at some point $x$.
2. Look at the **neighbours** of $x$. Here they are $x - \text{step}$ and $x + \text{step}$.
3. If the better neighbour is **higher** than where you stand, move there.
4. If neither neighbour is higher, you are at the top of a hill. **Stop.**

This is a **greedy local search**:

- *Greedy:* it always takes the best immediate improvement.
- *Local:* it only remembers the current point, not the path, so it uses almost no memory.

### Typing in your own function

The program asks you for $f(x)$, the start point and the step size, so you can try any single-variable function without editing the code. You can use:

- `x`, numbers, `+ - * /`, brackets, and powers written as `x**2` or `x^2`.
- Anything from Python's `math` module: `sin`, `cos`, `tan`, `exp`, `log`, `sqrt`, `fabs`, `pi`, `e` and so on.

### Example function

$$f(x) = -(x - 3)^2 + 5$$

This is an upside-down parabola with a single peak at $x = 3$, where $f(3) = 5$. Typed in with start 0 and step 0.1, the search needs $3 / 0.1 = 30$ steps to reach the top.

```
f(x)
 5 |            *  <- peak at x = 3
   |        *       *
   |     *             *
   |  *                   *
   +--+----+----+----+----+---- x
      0    1    2    3    4
      ^ start     30 steps of +0.1
```

### Limitations

- **Local maxima:** if $f$ has several hills, the search stops at the top of whichever hill it starts on. That might not be the highest one. Common fixes are *random-restart* hill climbing (start from many points and keep the best) and *simulated annealing* (sometimes accept a downhill move).
- **Plateaus:** on flat ground, no neighbour is higher, so the search stops even though it is not at a peak.
- **Step size:** the answer can only be accurate to within one step. A smaller step is more precise but needs more iterations.
- **Unbounded functions:** if $f$ keeps rising forever (for example $f(x) = x^3$), the search never stops by itself. It ends when the 1000-move limit runs out, and the program prints a warning.

## Line by line

**Imports**

- **L1** `import math` gives access to `sin`, `log`, `pi` and the other maths names you can use in your function.

**`hill_climb`: the search**

- **L4** `hill_climb(f, x, step, iters)` takes the function, the start point, the distance to a neighbour, and a safety limit on the number of moves.
- **L5** `for i in range(iters):` makes at most `iters` moves. `i` counts the moves made so far.
- **L6** `best = max((x - step, x + step), key=f)` picks whichever of the two neighbours has the larger `f` value. `key=f` tells `max` to compare the points by `f(point)` rather than by the numbers themselves.
- **L7-8** If even the better neighbour is not higher than the current point, we are on a peak (or a plateau), so return the point, its height and the number of moves `i`. The `<=` matters: with `<`, the search could step back and forth forever on flat ground.
- **L9** `x = best` moves uphill.
- **L10** This line runs only if all `iters` moves were used without finding a peak. It returns `iters` as the move count, which the main program uses to print a warning.

**`make_function`: text to function**

- **L13** `make_function(expr)` takes the text you typed, such as `'sin(x) + x/5'`, and returns a real Python function of `x`.
- **L14**
  - `expr.replace('^', '**')` lets you write `x^2`. In Python, `^` means something else (bitwise XOR), and `**` is the power operator.
  - `compile(..., 'eval')` checks the text and turns it into code **once**, so it doesn't have to be re-read on every step. A typing mistake like `x +* 2` fails here with a `SyntaxError`.
- **L15** `vars(math)` is a dictionary of everything in the `math` module. The comprehension keeps every name that doesn't start with `_` (`sin`, `exp`, `pi`, ...).
- **L16** Returns a `lambda`: a small unnamed function. Each time it is called with a number `x`, `eval` runs the compiled code.
  - `{'__builtins__': {}}` hides Python's built-in functions, so names like `open` or `print` can't be used.
  - `{**names, 'x': x}` provides the maths names plus the current value of `x`.
  - So only maths names and `x` are visible to your expression. This is not a security sandbox, so only type expressions you trust.

**Main program**

- **L19** Prints what the program does.
- **L20** Reads your function as text.
- **L21** Reads the start point. `float(...)` turns the text into a number. Typing something that isn't a number stops the program with a `ValueError`.
- **L22** Reads the step size the same way.
- **L23** `iters = 1000` sets the move limit. It is stored in a variable so that L31 can compare against the same number.
- **L25-26** Builds the function from your text and runs the search.
- **L27-28** If anything goes wrong, print the problem instead of crashing. Typical causes:
  - a typing mistake in the expression;
  - an unknown name, like `foo(x)`;
  - a function that isn't defined at some point the search visits. For example, `log(x)` fails if the search reaches $x \le 0$.
- **L29-30** `else:` runs only if no error happened. It prints the result to 4 decimals. Rounding hides floating-point noise: adding 0.1 thirty times gives `3.0000000000000013`, not exactly 3.
- **L31-32** If all 1000 moves were used, warn that the result is probably not a peak.

Example runs:

```
f(x) = -(x - 3)^2 + 5, start 0, step 0.1
Max found at x = 3.0000, f(x) = 5.0000 after 30 steps

f(x) = sin(x) + x/5, start 0, step 0.01
Max found at x = 1.7700, f(x) = 1.3342 after 177 steps

f(x) = x^3                             <- rises forever
Max found at x = 100.0000, f(x) = 1000000.0000 after 1000 steps
Warning: stopped after 1000 moves. f may keep rising, so this is not a peak.

f(x) = foo(x)
Could not evaluate f(x) = foo(x): name 'foo' is not defined
```

For `sin(x) + x/5`, the true local maximum is where $\cos x = -\tfrac15$, at $x \approx 1.7722$. A step of 0.01 gets within one step of it.

---

# 4. k-Nearest Neighbours (kNN) — [knn.py](knn.py)

## The algorithm from scratch

### Supervised classification

In **classification**, we have training examples whose correct **labels** are known, for example points labelled `A` or `B`. The goal is to predict the label of a new, unlabelled point.

### The idea: similar things are near each other

kNN is one of the simplest learning algorithms. It rests on one assumption: **points that are close together usually share a label.** To classify a new point:

1. Measure its **distance** to every training point.
2. Take the **k closest** ones, its "neighbours".
3. Let them **vote**. The most common label among them wins.

### Distance

The program uses **Euclidean distance**, the straight-line distance you would measure with a ruler. For points $p$ and $q$ with $d$ features:

$$\text{dist}(p, q) = \sqrt{(p_1 - q_1)^2 + (p_2 - q_2)^2 + \dots + (p_d - q_d)^2}$$

### Properties

- **No training step.** kNN just memorizes the data, which is why it is called a *lazy learner*. All the work happens at prediction time: about $n \times d$ operations per query, for $n$ training points with $d$ features.
- **Choosing k.**
  - With `k = 1`, the prediction follows the single nearest point, so one mislabelled or noisy point can flip it.
  - A larger `k` averages out noise but blurs the boundary between classes.
  - An odd `k` avoids tied votes when there are 2 classes.
- **Scale matters.** A feature measured in thousands dominates one measured in single digits. Features are usually rescaled to similar ranges first.

### Worked example: classifying `[4, 4]`

| Training point | Label | Distance to (4, 4) |
|---|---|---|
| (1, 2) | A | √(9+4) = 3.61 |
| (2, 3) | A | √(4+1) = **2.24** |
| (3, 1) | A | √(1+9) = **3.16** |
| (6, 5) | B | √(4+1) = **2.24** |
| (7, 7) | B | √(9+9) = 4.24 |
| (8, 6) | B | √(16+4) = 4.47 |

The 3 nearest are (2,3) A, (6,5) B and (3,1) A. The vote is 2 A to 1 B, so the prediction is **A**.

## Line by line

- **L1** `import numpy as np` for fast array maths.
- **L2** `from collections import Counter`. A `Counter` counts how often each item appears, which is exactly what the vote needs.
- **L4** `knn_predict(X_train, y_train, X_test, k=3)` takes the training points, their labels, the points to classify, and the number of neighbours.
- **L5** `preds = []` collects one prediction per test point.
- **L6** `for x in X_test:` handles one test point at a time.
- **L7** `nearest = np.argsort(np.linalg.norm(X_train - x, axis=1))[:k]`. Read it from the inside out:
  - `X_train - x`: NumPy **broadcasting** subtracts `x` from *every* row at once, giving the difference vector to each training point. Shape: `(6, 2)`.
  - `np.linalg.norm(..., axis=1)`: the length of each row, which is the Euclidean distance. Shape: `(6,)`.
  - `np.argsort(...)`: the *indexes* that would sort the distances from smallest to largest.
  - `[:k]`: keeps the first `k` indexes, the k nearest points.
- **L8**
  - `y_train[nearest]` gets the labels of those neighbours, for example `['A', 'B', 'A']`.
  - `Counter(...)` counts them: `{'A': 2, 'B': 1}`.
  - `.most_common(1)` returns the top entry as a list: `[('A', 2)]`.
  - `[0][0]` takes the label `'A'` out of that list.
  - If counts tie, `Counter` keeps the label it saw first, which is the label of the nearest neighbour.
- **L9** Returns all predictions as a NumPy array.
- **L11** Training points. Group A sits around (1-3, 1-3), and group B around (6-8, 5-7).
- **L12** Their labels, in the same order.
- **L13** New points to classify.
- **L15-16** `zip` pairs each test point with its prediction, and the loop prints them.

Output:

```
[2 2] -> A
[7 6] -> B
[4 4] -> A
```

---

# 5. K-Means Clustering — [kmeans.py](kmeans.py)

## The algorithm from scratch

### Unsupervised learning

This time **there are no labels**. We only have points, and we want to discover groups ("clusters") of points that sit close together. K-Means finds `k` clusters, where you choose `k`.

### What makes a good clustering?

Each cluster has a **centroid**, its centre point: the mean of all its points. A clustering is good when every point is close to its own centroid. K-Means minimizes the **inertia** (also called the within-cluster sum of squares):

$$\text{inertia} = \sum_{\text{each point } x} \lVert x - \text{centroid of } x\text{'s cluster} \rVert^2$$

### Lloyd's algorithm: repeat two steps

1. **Assign:** put every point in the cluster of its **nearest** centroid.
2. **Update:** move every centroid to the **mean** of the points assigned to it.

Repeat until the centroids stop moving.

**Why it always stops:**

- The assign step can only lower the inertia, because each point moves to a closer centroid.
- The update step can only lower it too, because the mean is the point with the smallest total squared distance to a group.
- The inertia therefore never goes up. There are also only finitely many ways to split the points into groups.

So the algorithm must settle. But it settles in a **local** minimum, which is not always the best possible clustering. That depends on where the centroids start.

### k-means++ initialization

Starting with random centroids can put two of them inside the same real cluster. **k-means++** spreads the starting centroids out:

1. Pick the first centroid uniformly at random from the data points.
2. For every point, compute $D(x)$, its distance to the **nearest** centroid chosen so far.
3. Pick the next centroid at random, with probability proportional to $D(x)^2$. Far-away points are much more likely to be picked.
4. Repeat until there are `k` centroids.

### Choosing k

K-Means cannot tell you the right `k`. Common methods are domain knowledge, the "elbow" in a plot of inertia against `k`, and silhouette scores. In this program the data clearly has 3 groups, so `k = 3`.

## Line by line

- **L1** `import numpy as np`.
- **L3** `kmeans(X, k, iters=100, seed=0)` takes the points, the number of clusters, the maximum number of iterations, and a random seed so that every run gives the same result.
- **L4** `rng = np.random.default_rng(seed)` creates a seeded random number generator.

**k-means++ initialization (L5-8)**

- **L5** `centroids = X[[rng.integers(len(X))]]` picks one random index and takes that point. The **double brackets** index with a list, so the result keeps 2 dimensions, shape `(1, 2)`: a list of centroids holding one centroid, not a bare point.
- **L6** `for _ in range(k - 1):` adds the remaining `k - 1` centroids.
- **L7** `d = np.linalg.norm(X[:, None] - centroids, axis=2).min(axis=1) ** 2` computes $D(x)^2$ for every point, using broadcasting:
  - `X[:, None]` has shape `(n, 1, 2)`. `centroids` has shape `(c, 2)`.
  - Subtracting them broadcasts to `(n, c, 2)`: the difference from every point to every centroid.
  - `norm(axis=2)` gives shape `(n, c)`: a table of distances, one row per point and one column per centroid.
  - `.min(axis=1)` gives shape `(n,)`: each point's distance to its **nearest** centroid.
  - `** 2` squares it.
- **L8** `rng.choice(len(X), p=d / d.sum())` picks an index with probability proportional to `d`. Dividing by the sum turns the distances into probabilities that add up to 1. Points that are already centroids have `d = 0`, so they can't be picked again. `np.vstack` appends the chosen point as a new row.

**Lloyd's loop (L9-14)**

- **L9** `for _ in range(iters):` repeats at most `iters` times.
- **L10** **Assign step.** The same distance table as L7, but `.argmin(axis=1)` returns the *index* of the nearest centroid instead of the distance. `labels[j]` is the cluster number of point `j`.
- **L11** **Update step.** For each cluster `i`:
  - `X[labels == i]` selects the points in cluster `i` (a boolean mask).
  - `.mean(axis=0)` averages them feature by feature. That average is the new centroid.
  - `if np.any(labels == i) else centroids[i]`: if a cluster ended up empty, its old centroid is kept. The mean of zero points would be `NaN`.
- **L12-13** `if np.allclose(new, centroids): break` If the centroids barely moved (within a tiny tolerance), the algorithm has converged, so stop early.
- **L14** `centroids = new` accepts the new centroids and loops again.
- **L15** Returns the final centroids and each point's cluster.

**Main program (L17-22)**

- **L17** 9 points forming 3 visible groups: bottom-left near (1, 1.5), top near (7, 9), and bottom-right near (9, 2).
- **L18** Clusters them into 3 groups.
- **L20** Prints the centroids, rounded to 2 decimals.
- **L21-22** Prints each point with its cluster number.

Output:

```
Centroids:
 [[9.   2.33]
 [1.17 1.47]
 [7.33 9.  ]]
[1. 2.] -> cluster 1
[1.5 1.8] -> cluster 1
[1.  0.6] -> cluster 1
[5. 8.] -> cluster 2
[8. 8.] -> cluster 2
[ 9. 11.] -> cluster 2
[8. 2.] -> cluster 0
[9. 3.] -> cluster 0
[10.  2.] -> cluster 0
```

The cluster *numbers* are arbitrary: "cluster 1" only means "the group whose centroid ended up in row 1". What matters is which points are grouped together.

---

# 6. Logistic Regression — [logistic_regression.py](logistic_regression.py)

## The algorithm from scratch

### From a line to a probability

We want to predict a **binary** label, class 0 or class 1, from features $x = (x_1, x_2, \dots)$.

**Step 1: a linear score.** Give each feature a **weight** $w_i$ and add a **bias** $b$:

$$z = w_1 x_1 + w_2 x_2 + \dots + b = w \cdot x + b$$

A large positive $z$ should mean "probably class 1". A large negative $z$ should mean "probably class 0".

**Step 2: squash the score into a probability.** The **sigmoid** function maps any number into the range $(0, 1)$:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

| z | σ(z) |
|---|---|
| −∞ | 0 |
| −2 | 0.12 |
| 0 | 0.5 |
| +2 | 0.88 |
| +∞ | 1 |

So $p = \sigma(w \cdot x + b)$ is the model's probability that $x$ belongs to class 1.

**Step 3: decide.** Predict class 1 if $p \ge 0.5$. That is the same as $z \ge 0$. The set of points where $w \cdot x + b = 0$ is the **decision boundary**: a straight line in 2D, or a flat plane in more dimensions. Logistic regression is therefore a **linear classifier**.

### Measuring error: log loss

For one example with true label $y$ (0 or 1) and predicted probability $p$:

$$L = -\big[\, y \log p + (1 - y) \log(1 - p) \,\big]$$

- If $y = 1$, the loss is $-\log p$. It is near 0 when $p \approx 1$ and grows huge when $p \approx 0$.
- If $y = 0$, the loss is $-\log(1 - p)$, which works the same way in reverse.

Confident wrong answers are punished heavily. The training loss is the average of $L$ over all examples.

### Learning: gradient descent

We need the $w$ and $b$ that minimize the average loss. **Gradient descent** does this by starting at $w = 0, b = 0$ and repeatedly taking a small step **downhill**, opposite to the gradient (the slope) of the loss:

$$w \leftarrow w - \text{lr} \cdot \frac{\partial L}{\partial w}, \qquad b \leftarrow b - \text{lr} \cdot \frac{\partial L}{\partial b}$$

Here **lr** is the *learning rate*, the size of each step.

**Deriving the gradient.** Using the chain rule, and the fact that the sigmoid's derivative is $\sigma'(z) = p(1-p)$:

$$\frac{\partial L}{\partial z} = -\frac{y}{p}\,p(1-p) + \frac{1-y}{1-p}\,p(1-p) = -y(1-p) + (1-y)p = p - y$$

Everything cancels down to the **error** $p - y$. Since $z = w \cdot x + b$, we have $\partial z / \partial w = x$ and $\partial z / \partial b = 1$. Averaged over $n$ examples, and written with matrices (where $X$ holds one example per row):

$$\nabla_w = \frac{1}{n} X^\top (p - y), \qquad \nabla_b = \frac{1}{n}\sum (p - y)$$

Each weight is nudged in proportion to how much its feature contributed to the errors.

This is the same idea as hill climbing (program 3), but going **downhill**. Instead of testing neighbours, it uses the slope to know which way is down.

### Worked example: classifying `[4, 4]`

The trained model is $w = [0.99, 0.49]$, $b = -5.74$:

$$z = 0.99 \cdot 4 + 0.49 \cdot 4 - 5.74 = 0.18 \;\Rightarrow\; p = \sigma(0.18) \approx 0.54 \ge 0.5 \;\Rightarrow\; \text{class } 1$$

The decision boundary is the line $0.99\,x_1 + 0.49\,x_2 = 5.74$, and `[4, 4]` lies just on the class-1 side of it.

## Line by line

- **L1** `import numpy as np`.
- **L3** `train(X, y, lr=0.1, iters=1000)` takes the features, labels (0/1), learning rate and number of gradient steps.
- **L4** `w, b = np.zeros(X.shape[1]), 0.0` starts with one zero weight per feature (`X.shape[1]` is the number of columns) and a zero bias. At this start, every prediction is $\sigma(0) = 0.5$.
- **L5** `for _ in range(iters):` takes 1000 gradient steps.
- **L6** `p = 1 / (1 + np.exp(-(X @ w + b)))` is the **forward pass**. `X @ w` is a matrix-vector product, giving every example's score at once. Adding `b` and applying the sigmoid gives a probability for every example.
- **L7** `w -= lr * X.T @ (p - y) / len(y)` is the weight update. `p - y` is the error per example. `X.T @ (p - y) / n` is the gradient $\nabla_w$ derived above. Step against it, scaled by `lr`.
- **L8** `b -= lr * np.mean(p - y)` is the bias update. Its gradient is the mean error.
- **L9** Returns the learned parameters.
- **L11-12** `predict` computes the probabilities, compares them with `>= 0.5` (giving `True`/`False`), and `.astype(int)` turns those into `1`/`0`.
- **L14-16** The same toy data as kNN, with labels 0 and 1.
- **L18** Trains the model.
- **L19** Prints the learned weights and bias.
- **L20-21** Prints each test point's predicted class.

Output:

```
Weights: [0.99 0.49] Bias: -5.74
[2 2] -> class 0
[7 6] -> class 1
[4 4] -> class 1
```

kNN called `[4, 4]` class A (0), but logistic regression says class 1. The point sits right between the two groups. kNN decides by its local neighbours, while logistic regression draws one straight line through the whole space. Different models can reasonably disagree near a boundary.

---

# 7. Gaussian Naive Bayes — [naive_bayes.py](naive_bayes.py)

## The algorithm from scratch

### Bayes' theorem

We want the probability of each class $c$ given an observed point $x$. Bayes' theorem turns that around into quantities we can estimate from data:

$$P(c \mid x) = \frac{P(x \mid c)\, P(c)}{P(x)}$$

- $P(c)$, the **prior:** how common class $c$ is overall.
- $P(x \mid c)$, the **likelihood:** how typical $x$ is for points of class $c$.
- $P(c \mid x)$, the **posterior:** the probability we want.
- $P(x)$, the **evidence:** the same for every class, so it does not affect which class wins and can be ignored.

The prediction is the class with the highest posterior: the largest $P(x \mid c) \cdot P(c)$.

### The "naive" assumption

Estimating $P(x \mid c)$ for all features jointly is hard. Naive Bayes **assumes the features are independent of each other within a class**, so the joint likelihood becomes a simple product:

$$P(x \mid c) = P(x_1 \mid c) \cdot P(x_2 \mid c) \cdots P(x_d \mid c)$$

This assumption is rarely exactly true, which is why the method is called naive. It still works surprisingly well in practice, and it makes training trivial.

### "Gaussian": modelling each feature as a bell curve

For numeric features, each $P(x_i \mid c)$ is modelled as a **normal (Gaussian) distribution**, with a mean $\mu$ and variance $\sigma^2$ estimated from the training points of class $c$:

$$P(x_i \mid c) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\left(-\frac{(x_i - \mu)^2}{2\sigma^2}\right)$$

So **training** means computing, for each class, its prior and each feature's mean and variance. Nothing else.

### The log trick

Multiplying many probabilities smaller than 1 can **underflow** to 0 in floating point. Logarithms turn products into sums, and because log only ever increases, the class with the largest product is also the class with the largest log. Taking the log of the Gaussian:

$$\log P(x_i \mid c) = -\tfrac12\left[\log(2\pi\sigma^2) + \frac{(x_i-\mu)^2}{\sigma^2}\right]$$

The score of class $c$ is:

$$\text{score}(c) = \log P(c) - \tfrac12 \sum_i \left[\log(2\pi\sigma_i^2) + \frac{(x_i-\mu_i)^2}{\sigma_i^2}\right]$$

The predicted class is the one with the highest score. This formula is exactly line 7 of the program.

## Line by line

- **L1** `import numpy as np`.
- **L3** `train(X, y)` learns the model.
- **L4** One dictionary comprehension builds the whole model:
  - `for c in np.unique(y)` loops over each distinct class (`'A'`, `'B'`).
  - `y == c` is a boolean mask that is `True` for rows of class `c`.
  - `np.mean(y == c)`: the mean of a True/False array is the fraction of `True` values. That fraction is the **prior** $P(c)$.
  - `X[y == c].mean(axis=0)`: the **mean** of each feature over the rows of class `c`.
  - `X[y == c].var(axis=0) + 1e-9`: the **variance** of each feature. The tiny `1e-9` keeps the variance above 0, because a feature with identical values in a class would otherwise cause a division by zero.
  - The result is `{class: (prior, means, variances)}`.
- **L6** `predict(X, model)` classifies many points at once.
- **L7-8** For each class, compute the log score of **every** test point at once:
  - `(X - mean) ** 2 / var`: the squared distance from the class mean, measured in units of variance, for every point and feature.
  - `np.log(2 * np.pi * var)`: the normalising term of the Gaussian.
  - `np.sum(..., axis=1)`: sums over features. This is the naive product, done in log space.
  - `np.log(prior) - 0.5 * ...`: the full score formula above.
  - `scores` ends up as a list with one array per class. Each array has one score per test point.
- **L9**
  - `np.argmax(scores, axis=0)`: NumPy stacks the list into a `(classes, points)` table and, for each point (column), takes the row of the highest score.
  - `np.array(list(model))[...]`: `list(model)` lists the class names in the same order as `model.values()`, so the winning index is turned back into a class name.
- **L11-13** The same toy data as kNN.
- **L15** Trains the model.
- **L16** Predicts the test points.
- **L17-18** Prints the predictions.

Output:

```
[2 2] -> A
[7 6] -> B
[4 4] -> A
```

---

# 8. 8-Puzzle with A* Search — [eight_puzzle.py](eight_puzzle.py)

## The algorithm from scratch

### The puzzle

The 8-puzzle is a 3×3 frame holding 8 numbered tiles and one empty cell (the **blank**). A move slides a tile next to the blank into it. The goal is to reach this board in the **fewest moves**:

```
1 2 3
4 5 6
7 8 _
```

### Puzzles as graph search

Think of every possible board as a **node** in a graph, and every legal move as an **edge** between two boards. Each move costs 1. Solving the puzzle optimally means finding the **shortest path** from the start node to the goal node.

The graph is big: $9!/2 = 181{,}440$ boards can reach the goal. A good search avoids looking at most of them.

### Three ways to search

- **Breadth-first search (BFS)** explores boards in order of distance from the start: all boards 1 move away, then all boards 2 moves away, and so on. It always finds the shortest path, but it has no sense of direction, so it explores a huge number of boards.
- **Greedy best-first search** always explores the board that *looks* closest to the goal. It is fast, but it can be fooled into a long path, so it does not guarantee the shortest solution.
- **A\*** combines both. For each board $n$ it computes:

$$f(n) = g(n) + h(n)$$

  - $g(n)$: the number of moves already made to reach $n$. This is the exact cost so far.
  - $h(n)$: the **heuristic**, an *estimate* of the moves still needed from $n$ to the goal.
  - $f(n)$: the estimated length of the best full solution that passes through $n$.

  A\* always explores the board with the **smallest $f$** next. It keeps the boards waiting to be explored (the **frontier**) in a **priority queue**, which hands back the smallest item quickly.

### Why A\* finds the shortest solution

A heuristic is **admissible** if it **never overestimates** the true number of moves left. With an admissible heuristic, A\* is guaranteed to return a shortest solution:

- Let $C^*$ be the length of the shortest solution.
- Every board on that shortest path has $f = g + h \le g + \text{(true moves left)} = C^*$.
- A longer solution, of length $C > C^*$, reaches the goal with $f = C$, because $h = 0$ at the goal.
- The queue always pops the smallest $f$ first. So every board on the shortest path, all with $f \le C^*$, is popped before the longer solution can be. The shortest one reaches the goal first.

### The heuristic: Manhattan distance

For each tile, count how many rows plus how many columns it is away from its goal cell. Add these up over all 8 tiles. The blank is not counted.

**Why it is admissible:** one move shifts one tile by one cell. A tile that is 3 cells from home needs at least 3 moves of its own, so the total can never be more than the real number of moves.

**Example:** the board `1 2 3 / _ 4 6 / 7 5 8`.

```
1 2 3        tile 4: 1 column away from home  -> 1
_ 4 6        tile 5: 1 row away               -> 1
7 5 8        tile 8: 1 column away            -> 1
             all other tiles are home         -> 0
                                       h = 3
```

Here $h = 3$, and the board needs exactly 3 moves, so the estimate is perfect. A\* goes straight to the goal and explores only 3 boards.

Better heuristics (closer to the true cost, but still never over it) mean fewer boards explored. A weaker admissible heuristic, such as "number of tiles out of place", still finds the shortest path but explores many more boards. With $h = 0$, A\* becomes plain BFS by distance.

### Unsolvable boards

Exactly half of all arrangements can **never** reach the goal. To tell which, read the tiles in order (row by row, skipping the blank) and count the **inversions**: pairs where a larger number comes before a smaller one.

- Sliding a tile left or right does not change the reading order, so the inversions stay the same.
- Sliding a tile up or down moves it past exactly 2 other tiles in the reading order. That changes the count by −2, 0 or +2.
- So whether the count is **even or odd never changes**. The goal has 0 inversions, which is even, so a board with an **odd** count can never reach it.

The program checks this first. Otherwise A\* would explore all 181,440 reachable boards before giving up.

### Stale queue entries

Python's `heapq` can't update an item already in the queue. When the program finds a cheaper route to a board, it pushes a **new** entry and leaves the old one in place. When an old entry is popped later, its $g$ is higher than the best known $g$ for that board, so it is skipped. This technique is called *lazy deletion*.

## Line by line

A board is stored as a **tuple of 9 numbers**, read row by row, with `0` for the blank. Cell index `i` sits in row `i // 3` and column `i % 3`:

```
index:  0 1 2      row = i // 3
        3 4 5      col = i % 3
        6 7 8
```

Tuples are used because they can't be changed, so they can be dictionary keys.

**Setup**

- **L1** `import heapq`: Python's built-in priority queue. `heappop` always returns the smallest item.
- **L3** `GOAL`: the solved board.

**`manhattan(s)`: the heuristic $h$**

- **L6** Takes a board and returns the Manhattan distance.
- **L7**
  - `for i, t in enumerate(s) if t` goes through each cell index `i` and tile `t`, skipping the blank (`t = 0` is false).
  - Tile `t` belongs at index `t - 1`, because tile 1 goes in cell 0, tile 2 in cell 1, and so on. Its goal row is `(t - 1) // 3` and its goal column is `(t - 1) % 3`.
  - `abs(i // 3 - (t - 1) // 3)` is the row distance. `abs(i % 3 - (t - 1) % 3)` is the column distance.
  - `sum(...)` adds them up over all tiles.

**`neighbours(s)`: legal moves**

- **L10** A generator: it `yield`s each next board one at a time.
- **L11** `i = s.index(0)` finds the blank.
- **L12** `divmod(i, 3)` gives the blank's row and column in one step.
- **L13** The four directions the blank can move: up, down, left, right. Moving the blank is the same as sliding the neighbouring tile into it.
- **L14** Skips directions that would leave the 3×3 grid.
- **L15** `j` is the index of the cell the blank moves into.
- **L16-17** Copies the board into a list, which can be changed, and swaps the blank with that tile.
- **L18** Turns it back into a tuple and yields it.

**`solvable(s)`: the inversion test**

- **L21** Returns `True` if the board can reach the goal.
- **L22** `tiles` is the 8 tiles in reading order, without the blank.
- **L23** For every tile `a`, it looks at every tile `b` after it (`tiles[k + 1:]`). `a > b` is `True` for an inversion, and `sum` counts `True` as 1. `% 2 == 0` checks that the count is even.

**`a_star(start)`: the search**

- **L26** Returns the fewest moves needed to solve the board.
- **L27** `frontier` is the priority queue. Each entry is `(f, g, board)`. Python compares tuples item by item, so the heap orders entries by `f` first. The start entry has `g = 0` and `f = h`.
- **L28** `g_cost` holds the fewest moves found so far to reach each board.
- **L29** Keeps going while there are boards to explore.
- **L30** Takes the entry with the smallest `f`.
- **L31-32** **Lazy deletion:** if this entry's `g` is higher than the best known for this board, a cheaper route was found later, so skip it.
- **L33-34** If the board is the goal, return `g`, the number of moves it took to get here. Because the heuristic is admissible, this is the fewest possible.
- **L35** Looks at every board one move away.
- **L36** Each move costs 1, so the neighbour can be reached in `g + 1` moves. `g_cost.get(n, float('inf'))` is the best known cost to reach `n`, or infinity if `n` hasn't been seen yet. Continue only if this route is **better**.
- **L37** Records the new best cost.
- **L38** Pushes the neighbour with `f = (g + 1) + h(n)`.

**Main program**

- **L41** Reads the board you type.
- **L42** `int(ch) for ch in text if ch.isdigit()` keeps only the digits, so `1 2 3 0 4 6 7 5 8`, `123046758` and `1,2,3,0,4,6,7,5,8` all work.
- **L44-45** A valid board holds each digit 0-8 exactly once. Sorting it must give `[0, 1, ..., 8]`. Anything else (an empty input, a missing digit, a repeated digit, too many digits) is rejected.
- **L46-47** Rejects unsolvable boards before searching.
- **L48-49** Solves the board and prints how many moves it took.

Example runs:

```
Start board, 9 digits row by row, 0 = blank: 1 2 3 0 4 6 7 5 8
Solved in 3 moves.

Start board, 9 digits row by row, 0 = blank: 8 6 7 2 5 4 3 0 1
Solved in 31 moves.

Start board, 9 digits row by row, 0 = blank: 1 2 3 4 5 6 8 7 0
This board cannot be solved (odd number of inversions).
```

31 moves is the most any solvable 8-puzzle board needs. A\* solves that board in about half a second. Along the way it explores 21,197 of the 181,440 reachable boards (about 12%).

---

# 9. Real-data versions — [working/](working/)

Toy data with 6 points is good for understanding, but real data is messier. The [working/](working/) folder runs programs 4-7 on a real, standard dataset, and measures how well each one performs.

## The Iris dataset — [working/iris.csv](working/iris.csv)

The **Iris** flower dataset (R. A. Fisher, 1936) is one of the most famous datasets in machine learning. It is downloaded from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris) and licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- **150 flowers**, with **50 of each species**: *Iris setosa*, *Iris versicolor* and *Iris virginica*.
- **4 measurements** per flower, in cm: sepal length, sepal width, petal length and petal width.
- Each CSV row looks like `5.1,3.5,1.4,0.2,Iris-setosa`: the four measurements, then the species.

Setosa is easy to tell apart, because its petals are much smaller. Versicolor and virginica overlap, so they are where models make mistakes.

## Key ideas used in this folder

- **Train/test split.** Testing a model on the same data it learned from overstates how good it is, because the model may simply have memorized that data. So 20% of the flowers (30) are hidden during training and used only for testing.
- **Accuracy.** The fraction of test flowers whose species was predicted correctly.
- **Feature standardization.** Subtract each feature's mean and divide by its standard deviation, so every feature has mean 0 and spread 1. Gradient descent (logistic regression) then treats all features equally. The mean and standard deviation are computed from the **training data only**, so no information leaks from the test set.
- **Multiple restarts.** K-Means can settle in a bad local minimum (see program 5). Running it from several random starts and keeping the result with the lowest inertia fixes that.

## Results

| Program | Result |
|---|---|
| `knn_iris.py` | Test accuracy: k=1 90%, k=3 90%, k=5 93.33%, k=7 96.67% |
| `naive_bayes_iris.py` | Test accuracy 90%. Setosa 5/5, versicolor 13/13, virginica 9/12 |
| `kmeans_iris.py` | Setosa: all 50 in one cluster. Versicolor/virginica: 84 of 100 grouped correctly (without ever seeing labels) |
| `logistic_regression_iris.py` | Versicolor vs virginica: train accuracy 98.75%, test 85% |

The accuracies come from one particular 30-flower test set (`seed=0`). A different shuffle would move them by a few percent.

## [working/iris.py](working/iris.py): shared data helper

- **L1** `import csv`: Python's built-in CSV reader.
- **L2** `from pathlib import Path`: file path handling.
- **L4** `import numpy as np`.
- **L6** `FEATURES` holds the names of the 4 columns, used for printing.
- **L9** `load_iris()` reads the dataset. It returns a `150 x 4` array of measurements and an array of species names.
- **L10** `Path(__file__).with_name('iris.csv')` builds the path of `iris.csv` **in the same folder as this file**, so the scripts work whichever folder you run them from. `with open(...) as f` opens the file and closes it automatically afterwards.
- **L11** `[r for r in csv.reader(f) if r]` reads every row as a list of strings. `if r` skips empty rows, because the file ends with a blank line.
- **L12** `r[:4]` takes the first 4 values of each row, and `dtype=float` converts them from text to numbers. That array is `X`. `r[4]`, the species name, goes into `y`.
- **L15** `split(X, y, test_frac=0.2, seed=0)` divides the data into training and test sets.
- **L16** `permutation(len(X))` returns the numbers `0..149` in a random (but seeded, so repeatable) order. The file is sorted by species, so shuffling is essential. Without it, the test set would contain only virginica.
- **L17** `n = int(len(X) * test_frac)` is the test set size: 30.
- **L18** The first `n` shuffled indexes become the test set, and the rest (120) the training set. Indexing `X` and `y` with the **same** indexes keeps every flower with its own label.

## [working/knn_iris.py](working/knn_iris.py)

- **L1-2** Imports, as in `knn.py`.
- **L4** Imports the loader and splitter from `iris.py`.
- **L7-12** `knn_predict`: identical to `knn.py`. Now each point has 4 features instead of 2. Euclidean distance works the same way in any number of dimensions.
- **L15** Loads the 150 flowers.
- **L16** Splits them into 120 for training and 30 for testing.
- **L18** Tries several values of `k` to show how the choice affects accuracy.
- **L19** `knn_predict(...) == y_test` gives a True/False array with one entry per test flower (`True` = correct). Its mean is the fraction correct, which is the accuracy.
- **L20** `:.2%` formats the number as a percentage with 2 decimals.

## [working/naive_bayes_iris.py](working/naive_bayes_iris.py)

- **L1-3** Imports.
- **L6-13** `train` and `predict`: identical to `naive_bayes.py`. Each class now stores 4 means and 4 variances.
- **L16-17** Load and split.
- **L19** Train on the 120 training flowers.
- **L20** Predict the 30 test flowers.
- **L21** Overall accuracy.
- **L22-23** Per-species results.
  - `(preds == c) & (y_test == c)` is `True` where the flower **is** species `c` **and** was predicted as `c`. Summing that counts the correct ones.
  - `np.sum(y_test == c)` counts how many test flowers are species `c`.
  - The output shows that all of naive Bayes' mistakes are virginica flowers mistaken for versicolor, the overlapping pair.

## [working/kmeans_iris.py](working/kmeans_iris.py)

- **L1-3** Imports.
- **L6-18** `kmeans`: identical to `kmeans.py`.
- **L21-22** `inertia(X, centroids, labels)` measures how tight a clustering is.
  - `centroids[labels]` builds, for every point, its own cluster's centroid (one row per point).
  - `(X - centroids[labels]) ** 2` gives each point's squared difference from that centroid.
  - `np.sum` adds it all up. Lower is better.
- **L25** Loads the data. **The species labels `y` are never given to K-Means.** They are only used afterwards, to check whether the clusters match real species.
- **L26** Runs K-Means 10 times (`seed=s` for `s = 0..9`) and keeps the result with the lowest inertia.
  - `kmeans(...) for s in range(10)` is a generator that produces 10 `(centroids, labels)` results.
  - `key=lambda r: inertia(X, *r)` scores each one. `*r` unpacks the pair into the `centroids` and `labels` arguments.
  - `min(...)` returns the best result, which is unpacked into `centroids, labels`.
  - Without the restarts, seed 0 alone got stuck in a poor solution: it split setosa into two clusters and merged versicolor with virginica.
- **L28** Prints the centroids with the feature names. Each centroid describes a "typical flower" for its cluster.
- **L29-32** For each cluster, counts which real species ended up in it. `np.unique(..., return_counts=True)` returns the distinct species and how often each appears. `.tolist()` converts both to plain Python values so they print cleanly.

Output:

```
Centroids (sepal length, sepal width, petal length, petal width):
 [[5.9  2.75 4.39 1.43]
 [6.85 3.07 5.74 2.07]
 [5.01 3.42 1.46 0.24]]

How many of each species landed in each cluster:
cluster 0: {'Iris-versicolor': 48, 'Iris-virginica': 14}
cluster 1: {'Iris-versicolor': 2, 'Iris-virginica': 36}
cluster 2: {'Iris-setosa': 50}
```

## [working/logistic_regression_iris.py](working/logistic_regression_iris.py)

- **L1-3** Imports.
- **L6-16** `train` and `predict`: identical to `logistic_regression.py`.
- **L19** Loads the data. Logistic regression as written here separates **two** classes, so the next two lines drop setosa, which is trivially separable. The interesting test is the overlapping pair.
- **L20** `keep = y != 'Iris-setosa'` is a mask that is `True` for the 100 non-setosa flowers.
- **L21** Keeps only those rows. `(y[keep] == 'Iris-virginica').astype(int)` turns the species names into numbers: virginica becomes 1 and versicolor becomes 0.
- **L22** Splits the 100 flowers into 80 for training and 20 for testing.
- **L24** Computes the mean and standard deviation of each feature **from the training set only**.
- **L25** Standardizes both sets with those training statistics.
- **L27** Trains.
- **L28** Prints the weights. Petal length (2.86) and petal width (3.66) get the largest weights, so they are the features that best separate the two species. Sepal size matters much less.
- **L29-30** Train and test accuracy. Test accuracy (85%) is lower than train accuracy (98.75%). That gap is normal: the model is scored on flowers it has never seen.

---

# 10. Evaluation with confusion matrices and graphs — [evaluation/](evaluation/)

The [working/](working/) programs print a single accuracy number. That number hides a lot: *which* classes get confused, and *how* the model reaches its answer. The [evaluation/](evaluation/) folder runs the same four algorithms on Iris and adds:

- a **confusion matrix**, printed and drawn as a heatmap;
- **precision, recall, F1-score and support** for every class;
- **graphs** for every algorithm, saved as a PNG and shown in a window.

Every program asks for its settings when it runs. There are no default values: you type every input. A wrong input (text instead of a number, or a number out of range) prints `Invalid input, try again.` and asks again.

| Program | You type | Graphs |
|---|---|---|
| `knn.py` | test size %, k | confusion matrix, test predictions, accuracy for k = 1 to 30 |
| `naive_bayes.py` | test size % | confusion matrix, test predictions, learned bell curves |
| `logistic_regression.py` | test size %, learning rate, iterations | confusion matrix, training loss, ROC curve |
| `kmeans.py` | k | species vs clusters, clusters with centroids, elbow method |

## The evaluation ideas from scratch

### Stratified train/test split

The model is trained on one part of the data (the **training set**) and scored on a part it has never seen (the **test set**). Scoring on training data would reward memorizing.

The split here is **stratified**: the test percentage is taken from **each species separately**. With 20%, that is 10 setosa, 10 versicolor and 10 virginica. Every class is always present in the test set in the same proportion as in the full data. A plain random split could, by bad luck, leave a class out of the test set completely.

The shuffle uses a fixed random seed (0), so the same inputs always give the same split and the same results.

### Confusion matrix

A table that counts every combination of **actual** class (rows) and **predicted** class (columns):

```
                  predicted
              setosa  versicolor  virginica
actual setosa     10           0          0
   versicolor      0           9          1     <- 1 versicolor was called virginica
    virginica      0           1          9     <- 1 virginica was called versicolor
```

- The **diagonal** (top-left to bottom-right) holds the correct predictions.
- Every number **off** the diagonal is a mistake, and its position says exactly which class was mistaken for which.

Here, setosa is never confused with anything, and all mistakes are between versicolor and virginica. A single accuracy number (93%) can't tell you that.

### Precision, recall, F1-score, support

For one class, say *virginica*, each test flower falls into one of four groups:

| | predicted virginica | predicted something else |
|---|---|---|
| **actually virginica** | true positive (TP) | false negative (FN) |
| **actually something else** | false positive (FP) | true negative (TN) |

- **Precision** $= \dfrac{TP}{TP + FP}$: of the flowers the model *called* virginica, the fraction that really are. In the confusion matrix, that is the diagonal cell divided by its **column** total.
- **Recall** $= \dfrac{TP}{TP + FN}$: of the flowers that really *are* virginica, the fraction the model found. That is the diagonal cell divided by its **row** total.
- **F1-score** $= \dfrac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}$: one number that is high only if **both** are high (their harmonic mean).
- **Support**: how many test flowers actually belong to the class, i.e. the row total.
- **Accuracy** $= \dfrac{\text{diagonal sum}}{\text{total}}$: the fraction of all test flowers that were predicted correctly.

Precision and recall pull in different directions. A model that calls *every* flower virginica has perfect recall for virginica but poor precision. A model that calls only the single most obvious flower virginica has perfect precision but poor recall.

### ROC curve and AUC (logistic regression only)

Logistic regression outputs a **probability** $p$, and a flower is called virginica when $p \ge 0.5$. But 0.5 is just one choice of threshold. The **ROC curve** shows what happens at **every** threshold:

- **True positive rate** (TPR, the same as recall): the fraction of real virginica that are called virginica.
- **False positive rate** (FPR): the fraction of real versicolor wrongly called virginica.

Lower the threshold and both rates go up: more flowers get called virginica, right or wrong. The curve traces TPR against FPR as the threshold moves from 1 down to 0.

- A **perfect** model goes straight up to TPR = 1 while FPR is still 0: every virginica scores higher than every versicolor.
- **Random guessing** is the diagonal line.

**AUC** (area under the curve) sums the curve up in one number: 1.0 is perfect and 0.5 is random. AUC equals the probability that a randomly picked virginica gets a higher $p$ than a randomly picked versicolor.

**How the program draws it:** sort the test flowers from highest $p$ to lowest. Moving down the list is the same as lowering the threshold one flower at a time. Each real virginica passed moves the curve **up**, and each real versicolor passed moves it **right**.

### Training loss curve (logistic regression only)

The log loss (see program 6) is recorded at every gradient-descent step. The curve should fall quickly and then flatten out.

- Falling steadily means the model is learning.
- Still falling steeply at the end means more iterations would help.
- Flat almost from the start means the learning rate is too small or training has already converged.

### Learned bell curves (naive Bayes only)

Gaussian naive Bayes learns one bell curve per class for each feature (see program 7). The graph plots the three curves for **petal length**. Where one class's curve is highest, that class is most likely for that petal length. Where the versicolor and virginica curves overlap (around 5 cm), the model is unsure, and that is exactly where its mistakes happen.

### Accuracy vs k (kNN only)

The program also runs kNN for every k from 1 to 30 and plots the test accuracy, with your k marked by a red dashed line. This shows how sensitive the result is to the choice of k.

### Elbow method (k-means only)

K-means always lowers the inertia (total squared distance to centroids) when k goes up: with k = 150, every point is its own centroid and the inertia is 0. So the lowest inertia isn't the goal. The graph plots the inertia for k = 1 to 10. The **elbow**, where the curve stops dropping steeply and starts to flatten, is a good choice of k. For Iris the elbow is around k = 3, which matches the 3 real species.

### Species vs clusters (k-means only)

K-means never sees the labels, so it can't have a confusion matrix in the usual sense: "cluster 0" isn't a species name. Instead, the table counts how many flowers of each species landed in each cluster. A good clustering puts each species mostly into one cluster.

## Example run (kNN)

```
Test set size in percent (10-50): 20
Number of neighbours k (1-120): 7

Confusion matrix (rows = actual, columns = predicted):
                  setosa  versicolor   virginica
      setosa          10           0           0
  versicolor           0           9           1
   virginica           0           1           9

       class   precision      recall    f1-score     support
      setosa        1.00        1.00        1.00          10
  versicolor        0.90        0.90        0.90          10
   virginica        0.90        0.90        0.90          10

Accuracy: 93.33% (28 of 30 correct)
Graphs saved to .../evaluation/knn.png
```

## Graphs from sample runs

kNN (test 20%, k = 7):

![kNN graphs](evaluation/knn.png)

Naive Bayes (test 20%), accuracy 86.67%:

![Naive Bayes graphs](evaluation/naive_bayes.png)

Logistic regression (test 20%, learning rate 0.1, 1000 iterations), accuracy 95%, AUC 1.000:

![Logistic regression graphs](evaluation/logistic_regression.png)

K-means (k = 3):

![K-means graphs](evaluation/kmeans.png)

Every run overwrites the PNG of that program with graphs for your inputs.

## [evaluation/helpers.py](evaluation/helpers.py): shared code

**Setup**

- **L1** `import csv`: Python's built-in CSV reader.
- **L2** `from pathlib import Path`: file path handling.
- **L4** `import numpy as np`.
- **L6** `FOLDER = Path(__file__).parent` is the folder this file is in. The data is read from there and the graphs are saved there, whatever folder you run the program from.

**`ask(prompt, cast, valid)`: safe input**

- **L9** Takes the question to show, a function that converts the typed text (`int` or `float`), and a function that says whether the value is allowed.
- **L10** `while True:` keeps asking until a good value arrives.
- **L12** `cast(input(prompt))` reads the text and converts it. `int('abc')` raises a `ValueError`.
- **L13-14** If the value passes the `valid` check, return it.
- **L15-16** A text that can't be converted lands here. `pass` does nothing, so the program moves on to L17 instead of crashing.
- **L17** Reached for any bad input, whether unconvertible or out of range. The loop then asks again.

Each program passes its own rule as a `lambda`, a one-line unnamed function. For example, `lambda v: 10 <= v <= 50` accepts only 10 to 50.

**`load_iris()`: read the data**

- **L20** Reads the dataset.
- **L21** Opens `iris.csv` from this folder. `with` closes the file automatically afterwards.
- **L22** Reads every row as a list of strings. `if r` skips the empty last line.
- **L23** Returns two arrays:
  - `X`: the first 4 values of each row, converted to numbers, shape `(150, 4)`.
  - `y`: the species names, with the `Iris-` prefix removed, so `Iris-setosa` becomes `setosa`. Shorter names fit the tables and graphs.

**`split(X, y, test_pct)`: stratified split**

- **L26** Takes the data and the test size in percent.
- **L27** A random generator with a fixed seed, so the split is the same every run.
- **L28** `test` will collect the row numbers of the test flowers.
- **L29** Goes through each class separately. This is what makes the split stratified.
- **L30** `np.flatnonzero(y == c)` gives the row numbers of class `c`. `rng.permutation` shuffles them.
- **L31** Takes the first `test_pct`% of the shuffled rows. `len(idx) * test_pct // 100` is the count, rounded down: 50 × 20 // 100 = 10.
- **L32** `np.setdiff1d` returns every row number that is **not** in the test list. Those rows are the training set.
- **L33** Returns training features, training labels, test features, test labels.

**`confusion_matrix(y_true, y_pred, classes)`**

- **L36** Takes the real labels, the predicted labels and the list of classes.
- **L37** A nested list comprehension. For each actual class `a` (a row) and each predicted class `b` (a column), count the flowers that are really `a` **and** were predicted `b`. `&` combines the two True/False arrays element by element, and `np.sum` counts the `True` values.

**`print_matrix(m, rows, cols)`: print a table**

- **L40** Prints any table with row and column names.
- **L41** The header: 12 spaces (above the row names), then each column name right-aligned in 12 characters (`:>12`).
- **L42-43** Each row: its name, then its numbers, all right-aligned in 12 characters, so the columns line up.

**`report(cm, classes)`: print the metrics**

- **L46** Prints everything about a confusion matrix.
- **L47-48** Prints the confusion matrix.
- **L49** `np.diag(cm)` takes the diagonal: the correct predictions (true positives) of each class.
- **L50** If a class is never predicted, its column sum is 0, and dividing by 0 gives `nan`. `np.errstate(...)` stops NumPy from printing a warning about that.
- **L51** Precision: each diagonal value divided by its **column** sum (`axis=0`). `np.nan_to_num` turns `nan` into 0.
- **L52** Recall: each diagonal value divided by its **row** sum (`axis=1`).
- **L53** F1-score from precision and recall.
- **L54** The table header. `:>12` right-aligns each title in 12 characters.
- **L55-56** One line per class. `zip` walks through the class names and the four metrics together. `.2f` prints 2 decimals. Support is the row sum.
- **L57** Accuracy: the diagonal sum divided by the total number of test flowers. `.2%` prints it as a percentage.

**`draw_matrix(ax, m, rows, cols, title, xlabel, ylabel)`: heatmap**

- **L60** Draws a table as a heatmap on `ax`, one panel of the figure.
- **L61** `imshow` colours each cell by its value: darker blue means a bigger number.
- **L62-64** Writes each number in its cell, centred. The text is white on dark cells (more than half of the largest value) and black on light cells, so it is always readable.
- **L65-66** Puts the class names on the axes, and sets the axis titles and the panel title.

**`draw_predictions(ax, X, y_true, y_pred, classes, title)`: scatter plot**

- **L69** Plots the test flowers by **petal length** (column 2) and **petal width** (column 3). Those two features separate the species best, so the plot is easy to read.
- **L70-71** One colour per **predicted** class.
- **L72** `wrong` is `True` for flowers whose prediction differs from the real species.
- **L73** Draws a red ring around each wrong flower. `facecolors='none'` makes the ring hollow, so the dot underneath stays visible.
- **L74-75** Axis titles, panel title and legend.

**`save(fig, name)`: save the figure**

- **L79** `tight_layout` adjusts the spacing so titles and labels don't overlap.
- **L80** Saves the figure as a PNG in this folder. `dpi=120` sets the resolution.
- **L81** Prints where it was saved.

## [evaluation/knn.py](evaluation/knn.py)

- **L1** `Counter` counts the neighbours' votes.
- **L3** `matplotlib.pyplot` draws the graphs.
- **L4** `numpy` for the maths.
- **L6** Imports the shared functions from `helpers.py`.
- **L9-14** `knn_predict`: identical to program 4. For each test flower, find the `k` nearest training flowers and take the most common species among them.
- **L17** Loads the 150 flowers.
- **L18** `classes` is the sorted list of species: `setosa`, `versicolor`, `virginica`.
- **L19** Asks for the test size, 10% to 50%.
- **L20** Splits the data.
- **L21** Asks for `k`. It can't be bigger than the number of training flowers, because there wouldn't be enough neighbours, so the allowed range is worked out from the split.
- **L23** Predicts every test flower.
- **L24** Builds the confusion matrix.
- **L25** Prints the matrix and the metrics.
- **L27-28** Runs kNN again for every `k` from 1 to 30 and records the accuracy of each. `predictions == y_test` gives True/False per flower, and its mean is the accuracy.
- **L30** Creates a figure with 3 panels side by side. `figsize` is the size in inches.
- **L31** Panel 1: the confusion matrix heatmap.
- **L32** Panel 2: the test flowers, coloured by prediction, with mistakes ringed in red.
- **L33** Panel 3: accuracy against k. `marker='o'` puts a dot on each point.
- **L34** A red dashed vertical line at your `k`.
- **L35-36** Axis titles, panel title and legend.
- **L37** Saves `knn.png`.
- **L38** Opens the graphs in a window. The program ends when you close it.

## [evaluation/naive_bayes.py](evaluation/naive_bayes.py)

- **L1-4** Imports.
- **L7-8** `train`: identical to program 7. Stores each class's prior, feature means and feature variances.
- **L11-14** `predict`: identical to program 7. Picks the class with the highest log score.
- **L17-20** Load the data, list the classes, ask for the test size, split.
- **L22** Trains on the training flowers.
- **L23** Predicts the test flowers.
- **L24-25** Builds and prints the confusion matrix and metrics.
- **L27** Creates a figure with 3 panels.
- **L28-29** Panels 1 and 2: the confusion matrix and the test predictions.
- **L30** `np.linspace(0, 8, 300)` gives 300 evenly spaced petal lengths from 0 to 8 cm, enough for a smooth curve.
- **L31** Goes through each class and its learned prior, means and variances. `model.items()` gives `(class, (prior, mean, var))` pairs.
- **L32** Draws the class's Gaussian bell curve for petal length (feature 2), using the formula $\frac{1}{\sqrt{2\pi\sigma^2}} e^{-(x-\mu)^2 / 2\sigma^2}$ with the learned mean `mean[2]` and variance `var[2]`.
- **L33-34** Axis titles, panel title and legend.
- **L35-36** Saves `naive_bayes.png` and shows the window.

## [evaluation/logistic_regression.py](evaluation/logistic_regression.py)

- **L1-4** Imports.
- **L7-8** `sigmoid(z)` squashes any number into a probability between 0 and 1. It is used in training and in prediction, so it is its own function.
- **L11** `train` takes the features, 0/1 labels, learning rate and number of iterations.
- **L12** Starts with zero weights, zero bias and an empty list of losses.
- **L13** Repeats `iters` times.
- **L14** Forward pass: the probability of class 1 for every training flower.
- **L15** Computes the log loss and appends it to `losses`, for the loss graph. The tiny `1e-12` avoids `log(0)`, which would be minus infinity.
- **L16-17** Gradient descent steps for the weights and the bias, exactly as in program 6.
- **L18** Returns the weights, the bias and the loss history.
- **L21** Loads the data.
- **L22-23** Logistic regression separates two classes, so setosa is removed. That leaves 100 flowers: versicolor and virginica.
- **L24** `classes` is `versicolor`, `virginica`.
- **L25-27** Asks for the test size (10-50%), the learning rate (above 0, at most 1) and the number of iterations (1 to 100,000).
- **L28** Splits the data.
- **L30-31** Standardizes the features using the training set's mean and standard deviation, so every feature has the same scale.
- **L33** Trains. The species names become numbers: `(y_train == 'virginica').astype(int)` gives 1 for virginica and 0 for versicolor.
- **L34** The probability of virginica for every test flower.
- **L35** `np.where(p >= 0.5, 'virginica', 'versicolor')` turns each probability back into a species name, so the shared confusion matrix and report work the same as for the other programs.
- **L36-38** Builds the confusion matrix, prints the learned weights and bias, then prints the metrics.
- **L40** The real test labels as 1 (virginica) or 0 (versicolor).
- **L41** `np.argsort(-p)` orders the test flowers from highest probability to lowest. The minus sign makes the sort descending.
- **L42** True positive rate after each flower: `np.cumsum` adds up the virginica passed so far, and dividing by the total number of virginica turns that into a rate. The curve starts at 0, which `np.concatenate([[0], ...])` adds at the front.
- **L43** False positive rate the same way, counting versicolor (`1 - actual`) instead.
- **L44** `np.trapezoid` measures the area under the curve by adding up thin trapezoids. That is the AUC.
- **L45** Prints the AUC.
- **L47** Creates a figure with 3 panels.
- **L48** Panel 1: the confusion matrix.
- **L49-50** Panel 2: the loss at every iteration.
- **L51** Panel 3: the ROC curve, with the AUC in the legend.
- **L52** The grey dashed diagonal: what random guessing would give.
- **L53-54** Axis titles, panel title and legend.
- **L55-56** Saves `logistic_regression.png` and shows the window.

## [evaluation/kmeans.py](evaluation/kmeans.py)

- **L1-4** Imports.
- **L7** `kmeans(X, k, seed)`: the algorithm from program 5.
- **L8-12** k-means++ initialization: the first centroid at random, then each next one with probability proportional to the squared distance from the nearest existing centroid.
- **L13** Lloyd's loop. Unlike program 5, there is no iteration limit: k-means always converges, so it runs until the centroids stop moving.
- **L14** Assign step: every flower goes to its nearest centroid.
- **L15** Update step: every centroid moves to the mean of its flowers. A cluster with no flowers keeps its old centroid.
- **L16-17** If the centroids didn't move, return them and the cluster of every flower.
- **L18** Otherwise accept the new centroids and loop again.
- **L21-22** `inertia`: the sum of squared distances from each flower to its own centroid. Lower means tighter clusters.
- **L25-26** `best_kmeans`: runs k-means with 10 different seeds and keeps the result with the lowest inertia. This avoids being stuck in a poor result from one unlucky start.
- **L29** Loads the data. The species `y` are **not** given to k-means. They are only used afterwards to check the clusters.
- **L30** The list of species names.
- **L31** Asks for `k`, the number of clusters (1 to 10).
- **L33** Runs the clustering.
- **L34** Names for the clusters: `cluster 0`, `cluster 1`, ...
- **L35** The species-vs-clusters table. For each species `s` (row) and cluster `i` (column), count the flowers of species `s` that landed in cluster `i`.
- **L36** Prints the centroids, rounded to 2 decimals.
- **L37-38** Prints the table.
- **L39** Prints the inertia.
- **L41-42** Clusters the data for every k from 1 to 10 and records the inertia of each, for the elbow graph.
- **L44** Creates a figure with 3 panels.
- **L45** Panel 1: the species-vs-clusters table as a heatmap.
- **L46-47** Panel 2: the flowers by petal length and width, one colour per cluster.
- **L48** The centroids as big black crosses.
- **L49-50** Axis titles, panel title and legend.
- **L51** Panel 3: inertia against k.
- **L52** A red dashed line at your k.
- **L53-54** Axis titles, panel title and legend.
- **L55-56** Saves `kmeans.png` and shows the window.

---

## License and credits

- Code: written by PRATHVI9607 for learning purposes.
- Iris dataset: Fisher, R. A. (1936). UCI Machine Learning Repository, licensed under CC BY 4.0.
