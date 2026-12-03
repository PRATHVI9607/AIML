# AI / ML Algorithms from Scratch

Classic Artificial Intelligence and Machine Learning algorithms written from scratch in plain Python and NumPy, with no ML libraries. Every program is short enough to read in one sitting. This README explains each algorithm from first principles, then walks through every program line by line.

**Author:** PRATHVI9607

---

## Contents

| # | Program | Topic | Type |
|---|---------|-------|------|
| 1 | [tictactoe.py](tictactoe.py) | Minimax game search (play against the computer) | Adversarial search |
| 2 | [alpha_beta.py](alpha_beta.py) | Minimax with Alpha-Beta pruning on a tree you type in (any branching factor per level) | Adversarial search |
| 3 | [hill_climbing.py](hill_climbing.py) | Hill climbing to maximize a single-variable function $f(x)$ | Local search / optimization |
| 4 | [knn.py](knn.py) | k-Nearest Neighbours classifier | Supervised learning |
| 5 | [kmeans.py](kmeans.py) | K-Means clustering | Unsupervised learning |
| 6 | [logistic_regression.py](logistic_regression.py) | Logistic regression trained by gradient descent | Supervised learning |
| 7 | [naive_bayes.py](naive_bayes.py) | Gaussian Naive Bayes classifier | Supervised / probabilistic |
| 8 | [eight_puzzle.py](eight_puzzle.py) | 8-puzzle solver using A* search | Informed (heuristic) search |
| 9 | [evaluation/](evaluation/) | Programs 4-7 on Iris with confusion matrices, classification reports and graphs | Model evaluation |

## Requirements and how to run

- Python 3.8 or newer (tested on Python 3.14)
- NumPy (`pip install numpy`). Programs 4-7 and 9 need it. Programs 1-3 and 8 use only the standard library.
- scikit-learn (`pip install scikit-learn`). Programs 4-7 and 9 need it, to load the Iris dataset and evaluate the models.
- Matplotlib (`pip install matplotlib`). Only program 9 needs it, for the graphs.

```bash
python3 tictactoe.py          # interactive game, type a cell number 0-8
python3 alpha_beta.py
python3 hill_climbing.py
python3 knn.py
python3 kmeans.py
python3 logistic_regression.py
python3 naive_bayes.py
python3 eight_puzzle.py       # type a board, e.g. 8 6 7 2 5 4 3 0 1

cd evaluation
python3 knn.py                # asks for k
python3 naive_bayes.py
python3 logistic_regression.py  # asks for learning rate and iterations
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

- **L24** Defines the function. It takes the board.
- **L25** `for r in (0, 3, 6):` the starting index of each row.
- **L26** For the 3 cells of the row (`range(r, r + 3)`), show the symbol, or the cell's number if it is empty, so you know what to type. `' | '.join(...)` puts separators between them.
- **L27** `print()` adds a blank line after the board.

**`game_over(b)`: has the game ended?**

- **L29** Defines the function. It takes the board.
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

Only values inside the window $(\alpha, \beta)$ can still change the final answer. A node whose value is certain to fall outside it can be skipped.

**Pruning rule:** as soon as $\beta \le \alpha$ at a node, stop exploring its remaining children.

**Why that is safe, with an example:** suppose MAX already has a move worth 5 (α = 5). MAX now looks at a second move, where MIN replies. MIN's first reply there is worth 2, so MIN can force a value of **at most 2** in this branch (β = 2). MAX would never choose this branch, because 5 beats anything ≤ 2. Whatever the other replies are worth, they cannot matter, so they are skipped.

### How much does it save?

- **Worst case:** if the best moves happen to be checked last, nothing is pruned and the cost stays $O(b^d)$.
- **Best case:** if the best moves are checked first, the cost drops to about $O(b^{d/2})$. That means you can search **twice as deep** in the same time.

## How the program builds the tree

The program asks for two things:

1. **The branching factor at each level**, top to bottom. `3 2` means the root has 3 children and each of those has 2 children. Each level can have a different branching factor.
2. **The leaf values**, left to right. There must be exactly as many as the branching factors multiplied together: `3 2` needs 3 × 2 = 6 leaves.

At each level, the program cuts the list of leaves into that many **equal groups**, one per child. A group with no branching factors left is a single leaf. Levels alternate: the root is MAX, its children MIN, their children MAX, and so on.

For example, branching `3 2` with leaves `3 12 8 2 4 6`:

```
Level 0 (MAX)            [3 12 8 2 4 6]
                     /         |         \
Level 1 (MIN)    [3 12]      [8 2]      [4 6]
                  /  \        /  \       /  \
Level 2          3   12      8    2     4    6
```

The example tree, branching `2 2 2` with leaves `3 5 6 9 1 2 0 -1`:

```
Level 0 (MAX)              [3 5 6 9 1 2 0 -1]
                         /                    \
Level 1 (MIN)      [3 5 6 9]                [1 2 0 -1]
                   /       \                /        \
Level 2 (MAX)   [3 5]     [6 9]          [1 2]      [0 -1]
                /  \      /  \           /  \       /   \
Level 3        3    5    6    9         1    2     0    -1
```

### Step-by-step trace

1. `[3 5]` (MAX) = max(3, 5) = **5**. Its parent `[3 5 6 9]` (MIN) now knows it can force ≤ 5, so β = 5.
2. `[6 9]` (MAX, with α = −∞ and β = 5) sees **6**, so α = 6. Now α = 6 ≥ β = 5: **prune `[9]`**. MIN already has 5, so it would never allow a branch worth ≥ 6.
3. `[3 5 6 9]` = min(5, 6) = **5**. The root (MAX) now has α = 5.
4. `[1 2]` (MAX, with α = 5 and β = +∞) = max(1, 2) = **2**. Its parent `[1 2 0 -1]` (MIN) sets β = 2. Now β = 2 ≤ α = 5: **prune `[0 -1]`**. MAX at the root already has 5, so a branch worth ≤ 2 is useless.
5. Root = max(5, 2) = **5**.

Three of the 8 leaves were never looked at, and the answer is still exactly what full Minimax gives.

```
Branching factor at each level, top to bottom (e.g. 3 2): 2 2 2
Leaf values, left to right: 3 5 6 9 1 2 0 -1
Pruned [9]: alpha=6 >= beta=5
Pruned [0, -1]: alpha=5 >= beta=2
Best value: 5
```

The classic textbook tree, branching `3 3`:

```
Branching factor at each level, top to bottom (e.g. 3 2): 3 3
Leaf values, left to right: 3 12 8 2 4 6 14 5 2
Pruned [4, 6]: alpha=3 >= beta=2
Best value: 3
```

The first MIN node `[3 12 8]` is worth 3, so the root has α = 3. The second MIN node sees 2 first, so it can force ≤ 2. MAX already has 3, so the rest of that node, `[4, 6]`, is skipped.

20 leaves, branching `2 2 5` (2 × 2 × 5 = 20):

```
Branching factor at each level, top to bottom (e.g. 3 2): 2 2 5
Leaf values, left to right: 4 8 15 16 23 42 7 1 9 3 12 5 6 2 11 19 13 17 10 14
Pruned [7, 1, 9, 3]: alpha=42 >= beta=23
Pruned [19, 13, 17, 10, 14]: alpha=23 >= beta=12
Best value: 23
```

The tree it builds:

```
MAX  all 20 leaves                            = 23
├─ MIN  [4 8 15 16 23 42 7 1 9 3]             = 23
│   ├─ MAX  [4 8 15 16 23]                    = 23
│   └─ MAX  [42 7 1 9 3]                      = 42
└─ MIN  [12 5 6 2 11 19 13 17 10 14]          = 12
    ├─ MAX  [12 5 6 2 11]                     = 12
    └─ MAX  [19 13 17 10 14]                  = 19
```

1. The left MIN node gets 23 from its first child, so β = 23. Its second child `[42 7 1 9 3]` (MAX) sees 42 first, so α = 42 ≥ β = 23: **prune `[7, 1, 9, 3]`**. MIN won't pick a branch worth ≥ 42 when it has 23.
2. The root now has α = 23. The right MIN node gets 12 from its first child, so β = 12 ≤ α = 23: **prune the whole last group `[19, 13, 17, 10, 14]`**. MAX won't pick a branch worth ≤ 12 when it has 23.

9 of the 20 leaves were never looked at.

Each "Pruned" line shows the leaves that were skipped.

## Line by line

- **L1** `import math` is needed for `math.inf` (infinity) and `math.prod` (multiplying a list of numbers).
- **L4** `alpha_beta(values, branching, alpha, beta, maximizing)` takes:
  - `values`: the leaves under this node;
  - `branching`: the branching factors of the levels **below** this node;
  - `alpha` and `beta`: the current window;
  - `maximizing`: `True` for a MAX node.
- **L5-6** `if not branching:` means there are no levels below, so this node is a single leaf. Return its value.
- **L7** `size` is how many leaves each child gets. With 6 leaves and a branching factor of 3, each child gets 2.
- **L8** `best` starts at the worst possible value: $-\infty$ for MAX and $+\infty$ for MIN.
- **L9** `range(0, len(values), size)` gives the start of each child's group: 0, `size`, `2 * size`, and so on.
- **L10** Recurses into one child:
  - `values[start:start + size]` is that child's group of leaves;
  - `branching[1:]` drops the current level's branching factor, leaving the levels below the child;
  - the window stays the same, and it is the other player's turn.
- **L11-12** **MAX node:** `best` becomes the larger value, and `alpha` is raised, because MAX is now guaranteed at least this score.
- **L13-14** **MIN node:** `best` becomes the smaller value, and `beta` is lowered, because MIN can now force at most this score.
- **L15** `if beta <= alpha and start + size < len(values):` is the pruning condition.
  - `beta <= alpha` means the remaining children cannot matter.
  - `start + size < len(values)` checks that there **are** remaining children. After the last child there is nothing left to prune.
- **L16** Prints the skipped leaves (everything after this child, `values[start + size:]`) and the `alpha` and `beta` that caused it.
- **L17** `break` skips all the remaining children. **This is the actual pruning.**
- **L18** Returns the node's value.
- **L21** Reads the branching factors. `.split()` cuts the text at the spaces, and `int(v)` turns each piece into a number.
- **L22** Reads the leaf values the same way.
- **L24-25** Every branching factor must be at least 1. A node can't have 0 or a negative number of children, so print an error.
- **L26-27** `math.prod(branching)` multiplies the branching factors together. The number of leaves must equal that product, or the leaves can't be split into equal groups. If it doesn't, print how many leaves are needed.
- **L28-29** Otherwise, start at the root with all the leaves and all the branching factors, window $(-\infty, +\infty)$, MAX to move, and print the result.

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

- **L1** `from math import *` makes `sin`, `log`, `sqrt`, `pi` and the other maths names usable directly, so you can type them in your function.

**`hill_climb`: the search**

- **L4** `hill_climb(f, x, step, iters)` takes the function, the start point, the distance to a neighbour, and a safety limit on the number of moves.
- **L5** `for i in range(iters):` makes at most `iters` moves. `i` counts the moves made so far.
- **L6** `best = max((x - step, x + step), key=f)` picks whichever of the two neighbours has the larger `f` value. `key=f` tells `max` to compare the points by `f(point)` rather than by the numbers themselves.
- **L7-8** If even the better neighbour is not higher than the current point, we are on a peak (or a plateau), so return the point, its height and the number of moves `i`. The `<=` matters: with `<`, the search could step back and forth forever on flat ground.
- **L9** `x = best` moves uphill.
- **L10** This line runs only if all `iters` moves were used without finding a peak. It returns `iters` as the move count, which the main program uses to print a warning.

**Main program**

- **L13** Reads your function as text, for example `sin(x) + x/5`.
- **L14** Reads the start point. `float(...)` turns the text into a number. Typing something that isn't a number stops the program with a `ValueError`.
- **L15** Reads the step size the same way.
- **L16-18** A step size of 0 (or below) can never move, so the program would call the start point a peak. It prints an error and `exit()` stops the program.
- **L19** `iters = 1000` sets the move limit. It is stored in a variable so that L29 can compare against the same number.
- **L21** Turns your text into a function of `x`.
  - `lambda x: ...` is a small unnamed function.
  - `eval(...)` runs the text as Python code each time the function is called, using the current `x`.
  - `expr.replace('^', '**')` lets you write `x^2`. In Python, `^` means something else (bitwise XOR), and `**` is the power operator.
  - `eval` runs any Python code, so only type expressions you trust.
- **L23-24** Runs the search.
- **L25-26** If anything goes wrong, print the problem instead of crashing. Typical causes:
  - a typing mistake in the expression;
  - an unknown name, like `foo(x)`;
  - a function that isn't defined at some point the search visits. For example, `log(x)` fails if the search reaches $x \le 0$.
- **L27-28** `else:` runs only if no error happened. It prints the result to 4 decimals. Rounding hides floating-point noise: adding 0.1 thirty times gives `3.0000000000000013`, not exactly 3.
- **L29-30** If all 1000 moves were used, warn that the result is probably not a peak.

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

# The Iris dataset (programs 4-7 and 9)

Programs 4-7 and the [evaluation/](evaluation/) folder all use the same real dataset. Each ML program runs straight from top to bottom: load the data, run the algorithm, print the result. The algorithms are written by hand. Only loading, splitting and scaling the data use scikit-learn (`sklearn`).

### The dataset

The **Iris** flower dataset (R. A. Fisher, 1936) comes built into scikit-learn, so there is no file to download: `load_iris()` returns it.

- **150 flowers**, **50 of each species**: *setosa*, *versicolor* and *virginica*.
- **4 numerical features**, in cm: sepal length, sepal width, petal length, petal width.
- **Target:** the species. It is categorical, stored as `0` (setosa), `1` (versicolor) and `2` (virginica).
- No missing values.

| Field | Contents |
|---|---|
| `iris.data` | the features, a `150 x 4` array |
| `iris.target` | the species number of each flower |
| `iris.target_names` | `['setosa', 'versicolor', 'virginica']` |

Setosa is easy to tell apart. Versicolor and virginica overlap, so that's where mistakes happen.

### Train/test split

`train_test_split(X, y, test_size=0.2, random_state=0)` shuffles the flowers and holds back 20% (30 flowers) for testing. The model learns only from the other 120. Testing on flowers it has never seen shows how well it really works. `random_state=0` fixes the shuffle, so every run gives the same split.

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

### Worked example on small hand-made data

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

- **L1** `Counter` counts the neighbours' votes.
- **L3** `import numpy as np`.
- **L4** `load_iris` loads the dataset.
- **L5** `train_test_split` splits it.
- **L7** Loads Iris.
- **L8** `X` is the features, `y` the species numbers.
- **L9** Splits off 20% as the test set.
- **L11** Uses the 3 nearest neighbours.
- **L12** `y_pred` collects one prediction per test flower.
- **L13** Goes through the test flowers one at a time.
- **L14** `X_train - x` subtracts the test flower from every training flower at once. `np.linalg.norm(..., axis=1)` turns each row into a distance.
- **L15** `np.argsort(distances)` lists the training flowers from nearest to farthest. `[:k]` keeps the first `k`.
- **L16** `y_train[nearest]` is the species of those neighbours. `Counter(...).most_common(1)[0][0]` picks the species that appears most often.
- **L17** Turns the list into a NumPy array, so it can be compared with `y_test`.
- **L19** `y_pred == y_test` is True where the prediction is right. Its mean is the accuracy.
- **L20** `iris.target_names[y_pred]` turns the numbers back into species names.

Output:

```
Accuracy: 0.9666666666666667
Predictions: ['virginica' 'versicolor' 'setosa' 'virginica' 'setosa' 'virginica'
 'setosa' 'versicolor' 'versicolor' 'versicolor' 'virginica' 'versicolor'
 'versicolor' 'versicolor' 'virginica' 'setosa' 'versicolor' 'versicolor'
 'setosa' 'setosa' 'virginica' 'versicolor' 'setosa' 'setosa' 'virginica'
 'setosa' 'setosa' 'versicolor' 'versicolor' 'setosa']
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

### Starting centroids

The program picks `k` different random flowers as the starting centroids. A fixed random seed (`0`) makes every run start from the same flowers, so the result is always the same. A bad start can leave K-Means in a poor local minimum; this seed gives the good 3-cluster result on Iris.

### Choosing k

K-Means cannot tell you the right `k`. Common methods are domain knowledge, the "elbow" in a plot of inertia against `k`, and silhouette scores. Iris has 3 species, so the program uses `k = 3`.

## Line by line

- **L1** `import numpy as np` for the maths.
- **L2** `load_iris` loads the dataset.
- **L4** Loads Iris.
- **L5** `X` is the features. The species `y` are **not** used by k-means.
- **L7** Looks for 3 clusters.
- **L8** A random generator. Seed `0` makes the result the same every run.
- **L9** Picks `k` different random flowers as the starting centroids.
- **L10** Repeats the two k-means steps 100 times, which is plenty for Iris to settle.
- **L11** The distance from every flower to every centroid. `X[:, None]` adds an axis so NumPy subtracts every centroid from every flower: one row per flower, one column per centroid.
- **L12** **Assign step:** every flower joins its nearest centroid.
- **L13** **Update step:** every centroid moves to the mean of its flowers.
- **L15** Prints a heading.
- **L16** Prints the 3 centroids: one row per cluster, one column per feature.
- **L17** Prints the cluster number of every flower. The first 50 flowers are setosa, and they all land in the same cluster.

Output:

```
Centroids:
[[5.006      3.428      1.462      0.246     ]
 [5.9016129  2.7483871  4.39354839 1.43387097]
 [6.85       3.07368421 5.74210526 2.07105263]]
Cluster of each flower: [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 2 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
 1 1 1 2 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 2 1 2 2 2 2 1 2 2 2 2
 2 2 1 1 2 2 2 2 1 2 1 2 1 2 2 1 1 2 2 2 2 2 1 2 2 2 2 1 2 2 2 1 2 2 2 1 2
 2 1]
```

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

### Worked example on small hand-made data

The trained model is $w = [0.99, 0.49]$, $b = -5.74$:

$$z = 0.99 \cdot 4 + 0.49 \cdot 4 - 5.74 = 0.18 \;\Rightarrow\; p = \sigma(0.18) \approx 0.54 \ge 0.5 \;\Rightarrow\; \text{class } 1$$

The decision boundary is the line $0.99\,x_1 + 0.49\,x_2 = 5.74$, and `[4, 4]` lies just on the class-1 side of it.

## Line by line

- **L1** `import numpy as np` for the maths.
- **L2** `load_iris` loads the dataset.
- **L3** `train_test_split` splits it.
- **L4** `StandardScaler` rescales the features.
- **L6** Loads Iris.
- **L7** Logistic regression separates two classes, so setosa (`0`) is dropped. 100 flowers remain.
- **L8** Subtracting 1 turns versicolor (`1`) into `0` and virginica (`2`) into `1`.
- **L9** Splits off 20% as the test set.
- **L11** Creates the scaler.
- **L12** `fit_transform` learns each feature's mean and standard deviation from the training set and rescales it to mean 0 and spread 1. Gradient descent then treats all features equally.
- **L13** Rescales the test set with the **same** training values.
- **L15** `lr = 0.1` is the learning rate: how big each gradient step is.
- **L16** `iterations = 1000` is how many training steps to take.
- **L17** `np.zeros(X_train.shape[1])` starts with one zero weight per feature. `X_train.shape[1]` is the number of columns, 4.
- **L18** The bias starts at 0. With all zeros, every first prediction is $\sigma(0) = 0.5$.
- **L19** Repeats the training step.
- **L20** The sigmoid gives the probability of virginica for every training flower.
- **L21** Weight update. `p - y_train` is the error for each flower. `X_train.T @ (p - y_train) / len(y_train)` is the gradient: how much each weight contributed to the errors (derived above). The weights step against it, scaled by the learning rate `lr`.
- **L22** Bias update. Its gradient is the average error, `np.mean(p - y_train)`.
- **L24** The probability of virginica for every test flower.
- **L25** Probability 0.5 or more means virginica (`1`), otherwise versicolor (`0`).
- **L27** Prints the learned weights. Petal length and width get the largest, so they matter most.
- **L28** Prints the accuracy.

Output:

```
Weights: [-0.46808969 -1.09325481  3.26390646  3.14670248] Bias: 0.21574375138583055
Accuracy: 0.9
```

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

The predicted class is the one with the highest score. The program computes this in L20-21 of the line-by-line section below.

## Line by line

- **L1** `import numpy as np` for the maths.
- **L2** `load_iris` loads the dataset.
- **L3** `train_test_split` splits it.
- **L5** Loads Iris.
- **L6** `X` is the features, `y` the species numbers.
- **L7** Splits off 20% as the test set.
- **L9** Empty lists for what is learned about each species.
- **L10** Goes through the 3 species, `0`, `1` and `2`.
- **L11** `Xc` is the training flowers of that species.
- **L12** The **prior**: the fraction of training flowers that are this species.
- **L13** The mean of each feature for this species.
- **L14** The variance of each feature for this species.
- **L16** `y_pred` collects one prediction per test flower.
- **L17** Goes through the test flowers.
- **L18** `scores` will hold one score per species.
- **L19** Tries each species.
- **L20** The Gaussian (bell curve) likelihood of each of the flower's 4 features, given this species: $\frac{1}{\sqrt{2\pi\sigma^2}} e^{-(x-\mu)^2 / 2\sigma^2}$, using the species' means and variances learned above. The result has one value per feature.
- **L21** The score: log of the prior plus the sum of the logs of the 4 likelihoods. Adding logs is the same as multiplying the probabilities, but it doesn't round down to 0.
- **L22** `np.argmax(scores)` is the species with the highest score.
- **L23** Turns the list into an array.
- **L25-26** Prints the accuracy and the predicted species names.

Output:

```
Accuracy: 0.9666666666666667
Predictions: ['virginica' 'versicolor' 'setosa' 'virginica' 'setosa' 'virginica'
 'setosa' 'versicolor' 'versicolor' 'versicolor' 'versicolor' 'versicolor'
 'versicolor' 'versicolor' 'versicolor' 'setosa' 'versicolor' 'versicolor'
 'setosa' 'setosa' 'virginica' 'versicolor' 'setosa' 'setosa' 'virginica'
 'setosa' 'setosa' 'versicolor' 'versicolor' 'setosa']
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

# 9. Evaluation with confusion matrices and graphs — [evaluation/](evaluation/)

Programs 4-7 only print accuracy. The [evaluation/](evaluation/) programs use the same code, and add:

- a **confusion matrix**, printed and drawn as a graph;
- a **classification report**: precision, recall, F1-score and support for each class.

You type the settings when the program runs:

| Program | You type |
|---|---|
| `knn.py` | k |
| `naive_bayes.py` | nothing |
| `logistic_regression.py` | learning rate, number of iterations |
| `kmeans.py` | number of clusters k |

## Confusion matrix

A table counting every combination of **actual** class (rows) and **predicted** class (columns). From `knn.py` with k = 3:

```
                  predicted
              setosa  versicolor  virginica
actual setosa     11           0          0
   versicolor      0          12          1     <- 1 versicolor was called virginica
    virginica      0           0          6
```

- The **diagonal** holds the correct predictions.
- Every number **off** the diagonal is a mistake, and its position says which class was mistaken for which.

## Precision, recall, F1-score, support

For one class, say *virginica*:

- **Precision**: of the flowers *called* virginica, the fraction that really are. That is the diagonal cell divided by its **column** total: 6 / 7 = 0.86.
- **Recall**: of the flowers that really *are* virginica, the fraction that were found. That is the diagonal cell divided by its **row** total: 6 / 6 = 1.00.
- **F1-score**: $\frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}$, high only if both are high.
- **Support**: how many test flowers really are this class, the row total.

`classification_report` prints all four for each class, then:
- **accuracy**: the fraction of all test flowers predicted correctly;
- **macro avg**: the plain average over the classes;
- **weighted avg**: the average weighted by support.

## Results

| Program | Settings | Accuracy |
|---|---|---|
| `knn.py` | k = 3 | 96.67% |
| `naive_bayes.py` | — | 96.67% |
| `logistic_regression.py` | learning rate 0.1, 1000 iterations | 90% |
| `kmeans.py` | k = 3 | no accuracy (no labels); see the species vs clusters table |

![kNN confusion matrix](evaluation/knn.png)
![Naive Bayes confusion matrix](evaluation/naive_bayes.png)
![Logistic regression confusion matrix](evaluation/logistic_regression.png)
![K-means clusters](evaluation/kmeans.png)

Each run saves its graph as a PNG in the folder you run it from, and opens it in a window.

## [evaluation/knn.py](evaluation/knn.py)

- **L1** `Counter` counts the neighbours' votes.
- **L3** `matplotlib.pyplot` draws the graph.
- **L4** `import numpy as np` for the maths.
- **L5** `load_iris` loads the dataset.
- **L6** The evaluation tools from `sklearn.metrics`: `confusion_matrix` builds the table, `classification_report` prints the scores, and `ConfusionMatrixDisplay` draws the table as a picture.
- **L7** `train_test_split` splits the data.
- **L9** Loads Iris.
- **L10** `X` is the features, `y` the species numbers.
- **L11** Splits off 20% as the test set. `random_state=0` makes the split the same every run.
- **L13** Asks for `k`. `int(...)` turns the typed text into a whole number.
- **L14-16** `k` must be at least 1 and at most the number of training flowers (120). `k = 0` would leave no neighbours to vote, and a negative `k` would make `[:k]` cut from the end and silently use almost every flower. On bad input it prints an error and `exit()` stops the program.
- **L18** `y_pred` collects one prediction per test flower.
- **L19** Goes through the test flowers one at a time.
- **L20** `X_train - x` subtracts the test flower from every training flower at once. `np.linalg.norm(..., axis=1)` turns each row into a distance.
- **L21** `np.argsort(distances)` lists the training flowers from nearest to farthest. `[:k]` keeps the first `k`.
- **L22** `y_train[nearest]` is the species of those neighbours. `Counter(...).most_common(1)[0][0]` picks the species that appears most often.
- **L23** Turns the list into a NumPy array, so it can be compared with `y_test`.
- **L25** `y_pred == y_test` is True where the prediction is right. Its mean is the accuracy.
- **L26** Prints a heading.
- **L27** `confusion_matrix(y_test, y_pred)` counts every (actual, predicted) pair and prints the table. Rows are the actual class and columns the predicted class, in order setosa, versicolor, virginica.
- **L28** Prints a heading.
- **L29** `classification_report(...)` prints precision, recall, F1-score and support for each class, then the overall accuracy and the averages. `target_names` shows names instead of numbers.
- **L31** `ConfusionMatrixDisplay.from_predictions(...)` builds the confusion matrix from the real and predicted labels and draws it as a grid. Brighter cells hold bigger numbers. `display_labels` puts species names on the axes.
- **L32** `plt.title(...)` sets the title above the picture.
- **L33** `plt.savefig('knn.png')` saves the picture as a PNG file in the folder you run the program from.
- **L34** `plt.show()` opens the picture in a window. The program ends when you close it.

## [evaluation/naive_bayes.py](evaluation/naive_bayes.py)

- **L1** `matplotlib.pyplot` draws the graph.
- **L2** `import numpy as np` for the maths.
- **L3** `load_iris` loads the dataset.
- **L4** The evaluation tools: `confusion_matrix`, `classification_report` and `ConfusionMatrixDisplay`.
- **L5** `train_test_split` splits the data.
- **L7** Loads Iris.
- **L8** `X` is the features, `y` the species numbers.
- **L9** Splits off 20% as the test set.
- **L11** Empty lists for what is learned about each species.
- **L12** Goes through the 3 species, `0`, `1` and `2`.
- **L13** `Xc` is the training flowers of that species.
- **L14** The **prior**: the fraction of training flowers that are this species.
- **L15** The mean of each feature for this species.
- **L16** The variance of each feature for this species.
- **L18** `y_pred` collects one prediction per test flower.
- **L19** Goes through the test flowers.
- **L20** `scores` will hold one score per species.
- **L21** Tries each species.
- **L22** The Gaussian (bell curve) likelihood of each of the flower's 4 features, given this species: $\frac{1}{\sqrt{2\pi\sigma^2}} e^{-(x-\mu)^2 / 2\sigma^2}$.
- **L23** The score: log of the prior plus the sum of the logs of the 4 likelihoods. Adding logs is the same as multiplying the probabilities, but it doesn't round down to 0.
- **L24** `np.argmax(scores)` is the species with the highest score.
- **L25** Turns the list into an array.
- **L27** Prints the accuracy.
- **L28** Prints a heading.
- **L29** `confusion_matrix(y_test, y_pred)` counts every (actual, predicted) pair and prints the table. Rows are the actual class and columns the predicted class, in order setosa, versicolor, virginica.
- **L30** Prints a heading.
- **L31** `classification_report(...)` prints precision, recall, F1-score and support for each class, then the overall accuracy and the averages. `target_names` shows names instead of numbers.
- **L33** `ConfusionMatrixDisplay.from_predictions(...)` builds the confusion matrix from the real and predicted labels and draws it as a grid. Brighter cells hold bigger numbers. `display_labels` puts species names on the axes.
- **L34** `plt.title(...)` sets the title above the picture.
- **L35** `plt.savefig('naive_bayes.png')` saves the picture as a PNG file in the folder you run the program from.
- **L36** `plt.show()` opens the picture in a window. The program ends when you close it.

## [evaluation/logistic_regression.py](evaluation/logistic_regression.py)

- **L1** `matplotlib.pyplot` draws the graph.
- **L2** `import numpy as np` for the maths.
- **L3** `load_iris` loads the dataset.
- **L4** The evaluation tools: `confusion_matrix`, `classification_report` and `ConfusionMatrixDisplay`.
- **L5** `train_test_split` splits the data.
- **L6** `StandardScaler` rescales the features.
- **L8** Loads Iris.
- **L9** Logistic regression separates two classes, so setosa (`0`) is dropped. 100 flowers remain.
- **L10** Subtracting 1 turns versicolor (`1`) into `0` and virginica (`2`) into `1`.
- **L11** Splits off 20% as the test set.
- **L13** Creates the scaler.
- **L14** `fit_transform` learns each feature's mean and standard deviation from the training set and rescales it to mean 0 and spread 1.
- **L15** Rescales the test set with the **same** training values.
- **L17** Asks for the learning rate. `float(...)` allows decimals like `0.1`.
- **L18** Asks for the number of iterations. `int(...)` turns it into a whole number.
- **L19-21** A learning rate of 0 or below would not learn (a negative one walks the wrong way and gets almost every flower wrong), and 0 iterations means no training at all. On bad input it prints an error and `exit()` stops the program.
- **L23** Starts with one zero weight per feature.
- **L24** The bias starts at 0.
- **L25** Repeats the training step.
- **L26** The sigmoid gives the probability of virginica for every training flower.
- **L27** Weight update: step against the gradient `X_train.T @ (p - y_train) / len(y_train)`, scaled by `lr`.
- **L28** Bias update: step against the average error.
- **L30** The probability of virginica for every test flower.
- **L31** Probability 0.5 or more means virginica (`1`), otherwise versicolor (`0`).
- **L33** Prints the learned weights and bias.
- **L34** Prints the accuracy.
- **L35** Prints a heading.
- **L36** `confusion_matrix(y_test, y_pred)` counts every (actual, predicted) pair and prints the table. Rows are the actual class and columns the predicted class, in order versicolor, virginica.
- **L37** Prints a heading.
- **L38** `classification_report(...)` prints precision, recall, F1-score and support for each class, then the overall accuracy and the averages. `target_names` shows names instead of numbers.
- **L40** `ConfusionMatrixDisplay.from_predictions(...)` builds the confusion matrix from the real and predicted labels and draws it as a grid. Brighter cells hold bigger numbers. `display_labels` puts species names on the axes.
- **L41** `plt.title(...)` sets the title above the picture.
- **L42** `plt.savefig('logistic_regression.png')` saves the picture as a PNG file in the folder you run the program from.
- **L43** `plt.show()` opens the picture in a window. The program ends when you close it.

## [evaluation/kmeans.py](evaluation/kmeans.py)

- **L1** `matplotlib.pyplot` draws the graph.
- **L2** `import numpy as np` for the maths.
- **L3** `load_iris` loads the dataset.
- **L4** `confusion_matrix` is used to count species against clusters.
- **L6** Loads Iris.
- **L7** `X` is the features. The species `y` are only used at the end to check the clusters.
- **L9** Asks for the number of clusters `k`.
- **L10-12** `k` must be between 1 and 10. `k = 0` or more clusters than flowers crashes, large `k` can leave a cluster empty (its mean becomes `nan`), and matplotlib has only 10 default colours, so more clusters would share colours in the plot. On bad input it prints an error and `exit()` stops the program.
- **L14** A random generator. Seed `0` makes the result the same every run.
- **L15** Picks `k` different random flowers as the starting centroids.
- **L16** Repeats the two k-means steps 100 times.
- **L17** The distance from every flower to every centroid: one row per flower, one column per centroid.
- **L18** **Assign step:** every flower joins its nearest centroid.
- **L19** **Update step:** every centroid moves to the mean of its flowers.
- **L21** Prints a heading.
- **L22** Prints the centroids: one row per cluster, one column per feature.
- **L23** Prints a heading.
- **L24** K-means has no labels, so there is no real confusion matrix. Instead, `confusion_matrix(y, labels)` counts how many flowers of each species landed in each cluster. It always makes a square table, so `[:3, :k]` keeps the 3 species rows and the `k` cluster columns. A good clustering puts each species mostly in one cluster.
- **L26** Goes through the clusters.
- **L27** Plots that cluster's flowers by petal length (column 2) and petal width (column 3), in its own colour.
- **L28** Marks the centroids with big black crosses.
- **L29** Title.
- **L30-31** Axis labels.
- **L32** Legend: which colour is which cluster.
- **L33** Saves `kmeans.png` in the folder you run the program from.
- **L34** Opens the window. The program ends when you close it.

---


## License and credits

- Code: written by PRATHVI9607 for learning purposes.
- Iris dataset: Fisher, R. A. (1936). UCI Machine Learning Repository, licensed under CC BY 4.0.
