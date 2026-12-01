# SEARCH!!

Use this when the world is known and the answer comes from reasoning rather than training: shortest paths, the best move against an opponent, puzzles with rules, plans of actions, beliefs updated from noisy observations, decisions under uncertainty, payoff tables. Learning a policy by trial and error: rl.md. Choosing questions to identify something: adaptive-questioning.md.

## Pipeline
 
| step | what happens | result |
|---|---|---|
| 1. MODEL | states, actions, costs, goal; what is known and what is hidden | small functions: `neighbors`, `moves`, `play` |
| 2. CHOOSE | the block that fits (table below) | the method |
| 3. RUN | within the time limit; cache what repeats | the answer |
| 4. CHECK | brute force on tiny cases, timing on the largest | trust |
 
| situation | block |
|---|---|
| shortest path, every move costs the same | breadth first search (2.A) |
| moves cost different amounts | Dijkstra (2.B) |
| one start, one goal, big map | A* (2.C) |
| two players taking turns | minimax with alpha-beta (3) |
| assign values that must satisfy rules (puzzles, schedules) | backtracking (4) |
| reach a goal by actions with preconditions | planning as search (5) |
| facts and if-then rules | forward chaining (6) |
| hidden state, noisy observations | belief updates (7) |
| choose under uncertainty, is it worth asking first | expected utility (8) |
| several players with payoffs | game theory (9) |
 
-----

## STEP 1: MODEL

Grid maps (the most common form): # wall, S start, G goal.

```python
grid = [list(row) for row in rows]                  # rows: list of strings
H = len(grid)
W = len(grid[0])
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]          # up, down, left, right
MOVE_NAMES = ['U', 'D', 'L', 'R']

def find(ch):
    for y in range(H):
        for x in range(W):
            if grid[y][x] == ch:
                return (y, x)

def neighbors(cell):
    y, x = cell
    out = []
    for dy, dx in MOVES:
        ny = y + dy
        nx = x + dx
        if 0 <= ny < H and 0 <= nx < W and grid[ny][nx] != '#':
            out.append((ny, nx))
    return out

start = find('S')
goal = find('G')
```

Anything else becomes a search problem the same way: a state (tuple, so it can be a dictionary key), a function listing the next states, and a goal test.

## STEP 2: paths

### 2.1: BFS

Explores in rings: all cells 1 step away, then 2, then 3. The first time it reaches a cell is by a shortest path.

```python
from collections import deque

def bfs(start):
  dist = {start: 0}
  queue = deque([start])
  while len(queue) > 0:
    cell = queue.popleft()
    for nxt in neighbours(cell):
      if nxt not in dist:
        dist[nxt] = dist[cell] + 1
        queue.append(nxt)
  return dist
```

Run it from the goal instead of the start: one search gives the distance to the goal from every cell, so the best move everywhere is "go to the neighbor with the smallest distance". These are perfect labels for imitation (rl.md 3.G).

```python
dist_to_goal = bfs(goal)

def best_move(cell):
    best = None
    for k in range(len(MOVES)):
        ny = cell[0] + MOVES[k][0]
        nx = cell[1] + MOVES[k][1]
        if (ny, nx) in dist_to_goal and (best is None or dist_to_goal[(ny, nx)] < dist_to_goal[best[1]]):
            best = (MOVE_NAMES[k], (ny, nx))
    return best[0] if best is not None else None
```

Moves that are not reversible (one way doors, ice): search backwards with reversed moves, or run bfs from every cell.

### 2.2: Dijkstra

```python
import heapq

def dijkstra(start, cost):                          # cost(a, b): price of moving from a to b, never negative
    dist = {start: 0}
    prev = {start: None}
    heap = [(0, start)]
    while len(heap) > 0:
        d, cell = heapq.heappop(heap)
        if d > dist[cell]:
            continue                                # an old, worse entry for this cell
        for nxt in neighbors(cell):
            nd = d + cost(cell, nxt)
            if nxt not in dist or nd < dist[nxt]:
                dist[nxt] = nd
                prev[nxt] = cell
                heapq.heappush(heap, (nd, nxt))
    return dist, prev

def path_to(prev, end):
    path = []
    cell = end
    while cell is not None:
        path.append(cell)
        cell = prev[cell]
    return path[::-1]                               # start ... end
```

### 2.3: A* (one goal, big map)

Dijkstra plus a guess of the remaining distance, so cells toward the goal are tried first.

```python
def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def astar(start, goal, cost, h):
    g = {start: 0}                                  # cost so far
    prev = {start: None}
    heap = [(h(start, goal), 0, start)]             # (cost so far + guess, cost so far, cell)
    while len(heap) > 0:
        f, d, cell = heapq.heappop(heap)
        if cell == goal:
            return d, path_to(prev, goal)
        if d > g[cell]:
            continue
        for nxt in neighbors(cell):
            nd = d + cost(cell, nxt)
            if nxt not in g or nd < g[nxt]:
                g[nxt] = nd
                prev[nxt] = cell
                heapq.heappush(heap, (nd + h(nxt, goal), nd, nxt))
    return None, []
```
The guess must never be larger than the true remaining cost (Manhattan distance on a 4 direction grid with cost 1 per step is safe); then A* still finds a shortest path.

A guess of 0 everywhere is Dijkstra. A larger guess is faster but can miss the shortest path; fine when "good enough, fast" is what scores.

Diagonal moves: use max(|dy|, |dx|) instead of Manhattan.

Sizes: breadth first search and Dijkstra visit every reachable state once, so millions of grid cells are fine; puzzles with huge state spaces (sliding tiles) need A* and a good guess.

## STEP 3: 2-PLAYER GAMES

Write the game as four functions; minimax never needs anything else.

```python
# moves(state) -> list of moves; play(state, m) -> new state (do not change the old one)
# is_over(state) -> True/False; evaluate(state) -> score from the first player's view (+ good for them)
# turn(state) -> 0 for the first player (maximizes), 1 for the second (minimizes)

def alphabeta(state, depth, alpha, beta):
  if depth==0 or isover(state)==True:
    return evaluate(state), None

  bestmove = None
  if turn(state)==0:
    best = -float('inf')
    for m in moves(state):
      v, _ = alphabeta(playstate(state, m), depth-1, alpha, beta)
      if v > best:
        best = v
        bestmove = m
      alpha = max(alpha, best)
      if alpha >= beta:
        break
  else:
    best = float('inf')
    for m in moves(state):
      v, _ = alphabeta(playstate(state, m), depth-1, alpha, beta)
      if v < best:
        best = v
        bestmove = m
      beta = min(beta, best)
      if alpha <= beta:
        break
  return best, bestmove
```
* alpha: the best score the maximizer is already sure of; beta: the same for the minimizer. When they cross, the rest of the moves here cannot change the result, so they are skipped. Same answer as plain minimax, far fewer states.
* Try the most promising moves first (captures, center): more cuts.
* evaluate on unfinished games is the heuristic part: material, mobility, distance to winning lines. On finished games: a large win or loss value; a win in fewer moves can get a slightly larger value.

Deeper while time remains:

```python
def bestmoveintime(state, seconds):
  start = time.time()
  move = None
  depth = 1
  while time.time() - start < seconds / 3 and depth <= 50:
    _, m = alphabeta(state, depth, -float('inf'), float('inf'))
    if m is not None:
      move = m
    depth += 1
  return move
```

No good evaluate: estimate a position by random games to the end.

```python
import random

def playout(state, n=50):
  total = 0.0
  for k in range(n):
    s = state
    while not isover(state):
      s = play(s, random.choice(moves(state)))
    total += evaluate(s)
  return total / n
```

Use it as evaluate at the depth limit, or pick the move with the best average directly. Monte Carlo tree search builds on this idea.

## STEP 4: constraint satisfaction (lowk sa ma uit peste asta ca nu m-am uitat)

Variables, possible values for each, rules between pairs. Backtracking: assign one variable at a time, undo when stuck.

```python
def solve(variables, domains, related, ok):
    # domains: dict var -> list of values; related[var]: vars sharing a rule with var
    # ok(a, va, b, vb): True if a = va and b = vb break no rule
    assignment = {}

    def backtrack(domains):
        if len(assignment) == len(variables):
            return dict(assignment)
        var = None                                  # the unassigned variable with the fewest values left
        for v in variables:
            if v not in assignment and (var is None or len(domains[v]) < len(domains[var])):
                var = v
        for val in domains[var]:
            new_domains = dict(domains)
            new_domains[var] = [val]
            dead = False
            for other in related[var]:              # remove values the choice makes impossible
                if other not in assignment:
                    keep = []
                    for vo in new_domains[other]:
                        if ok(var, val, other, vo):
                            keep.append(vo)
                    new_domains[other] = keep
                    if len(keep) == 0:
                        dead = True                 # a neighbor has nothing left: give up early
                        break
            if not dead:
                assignment[var] = val
                result = backtrack(new_domains)
                if result is not None:
                    return result
                del assignment[var]
        return None

    return backtrack(domains)
```

* Fewest values first: failures show up early, when undoing is cheap.
* Removing impossible neighbor values right after each choice catches most dead ends before going deeper.
* Rules on more than two variables (a row sums to 10): check them in ok-like code when the last of their variables is assigned.

## STEP 5: PLANNING

A state is a set of facts that are true; an action has preconditions (facts that must hold), facts it adds and facts it removes. Planning is then breadth first search over sets of facts.

```python
def plan(start_facts, goal_facts, actions):         # actions: list of (name, pre, add, delete), sets of strings
    start = frozenset(start_facts)
    prev = {start: None}
    queue = deque([start])
    while len(queue) > 0:
        s = queue.popleft()
        if goal_facts <= s:                         # every goal fact holds
            steps = []
            while prev[s] is not None:
                s, name = prev[s]
                steps.append(name)
            return steps[::-1]
        for name, pre, add, delete in actions:
            if pre <= s:
                nxt = frozenset((s - delete) | add)
                if nxt not in prev:
                    prev[nxt] = (s, name)
                    queue.append(nxt)
    return None
```

frozenset is a set that cannot change, so it can be a dictionary key. Big problems: A* with "number of goal facts still missing" as the guess.
