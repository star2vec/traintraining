# REINFORCEMENT LEARNING

Use this when an agent acts step by step and gets rewards: choose actions in an environment, write a policy, pick among options that pay off by chance, or learn from recorded demonstrations. Search over a fully known map or game (breadth first search, A*, minimax): search.md.

## Pipeline
 
| step | what happens | result |
|---|---|---|
| 1. UNDERSTAND | states, actions, rewards, when an episode ends, are the rules known | the method to use |
| 2. BASELINES | random policy, a hand written rule | the scores to beat |
| 3. TRAIN | one method block below | a Q table, values, or a network |
| 4. EVALUATE | many episodes, fixed seeds, mean and spread | a fair score |
| 5. SUBMIT | the policy in the asked format | a function, table or weights |
 
| situation | method |
|---|---|
| one state, several options paying off by chance | bandits (3.A) |
| rules known (transition probabilities given) | value iteration (3.B) |
| few states, rules unknown | Q-learning (3.C) |
| many or continuous states | bins + Q-learning (3.C), or DQN (3.D) |
| a policy must be smooth or random | REINFORCE (3.E) |
| demonstrations given | behavior cloning (3.G) |
| a fully known map | `search.md` gives the best action for every state; then 3.G on those labels |

## STEP 1: UNDERSTAND

```python
import numpy as np
import gymnasium as gym

env = gym.make(ENV_NAME)
print(env.observation_space, env.action_space)

s, info = env.reset(seed=0)
total = 0
steps = 0
done = False
while not done:
  a = env.action_space.sample()
  s, r, terminated, truncated, info = env.step(a)
  total += r
  steps += 1
  done = terminated or truncated

print(total, steps)
```
Questions to answer before training:
* Is the reward only at the end (sparse) or at every step? Sparse = exploration matters most.
* Is the environment random (same action, different results)? Then evaluate over many episodes.
* Are the transition probabilities available (env.unwrapped.P, a table in the statement)? Then plan (3.B), no learning needed.
* How long may training run? Time 100 episodes first.

## STEP 2:  baselines

```python
def runpolicy(env, policy, episodes=100, seed=0):
  returns = []
  for ep in range(episodes):
    s, info = env.reset(seed=seed + ep)
    total = 0.0
    done = False
    while not done:
      a = policy(s)
      s, r, terminated, truncated, info = env.step(a)
      total += r
      done = terminated or truncated
    returns.append(total)
  return float(np.mean(returns)), float(np.std(returns))

def randompolicy(s):
  return env.action_space.sample()

print('random: ', runpolicy(env, randompolicy)) 
```

A hand written rule (always move toward the goal, push the cart the way the pole leans) is often a strong second baseline.

## STEP 3: train

### 3.1: bandits

K options, each pays a random reward; play T times, maximize the total. Explore enough to find the best, then use it.

#### metoda epsilon greedy:

Epsilon-greedy: most of the time (say 90%), play the machine with the best average so far. The other 10%, pick one at random, just to keep learning.

```python
def epsgreedy(pull, K, T, eps=0.1, seed=0):    # pull da un reward la acea actiune
  rng = np.random.default_rng(seed)
  means = np.zeros(K)
  counts = np.zeros(K)
  total = 0.0
  for t in range(T):
    if t<K:
      k = t
    elif rng.random() < eps:
      k = rng.integers(K)
    else:
      k = int(np.argmax(means))
    r = pull(k)
    counts[k] += 1
    means[k] = (r - means[k]) / counts[k]
    total += r
  return total, means
```

#### metoda upper confidence bound: 

UCB ("upper confidence bound"): give every machine its average plus a bonus that is large when it has been tried rarely, and play the highest. Rarely tried machines get a chance because they might be better than they look. Once a machine has been tried many times its bonus shrinks, and only its real average counts. No randomness and nothing to tune, so it's usually the better default.

```python
def ucb(pull, K, T, c=2.0):
  means = np.zeros(K)
  counts = np.zeros(K)
  total = 0.0
  for t in range(T):
    if t<K:
      k = t
    else:
      bonus = np.sqrt(c * np.log(t) / counts)
      k = np.argmax(bonus + means)
    r = pull(k)
    total += r
    counts[k] += 1
    means[k] += (r - means[k]) / counts[k]
  return total, means
```

UCB needs no eps and usually wins. Rewards that change over time: 
replace the running average with `means[k] += 0.1 * (r - means[k]).`

### 3.2: value iteration (rules known)

The value of a state = the best action's expected reward plus the discounted value of where it leads. Repeat until nothing changes.

tol is short for "tolerance": how small a change counts as "nothing changed".

```python
def value_iteration(P, nS, nA, gamma=0.99, tol=1e-8):
    # P[s][a] = list of (probability, next_state, reward, done)   (gymnasium toy text format)
    V = np.zeros(nS)
    while True:
        new_V = np.zeros(nS)
        for s in range(nS):
            best = None
            for a in range(nA):
                q = 0.0
                for prob, s2, r, done in P[s][a]:
                    q += prob * (r + (0 if done else gamma * V[s2]))
                if best is None or q > best:
                    best = q
            new_V[s] = best
        if np.max(np.abs(new_V - V)) < tol:
            return new_V
        V = new_V

def policy_from_values(P, V, nS, nA, gamma=0.99):
    policy = np.zeros(nS, dtype=int)
    for s in range(nS):
        qs = []
        for a in range(nA):
            q = 0.0
            for prob, s2, r, done in P[s][a]:
                q += prob * (r + (0 if done else gamma * V[s2]))
            qs.append(q)
        policy[s] = int(np.argmax(qs))
    return policy
```

The statement gives the rules in another form (a grid, a matrix): write a small function that builds P in this format, then reuse both functions. Parts of the map unknown: run it on several random guesses of the map and average the values (stochastic-rift).

### 3.3: Q-learning (rules unknown, few states)

Q[s, a] = expected return of action a in state s. 

After every step, move it toward the reward plus the best value of the next state.

```python
def Qlearn(env, episodes, alpha=0.1, gamma=0.99, seed=0, min_eps=0.05):
  nA = env.action_space.n
  nS = env.observation_space.n
  rng = np.random.default_rng(seed)
  Q = np.zeros((nS, nA))
  for ep in range(episodes):
    eps = max(min_eps, 1 - ep / (0.7 * episodes))
    s, _ = env.reset(seed=seed + ep)
    done = False
    while not done:
      if rng.random() < eps:
        a = int(rng.integers(nA))
      else:
        a = np.argmax(Q[s])
      s2, r, terminated, truncated, _ = env.step(a)
      if terminated:
        target = r
      else:
        target = r + gamma * np.max(Q[s2])
      Q[s, a] += alpha * (target - Q[s, a])
      s = s2
      done = terminated or truncated
  return Q

def greedy(s):
  return np.argmax(Q[s])
```

- SARSA: `target = r + gamma * Q[s2, a2]` with `a2` the action actually taken next. Safer when exploring is costly.
- TD(0) for state values only: `V[s] += alpha * (r + gamma * V[s2] - V[s])`.
- `truncated` (time limit) is not an end: the future still counts there, so only `terminated` cuts it.

#### SARSA:

```python
def choose(Q, s, eps, rng, nA):
    if rng.random() < eps:
        return int(rng.integers(nA))
    return int(np.argmax(Q[s]))

def sarsa(env, episodes, alpha=0.1, gamma=0.99, seed=0, eps_min=0.05):
    rng = np.random.default_rng(seed)
    nA = env.action_space.n
    Q = np.zeros((env.observation_space.n, nA))
    for ep in range(episodes):
        eps = max(eps_min, 1.0 - ep / (0.7 * episodes))
        s, _ = env.reset(seed=seed + ep)
        a = choose(Q, s, eps, rng, nA)              # the first action, chosen before the loop
        done = False
        while not done:
            s2, r, terminated, truncated, _ = env.step(a)
            a2 = choose(Q, s2, eps, rng, nA)        # the next action, chosen now
            if terminated:
                target = r
            else:
                target = r + gamma * Q[s2, a2]      # its value, not the max
            Q[s, a] += alpha * (target - Q[s, a])
            s = s2
            a = a2                                  # and it really is the action taken next
            done = terminated or truncated
    return Q
```

#### Continuous states:

Continuous states: cut every number into bins, so a state becomes one integer.

A continuous state example: CartPole

A cart on a track holds a pole upright; each step you push the cart left or right. The state is 4 real numbers: cart position, cart speed, pole angle, and pole rotation speed. For example:

s = [0.03, -0.41, 0.07, 0.58]

These can take any value, so there are infinitely many states, and a Q table needs a row per state. You can't write Q[s] for s = [0.03, -0.41, ...].

```python
def make_binner(lows, highs, n_bins):
    def to_state(obs):
        idx = 0
        for i in range(len(obs)):
            width = (highs[i] - lows[i]) / n_bins        # size of one slice for number i
            b = int((obs[i] - lows[i]) / width)          # which slice obs[i] falls in
            if b < 0:
                b = 0                                    # below the range: first slice
            if b > n_bins - 1:
                b = n_bins - 1                           # above the range: last slice
            idx = idx * n_bins + b                       # combine the slices into one number
        return idx
    return to_state
```
idx = idx * n_bins + b works like writing digits. With 6 bins, slices (1, 4, 2, 5) become ((1·6 + 4)·6 + 2)·6 + 5 = 1309. Every combination of slices gets its own number, from 0 to 6⁴ − 1 = 1295... no, from 0 up to 6⁴ − 1, so the Q table needs n_bins ** 4 = 1296 rows.

lows and highs from a few random episodes (the observation space limits are often infinite).

### 3.4: DQN (many states)

A network replaces the Q table: input the state, output one value per action. Two additions make it stable: a replay buffer (learn from random old steps, not only the last one) and a target network (a slowly updated copy used for the targets).

```python
import copy
import random
import numpy as np
import torch
import torch.nn as nn

class QNet(nn.Module):
  def __init__(self, n_obs, nA):
    super().__init__()
    self.net = nn.Sequential(nn.Linear(n_obs, 64), nn.ReLU(),
                             nn.Linear(64, 64), nn.ReLU(),
                             nn.Linear(64, nA))

  def forward(self, x):
    return self.net(x)                              # (B, n_obs) -> (B, nA): one value per action

def dqn(env, episodes=300, seed=0, gamma=0.99, lr=5e-4, bs=64, buffer_size=10000, sync=500, min_eps=0.05, check=20):
  random.seed(seed)
  torch.manual_seed(seed)
  n_obs = env.observation_space.shape[0]
  nA = env.action_space.n

  net = QNet(n_obs, nA)
  target_net = QNet(n_obs, nA)                      # the copy used for the targets
  target_net.load_state_dict(net.state_dict())
  opt = torch.optim.Adam(net.parameters(), lr=lr)

  buffer = []                                       # old steps: (s, a, r, s2, terminated)
  pos = 0
  steps = 0
  best_score = None
  best_state = None
  for ep in range(episodes):
    eps = max(min_eps, 1 - ep / (0.7 * episodes))
    s, _ = env.reset(seed=seed + ep)
    done = False
    while not done:
      if random.random() < eps:
        a = random.randrange(nA)
      else:
        with torch.no_grad():
          a = int(net(torch.tensor(s, dtype=torch.float32)).argmax())
      s2, r, terminated, truncated, _ = env.step(a)

      step = (s, a, r, s2, terminated)
      if len(buffer) < buffer_size:
        buffer.append(step)
      else:
        buffer[pos] = step                          # full: overwrite the oldest
        pos = (pos + 1) % buffer_size
      s = s2
      done = terminated or truncated
      steps += 1

      if len(buffer) >= bs:
        rows = random.sample(buffer, bs)            # random old steps, not only the last one
        S = []
        A = []
        R = []
        S2 = []
        T = []
        for row in rows:
          S.append(row[0])
          A.append(row[1])
          R.append(row[2])
          S2.append(row[3])
          T.append(row[4])
        S = torch.tensor(np.array(S), dtype=torch.float32)          # (bs, n_obs)
        A = torch.tensor(A, dtype=torch.long)                       # (bs,)
        R = torch.tensor(R, dtype=torch.float32)
        S2 = torch.tensor(np.array(S2), dtype=torch.float32)
        T = torch.tensor(T, dtype=torch.float32)                    # 1 where the episode really ended

        q = net(S)[torch.arange(bs), A]                             # the value of the action taken, one per row
        with torch.no_grad():
          best_next = target_net(S2).max(dim=1).values
          target = R + gamma * best_next * (1 - T)                  # same target as Q-learning
        loss = nn.functional.smooth_l1_loss(q, target)
        opt.zero_grad()
        loss.backward()
        opt.step()

      if steps % sync == 0:
        target_net.load_state_dict(net.state_dict())                # refresh the copy

    if (ep + 1) % check == 0:                       # DQN swings: keep the best network seen, like fit keeps the best epoch
      score = runpolicy(env, dqn_policy(net), episodes=10, seed=5000)[0]
      if best_score is None or score > best_score:
        best_score = score
        best_state = copy.deepcopy(net.state_dict())
      print('episode', ep + 1, 'eps', round(eps, 2), 'score', round(score, 1), 'best', round(best_score, 1))

  net.load_state_dict(best_state)
  return net

def dqn_policy(net):
  def policy(s):
    with torch.no_grad():
      return int(net(torch.tensor(s, dtype=torch.float32)).argmax())
  return policy
```

- Needs `runpolicy` from step 2.
- `net(S)[torch.arange(bs), A]`: row i, column `A[i]`. `net(S)` is `(bs, nA)`, the result is `(bs,)`.
- `(1 - T)`: where the episode really ended there is no future, so the target is only `r`. It is the `if terminated` of Q-learning.
- The targets come from `target_net`, which changes only every `sync` steps. With `net` itself the target would move at every update.
- The score swings a lot between checks, so the best network is kept, not the last one.
- Slow or stuck: more episodes first, then `lr` 1e-3 or 1e-4. Observations of very different sizes: scale them before the network.
- CartPole-v1, 300 episodes, about 20 seconds on CPU: random policy 24, DQN between 190 and 300 over three seeds.

### 3.5: REINFORCE

### 3.6: REWARD DESIGN

When the task lets you choose the training reward (the final score stays the statement's):
* Sparse reward: add small progress rewards, e.g. r + 0.1 * (dist_before - dist_after). Rewards that are a difference of a "potential" like this do not change which policy is best.
* A penalty per step (r - 0.01) makes the agent finish faster.
* Check the learned behavior by watching episodes with trace (step 4): agents find loopholes (circling to collect progress rewards forever).

### 3.7: BEHAVIOUR CLONING - IMITATION (DEMONSTRATIONS GIVEN)

Behavior cloning: a normal classifier from state to the demonstrated action.

```python
from sklearn.ensemble import HistGradientBoostingClassifier

model = HistGradientBoostingClassifier(max_iter=300).fit(demo_states, demo_action)

def policy(s):
  return int(model.predict([list(s)])[0])
```
* Validate by running the policy in the environment, not only by accuracy: small errors lead to states never demonstrated.
* Bad demonstrations: keep only episodes with high return before training.
* Known map: label every state with the best action from search.md and train on those labels instead.
* Augmentation for grids: rotated and mirrored maps with the actions rotated the same way (curier).

### 3.8 MODEL BASED (learn the rules then plan)

Count what happens, turn counts into probabilities, then value iteration (3.B).

```python
def learnmodel(env, nS, nA, episodes=100, seed=0):
  counts = np.zeros((nS, nA, nS))
  rew = np.zeros((nS, nA, nS))
  ends = np.zeros((nS, nA, nS))
  rng = np.random.default_rng(seed)
  for ep in range(episodes):
    s, _ = env.reset(seed=seed + ep)
    done = False
    while not done:
      a = int(rng.integers(nA))
      s2, r, terminated, truncated, _ = env.step(a)
      counts[s, a, s2] += 1
      rew[s, a, s2] += r
      ends[s, a, s2] += terminated
      s = s2
      done = terminated or truncated

  P = {}
  for s in range(nS):
    P[s] = {}
    for a in range(nA):
      P[s][a] = []
      n = counts[s, a].sum()
      if n == 0:
        P[s][a].append((1.0, s, 0.0, True))
      else:
        for s2 in range(nS):
          c = counts[s, a, s2]
          if c > 0:
            P[s][a].append((c/n, s2, rew[s, a, s2]/c, ends[s, a, s2] / c > 0.5))
  return P
```

Much less data than Q-learning when the state count is small.

### 3.9: SEVERAL AGENTS

* Independent learners: every agent runs its own Q-learning and treats the others as part of the environment. Simple, often enough.
* Against a fixed opponent: train against it, then against copies of your own earlier versions (self play) so the policy does not overfit one opponent.
* Games with known rules and turns: minimax in search.md.

## STEP 4: EVALUATE

runpolicy from step 2, on many episodes and seeds the training never used:

```python
for name, pol in [('random', randompolicy), ('rule', rule_policy), ('learned', greedy)]:
    mean, std = runpolicy(env, pol, episodes=500, seed=10000)
    print(name, round(mean, 3), '+-', round(std / np.sqrt(500), 3))     # +- = uncertainty of the mean
```

* Two policies are different only if their means differ by more than about twice the uncertainty.
* Train with 3 seeds: one lucky run is not a method. Report the average.
* The final policy is greedy (no exploration) unless the task wants a random policy.

Watch one episode step by step, to see what the score does not show (loops, heading the wrong way, ending the game on purpose):

```python
def trace(env, policy, seed=0, max_print=30):
    s, _ = env.reset(seed=seed)
    total = 0.0
    t = 0
    done = False
    while not done:
        a = policy(s)
        s2, r, terminated, truncated, _ = env.step(a)
        if t < max_print:
            print(t, 'state', s, 'action', a, 'reward', r, '->', s2)
        total += r
        s = s2
        t += 1
        done = terminated or truncated
    print('steps', t, 'return', total, 'ended by', 'the task' if terminated else 'the time limit')

trace(env, greedy, seed=10000)
```
Grid environments can also print the map: gym.make(ENV_NAME, render_mode='ansi'), then print(env.render()) after a step.

## STEP 5:

Follow the statement's interface exactly (select_action(agent, observation), a saved table, saved weights):

```python
np.save('q_table.npy', Q)                           # table
torch.save(net.state_dict(), 'policy.pt')           # network

def select_action(agent, observation, deterministic=True):
    return int(np.argmax(agent[observation]))
```

Run the statement's own evaluation script on the saved file before submitting, and check the time limit for training inside the grader.

## TRAPS:

* truncated treated as a real end: the agent learns that time running out is the same as failing.
* Exploration never decreasing, or decreasing too fast (stuck on the first thing that worked).
* Evaluating on the training seeds, or on 10 episodes of a random environment.
* Q table indexed with a continuous observation: bin it first (3.C).
* DQN without a target network or replay buffer: training swings and collapses.
* Rewards of very different sizes (+1000 at the goal, -1 per step): scale them, or the network fits only the big one.
* A grader with a time limit: training that runs longer than allowed is cut, so stop on time inside the loop.

## CODE EXAMPLES

### template 1: Q-learning on a discrete environment

```python
import time
import numpy as np
import gymnasium as gym

env = gym.make(ENV_NAME)
nS = env.observation_space.n
nA = env.action_space.n

def train(episodes, seed, alpha=0.1, gamma=0.99, time_limit=60):
    rng = np.random.default_rng(seed)
    Q = np.zeros((nS, nA))
    start = time.time()
    for ep in range(episodes):
        if time.time() - start > time_limit:
            break
        eps = max(0.05, 1.0 - ep / (0.7 * episodes))
        s, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            if rng.random() < eps:
                a = int(rng.integers(nA))
            else:
                a = int(np.argmax(Q[s]))
            s2, r, terminated, truncated, _ = env.step(a)
            target = r if terminated else r + gamma * np.max(Q[s2])
            Q[s, a] += alpha * (target - Q[s, a])
            s = s2
            done = terminated or truncated
    return Q

print('random:', runpolicy(env, lambda s: env.action_space.sample(), episodes=500, seed=10000))
for alpha in [0.05, 0.1, 0.3]:
    results = []
    for seed in [0, 1, 2]:
        Q = train(5000, seed, alpha=alpha)
        results.append(runpolicy(env, lambda s: int(np.argmax(Q[s])), episodes=500, seed=10000)[0])
    print('alpha', alpha, 'mean over seeds', round(np.mean(results), 3))
```

### template 2: value iteration when the rules are known

```python
env = gym.make(ENV_NAME)
P = env.unwrapped.P                                 # or build it from the statement
nS = env.observation_space.n
nA = env.action_space.n

V = value_iteration(P, nS, nA, gamma=0.99)
policy = policy_from_values(P, V, nS, nA, gamma=0.99)
print('planned:', runpolicy(env, lambda s: int(policy[s]), episodes=1000, seed=10000))
print(V.reshape(int(np.sqrt(nS)), -1).round(2))    # grid maps: values laid out as the map
```

### template 3: DQN on a continuous environment

```python
env = gym.make(ENV_NAME)                            # observation: a vector of numbers; actions: Discrete
print('random:', runpolicy(env, lambda s: env.action_space.sample(), episodes=100, seed=10000))

best = None
for seed in [0, 1]:
    net = dqn(env, episodes=300, seed=seed)
    score = runpolicy(env, dqn_policy(net), episodes=100, seed=10000)[0]
    print('seed', seed, 'score', round(score, 2))
    if best is None or score > best[0]:
        best = (score, net)
torch.save(best[1].state_dict(), 'policy.pt')
```
