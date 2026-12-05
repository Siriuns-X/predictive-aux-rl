"""Three small batched grid environments with pixel observations.

All environments share one interface:
    env = Env(n, seed)
    obs = env.obs()                      # (n, 1, 32, 32) float32 in [0, 1]
    rew, done, stuck, info = env.step(a) # a: (n,) int actions in {0, 1, 2, 3}
`done` episodes are reset automatically; `info` is a list with one (episode_stat, length)
tuple per finished episode (episode_stat: max tile / snake length / episode score).
Rewards are the environment's own score; no shaping.
"""
import numpy as np


# ---------------------------------------------------------------- 2048

def _row_table():
    """Lookup table for sliding one row of 4 exponents (0 = empty) to the left.
    Index = a*4096 + b*256 + c*16 + d. Returns the new row and the points scored."""
    out = np.zeros((65536, 4), np.int8)
    rew = np.zeros(65536, np.int64)
    for idx in range(65536):
        row = [(idx >> 12) & 15, (idx >> 8) & 15, (idx >> 4) & 15, idx & 15]
        t = [x for x in row if x]
        res, r, i = [], 0, 0
        while i < len(t):
            if i + 1 < len(t) and t[i] == t[i + 1]:
                e = min(t[i] + 1, 15)
                res.append(e)
                r += 1 << e
                i += 2
            else:
                res.append(t[i])
                i += 1
        out[idx, :len(res)] = res
        rew[idx] = r
    return out, rew


class Game2048:
    """Standard 2048 on a 4x4 board. Actions: 0 left, 1 right, 2 up, 3 down.
    Reward = sum of tiles merged this step. A move that changes nothing is a no-op (reward 0, no spawn).
    The episode ends when no move is possible (or at max_len steps).
    Observation: each cell is a 6x6 patch with brightness log2(tile) / 15."""

    def __init__(self, n, seed, max_len=5000):
        self.n, self.max_len = n, max_len
        self.rng = np.random.default_rng(seed)
        self.T, self.R = _row_table()
        self.board = np.zeros((n, 4, 4), np.int8)
        self.len = np.zeros(n, np.int64)
        for i in range(n):
            self._reset(i)

    def _spawn(self, i):
        e = np.argwhere(self.board[i] == 0)
        if len(e):
            y, x = e[self.rng.integers(len(e))]
            self.board[i, y, x] = 1 if self.rng.random() < 0.9 else 2

    def _reset(self, i):
        self.board[i] = 0
        self.len[i] = 0
        self._spawn(i)
        self._spawn(i)

    def _left(self, b):
        idx = (b[..., 0].astype(np.int64) << 12) | (b[..., 1].astype(np.int64) << 8) | (b[..., 2].astype(np.int64) << 4) | b[..., 3].astype(np.int64)
        return self.T[idx], self.R[idx].sum(-1)

    def moves(self, b):
        """All four moves at once -> boards (4, M, 4, 4) and rewards (4, M)."""
        res = []
        for v in (b, b[..., ::-1], b.transpose(0, 2, 1), b.transpose(0, 2, 1)[..., ::-1]):
            nb, r = self._left(np.ascontiguousarray(v))
            res.append((nb, r))
        nb = np.stack([res[0][0], res[1][0][..., ::-1], res[2][0].transpose(0, 2, 1), res[3][0][..., ::-1].transpose(0, 2, 1)])
        return nb, np.stack([x[1] for x in res])

    def obs(self):
        img = np.zeros((self.n, 1, 32, 32), np.float32)
        v = self.board.astype(np.float32) / 15.0
        for y in range(4):
            for x in range(4):
                img[:, 0, 8 * y + 1:8 * y + 7, 8 * x + 1:8 * x + 7] = v[:, y, x, None, None]
        return img

    def step(self, a):
        nb, r = self.moves(self.board)
        ar = np.arange(self.n)
        new, rew = nb[a, ar], r[a, ar]
        moved = (new != self.board).any((1, 2))
        self.board = np.where(moved[:, None, None], new, self.board).astype(np.int8)
        rew = np.where(moved, rew, 0)
        for i in np.nonzero(moved)[0]:
            self._spawn(i)
        self.len += 1
        nb2, _ = self.moves(self.board)
        stuck = ~(nb2 != self.board[None]).any((2, 3)).any(0)
        done = stuck | (self.len >= self.max_len)
        maxt = (1 << self.board.reshape(self.n, -1).max(1).astype(np.int64))
        info = [(int(maxt[i]), int(self.len[i])) for i in np.nonzero(done)[0]]
        for i in np.nonzero(done)[0]:
            self._reset(i)
        return rew.astype(np.float32), done, ~moved, info


# ---------------------------------------------------------------- Snake

DIRS = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)])                  # up, down, left, right (row, col)
OPP = {0: 1, 1: 0, 2: 3, 3: 2}


class Snake:
    """Snake on a 16x16 grid (2x2 pixels per cell): empty 0, body 0.45, head 1.0, food 0.75.
    Reversing into the body is treated as continuing straight. +1 per food; the episode ends on hitting
    a wall or the body, or after `starve` steps without food. Most of the future is predictable;
    only the food position is random."""

    G = 16

    def __init__(self, n, seed, max_len=5000, starve=200):
        self.n, self.max_len, self.starve = n, max_len, starve
        self.rng = np.random.default_rng(seed)
        self.body = [None] * n                                        # list of cells per game, head first
        self.dir = np.zeros(n, np.int64)
        self.food = np.zeros((n, 2), np.int64)
        self.len = np.zeros(n, np.int64)
        self.hungry = np.zeros(n, np.int64)
        for i in range(n):
            self._reset(i)

    def _place_food(self, i):
        G = self.G
        occ = set(map(tuple, self.body[i]))
        free = [(r, c) for r in range(G) for c in range(G) if (r, c) not in occ]
        self.food[i] = free[self.rng.integers(len(free))]

    def _reset(self, i):
        G = self.G
        r, c = self.rng.integers(3, G - 3, size=2)
        d = int(self.rng.integers(4))
        dr, dc = DIRS[d]
        self.body[i] = [(int(r), int(c)), (int(r - dr), int(c - dc)), (int(r - 2 * dr), int(c - 2 * dc))]
        self.dir[i] = d
        self.len[i] = 0
        self.hungry[i] = 0
        self._place_food(i)

    def obs(self):
        img = np.zeros((self.n, 1, 32, 32), np.float32)
        for i in range(self.n):
            fr, fc = self.food[i]
            img[i, 0, 2 * fr:2 * fr + 2, 2 * fc:2 * fc + 2] = 0.75
            for k, (r, c) in enumerate(self.body[i]):
                img[i, 0, 2 * r:2 * r + 2, 2 * c:2 * c + 2] = 1.0 if k == 0 else 0.45
        return img

    def step(self, a):
        G = self.G
        rew = np.zeros(self.n, np.float32)
        done = np.zeros(self.n, bool)
        info = []
        for i in range(self.n):
            d = int(a[i])
            if d == OPP[int(self.dir[i])]:
                d = int(self.dir[i])
            self.dir[i] = d
            hr, hc = self.body[i][0]
            nr, nc = hr + DIRS[d][0], hc + DIRS[d][1]
            self.len[i] += 1
            self.hungry[i] += 1
            eat = (nr, nc) == tuple(self.food[i])
            body_check = self.body[i] if eat else self.body[i][:-1]    # the tail moves away unless we grow
            if not (0 <= nr < G and 0 <= nc < G) or (nr, nc) in body_check:
                done[i] = True
            else:
                self.body[i].insert(0, (int(nr), int(nc)))
                if eat:
                    rew[i] = 1.0
                    self.hungry[i] = 0
                    if len(self.body[i]) >= G * G:
                        done[i] = True
                    else:
                        self._place_food(i)
                else:
                    self.body[i].pop()
            if self.len[i] >= self.max_len or self.hungry[i] >= self.starve:
                done[i] = True
            if done[i]:
                info.append((len(self.body[i]), int(self.len[i])))
                self._reset(i)
        return rew, done, np.zeros(self.n, bool), info


# ---------------------------------------------------------------- Delayed switch

class DelaySwitch:
    """Delayed consequences. A grid with two switches (A 0.5, B 0.3), the agent (1.0) and up to two items
    (A 0.85, B 0.65). Stepping on a switch starts a hidden countdown of D steps (fixed, or uniform in
    [lo, hi]); then that switch's item appears on a random free cell. The switch looks the same while
    counting down, so the agent has to remember it pressed it. Items vanish after `life` steps.
    Eating the item of the currently rewarded kind gives +1, the other kind 0. Episodes last ep_len steps;
    switch positions are random per episode. set_rewarded(k) swaps which kind pays (reward revaluation).
    The optimal policy does not need to know D (the item is visible once it appears): the delay only
    makes credit assignment from the press to the reward harder."""

    def __init__(self, n, seed, delay=(3, 9), ep_len=200, grid=6, life=60):
        self.n, self.ep_len, self.G, self.life, self.px = n, ep_len, grid, life, 32 // grid
        self.lo, self.hi = (delay, delay) if isinstance(delay, int) else delay
        self.rng = np.random.default_rng(seed)
        self.rewarded = 0
        self.pos = np.zeros((n, 2), np.int64)
        self.sw = np.zeros((n, 2, 2), np.int64)
        self.pending = np.full((n, 2), -1, np.int64)                  # steps until the item appears (-1 = idle)
        self.item = np.full((n, 2, 2), -1, np.int64)                  # item position (-1 = none)
        self.item_life = np.zeros((n, 2), np.int64)
        self.t = np.zeros(n, np.int64)
        self.score = np.zeros(n, np.float64)
        for i in range(n):
            self._reset(i)

    def set_rewarded(self, k):
        self.rewarded = int(k)

    def _free(self, i):
        occ = {tuple(self.pos[i])} | {tuple(s) for s in self.sw[i]} | {tuple(it) for it in self.item[i] if it[0] >= 0}
        cells = [(r, c) for r in range(self.G) for c in range(self.G) if (r, c) not in occ]
        return cells[self.rng.integers(len(cells))]

    def _reset(self, i):
        cells = self.rng.choice(self.G * self.G, 3, replace=False)
        self.pos[i] = divmod(int(cells[0]), self.G)
        self.sw[i, 0] = divmod(int(cells[1]), self.G)
        self.sw[i, 1] = divmod(int(cells[2]), self.G)
        self.pending[i] = -1
        self.item[i] = -1
        self.item_life[i] = 0
        self.t[i] = 0
        self.score[i] = 0

    def obs(self):
        img = np.zeros((self.n, 1, 32, 32), np.float32)
        q = self.px
        for i in range(self.n):
            for k, v in ((0, 0.5), (1, 0.3)):
                r, c = self.sw[i, k]
                img[i, 0, q * r:q * r + q, q * c:q * c + q] = v
            for k, v in ((0, 0.85), (1, 0.65)):
                if self.item[i, k, 0] >= 0:
                    r, c = self.item[i, k]
                    img[i, 0, q * r:q * r + q, q * c:q * c + q] = v
            r, c = self.pos[i]
            img[i, 0, q * r:q * r + q, q * c:q * c + q] = 1.0
        return img

    def step(self, a):
        rew = np.zeros(self.n, np.float32)
        done = np.zeros(self.n, bool)
        info = []
        for i in range(self.n):
            nr, nc = self.pos[i] + DIRS[int(a[i])]
            if 0 <= nr < self.G and 0 <= nc < self.G:
                self.pos[i] = (nr, nc)
            p = tuple(self.pos[i])
            for k in range(2):                                        # eat / expire items
                if self.item[i, k, 0] >= 0:
                    if tuple(self.item[i, k]) == p:
                        rew[i] += 1.0 if k == self.rewarded else 0.0
                        self.item[i, k] = -1
                    else:
                        self.item_life[i, k] -= 1
                        if self.item_life[i, k] <= 0:
                            self.item[i, k] = -1
            for k in range(2):                                        # press a switch (ignored while counting down or while its item is out)
                if tuple(self.sw[i, k]) == p and self.pending[i, k] < 0 and self.item[i, k, 0] < 0:
                    self.pending[i, k] = int(self.rng.integers(self.lo, self.hi + 1))
            for k in range(2):                                        # countdown -> spawn
                if self.pending[i, k] >= 0:
                    self.pending[i, k] -= 1
                    if self.pending[i, k] < 0:
                        self.item[i, k] = self._free(i)
                        self.item_life[i, k] = self.life
            self.score[i] += rew[i]
            self.t[i] += 1
            if self.t[i] >= self.ep_len:
                done[i] = True
                info.append((float(self.score[i]), int(self.t[i])))
                self._reset(i)
        return rew, done, np.zeros(self.n, bool), info


def make_env(name, n, seed, delay=(3, 9)):
    if name == "2048":
        return Game2048(n, seed)
    if name == "snake":
        return Snake(n, seed)
    if name == "delay":
        return DelaySwitch(n, seed, delay=delay)
    raise ValueError(name)
