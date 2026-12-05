"""Rule checks for the three environments (hand-computed cases)."""
import numpy as np

from par.envs import DIRS, DelaySwitch, Game2048, Snake, _row_table


def test_2048():
    T, R = _row_table()
    idx = lambda r: (r[0] << 12) | (r[1] << 8) | (r[2] << 4) | r[3]
    for row, want, wr in (([1, 1, 2, 0], [2, 2, 0, 0], 4), ([1, 1, 1, 1], [2, 2, 0, 0], 8), ([0, 2, 0, 2], [3, 0, 0, 0], 8),
                          ([1, 2, 3, 4], [1, 2, 3, 4], 0), ([2, 2, 2, 0], [3, 2, 0, 0], 8)):
        assert list(T[idx(row)]) == want and R[idx(row)] == wr
    g = Game2048(1, 0)
    g.board[0] = np.array([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 2], [0, 0, 0, 2]], np.int8)
    nb, r = g.moves(g.board)
    assert nb[0, 0, 0, 0] == 2 and r[0, 0] == 4          # left
    assert nb[1, 0, 0, 3] == 2 and nb[1, 0, 2, 3] == 2    # right
    assert nb[2, 0, 0, 3] == 3 and r[2, 0] == 8           # up
    assert nb[3, 0, 3, 3] == 3 and nb[3, 0, 3, 0] == 1    # down


def test_snake():
    s = Snake(1, 0)
    s.body[0] = [(5, 5), (5, 4), (5, 3)]
    s.dir[0] = 3
    s.food[0] = (5, 6)
    r, d, _, _ = s.step(np.array([3]))
    assert r[0] == 1 and len(s.body[0]) == 4 and s.body[0][0] == (5, 6)
    s.step(np.array([2]))                                 # reversing = keep going right
    assert s.body[0][0] == (5, 7)
    s.body[0] = [(0, 5), (1, 5), (2, 5)]
    s.dir[0] = 0
    s.food[0] = (9, 9)
    r, d, _, info = s.step(np.array([0]))                 # wall
    assert d[0] and info[0][0] == 3
    assert s.obs().shape == (1, 1, 32, 32)


def test_delay_switch():
    e = DelaySwitch(1, 0, delay=3, grid=16, life=40)
    e.pos[0] = (5, 5); e.sw[0, 0] = (5, 6); e.sw[0, 1] = (0, 0)
    e.step(np.array([3]))                                 # press switch A
    assert e.pending[0, 0] == 2
    for _ in range(2):
        e.step(np.array([0]))
    assert e.item[0, 0, 0] < 0
    e.step(np.array([1]))                                 # item appears on the 3rd step
    assert e.item[0, 0, 0] >= 0
    e.pos[0] = e.item[0, 0] - DIRS[3]
    r, _, _, _ = e.step(np.array([3]))
    assert r[0] == 1.0 and e.item[0, 0, 0] < 0
    e.set_rewarded(1)
    assert e.obs().shape == (1, 1, 32, 32)
