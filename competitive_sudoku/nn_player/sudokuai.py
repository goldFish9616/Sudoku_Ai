#  Neural network agent without an opening book (AlphaZero style, December 2026).
#
#  A small residual network looks at the board from the side of the player to
#  move and gives (1) a probability for every cell and for a deliberate pass and
#  (2) a distribution of the points difference still to come. A Monte Carlo
#  tree search (PUCT) uses both. The network was trained only on games against
#  itself: no opening book and no hand-written evaluation.
#
#  Only the 3x3 board in the rows play mode is supported. Needs numpy.
import math
import os
import random
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')   # the search is single-threaded
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
import numpy as np

from competitive_sudoku.sudoku import GameState, Move
import competitive_sudoku.sudokuai

N_CELLS = 81
PASS = 81                       # action number of a deliberate pass
POINTS = (0, 1, 3, 7)
FULL = (1 << N_CELLS) - 1

UNITS_OF = [(k // 9, 9 + k % 9, 18 + k // 27 * 3 + k % 9 // 3) for k in range(81)]
UNIT_CELLS = [[k for k in range(81) if u in UNITS_OF[k]] for u in range(27)]
UNIT_MASK = [sum(1 << k for k in cells) for cells in UNIT_CELLS]
PEERS = [sorted({p for u in UNITS_OF[k] for p in UNIT_CELLS[u]} - {k}) for k in range(81)]
NEIGHBOURS = [sum(1 << (r * 9 + c) for r in range(k // 9 - 1, k // 9 + 2) for c in range(k % 9 - 1, k % 9 + 2)
                  if 0 <= r < 9 and 0 <= c < 9 and r * 9 + c != k) for k in range(81)]
NOT_LEFT = FULL & ~sum(1 << (r * 9) for r in range(9))
NOT_RIGHT = FULL & ~sum(1 << (r * 9 + 8) for r in range(9))


# ----------------------------------------------------------------------
# Sudoku: which values can still be part of a solution
# ----------------------------------------------------------------------
def solve(values, cell=None, value=None):
    """A solution (list of 81 values) that extends the board, or None."""
    grid = list(values)
    if cell is not None:
        grid[cell] = value
    used = [0] * 27
    for k, v in enumerate(grid):
        if v:
            for u in UNITS_OF[k]:
                if used[u] >> v & 1:
                    return None
                used[u] |= 1 << v
    empty = [k for k in range(81) if not grid[k]]
    return grid if _extend(grid, used, empty) else None


def _extend(grid, used, empty):
    if not empty:
        return True
    best, best_mask, best_count = None, 0, 10
    masks = {}
    for k in empty:
        a, b, c = UNITS_OF[k]
        mask = 0x3FE & ~(used[a] | used[b] | used[c])
        masks[k] = mask
        count = bin(mask).count('1')
        if count < best_count:
            best, best_mask, best_count = k, mask, count
            if count == 0:
                return False
    if best_count > 1:   # hidden single: a value that fits in one cell of a region
        for u in range(27):
            once = twice = 0
            cells = [k for k in UNIT_CELLS[u] if not grid[k]]
            for k in cells:
                twice |= once & masks[k]
                once |= masks[k]
            if (once | used[u]) & 0x3FE != 0x3FE:
                return False
            hidden = once & ~twice
            if hidden:
                bit = hidden & -hidden
                best, best_mask = next(k for k in cells if masks[k] & bit), bit
                break
    a, b, c = UNITS_OF[best]
    rest = [k for k in empty if k != best]
    choices = [v for v in range(1, 10) if best_mask >> v & 1]
    random.shuffle(choices)
    for v in choices:
        bit = 1 << v
        grid[best] = v
        used[a] |= bit
        used[b] |= bit
        used[c] |= bit
        if _extend(grid, used, rest):
            return True
        used[a] &= ~bit
        used[b] &= ~bit
        used[c] &= ~bit
    grid[best] = 0
    return False


def doomed_values(values, solution, taboo, deadline):
    """All (cell, value, mask) that obey the rules but leave no solution.

    Playing one is rejected by the oracle, so it works as a pass. The mask
    holds the empty peers that take the same value in our solution: once one
    of them is filled, the value is no longer allowed in the cell."""
    possible = [1 << v for v in solution]
    result = []
    for k in range(81):
        if values[k]:
            continue
        seen = {values[p] for p in PEERS[k]}
        for v in range(1, 10):
            if v in seen or possible[k] >> v & 1 or (k, v) in taboo:
                continue
            if time.perf_counter() > deadline:
                return result
            other = solve(values, k, v)
            if other is None:
                result.append((k, v, sum(1 << p for p in PEERS[k] if not values[p] and solution[p] == v)))
            else:
                for q in range(81):
                    possible[q] |= 1 << other[q]
    return result


# ----------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------
class Network:
    def __init__(self, path):
        data = np.fromfile(path, dtype='<f4')
        channels, blocks, self.planes, self.globals = np.frombuffer(data[:4].tobytes(), '<i4')
        self.position = 4
        c, s, g, bins, hidden = int(channels), int(self.planes), int(self.globals), 121, 64

        def take(*shape):
            size = int(np.prod(shape))
            part = data[self.position:self.position + size].reshape(shape)
            self.position += size
            return np.ascontiguousarray(part)

        self.c = c
        self.in_planes = take(9 * s, c)
        self.in_globals, self.in_bias = take(g, c), take(c)
        self.blocks = [dict(conv=take(9 * c, c), row=take(c, c), col=take(c, c), box=take(c, c), all=take(c, c),
                            bias=take(c), out=take(c, c), out_bias=take(c)) for _ in range(blocks)]
        self.policy, self.policy_bias = take(c), take(1)
        self.pass_, self.pass_bias = take(2 * c), take(1)
        self.v1, self.v1_bias, self.v1_globals = take(2 * c, hidden), take(hidden), take(g, hidden)
        self.v2, self.v2_bias = take(hidden, bins), take(bins)
        assert self.position == len(data)
        around = [(k // 9 + 1 + dr) * 11 + k % 9 + 1 + dc
                  for k in range(81) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
        self.around = np.array(around)
        self.inside = np.array([(k // 9 + 1) * 11 + k % 9 + 1 for k in range(81)])
        self.scale = np.array([1, 1, 1, 1, 1, 1 / 9, 1 / 9, 1 / 9, 1 / 3, 1 / 3, 1, 1, 1 / 4, 1 / 3], 'f4')

    def windows(self, x):
        """(n, 81, c) -> (n * 81, 9 * c): the 3x3 neighbourhood of every cell."""
        n, _, c = x.shape
        padded = np.zeros((n, 121, c), 'f4')
        padded[:, self.inside] = x
        return padded.take(self.around, axis=1).reshape(n * 81, 9 * c)

    def __call__(self, planes, extra):
        """planes (n, 81, 14), extra (n, 20) -> logits (n, 82), value distribution (n, 121)"""
        n, c = len(planes), self.c
        x = (self.windows(planes * self.scale) @ self.in_planes).reshape(n, 81, c)
        x += (extra @ self.in_globals + self.in_bias)[:, None]
        np.maximum(x, 0, out=x)
        for b in self.blocks:
            y = (self.windows(x) @ b['conv']).reshape(n, 9, 9, c)
            grid = x.reshape(n, 9, 9, c)
            y += (grid.mean(2) @ b['row'])[:, :, None]
            y += (grid.mean(1) @ b['col'])[:, None]
            box = grid.reshape(n, 3, 3, 3, 3, c).mean((2, 4)) @ b['box']
            y += box.repeat(3, 1).repeat(3, 2)
            y += (x.mean(1) @ b['all'] + b['bias'])[:, None, None]
            np.maximum(y, 0, out=y)
            x = x + (y.reshape(n * 81, c) @ b['out'] + b['out_bias']).reshape(n, 81, c)
        pooled = np.concatenate([x.mean(1), x.max(1)], 1)
        logits = np.concatenate([x @ self.policy + self.policy_bias,
                                 (pooled @ self.pass_ + self.pass_bias)[:, None]], 1)
        value = np.maximum(pooled @ self.v1 + self.v1_bias + extra @ self.v1_globals, 0) @ self.v2 + self.v2_bias
        value = np.exp(value - value.max(1, keepdims=True))
        return logits, value / value.sum(1, keepdims=True)


# ----------------------------------------------------------------------
# Search
# ----------------------------------------------------------------------
class Position:
    """Bit masks of the board. The values do not matter, except for the passes."""
    __slots__ = ('empty', 'reach', 'own', 'left', 'side', 'score', 'used', 'over')

    def copy(self):
        p = Position()
        p.empty, p.side, p.used, p.over = self.empty, self.side, self.used, self.over
        p.reach, p.own, p.left, p.score = self.reach[:], self.own[:], self.left[:], self.score[:]
        return p

    def next_turn(self):
        """The other player moves, unless it has no cell left."""
        self.side = 1 - self.side
        if not self.reach[self.side] & self.empty:
            self.side = 1 - self.side
            self.over = not self.reach[self.side] & self.empty

    def play(self, cell):
        me, left, full = self.side, self.left, 0
        for u in UNITS_OF[cell]:
            left[u] -= 1
            full += left[u] == 0
        self.score[me] += POINTS[full]
        self.empty &= ~(1 << cell)
        self.own[me] |= 1 << cell
        self.reach[me] |= NEIGHBOURS[cell]
        self.next_turn()


class Node:
    __slots__ = ('pos', 'n', 'w', 'pending', 'actions', 'priors', 'children', 'pass_index')

    def __init__(self, pos):
        self.pos, self.n, self.w, self.pending = pos, 0, 0.0, 0
        self.actions, self.priors, self.children, self.pass_index = None, None, None, -1


def bits(mask):
    raw = np.frombuffer(mask.to_bytes(11, 'little'), 'u1')
    return np.unpackbits(raw, bitorder='little')[:81]


def cells_of(mask):
    result = []
    while mask:
        low = mask & -mask
        result.append(low.bit_length() - 1)
        mask ^= low
    return result


def flood(start, empty):
    x = start & empty
    while True:
        y = x | (x & NOT_RIGHT) << 1 | (x & NOT_LEFT) >> 1
        y = (y | y << 9 | y >> 9) & empty
        if y == x:
            return x
        x = y


UNIT_INDEX = np.array(UNITS_OF)
FLIP = np.array([(8 - k // 9) * 9 + k % 9 for k in range(81)])


class SudokuAI(competitive_sudoku.sudokuai.SudokuAI):
    MAX_SIMULATIONS = 200000
    BATCH = 8
    C_PUCT = 1.4
    FPU = 0.25
    WIN_WEIGHT = 0.75        # rest: size of the final points difference

    _network = None

    def __init__(self):
        super().__init__()
        self.load_network()
        margins = np.arange(-200, 201)
        self.utility = (self.WIN_WEIGHT * np.sign(margins)
                        + (1 - self.WIN_WEIGHT) * np.clip(margins / 30, -1, 1)).astype('f4')

    @classmethod
    def load_network(cls):
        # The framework may start every move in a fresh process (macOS, Windows),
        # where __init__ is not called again: so this is repeated before a move.
        if SudokuAI._network is None:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights.bin')
            SudokuAI._network = Network(path)

    # -- passes ---------------------------------------------------------
    def passes(self, pos):
        """(number for me, number for the opponent, shared, index of the one to play, count per cell)"""
        me, shared, theirs, first, first_shared = 0, 0, 0, -1, -1
        reach_me, reach_op, empty, per_cell = pos.reach[pos.side], pos.reach[1 - pos.side], pos.empty, {}
        for i, (cell, _, mask) in enumerate(self.doomed):
            if not empty >> cell & 1 or pos.used >> i & 1 or mask & ~empty:
                continue
            per_cell[cell] = per_cell.get(cell, 0) + 1
            a, b = reach_me >> cell & 1, reach_op >> cell & 1
            theirs += b
            if a:
                me += 1
                if first < 0:
                    first = i
                if b:
                    shared += 1
                    if first_shared < 0:
                        first_shared = i
        return me, theirs, shared, first_shared if first_shared >= 0 else first, per_cell

    # -- network input ----------------------------------------------------
    def features(self, pos):
        me, op, empty = pos.side, 1 - pos.side, pos.empty
        mine, theirs = pos.reach[me] & empty, pos.reach[op] & empty
        area_me, area_op = flood(mine, empty), flood(theirs, empty)
        n_me, n_op, n_shared, index, per_cell = self.passes(pos)
        e = bits(empty)
        planes = np.zeros((14, 81), 'f4')
        planes[0], planes[1], planes[2] = e, bits(pos.own[me]), bits(pos.own[op])
        planes[3], planes[4] = bits(mine), bits(theirs)
        left = np.array(pos.left, 'f4')[UNIT_INDEX]
        planes[5:8] = left.T * e
        planes[8], planes[9], planes[13] = [(left == q).sum(1) * e for q in (1, 2, 3)]
        planes[10], planes[11] = bits(area_me & ~area_op), bits(area_op & ~area_me)
        for cell, count in per_cell.items():
            planes[12, cell] = min(count, 8)
        if me == 1:
            planes = planes[:, FLIP]
        count = lambda x: bin(x).count('1')
        total, own_area = count(empty), count(area_me & ~area_op)
        op_area, common = count(area_op & ~area_me), count(area_me & area_op)
        extra = [(pos.score[me] - pos.score[op]) / 20, total / 81, total & 1, own_area & 1, op_area & 1,
                 own_area / 20, op_area / 20, common / 40, common == 0, min(n_me, 10) / 10, min(n_op, 10) / 10,
                 min(n_shared, 10) / 10, n_me > 0, n_op > 0, n_me > n_shared, n_op > n_shared,
                 n_me & 1, n_op & 1, mine == 0, theirs == 0]
        return planes.T, extra, index, cells_of(mine)

    # -- tree -------------------------------------------------------------
    def expand(self, nodes):
        """Evaluates new nodes together; returns their values for the side to move."""
        data = [self.features(node.pos) for node in nodes]
        logits, dist = self._network(np.stack([d[0] for d in data]).astype('f4'), np.array([d[1] for d in data], 'f4'))
        values = []
        for row, node in enumerate(nodes):
            pos, (_, _, index, cells) = node.pos, data[row]
            me = pos.side
            order = [(8 - k // 9) * 9 + k % 9 for k in cells] if me == 1 else list(cells)
            if index >= 0:
                cells, order = cells + [PASS], order + [PASS]
            p = logits[row, order]
            p = np.exp(p - p.max())
            node.actions, node.priors, node.pass_index = cells, (p / p.sum()).tolist(), index
            node.children = [None] * len(cells)
            diff = pos.score[me] - pos.score[1 - me]
            values.append(float(dist[row] @ self.utility[140 + diff:261 + diff]))
        return values

    def select(self, node, is_root):
        n, c = node.n + node.pending, self.C_PUCT
        c = (c + math.log((n + 5000) / 5000)) * math.sqrt(n)
        side = node.pos.side
        seen = sum(p for p, child in zip(node.priors, node.children) if child is not None)
        default = node.w / max(node.n, 1) - (0 if is_root else self.FPU * math.sqrt(seen))
        best, best_score = 0, -math.inf
        for i, child in enumerate(node.children):
            if child is None:
                score = default + c * node.priors[i]
            else:
                visits = child.n + child.pending
                q = child.w if child.pos.side == side else -child.w
                # a simulation that is still waiting for the network counts as a loss
                score = (q - child.pending) / visits + c * node.priors[i] / (1 + visits)
            if score > best_score:
                best, best_score = i, score
        return best

    def simulate(self, root, count):
        waiting = []
        for _ in range(count):
            node, path = root, [root]
            while node.actions is not None:
                i = self.select(node, node is root)
                child = node.children[i]
                if child is None:
                    pos = node.pos.copy()
                    if node.actions[i] == PASS:
                        pos.used |= 1 << node.pass_index
                        pos.next_turn()
                    else:
                        pos.play(node.actions[i])
                    child = node.children[i] = Node(pos)
                node = child
                path.append(node)
                if node.pos.over:
                    break
            if node.pos.over:
                diff = node.pos.score[node.pos.side] - node.pos.score[1 - node.pos.side]
                self.backup(path, float(self.utility[200 + diff]))
            elif any(node is other[-1] for other in waiting):
                break    # the batch already contains this node
            else:
                for x in path:
                    x.pending += 1
                waiting.append(path)
        if waiting:
            for path, value in zip(waiting, self.expand([path[-1] for path in waiting])):
                for x in path:
                    x.pending -= 1
                self.backup(path, value)

    @staticmethod
    def backup(path, value):
        side = path[-1].pos.side
        for node in path:
            node.n += 1
            node.w += value if node.pos.side == side else -value

    # -- main entry point ---------------------------------------------------
    def propose(self, action, root):
        if action == PASS:
            cell, value, _ = self.doomed[root.pass_index]
        else:
            cell, value = action, self.solution[action]
        self.propose_move(Move((cell // 9, cell % 9), value))

    def compute_best_move(self, game_state: GameState) -> None:
        start = time.perf_counter()
        self.load_network()
        values = list(game_state.board.squares)
        self.solution, self.doomed = solve(values), []
        pos = Position()
        pos.empty = sum(1 << k for k in range(81) if not values[k])
        pos.own = [sum(1 << (r * 9 + c) for r, c in squares)
                   for squares in (game_state.occupied_squares1, game_state.occupied_squares2)]
        pos.reach = [UNIT_MASK[0], UNIT_MASK[8]]
        for p in (0, 1):
            for k in cells_of(pos.own[p]):
                pos.reach[p] |= NEIGHBOURS[k]
        pos.left = [bin(m & pos.empty).count('1') for m in UNIT_MASK]
        pos.side, pos.score, pos.used, pos.over = game_state.current_player - 1, list(game_state.scores), 0, False
        root = Node(pos)
        self.expand([root])
        self.propose(root.actions[max(range(len(root.actions)), key=lambda i: root.priors[i])], root)

        # Which moves can serve as a pass
        taboo = {(t.square[0] * 9 + t.square[1], t.value) for t in game_state.taboo_moves}
        self.doomed = doomed_values(values, self.solution, taboo, start + 0.25)
        random.shuffle(self.doomed)
        root = Node(pos)
        root.w, root.n = self.expand([root])[0], 1
        if len(root.actions) == 1:
            self.propose(root.actions[0], root)
            return
        proposed, done = None, 1
        while done < self.MAX_SIMULATIONS:
            size = 1 if done < 8 else self.BATCH
            self.simulate(root, size)
            done += size
            best = max((c.n, i) for i, c in enumerate(root.children) if c is not None)[1]
            if best != proposed:
                proposed = best
                self.propose(root.actions[best], root)
        self.root = root
