#  (C) Copyright Wieger Wesselink 2021. Distributed under the GPL-3.0-or-later
#  Software License, (See accompanying file LICENSE or copy at
#  https://www.gnu.org/licenses/gpl-3.0.txt)

import random
import time
from competitive_sudoku.sudoku import GameState, Move, SudokuBoard, TabooMove
import competitive_sudoku.sudokuai
import copy
import math

# Points for completing 0, 1, 2 or 3 regions with one move
SCORE_TABLE = [0, 1, 3, 7]


class PassMove(Move):
    """A move that constraint propagation proved to be unsolvable.

    The oracle will reject it (it becomes taboo), so playing it scores
    nothing and leaves the board unchanged: in effect the player passes
    the turn. That changes the parity of who completes the last regions,
    which decides the endgame. Playing it is legal: only moves that are
    already on the taboo list lose the game.
    """
    is_pass = True


class SudokuAI(competitive_sudoku.sudokuai.SudokuAI):
    """
    A3 (experimental): the A2 agent plus
      - TERRITORY (on): evaluation terms based on which empty cells each
        player can still reach in the rows play mode (secured regions,
        territory-aware quiet moves), and (v2, VORONOI) a territory race:
        contested cells count for the player who reaches them first, cells
        only one player can reach count extra; passes only in the endgame;
      - PASS_FIX (off): the opponent may answer a pass with a pass in the
        search (A2 assumes it cannot);
      - ROOT_PASS_EXACT_ONLY (off): play a pass only when the search was exact.
    The two pass options made the agent weaker in our first tests against A2.
    Both are switched on/off with class attributes, so ablation variants are
    small subclasses in their own folders.

    A2 agent: the A1 alpha-beta minimax agent with iterative deepening, plus
      - sudoku constraint propagation (naked and hidden singles): moves that
        are proven to make the sudoku unsolvable (taboo) are never searched
        or played, and forced ("safe") moves are searched first;
      - a transposition table, and iterative deepening until the game is
        searched to the end (exact endgame).
    Experimental options (switched off by default because they did not help
    in our experiments): searching only safe moves (FOCUS_SAFE) and
    deliberate passes by playing a doomed move (PASS_MAX_EMPTY_FRACTION,
    PASS_ROOT_MARGIN).
    """

    def __init__(self):
        super().__init__()

    # ------------------------------------------------------------------
    # Main entry point (anytime): iterative deepening over alpha-beta
    # ------------------------------------------------------------------
    def compute_best_move(self, game_state: GameState) -> None:
        # Work on our own copy: the search mutates the state (play / undo)
        state = copy.deepcopy(game_state)
        me = state.current_player
        self._me = me

        moves = self.legal_moves(state, at_root=True)
        if not moves:
            return

        # Safety move: moves[0] is a safe (forced) move whenever one exists
        best_move = moves[0]
        self.propose_move(best_move)

        # Transposition table for this turn: key -> (depth, flag, value
        # relative to the current score difference, exact subtree, best move)
        self.tt = {}
        self.history = {}
        self._root_pen = self.root_cut_penalties(state, me, moves) if (self.ROOT_CUT_W or self.ROOT_CUT_OFF) else {}
        depth = 1
        while True:
            self._exact = True  # stays True if every line reached the end of the game
            move = self.search_root(state, depth, me, best_move)
            if move is not None:
                best_move = move
                self.propose_move(best_move)  # only after a fully finished depth
            if self._exact:
                break  # the game was searched to the end: the result is exact
            depth += 1

    def search_root(self, state: GameState, depth: int, me: int, previous_best: Move):
        moves = self.order_moves(state.board, self.legal_moves(state, at_root=True))
        if previous_best is not None:
            moves.sort(key=lambda mv: not (mv.square == previous_best.square
                                           and mv.value == previous_best.value))

        passes = [mv for mv in moves if getattr(mv, 'is_pass', False)]
        moves = [mv for mv in moves if not getattr(mv, 'is_pass', False)]

        best_value = -math.inf
        best_move = None
        alpha, beta = -math.inf, math.inf
        pen_of = self._root_pen
        for move in moves:
            pen = pen_of.get(move.square, 0.0) if pen_of else 0.0
            points = self.play(state, move)
            value = self.alphabeta(state, depth - 1, alpha + pen, beta, me, passes_in_row=0) - pen
            self.undo(state, move, points)
            if value > best_value:
                best_value, best_move = value, move
            alpha = max(alpha, best_value)

        # A deliberate pass is played only when it is better than the best real
        # move AND the search was exact (searched to the end of the game). A pass
        # chosen on a heuristic evaluation turned out to be a coin flip.
        better_pass, better_pass_value = None, -math.inf
        for move in passes:
            points = self.play(state, move)
            value = self.alphabeta(state, depth - 1, best_value, beta, me, passes_in_row=1)
            self.undo(state, move, points)
            if best_move is None:
                best_value, best_move = value, move  # no real move: we must pass
            elif value > best_value:
                better_pass, better_pass_value = move, value
        margin = math.inf if self.ROOT_PASS_EXACT_ONLY else self.PASS_ROOT_MARGIN
        if better_pass is not None and (self._exact or better_pass_value > best_value + margin):
            best_move = better_pass
        return best_move

    # ------------------------------------------------------------------
    # Alpha-beta minimax with a transposition table
    # ------------------------------------------------------------------
    EXACT, LOWER, UPPER = 0, 1, 2

    @staticmethod
    def tt_key(state: GameState):
        occupied1 = frozenset(state.occupied_squares1 or ())
        occupied2 = frozenset(state.occupied_squares2 or ())
        taboo = frozenset((t.square, t.value) for t in state.taboo_moves)
        return tuple(state.board.squares), state.current_player, occupied1, occupied2, taboo

    def alphabeta(self, state: GameState, depth: int, alpha: float, beta: float, me: int,
                  passes_in_row: int = 0) -> float:
        if self.is_board_full(state):
            return self.evaluate(state, me)  # end of the game: exact value
        if depth == 0:
            self._exact = False  # cut off by the depth limit: heuristic value
            return self.evaluate(state, me)

        # The value of a position = current score difference + what is still to
        # come, so the table stores values relative to the score difference.
        diff = state.scores[me - 1] - state.scores[2 - me]
        # A2: no pass right after a pass. A3 (PASS_FIX): a pass may be
        # answered by a pass (the real opponent can do that too); after two
        # passes in a row the player to move must play a real move.
        allow_pass = passes_in_row < (2 if self.PASS_FIX else 1)
        key = self.tt_key(state) + (allow_pass,)
        entry = self.tt.get(key)
        tt_move = None
        if entry is not None:
            e_depth, flag, value_rel, e_exact, tt_move = entry
            if e_exact or e_depth >= depth:
                value = value_rel + diff
                if flag == self.EXACT or (flag == self.LOWER and value >= beta) \
                        or (flag == self.UPPER and value <= alpha):
                    if not e_exact:
                        self._exact = False
                    return value

        moves = self.legal_moves(state, allow_pass=allow_pass)
        if not moves:
            if not self.allowed_empty(state, 3 - state.current_player):
                # neither player can move: the game is over (simulate_game stops)
                return state.scores[me - 1] - state.scores[2 - me]
            # Rules: a player without allowed empty cells skips the turn.
            # The opponent may not answer with a pass (that would just loop).
            state.current_player = 3 - state.current_player
            value = self.alphabeta(state, depth - 1, alpha, beta, me, passes_in_row=passes_in_row + 1)
            state.current_player = 3 - state.current_player
            return value

        moves = self.order_moves(state.board, moves)
        if self.HISTORY:
            # history heuristic: moves (cells) that caused cut-offs elsewhere
            # in the tree first, after the scoring moves (stable sort)
            hist = self.history
            moves.sort(key=lambda mv: -hist.get(mv.square, 0) if not getattr(mv, 'is_pass', False) else 1)
            self.order_moves(state.board, moves)
        if tt_move is not None:  # best move from an earlier search of this position first
            moves.sort(key=lambda mv: not (mv.square == tt_move.square and mv.value == tt_move.value
                                           and getattr(mv, 'is_pass', False) == getattr(tt_move, 'is_pass', False)))

        exact_outside = self._exact
        self._exact = True
        alpha0, beta0 = alpha, beta
        best_child = None
        if state.current_player == me:  # maximizing
            value = -math.inf
            for move in moves:
                points = self.play(state, move)
                child = self.alphabeta(state, depth - 1, alpha, beta, me,
                                       passes_in_row=passes_in_row + 1 if getattr(move, 'is_pass', False) else 0)
                self.undo(state, move, points)
                if child > value:
                    value, best_child = child, move
                alpha = max(alpha, value)
                if alpha >= beta:
                    if self.HISTORY and not getattr(move, 'is_pass', False):
                        self.history[move.square] = self.history.get(move.square, 0) + depth * depth
                    break  # beta cut-off
        else:  # minimizing
            value = math.inf
            for move in moves:
                points = self.play(state, move)
                child = self.alphabeta(state, depth - 1, alpha, beta, me,
                                       passes_in_row=passes_in_row + 1 if getattr(move, 'is_pass', False) else 0)
                self.undo(state, move, points)
                if child < value:
                    value, best_child = child, move
                beta = min(beta, value)
                if alpha >= beta:
                    if self.HISTORY and not getattr(move, 'is_pass', False):
                        self.history[move.square] = self.history.get(move.square, 0) + depth * depth
                    break  # alpha cut-off

        subtree_exact = self._exact
        self._exact = exact_outside and subtree_exact
        flag = self.UPPER if value <= alpha0 else self.LOWER if value >= beta0 else self.EXACT
        self.tt[key] = (depth, flag, value - diff, subtree_exact, best_child)
        return value

    # ------------------------------------------------------------------
    # Make / unmake a move on the (copied) state
    # ------------------------------------------------------------------
    def play(self, state: GameState, move: Move) -> int:
        if getattr(move, 'is_pass', False):
            # rejected by the oracle: becomes taboo, turn goes to the opponent
            state.taboo_moves.append(TabooMove(move.square, move.value))
            state.current_player = 3 - state.current_player
            return 0
        board = state.board
        board.put(move.square, move.value)
        points = SCORE_TABLE[self.completed_regions(board, move.square)]
        player = state.current_player
        state.scores[player - 1] += points
        occupied = state.occupied_squares1 if player == 1 else state.occupied_squares2
        if occupied is not None:
            occupied.append(move.square)
        state.current_player = 3 - player
        return points

    def undo(self, state: GameState, move: Move, points: int) -> None:
        state.current_player = 3 - state.current_player
        if getattr(move, 'is_pass', False):
            state.taboo_moves.pop()
            return
        player = state.current_player
        occupied = state.occupied_squares1 if player == 1 else state.occupied_squares2
        if occupied is not None:
            occupied.pop()
        state.scores[player - 1] -= points
        state.board.put(move.square, SudokuBoard.empty)

    @staticmethod
    def completed_regions(board: SudokuBoard, square) -> int:
        i, j = square
        N, m, n = board.N, board.m, board.n  # region: m rows x n columns
        sq = board.squares
        count = 0
        if all(sq[i * N + c] != SudokuBoard.empty for c in range(N)):
            count += 1
        if all(sq[r * N + j] != SudokuBoard.empty for r in range(N)):
            count += 1
        r0, c0 = (i // m) * m, (j // n) * n
        if all(sq[r * N + c] != SudokuBoard.empty
               for r in range(r0, r0 + m) for c in range(c0, c0 + n)):
            count += 1
        return count

    @staticmethod
    def order_moves(board: SudokuBoard, moves):
        """Move ordering: moves that complete more regions are searched first.
        A move completes a region if its cell is the only empty cell of that region."""
        N, m, n = board.N, board.m, board.n
        sq = board.squares
        empty = SudokuBoard.empty
        # One pass over the board: count empty cells per row, column and block
        row_empty = [0] * N
        col_empty = [0] * N
        block_empty = [0] * N
        blocks_per_row = N // n  # number of blocks next to each other
        for k in range(N * N):
            if sq[k] == empty:
                i, j = divmod(k, N)
                row_empty[i] += 1
                col_empty[j] += 1
                block_empty[(i // m) * blocks_per_row + j // n] += 1

        def gain(move):
            if getattr(move, 'is_pass', False):
                return -1  # a pass never scores: search it last
            i, j = move.square
            return ((row_empty[i] == 1) + (col_empty[j] == 1)
                    + (block_empty[(i // m) * blocks_per_row + j // n] == 1))

        moves.sort(key=gain, reverse=True)
        return moves

    @staticmethod
    def is_board_full(state: GameState) -> bool:
        return SudokuBoard.empty not in state.board.squares

    # ------------------------------------------------------------------
    # A2 feature: "safe moves" via sudoku constraint propagation
    # ------------------------------------------------------------------
    # Endgame: at most this fraction of the board is still empty. Only there
    # deliberate passes are part of the search (for both players).
    PASS_MAX_EMPTY_FRACTION = 0.25  # passes only in the endgame (A2/A3 v1: 1.0 = always);
    # a pass in the middle game gives the opponent a free move to build its wall
    OPP_PASS_MAX_EMPTY_FRACTION = 0.25  # the same for the opponent's passes in the search
    # True: when safe moves exist, search only safe (+ scoring) moves.
    # False: search all moves except those proven doomed.
    FOCUS_SAFE = False
    # True: inside the search one move per cell (the value does not change the
    # score); at the root all values are still considered.
    CELL_MOVES = True
    # True: history heuristic for move ordering (cells that caused cut-offs)
    HISTORY = True
    # True: passes are also allowed before the endgame once the territories
    # are separated (the teachers' AI waits with passes there; challenge game 2)
    SEPARATED_PASS = True
    # Weights of the A2 evaluation terms (0 = term switched off)
    W_QUIET = 0.5
    W_ZUGZWANG = 1.0
    # Without an exact (searched-to-the-end) result, a pass is played at the
    # root only if it beats the best real move by more than this margin.
    # math.inf = never pass on a heuristic evaluation.
    PASS_ROOT_MARGIN = 0.0

    # ---- A3 switches ----------------------------------------------------
    PASS_FIX = False     # True: opponent may pass back in the search (max 2 in a row); tested: worse
    ROOT_PASS_EXACT_ONLY = False  # True: play a pass only if the search was exact
    TERRITORY = True     # territory terms in the evaluation
    W_SECURE = 1.0       # per region whose empty cells only one player can reach
    W_SPARE = 0.0        # bounded difference in exclusive cells (A3 v1: 0.5; replaced by W_EXCLUSIVE)
    # Territory race (added after the challenge log: we were walled off in all
    # 6 games and the teachers' AI filled its closed area alone at the end).
    VORONOI = True
    W_VORONOI = 0.6      # per contested cell that I reach first (ties: side to move)
    W_EXCLUSIVE = 1.4    # per cell that only I can still reach (not bounded)
    W_CUT = 0.0          # (v4 test) share of the best one-move cut of the side to move; 0.5 and 0.2 played worse than v3, so off
    ROOT_CUT_W = 0.0     # (v4b test) root-only penalty for allowing a forced two-move cut; 0.5 scored 14/32 vs v3, so off
    ROOT_CUT_OFF = 0.5   # (v4b test) root-only bonus for our own forced cut threat
    ROOT_CUT_MIN = 4     # smallest cut (cells) that counts
    ROOT_CUT_MIN_EMPTY = 20
    FAST_CUT = True      # articulation-point version of best_cut (5x faster)
    CUT_COMPUTE = False  # test only: compute the cut term even when W_CUT = 0

    _geometry_cache = {}

    @classmethod
    def geometry(cls, board: SudokuBoard):
        """Units (rows, columns, blocks) and peers of every cell, cached per board size."""
        key = (board.m, board.n)
        if key not in cls._geometry_cache:
            N, m, n = board.N, board.m, board.n
            rows = [[i * N + j for j in range(N)] for i in range(N)]
            cols = [[i * N + j for i in range(N)] for j in range(N)]
            blocks = [[(r0 + r) * N + c0 + c for r in range(m) for c in range(n)]
                      for r0 in range(0, N, m) for c0 in range(0, N, n)]
            units = rows + cols + blocks
            peers = [set() for _ in range(N * N)]
            for unit in units:
                for k in unit:
                    peers[k].update(unit)
            for k in range(N * N):
                peers[k].discard(k)
            cls._geometry_cache[key] = (units, [list(p) for p in peers])
        return cls._geometry_cache[key]

    def propagate(self, state: GameState):
        """Candidate values of every empty cell after constraint propagation.

        Starts from the basic candidates (C0 rule, minus taboo values) and
        repeatedly applies
          - naked single : a cell with one candidate must take that value;
          - hidden single: a value that fits in only one cell of a row,
                           column or block must go in that cell.
        Every forced value is removed from the candidates of its peers.

        Returns (cand, forced):
          cand   -- dict cell index -> bitmask of remaining candidate values
                    (bit v set = value v still possible);
          forced -- dict cell index -> value that is certain to be part of the
                    solution (such a move is never rejected by the oracle).
        Returns (None, None) if a contradiction is found (should not happen
        for a solvable board; the caller then falls back to plain moves).
        """
        board = state.board
        N = board.N
        sq = board.squares
        units, peers = self.geometry(board)
        full = (1 << (N + 1)) - 2  # bits 1..N

        taboo_mask = {}
        for t in state.taboo_moves:
            k = t.square[0] * N + t.square[1]
            taboo_mask[k] = taboo_mask.get(k, 0) | (1 << t.value)

        cand = {}
        for k in range(N * N):
            if sq[k] == SudokuBoard.empty:
                used = 0
                for p in peers[k]:
                    if sq[p] != SudokuBoard.empty:
                        used |= 1 << sq[p]
                cand[k] = full & ~used & ~taboo_mask.get(k, 0)

        forced = {}

        def assign(k, bit):
            cand[k] = bit
            forced[k] = bit.bit_length() - 1
            for p in peers[k]:
                if p in cand and p not in forced:
                    cand[p] &= ~bit

        changed = True
        while changed:
            changed = False
            # naked singles
            for k, mask in cand.items():
                if k in forced:
                    continue
                if mask == 0:
                    return None, None
                if mask & (mask - 1) == 0:
                    assign(k, mask)
                    changed = True
            # hidden singles
            for unit in units:
                placed = 0
                for k in unit:
                    if sq[k] != SudokuBoard.empty:
                        placed |= 1 << sq[k]
                    elif k in forced:
                        placed |= cand[k]
                for v in range(1, N + 1):
                    bit = 1 << v
                    if placed & bit:
                        continue
                    spots = [k for k in unit if k in cand and k not in forced and cand[k] & bit]
                    if not spots:
                        return None, None
                    if len(spots) == 1:
                        assign(spots[0], bit)
                        placed |= bit
                        changed = True
        return cand, forced

    def legal_moves(self, state: GameState, at_root: bool = False, allow_pass: bool = True):
        """Moves considered by the search (A2 version).

        - values ruled out by propagation are dropped: they would be rejected
          by the oracle (taboo) anyway;
        - safe (forced) moves come first, then the other remaining moves;
        - FOCUS_SAFE = True: if there are safe moves, the root only considers
          safe moves and inner nodes safe moves plus moves that score right
          away (smaller branching factor);
        - with passes enabled, in the endgame one doomed move (certain to be
          rejected) is added as a PassMove, so the search can deliberately
          give the turn away, and can expect the opponent to do the same.
        Falls back to the plain A1 move list if propagation fails or rules
        out everything.
        """
        plain = self.plain_legal_moves(state)
        if not plain:
            return plain
        cand, forced = self.propagate(state)
        if cand is None:
            return plain

        N = state.board.N
        moves, doomed = [], []
        for mv in plain:
            if cand[mv.square[0] * N + mv.square[1]] & (1 << mv.value):
                moves.append(mv)
            else:
                doomed.append(mv)
        # A doomed move is certain to be rejected: offer it once, as a pass.
        # Only in the endgame, where the parity of the remaining moves decides
        # who completes the last regions; earlier a pass just gives away turns.
        empties = sum(1 for v in state.board.squares if v == SudokuBoard.empty)
        # Our own passes only in the endgame; the opponent's passes may be
        # modelled earlier (OPP_PASS_MAX_EMPTY_FRACTION), because the real
        # opponent may pass whenever it likes.
        fraction = self.PASS_MAX_EMPTY_FRACTION
        if state.current_player != getattr(self, '_me', state.current_player):
            fraction = max(fraction, self.OPP_PASS_MAX_EMPTY_FRACTION)
        endgame = empties <= fraction * N * N
        if not endgame and self.SEPARATED_PASS and doomed and allow_pass \
                and state.allowed_squares1 is not None and self.separated(state):
            # The territories are separated: nobody can reach a cell the other
            # can reach, so there is no race left and a pass gives nothing
            # away. Rows, columns and blocks that cross the border are
            # completed by whoever fills last, so this is a waiting game:
            # passes are allowed (for both players) from here on.
            endgame = True
        passes = [PassMove(doomed[0].square, doomed[0].value)] if doomed and endgame and allow_pass else []
        if not moves:
            # only doomed moves left: playing one is a (forced) pass
            return [PassMove(doomed[0].square, doomed[0].value)] if doomed else []

        safe = [mv for mv in moves if forced.get(mv.square[0] * N + mv.square[1]) == mv.value]
        if self.CELL_MOVES and not at_root:
            # Inside the search only WHICH cell is filled matters for the score
            # (points come from completing regions, not from the value), so
            # keep one value per cell: the forced (safe) one if known. This cuts
            # the branching factor by the number of candidate values per cell,
            # so the exact endgame search starts several moves earlier.
            seen, per_cell = set(), []
            for mv in safe + moves:
                if mv.square not in seen:
                    seen.add(mv.square)
                    per_cell.append(mv)
            return per_cell + passes
        if not safe:
            return moves + passes
        if not self.FOCUS_SAFE:
            # keep every non-doomed move, safe ones first (better move ordering)
            safe_set = {(mv.square, mv.value) for mv in safe}
            return safe + [mv for mv in moves if (mv.square, mv.value) not in safe_set] + passes

        if at_root:
            # The move we actually play: a safe move (never taboo) or a deliberate pass.
            return safe + passes

        # Inside the tree: safe moves plus moves that score right away (a
        # player may take that risk for points), plus the pass option.
        safe_set = {(mv.square, mv.value) for mv in safe}
        scoring = [mv for mv in moves if (mv.square, mv.value) not in safe_set
                   and self.completes_region(state.board, mv.square)]
        return safe + scoring + passes

    @staticmethod
    def completes_region(board: SudokuBoard, square) -> bool:
        """True if `square` is the last empty cell of its row, column or block."""
        i, j = square
        N, m, n = board.N, board.m, board.n
        sq = board.squares
        empty = SudokuBoard.empty
        if sum(1 for c in range(N) if sq[i * N + c] == empty) == 1:
            return True
        if sum(1 for r in range(N) if sq[r * N + j] == empty) == 1:
            return True
        r0, c0 = (i // m) * m, (j // n) * n
        return sum(1 for r in range(r0, r0 + m) for c in range(c0, c0 + n)
                   if sq[r * N + c] == empty) == 1

    # ------------------------------------------------------------------
    # Plain move generation (unchanged from A1)
    # ------------------------------------------------------------------
    def plain_legal_moves(self, state: GameState):
        """Legal = empty cell, allowed for the player, respects C0, not taboo."""
        board = state.board
        N, m, n = board.N, board.m, board.n
        squares = self.fast_player_squares(state, state.current_player)  # only empty cells
        if squares is None:  # classic mode: every empty cell is allowed
            squares = [(i, j) for i in range(N) for j in range(N)
                       if board.get((i, j)) == SudokuBoard.empty]
        taboo = {(t.square, t.value) for t in state.taboo_moves}

        # Same moves as before, in the same order, using cell indices and the
        # precomputed peers instead of board.get (much faster).
        peers = self.geometry(board)[1]
        sq = board.squares
        moves = []
        for (i, j) in squares:
            k = i * N + j
            used = {sq[p] for p in peers[k]}
            for value in range(1, N + 1):
                if value not in used and ((i, j), value) not in taboo:
                    moves.append(Move((i, j), value))
        return moves

    # ------------------------------------------------------------------
    # This function(now!!) selects the permitted empty squares (player_squares(); in classic mode, all are empty),
    # removes values already present in the row, column and block (C0 rule), and taboo moves.
    # ------------------------------------------------------------------

    W_TEMPO = 0.5      # weight of points the side to move can take right now
    W_MOBILITY = 0.25  # bound of the mobility tiebreaker (< smallest tempo step)

    def evaluate(self, state: GameState, me: int) -> float:
        """Heuristic value of `state` from `me`'s point of view (higher = better).
        1. score difference            -- dominant term
        2. tempo: points the side to move can score with its next move
           (+ if that is `me`, - otherwise); reduces the horizon effect
           of handing the opponent a region with one empty cell
        3. mobility: normalized difference in allowed empty cells, bounded
           by W_MOBILITY so it only breaks ties
        4. (A2) quiet moves: normalized difference in "quiet" cells, i.e.
           cells a player can fill without scoring and without leaving a
           region with exactly one empty cell (a gift for the opponent).
           The player with more quiet moves can wait longer.
        5. (A2) zugzwang: if the side to move can neither score nor play a
           quiet move, every move gives points away."""
        opp = 3 - me
        value = state.scores[me - 1] - state.scores[opp - 1]
        if self.is_board_full(state):
            return value

        to_move = state.current_player
        squares_to_move = self.allowed_empty(state, to_move)

        gain = self.best_immediate_gain(state, squares_to_move)
        value += self.W_TEMPO * gain if to_move == me else -self.W_TEMPO * gain

        squares_other = self.allowed_empty(state, 3 - to_move)
        mob = {to_move: len(squares_to_move), 3 - to_move: len(squares_other)}
        value += self.W_MOBILITY * (mob[me] - mob[opp]) / max(1, mob[me] + mob[opp])

        territory = self.TERRITORY and state.allowed_squares1 is not None
        if territory:
            # (A3) Which empty cells can each player still reach? A player may
            # play next to its own stones, so it can reach every empty cell that
            # is connected (8-neighbourhood, through empty cells) to a cell it
            # may play now. This is an upper bound: the opponent may block.
            units, empties_of_unit, unit_of_cell = self.unit_data(state)
            dist = {to_move: self.distances(state, squares_to_move),
                    3 - to_move: self.distances(state, squares_other)}
            reach = {p: set(dist[p]) for p in (1, 2)}
            only = {p: reach[p] - reach[3 - p] for p in (1, 2)}
            if self.VORONOI:
                # Territory race (as in Tron bots): every contested cell counts
                # for the player who can reach it in fewer moves; cells that
                # only one player can reach count fully. Being walled off
                # means the opponent makes all the last moves (+3/+7).
                vor = {1: 0, 2: 0}
                d_to, d_ot = dist[to_move], dist[3 - to_move]
                for k in reach[1] & reach[2]:
                    vor[to_move if d_to[k] <= d_ot[k] else 3 - to_move] += 1
                value += self.W_VORONOI * (vor[me] - vor[opp])
                value += self.W_EXCLUSIVE * (len(only[me]) - len(only[opp]))
                if (self.W_CUT or self.CUT_COMPUTE) and reach[1] & reach[2]:
                    # Cut threat: the side to move may wall off a pocket with
                    # its next move (the teachers' AI did this in the challenge:
                    # one stone closed a 12-cell pocket). Count the best gain in
                    # exclusive cells one move can make, half-weighted like the
                    # tempo term, so the search sees such cuts one move earlier.
                    if self.FAST_CUT:
                        cut = self.fast_cut(state, to_move, squares_to_move, reach[to_move],
                                            reach[3 - to_move], squares_other)
                    else:
                        cut = self.best_cut(state, to_move, squares_to_move,
                                            len(only[to_move]) - len(only[3 - to_move]))
                    value += self.W_CUT * self.W_EXCLUSIVE * (cut if to_move == me else -cut)
            # Secured regions: all empty cells only reachable by one player, so
            # that player will complete it (worth at least 1 point). Taking such
            # a point early gains nothing and spends a spare move.
            secured = {1: 0, 2: 0}
            for cells in empties_of_unit:
                if cells:
                    for p in (1, 2):
                        if all(k in only[p] for k in cells):
                            secured[p] += 1
                            break
            value += self.W_SECURE * (secured[me] - secured[opp])
            # Spare moves: cells only one player can reach. In the endgame the
            # player with more spare moves can wait and make the other player
            # open regions (the +3/+7 moves).
            spare_me, spare_opp = len(only[me]), len(only[opp])
            value += self.W_SPARE * (spare_me - spare_opp) / max(1, spare_me + spare_opp)
            quiet = {to_move: self.count_quiet_territory(state, squares_to_move, empties_of_unit,
                                                         unit_of_cell, reach[3 - to_move]),
                     3 - to_move: self.count_quiet_territory(state, squares_other, empties_of_unit,
                                                             unit_of_cell, reach[to_move])}
        elif self.W_QUIET or self.W_ZUGZWANG:
            quiet = {to_move: self.count_quiet(state, squares_to_move),
                     3 - to_move: self.count_quiet(state, squares_other)}
        if territory or self.W_QUIET or self.W_ZUGZWANG:
            value += self.W_QUIET * (quiet[me] - quiet[opp]) / max(1, quiet[me] + quiet[opp])
            if gain == 0 and quiet[to_move] == 0 and squares_to_move:
                value += -self.W_ZUGZWANG if to_move == me else self.W_ZUGZWANG
        return value

    # ------------------------------------------------------------------
    # A3: territory helpers (rows play mode)
    # ------------------------------------------------------------------
    @classmethod
    def unit_data(cls, state: GameState):
        """Units of the board, the empty cells of every unit, and for every
        cell index the three unit numbers (row, column, block)."""
        board = state.board
        N, m, n = board.N, board.m, board.n
        units = cls.geometry(board)[0]
        sq, empty = board.squares, SudokuBoard.empty
        empties_of_unit = [[k for k in unit if sq[k] == empty] for unit in units]
        key = ('units', N, m, n)
        unit_of_cell = cls._geometry_cache.get(key)
        if unit_of_cell is None:
            bpr = N // n
            unit_of_cell = [(k // N, N + k % N, 2 * N + ((k // N) // m) * bpr + (k % N) // n)
                            for k in range(N * N)]
            cls._geometry_cache[key] = unit_of_cell
        return units, empties_of_unit, unit_of_cell

    def root_cut_penalties(self, state: GameState, me: int, moves) -> dict:
        """(v4b) For every root square: how many cells the opponent could
        wall off with a forced two-move cut after we play there (and that it
        cannot cut off at once: the search already sees that). Root only, so
        the search itself keeps its speed."""
        if state.allowed_squares1 is None or state.board.squares.count(SudokuBoard.empty) < self.ROOT_CUT_MIN_EMPTY:
            return {}
        if not (self.reachable(state, self.allowed_empty(state, 1)) & self.reachable(state, self.allowed_empty(state, 2))):
            return {}
        N = state.board.N
        opp = 3 - me
        pen = {}
        for sqr in {mv.square for mv in moves if not getattr(mv, 'is_pass', False)}:
            k = sqr[0] * N + sqr[1]
            self._put(state, me, k)
            g1, _ = self.cut_now(state, opp)
            f = self.forced_cut(state, opp, self.ROOT_CUT_MIN) if self.ROOT_CUT_W else 0
            value = self.ROOT_CUT_W * self.W_EXCLUSIVE * (f - g1) if f > g1 else 0.0
            if self.ROOT_CUT_OFF and g1 == 0:
                # our own threat: a cut we can still play whatever they reply
                ours = None
                for (ri, rj) in self.allowed_empty(state, opp):
                    r = ri * N + rj
                    self._put(state, opp, r)
                    g, _ = self.cut_now(state, me)
                    self._take(state, opp, r)
                    if ours is None or g < ours:
                        ours = g
                        if ours < self.ROOT_CUT_MIN:
                            break
                if ours and ours >= self.ROOT_CUT_MIN:
                    value -= self.ROOT_CUT_OFF * self.W_EXCLUSIVE * ours
            self._take(state, me, k)
            if value:
                pen[sqr] = value
        return pen

    def cut_now(self, state: GameState, player: int):
        """(gain, cell) of the best one-stone cut `player` could play now."""
        sp = self.allowed_empty(state, player)
        so = self.allowed_empty(state, 3 - player)
        rp = self.reachable(state, sp)
        ro = self.reachable(state, so)
        if not (rp & ro):
            return 0, None
        g = self.fast_cut(state, player, sp, rp, ro, so)
        return g, self._cut_cell

    def _put(self, state, player, k):
        N = state.board.N
        state.board.squares[k] = -1
        (state.occupied_squares1 if player == 1 else state.occupied_squares2).append((k // N, k % N))

    def _take(self, state, player, k):
        state.board.squares[k] = SudokuBoard.empty
        (state.occupied_squares1 if player == 1 else state.occupied_squares2).pop()

    def forced_cut(self, state: GameState, player: int, minimum: int) -> int:
        """`player` is to move. Largest cut gain (>= minimum) that `player` can
        force in two moves: a first stone, then whatever the other side
        replies, a cutting stone. Only the emptiness of cells is used."""
        N = state.board.N
        other = 3 - player
        worst = 0
        for (i, j) in self.allowed_empty(state, player):
            o = i * N + j
            self._put(state, player, o)
            g, c = self.cut_now(state, player)
            if g >= minimum and g > worst:
                # can the other side stop it with one stone? try cells near the cut first
                replies = self.allowed_empty(state, other)
                if c is not None:
                    ci, cj = c // N, c % N
                    replies = sorted(replies, key=lambda rc: max(abs(rc[0] - ci), abs(rc[1] - cj)))
                stopped = g
                for (ri, rj) in replies:
                    r = ri * N + rj
                    self._put(state, other, r)
                    g2, _ = self.cut_now(state, player)
                    self._take(state, other, r)
                    if g2 < stopped:
                        stopped = g2
                        if stopped < minimum:
                            break
                if stopped >= minimum and stopped > worst:
                    worst = stopped
            self._take(state, player, o)
        return worst

    def fast_cut(self, state: GameState, player: int, squares, reach_p, reach_o, opp_squares) -> int:
        """Same idea as best_cut, in one depth-first pass: a stone of `player`
        on an empty cell v cuts off every part of the empty area that hangs
        on v only (v is an articulation point) and holds no cell the opponent
        may play now. Contested cells in such a part become ours (+1), cells
        only the opponent could reach become ours (+2). Returns the best gain
        over the cells `player` may play now."""
        board = state.board
        N = board.N
        neighbours = self._neighbour_cache.get(N)
        if neighbours is None:
            self.fast_player_squares(state, 1)
            neighbours = self._neighbour_cache[N]
        sq, empty = board.squares, SudokuBoard.empty
        cand = {i * N + j for (i, j) in squares}
        opp_allowed = {i * N + j for (i, j) in opp_squares}
        disc = {}
        low = {}
        best = 0
        self._cut_cell = None
        counter = [0]

        def weight(v):
            if v in reach_o:
                return (1, 0, 1 if v in opp_allowed else 0) if v in reach_p else (0, 1, 1 if v in opp_allowed else 0)
            return (0, 0, 0)

        def dfs(v, parent):
            # returns subtree sums (contested, opp-only, opp-allowed)
            nonlocal best
            disc[v] = low[v] = counter[0]
            counter[0] += 1
            c0, x0, a0 = weight(v)
            sc, sx, sa = c0, x0, a0
            cut_gain = 0
            sep_c = sep_x = sep_a = 0
            children = 0
            for nb in neighbours[v]:
                if sq[nb] != empty or nb == parent:
                    continue
                if nb in disc:
                    if disc[nb] < low[v]:
                        low[v] = disc[nb]
                    continue
                children += 1
                cc, cx, ca = dfs(nb, v)
                if low[nb] < low[v]:
                    low[v] = low[nb]
                sc += cc; sx += cx; sa += ca
                if low[nb] >= disc[v] and v in cand:
                    sep_c += cc; sep_x += cx; sep_a += ca
                    if ca == 0:
                        cut_gain += cc + 2 * cx
            if v in cand:
                pending.append((v, parent, cut_gain, sep_c + c0, sep_x + x0, sep_a + a0))
            return sc, sx, sa

        pending = []
        for v in range(N * N):
            if sq[v] == empty and v not in disc:
                pending.clear()
                tc, tx, ta = dfs(v, -1)
                for (u, parent, g, uc, ux, ua) in pending:
                    if parent != -1:
                        # the part above u (towards the root of this search)
                        rc, rx, ra = tc - uc, tx - ux, ta - ua
                        if ra == 0 and (rc or rx):
                            g += rc + 2 * rx
                    if g > best:
                        best = g
                        self._cut_cell = u
        return best

    def best_cut(self, state: GameState, player: int, squares, now: int) -> int:
        """Largest increase of (own exclusive cells - opponent's exclusive
        cells) that `player` can get by putting one stone on one of `squares`.
        Only cells that can split the empty area are tried: a cell whose empty
        neighbours are all connected to each other around it cannot cut
        anything off (cheap local test, so the evaluation stays fast)."""
        board = state.board
        N = board.N
        sq = board.squares
        empty = SudokuBoard.empty
        occupied = state.occupied_squares1 if player == 1 else state.occupied_squares2
        best = 0
        for (i, j) in squares:
            # empty cells of the 8-ring around (i, j), in ring order
            ring = [(i - 1, j - 1), (i - 1, j), (i - 1, j + 1), (i, j + 1),
                    (i + 1, j + 1), (i + 1, j), (i + 1, j - 1), (i, j - 1)]
            empt = [0 <= r < N and 0 <= c < N and sq[r * N + c] == empty for (r, c) in ring]
            # count runs of empty cells around the ring; corner cells also touch
            # both edge neighbours, so a run breaks only at a non-empty EDGE cell
            # (positions 1, 3, 5, 7) or when a corner is non-empty between them
            runs = 0
            for t in range(8):
                if empt[t] and not empt[t - 1]:
                    runs += 1
            if runs == 0 and all(empt):
                runs = 1
            if runs <= 1:
                continue
            k = i * N + j
            sq[k] = -1  # any non-empty value: only emptiness matters here
            occupied.append((i, j))
            r_me = self.reachable(state, self.allowed_empty(state, player))
            r_ot = self.reachable(state, self.allowed_empty(state, 3 - player))
            occupied.pop()
            sq[k] = empty
            gain = (len(r_me - r_ot) - len(r_ot - r_me)) - now
            if gain > best:
                best = gain
        return best

    def separated(self, state: GameState) -> bool:
        """True if no empty cell can be reached by both players."""
        r1 = self.reachable(state, self.allowed_empty(state, 1))
        r2 = self.reachable(state, self.allowed_empty(state, 2))
        return not (r1 & r2)

    @classmethod
    def distances(cls, state: GameState, squares) -> dict:
        """Number of moves needed to reach every reachable empty cell
        (0 = may be played now): breadth-first search through empty cells,
        8-neighbourhood. The keys are the reachable cells."""
        board = state.board
        N = board.N
        neighbours = cls._neighbour_cache.get(N)
        if neighbours is None:
            cls.fast_player_squares(state, 1)  # builds the cache
            neighbours = cls._neighbour_cache[N]
        sq, empty = board.squares, SudokuBoard.empty
        dist = {i * N + j: 0 for (i, j) in squares}
        frontier = list(dist)
        d = 0
        while frontier:
            d += 1
            nxt = []
            for k in frontier:
                for nb in neighbours[k]:
                    if nb not in dist and sq[nb] == empty:
                        dist[nb] = d
                        nxt.append(nb)
            frontier = nxt
        return dist

    @classmethod
    def reachable(cls, state: GameState, squares) -> set:
        """Indices of the empty cells connected (8-neighbourhood, through empty
        cells) to the cells in `squares` (the cells a player may play now)."""
        board = state.board
        N = board.N
        neighbours = cls._neighbour_cache.get(N)
        if neighbours is None:
            cls.fast_player_squares(state, 1)  # builds the cache
            neighbours = cls._neighbour_cache[N]
        sq, empty = board.squares, SudokuBoard.empty
        seen = {i * N + j for (i, j) in squares}
        stack = list(seen)
        while stack:
            k = stack.pop()
            for nb in neighbours[k]:
                if nb not in seen and sq[nb] == empty:
                    seen.add(nb)
                    stack.append(nb)
        return seen

    @staticmethod
    def count_quiet_territory(state: GameState, squares, empties_of_unit, unit_of_cell, reach_other) -> int:
        """Like count_quiet, but a region with 2 empty cells is also fine when
        the other empty cell cannot be reached by the opponent: filling this
        cell then gives the opponent nothing."""
        N = state.board.N
        count = 0
        for (i, j) in squares:
            k = i * N + j
            ok = True
            for u in unit_of_cell[k]:
                cells = empties_of_unit[u]
                if len(cells) >= 3:
                    continue
                if len(cells) == 2 and all(c == k or c not in reach_other for c in cells):
                    continue
                ok = False
                break
            if ok:
                count += 1
        return count

    @staticmethod
    def count_quiet(state: GameState, squares) -> int:
        """Number of `squares` whose region (row, column, block) counts of
        empty cells are all at least 3: filling such a cell neither scores
        nor leaves a region with a single empty cell for the opponent."""
        board = state.board
        N, m, n = board.N, board.m, board.n
        sq, empty = board.squares, SudokuBoard.empty
        bpr = N // n
        row_e, col_e, blk_e = [0] * N, [0] * N, [0] * N
        for k in range(N * N):
            if sq[k] == empty:
                i, j = divmod(k, N)
                row_e[i] += 1
                col_e[j] += 1
                blk_e[(i // m) * bpr + j // n] += 1
        return sum(1 for (i, j) in squares
                   if row_e[i] >= 3 and col_e[j] >= 3 and blk_e[(i // m) * bpr + j // n] >= 3)

    _neighbour_cache = {}

    @classmethod
    def fast_player_squares(cls, state: GameState, player: int):
        """Same result as GameState.player_squares() for `player`, but much faster.

        Profiling showed that the framework version took about 80% of the
        search time (it loops over the board through generator functions);
        this version works on cell indices with precomputed neighbours.
        Returns None if every square is allowed (classic mode)."""
        allowed = state.allowed_squares1 if player == 1 else state.allowed_squares2
        if allowed is None:
            return None
        occupied = state.occupied_squares1 if player == 1 else state.occupied_squares2
        board = state.board
        N = board.N
        neighbours = cls._neighbour_cache.get(N)
        if neighbours is None:
            neighbours = []
            for k in range(N * N):
                r, c = divmod(k, N)
                neighbours.append([rr * N + cc for rr in (r - 1, r, r + 1) for cc in (c - 1, c, c + 1)
                                   if (rr, cc) != (r, c) and 0 <= rr < N and 0 <= cc < N])
            cls._neighbour_cache[N] = neighbours
        sq = board.squares
        empty = SudokuBoard.empty
        cells = {r * N + c for (r, c) in allowed if sq[r * N + c] == empty}
        for (r, c) in occupied or ():
            for k in neighbours[r * N + c]:
                if sq[k] == empty:
                    cells.add(k)
        return [divmod(k, N) for k in sorted(cells)]

    @staticmethod
    def allowed_empty(state: GameState, player: int):
        """Empty cells `player` may play in (all empty cells in classic mode)."""
        squares = SudokuAI.fast_player_squares(state, player)
        if squares is None:
            N = state.board.N
            squares = [divmod(k, N) for k, v in enumerate(state.board.squares)
                       if v == SudokuBoard.empty]
        return squares

    @staticmethod
    def best_immediate_gain(state: GameState, squares) -> int:
        """Max points obtainable with one legal move on `squares`."""
        board = state.board
        N, m, n = board.N, board.m, board.n
        sq, empty = board.squares, SudokuBoard.empty
        bpr = N // n  # blocks per block-row
        row_e, col_e, blk_e = [0] * N, [0] * N, [0] * N
        for k in range(N * N):
            if sq[k] == empty:
                i, j = divmod(k, N)
                row_e[i] += 1
                col_e[j] += 1
                blk_e[(i // m) * bpr + j // n] += 1

        taboo = {(t.square, t.value) for t in state.taboo_moves}
        best = 0
        for (i, j) in squares:
            done = (row_e[i] == 1) + (col_e[j] == 1) + (blk_e[(i // m) * bpr + j // n] == 1)
            if SCORE_TABLE[done] <= best:
                continue
            r0, c0 = (i // m) * m, (j // n) * n
            used = {sq[i * N + c] for c in range(N)} | {sq[r * N + j] for r in range(N)}
            used |= {sq[r * N + c] for r in range(r0, r0 + m) for c in range(c0, c0 + n)}
            if any(v not in used and ((i, j), v) not in taboo for v in range(1, N + 1)):
                best = SCORE_TABLE[done]
                if best == SCORE_TABLE[3]:
                    break
        return best
