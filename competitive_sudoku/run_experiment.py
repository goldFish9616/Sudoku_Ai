#!/usr/bin/env python3
"""
Experiment runner for competitive sudoku (Assignment A2).

Plays a series of games between two agents, alternating who starts, and
appends one row per game to a CSV file. After the series it prints a
summary with win rates, 95% confidence intervals, an exact binomial test on
wins, and a Wilcoxon signed-rank test on the score differences (which also
uses how big each win or loss was, so it is more sensitive).

Usage (from the competitive_sudoku folder):
    python run_experiment.py player_a1 greedy_player --games 20 --time 1.0
    python run_experiment.py player_a2 player_a1 --games 20 --opening 4 --seed 1
    python run_experiment.py player_a1 greedy_player --summary-only

--opening K plays K random valid moves (checked by the oracle) before the
agents take over, so that games between deterministic agents differ. Games
come in pairs (agent first, then agent second) that share the same opening,
so both agents get the same positions. The opening is reproducible from
--seed and the game number.

The framework files (simulate_game.py, competitive_sudoku/) are not modified:
this script reuses simulate_game() and only observes the oracle's answers to
count taboo moves per player.
"""

import argparse
import contextlib
import csv
import importlib
import io
import math
import multiprocessing
import random
import time
from datetime import datetime
from pathlib import Path

import simulate_game as sg
from competitive_sudoku.sudoku import Move, SudokuBoard, parse_game_state

FIELDS = ['timestamp', 'board', 'time', 'agent', 'opponent', 'agent_first',
          'agent_score', 'opponent_score', 'agent_result',
          'agent_taboo', 'opponent_taboo', 'end_reason', 'duration_s',
          'opening', 'opening_seed']


def play_opening(game_state, n_moves, seed):
    """Play n_moves random valid moves (alternating players) on game_state.

    Every move is checked with the oracle, so it is never taboo; it is
    applied exactly as simulate_game applies a valid move."""
    rng = random.Random(seed)
    board = game_state.board
    N = board.N
    for _ in range(n_moves):
        squares = game_state.player_squares()
        if squares is None:
            squares = [(i, j) for i in range(N) for j in range(N) if board.get((i, j)) == SudokuBoard.empty]
        candidates = []
        for (i, j) in squares:
            for value in range(1, N + 1):
                if all(board.get((i, c)) != value for c in range(N)) and \
                        all(board.get((r, j)) != value for r in range(N)) and \
                        all(board.get((r, c)) != value
                            for r in range((i // board.m) * board.m, (i // board.m + 1) * board.m)
                            for c in range((j // board.n) * board.n, (j // board.n + 1) * board.n)):
                    candidates.append(((i, j), value))
        rng.shuffle(candidates)
        for square, value in candidates:
            options = f'--move "{board.square2index(square)} {value}"'
            if squares is not None:
                options += ' --allowed="' + ' '.join(str(board.square2index(s)) for s in squares) + '"'
            output = sg.solve_sudoku(sg.SUDOKU_SOLVER, str(board), options)
            if 'The score is' in output:
                player = game_state.current_player
                board.put(square, value)
                game_state.moves.append(Move(square, value))
                if game_state.occupied_squares() is not None:
                    game_state.occupied_squares().append(square)
                game_state.scores[player - 1] += int(output.split('The score is')[1].split()[0])
                game_state.current_player = 3 - player
                break
        else:
            break  # no valid move found: stop the opening early


def play_one_game(board_file, first, second, calc_time, opening=0, opening_seed=0):
    """Play one game; return (scores, result, taboo counts per player, end reason)."""
    game_state = parse_game_state(Path(board_file).read_text(), 'rows')
    if opening:
        play_opening(game_state, opening, opening_seed)
    player1 = importlib.import_module(first + '.sudokuai').SudokuAI()
    player2 = importlib.import_module(second + '.sudokuai').SudokuAI()
    player1.player_number, player2.player_number = 1, 2
    for name, player in ((first, player1), (second, player2)):
        if name in ('greedy_player', 'random_player', 'random_save_player'):
            player.solve_sudoku_path = sg.SUDOKU_SOLVER

    # Count taboo moves per player by observing the oracle's answers.
    taboo = {1: 0, 2: 0}
    original_solver = sg.solve_sudoku

    def counting_solver(solver_path, board_text, options=''):
        output = original_solver(solver_path, board_text, options)
        if '--move' in options and 'has no solution' in output:
            taboo[game_state.current_player] += 1
        return output

    sg.solve_sudoku = counting_solver
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            result = sg.simulate_game(game_state, player1, player2,
                                      calculation_time=calc_time, verbose=False)
    finally:
        sg.solve_sudoku = original_solver

    text = printed.getvalue()
    if 'No move was supplied' in text:
        reason = 'no_move'
    elif 'Error:' in text:
        reason = 'illegal_move'
    else:
        reason = 'normal'
    return game_state.scores, result, taboo, reason


def upgrade_csv(out_file):
    """Add columns that older versions of this script did not write."""
    if not out_file.exists():
        return
    with out_file.open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames == FIELDS:
            return
        rows = list(reader)
    with out_file.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) or ('0' if k == 'opening' else '') for k in FIELDS})


def run_series(agent, opponent, games, board, calc_time, out_file, opening=0, seed=0):
    upgrade_csv(out_file)
    new_file = not out_file.exists()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for g in range(1, games + 1):
            agent_first = g % 2 == 1
            first, second = (agent, opponent) if agent_first else (opponent, agent)
            a, o = (1, 2) if agent_first else (2, 1)
            opening_seed = seed * 100000 + (g - 1) // 2  # same opening for both games of a pair
            t0 = time.time()
            scores, result, taboo, reason = play_one_game(board, first, second, calc_time,
                                                          opening, opening_seed)
            row = {
                'timestamp': datetime.now().isoformat(timespec='seconds'),
                'board': Path(board).stem, 'time': calc_time,
                'agent': agent, 'opponent': opponent, 'agent_first': int(agent_first),
                'agent_score': scores[a - 1], 'opponent_score': scores[o - 1],
                'agent_result': result[a - 1],
                'agent_taboo': taboo[a], 'opponent_taboo': taboo[o],
                'end_reason': reason, 'duration_s': round(time.time() - t0, 1),
                'opening': opening, 'opening_seed': opening_seed if opening else '',
            }
            writer.writerow(row)
            f.flush()  # keep finished games even if the run is interrupted
            print(f"Game {g}/{games}: {first} - {second}  "
                  f"score {scores[0]}-{scores[1]}  {agent} {'first' if agent_first else 'second'}: "
                  f"result {row['agent_result']}, taboo {taboo[a]} vs {taboo[o]}"
                  + ('' if reason == 'normal' else f'  [{reason}]'), flush=True)


# ---------------------------------------------------------------- statistics
def wilson_interval(wins, n, z=1.96):
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return 0.0, 0.0
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def binomial_test(wins, n):
    """Exact two-sided binomial test of H0: win probability = 0.5."""
    if n == 0:
        return 1.0
    probs = [math.comb(n, k) / 2 ** n for k in range(n + 1)]
    observed = probs[wins]
    return min(1.0, sum(p for p in probs if p <= observed + 1e-12))


def wilcoxon_signed_rank(diffs):
    """Two-sided Wilcoxon signed-rank test of H0: score differences are
    symmetric around 0. Normal approximation with tie correction; zero
    differences are dropped. Returns (z, p); (0.0, 1.0) if too few data."""
    nonzero = [d for d in diffs if d != 0]
    m = len(nonzero)
    if m < 6:
        return 0.0, 1.0
    order = sorted(range(m), key=lambda i: abs(nonzero[i]))
    ranks = [0.0] * m
    tie_term = 0
    i = 0
    while i < m:
        j = i
        while j + 1 < m and abs(nonzero[order[j + 1]]) == abs(nonzero[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1  # average rank for ties
        size = j - i + 1
        tie_term += size ** 3 - size
        i = j + 1
    w_plus = sum(r for r, d in zip(ranks, nonzero) if d > 0)
    mean = m * (m + 1) / 4
    var = m * (m + 1) * (2 * m + 1) / 24 - tie_term / 48
    z = (w_plus - mean) / math.sqrt(var)
    return z, math.erfc(abs(z) / math.sqrt(2))


def describe(rows, label):
    n = len(rows)
    if n == 0:
        return
    wins = sum(1 for r in rows if float(r['agent_result']) == 1)
    draws = sum(1 for r in rows if float(r['agent_result']) == 0.5)
    losses = n - wins - draws
    decisive = wins + losses
    lo, hi = wilson_interval(wins, n)
    diff = sum(int(r['agent_score']) - int(r['opponent_score']) for r in rows) / n
    at = sum(int(r['agent_taboo']) for r in rows) / n
    ot = sum(int(r['opponent_taboo']) for r in rows) / n
    p = binomial_test(wins, decisive) if decisive else 1.0
    _, p_w = wilcoxon_signed_rank([int(r['agent_score']) - int(r['opponent_score']) for r in rows])
    print(f"  {label:<14} n={n:<3} W/D/L={wins}/{draws}/{losses}  "
          f"win rate {wins / n:.0%} [95% CI {lo:.0%}-{hi:.0%}]  "
          f"binomial p={p:.3f}  mean score diff {diff:+.1f} (Wilcoxon p={p_w:.3f})  "
          f"taboo/game {at:.1f} vs {ot:.1f}")


def summarize(out_file, agent, opponent, board, calc_time, opening=0):
    upgrade_csv(out_file)
    with out_file.open() as f:
        rows = [r for r in csv.DictReader(f)
                if r['agent'] == agent and r['opponent'] == opponent
                and r['board'] == Path(board).stem and float(r['time']) == calc_time
                and int(r['opening'] or 0) == opening]
    print(f"\nSummary: {agent} vs {opponent}, board {Path(board).stem}, "
          f"{calc_time}s per move, {opening} random opening moves (all games in {out_file})")
    if not rows:
        print('  no games recorded yet')
        return
    describe(rows, 'all games')
    describe([r for r in rows if r['agent_first'] == '1'], f'{agent} first')
    describe([r for r in rows if r['agent_first'] == '0'], f'{agent} second')
    odd = [r for r in rows if r['end_reason'] != 'normal']
    if odd:
        print(f"  WARNING: {len(odd)} game(s) ended early: "
              + ', '.join(sorted({r['end_reason'] for r in odd})))


def main():
    parser = argparse.ArgumentParser(description='Run a series of games and record the results.')
    parser.add_argument('agent', help='module name of the agent under test, e.g. player_a1')
    parser.add_argument('opponent', help='module name of the opponent, e.g. greedy_player')
    parser.add_argument('--games', type=int, default=10, help='number of games (default 10)')
    parser.add_argument('--board', default='boards/empty-3x3.txt', help='start position (default empty 3x3)')
    parser.add_argument('--time', type=float, default=1.0, help='seconds per move (default 1.0)')
    parser.add_argument('--out', default='results/experiments.csv', help='CSV file (results are appended)')
    parser.add_argument('--opening', type=int, default=0,
                        help='random valid opening moves before the agents play (default 0; use an even number)')
    parser.add_argument('--seed', type=int, default=0, help='seed for the random openings (default 0)')
    parser.add_argument('--summary-only', action='store_true', help='only print the summary of recorded games')
    args = parser.parse_args()

    out_file = Path(args.out)
    if not args.summary_only:
        multiprocessing.set_start_method('fork')
        run_series(args.agent, args.opponent, args.games, args.board, args.time, out_file,
                   args.opening, args.seed)
    if out_file.exists():
        summarize(out_file, args.agent, args.opponent, args.board, args.time, args.opening)
    else:
        print(f'No results file yet: {out_file}')


if __name__ == '__main__':
    main()
