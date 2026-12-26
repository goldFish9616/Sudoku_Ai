# Sparring partner that plays like the teachers' AI (krak_player) as far as
# our engine can: player_a3 (v3) with the settings that matched krak's moves
# best in krak_match.py (557 krak moves from the challenges of 2026-12-17/18:
# W_EXCLUSIVE 2.8, W_QUIET 0, W_SECURE 2.0 each raised the match by 1-2%).
# For tests only.
from player_a3.sudokuai import SudokuAI as _A3


class SudokuAI(_A3):
    W_EXCLUSIVE = 2.8
    W_QUIET = 0.0
    W_SECURE = 2.0
