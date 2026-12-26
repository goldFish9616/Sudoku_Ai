# krak_like + the v4b root defence against forced cuts (ROOT_CUT_W), after the
# challenge of 2026-12-19: krak cut off the same 12-cell top-right pocket as on
# 2026-12-18; at 64 empties only (3,5) or (4,7) prevent it. For tests.
from player_a3_cutter.sudokuai import SudokuAI as Base


class SudokuAI(Base):
    ROOT_CUT_OFF = 0.0
    ROOT_CUT_W = 0.5
    ROOT_CUT_MIN = 8
    W_EXCLUSIVE = 2.8
    W_QUIET = 0.0
    W_SECURE = 2.0
