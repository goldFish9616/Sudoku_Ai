# Variant of player_a3 (test only): our own passes as in player_a3 (endgame
# only), but the opponent's passes are modelled in the search at any time,
# because a real opponent may pass whenever it likes.
from player_a3.sudokuai import SudokuAI as _A3


class SudokuAI(_A3):
    OPP_PASS_FRACTION = 1.0

    def compute_best_move(self, game_state):
        self._me_opp = game_state.current_player
        super().compute_best_move(game_state)

    def legal_moves(self, state, at_root=False, allow_pass=True):
        if state.current_player != getattr(self, '_me_opp', state.current_player):
            self.PASS_MAX_EMPTY_FRACTION = max(type(self).PASS_MAX_EMPTY_FRACTION, self.OPP_PASS_FRACTION)
            try:
                return super().legal_moves(state, at_root, allow_pass)
            finally:
                del self.PASS_MAX_EMPTY_FRACTION
        return super().legal_moves(state, at_root, allow_pass)
