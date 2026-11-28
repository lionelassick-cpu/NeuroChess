import unittest
import chess
import numpy as np
from engine import choose_move, features, VALUES

class EngineTests(unittest.TestCase):
    def test_legal_move_and_unchanged_board(self):
        board = chess.Board()
        before = board.fen()
        move = choose_move(board, np.r_[VALUES, .15, 0.])
        self.assertIn(move, board.legal_moves)
        self.assertEqual(board.fen(), before)
    def test_initial_features(self):
        np.testing.assert_array_equal(features(chess.Board()), [0,0,0,0,0,0,0,1])
