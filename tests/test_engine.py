import unittest

import chess

from src.engine import evaluate, Searcher


class EngineRulesTests(unittest.TestCase):
    def test_start_position_has_twenty_legal_moves(self):
        self.assertEqual(len(list(chess.Board().legal_moves)), 20)

    def test_material_score_is_side_to_move_relative(self):
        board = chess.Board()
        board.remove_piece_at(chess.E2)
        self.assertEqual(evaluate(board), -100)
        board.turn = chess.BLACK
        self.assertEqual(evaluate(board), 100)

    def test_checkmate_is_terminal_loss_for_side_to_move(self):
        board = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
        self.assertTrue(board.is_checkmate())
        self.assertEqual(evaluate(board), -100_000)

    def test_search_returns_a_legal_move(self):
        board = chess.Board()
        result = Searcher().search(board, depth=1)
        self.assertTrue(result.pv)
        self.assertIn(result.pv[0], board.legal_moves)

    def test_en_passant_is_legal_and_recognized(self):
        board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")
        move = chess.Move.from_uci("e5d6")
        self.assertIn(move, board.legal_moves)
        self.assertTrue(board.is_en_passant(move))


if __name__ == "__main__":
    unittest.main()
