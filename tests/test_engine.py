import unittest

import chess

from src.engine import Searcher, evaluate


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
        result = Searcher().search(board, depth=2)
        self.assertTrue(result.pv)
        self.assertIn(result.pv[0], board.legal_moves)

    def test_en_passant_is_legal_and_recognized(self):
        board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")
        move = chess.Move.from_uci("e5d6")
        self.assertIn(move, board.legal_moves)
        self.assertTrue(board.is_en_passant(move))

    def test_castling_is_generated_when_legal(self):
        board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        self.assertIn(chess.Move.from_uci("e1g1"), board.legal_moves)
        self.assertIn(chess.Move.from_uci("e1c1"), board.legal_moves)

    def test_promotion_moves_are_generated(self):
        board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
        promotions = [m for m in board.legal_moves if m.from_square == chess.A7]
        self.assertEqual(len(promotions), 4)

    def test_each_legal_root_move_gets_its_own_reply_branch_set(self):
        board = chess.Board()
        searcher = Searcher()
        roots = searcher.root_branches(board, depth=2, width=20)
        self.assertEqual({r.move for r in roots}, set(board.legal_moves))
        self.assertTrue(all(1 <= len(r.branches) <= 20 for r in roots))
        for root in roots:
            for branch in root.branches:
                self.assertEqual(branch.pv[0], root.move)
                if len(branch.pv) > 1:
                    after_root = board.copy()
                    after_root.push(root.move)
                    self.assertIn(branch.pv[1], after_root.legal_moves)

    def test_search_does_not_mutate_input_board(self):
        board = chess.Board()
        before = board.fen()
        Searcher().search(board, depth=2)
        self.assertEqual(board.fen(), before)


if __name__ == "__main__":
    unittest.main()
