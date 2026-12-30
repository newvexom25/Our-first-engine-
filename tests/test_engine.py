import unittest
from unittest.mock import Mock

import chess

from our_first_engine.engine import Searcher, UCIEngine, evaluate, select_reply_branches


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

    def test_stalemate_is_a_draw(self):
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        self.assertTrue(board.is_stalemate())
        self.assertEqual(evaluate(board), 0)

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

    def test_each_legal_root_move_gets_up_to_twenty_reply_branches(self):
        board = chess.Board()
        roots = Searcher().root_branches(board, depth=2, width=20)
        self.assertEqual({root.move for root in roots}, set(board.legal_moves))
        self.assertTrue(all(len(root.branches) == 20 for root in roots))

    def test_every_move_in_each_branch_is_legal_in_sequence(self):
        board = chess.Board()
        roots = Searcher().root_branches(board, depth=3, width=20)
        for root in roots:
            for branch in root.branches:
                position = board.copy()
                for move in branch.pv:
                    self.assertIn(move, position.legal_moves)
                    position.push(move)

    def test_reply_branches_are_ranked_for_opponent_choice(self):
        board = chess.Board()
        roots = Searcher().root_branches(board, depth=2, width=20)
        for root in roots:
            scores = [branch.score for branch in root.branches]
            self.assertEqual(scores, sorted(scores))

    def test_tactical_reply_is_reserved_when_outside_top_twenty(self):
        quiet = [(score, [chess.Move.null()], False) for score in range(20)]
        forcing = (50, [chess.Move.null()], True)
        selected = select_reply_branches(quiet + [forcing], width=20)
        self.assertEqual(len(selected), 20)
        self.assertIn(forcing, selected)

    def test_search_does_not_mutate_input_board(self):
        board = chess.Board()
        before = board.fen()
        Searcher().search(board, depth=2)
        self.assertEqual(board.fen(), before)


class UCIEngineTests(unittest.TestCase):
    def test_position_command_applies_legal_moves(self):
        engine = UCIEngine()
        engine.set_position(["startpos", "moves", "e2e4", "e7e5"])
        self.assertEqual(engine.board.ply(), 2)

    def test_position_command_rejects_illegal_moves(self):
        engine = UCIEngine()
        with self.assertRaises(ValueError):
            engine.set_position(["startpos", "moves", "e2e5"])

    def test_go_clock_allocation_uses_side_to_move_clock_and_increment(self):
        engine = UCIEngine()
        depth, movetime = engine.parse_go_limits(
            ["wtime", "60000", "btime", "30000", "winc", "1000",
             "binc", "500", "movestogo", "30"]
        )
        self.assertEqual(depth, 4)
        self.assertEqual(movetime, 2700)

        engine.board.turn = chess.BLACK
        _, black_time = engine.parse_go_limits(
            ["wtime", "60000", "btime", "30000", "winc", "1000",
             "binc", "500", "movestogo", "10"]
        )
        self.assertEqual(black_time, 3250)

    def test_go_movetime_overrides_clock_allocation(self):
        engine = UCIEngine()
        _, movetime = engine.parse_go_limits(
            ["wtime", "60000", "winc", "1000", "movetime", "125"]
        )
        self.assertEqual(movetime, 125)

    def test_go_depth_one_is_preserved(self):
        engine = UCIEngine()
        depth, movetime = engine.parse_go_limits(["depth", "1"])
        self.assertEqual(depth, 1)
        self.assertIsNone(movetime)

    def test_depth_one_search_returns_legal_move(self):
        engine = UCIEngine()
        messages = []
        engine.send = messages.append
        engine.go(["depth", "1"])
        thread = engine.search_thread
        self.assertIsNotNone(thread)
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive(), "depth-1 search did not finish")
        self.assertTrue(any(line.startswith("info depth 1 ") for line in messages))
        best_lines = [line for line in messages if line.startswith("bestmove ")]
        self.assertEqual(len(best_lines), 1)
        move = chess.Move.from_uci(best_lines[0].split()[1])
        self.assertIn(move, engine.board.legal_moves)

    def test_go_infinite_uses_maximum_search_depth_without_deadline(self):
        engine = UCIEngine()
        depth, movetime = engine.parse_go_limits(["infinite"])
        self.assertEqual(depth, 12)
        self.assertIsNone(movetime)

    def test_go_clock_allocation_keeps_a_positive_budget(self):
        engine = UCIEngine()
        _, movetime = engine.parse_go_limits(["wtime", "0", "winc", "0"])
        self.assertEqual(movetime, 1)

    def test_completed_search_iteration_reports_depth_and_legal_bestmove(self):
        engine = UCIEngine()
        messages = []
        engine.send = messages.append
        engine.go(["depth", "2"])
        thread = engine.search_thread
        self.assertIsNotNone(thread)
        thread.join(timeout=10)
        self.assertFalse(thread.is_alive(), "depth-2 search did not finish")
        self.assertTrue(any(line.startswith("info depth 2 ") for line in messages))
        best_lines = [line for line in messages if line.startswith("bestmove ")]
        self.assertEqual(len(best_lines), 1)
        move = chess.Move.from_uci(best_lines[0].split()[1])
        self.assertIn(move, engine.board.legal_moves)

    def test_timed_search_always_returns_a_legal_fallback_move(self):
        engine = UCIEngine()
        messages = []
        engine.send = messages.append
        start = chess.Board()
        engine.go(["movetime", "1"])
        thread = engine.search_thread
        self.assertIsNotNone(thread)
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive(), "search did not respect its time limit")
        best_lines = [line for line in messages if line.startswith("bestmove ")]
        self.assertEqual(len(best_lines), 1)
        move = chess.Move.from_uci(best_lines[0].split()[1])
        self.assertIn(move, start.legal_moves)

    def test_checkmated_position_returns_uci_null_move(self):
        engine = UCIEngine()
        engine.board = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
        messages = []
        engine.send = messages.append
        engine.go(["depth", "2"])
        thread = engine.search_thread
        self.assertIsNotNone(thread)
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertIn("bestmove 0000", messages)


if __name__ == "__main__":
    unittest.main()
