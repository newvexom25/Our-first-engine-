"""Calculation-first chess engine with a UCI command loop.

The evaluator intentionally uses only terminal outcomes and material balance.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass

import chess

MATE = 100_000
MATERIAL = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 320,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}


def evaluate(board: chess.Board) -> int:
    """Return a material-only score from the side-to-move perspective."""
    outcome = board.outcome(claim_draw=True)
    if outcome is not None:
        if outcome.winner is None:
            return 0
        return MATE if outcome.winner == board.turn else -MATE

    white_score = 0
    for piece_type, value in MATERIAL.items():
        white_score += len(board.pieces(piece_type, chess.WHITE)) * value
        white_score -= len(board.pieces(piece_type, chess.BLACK)) * value
    return white_score if board.turn == chess.WHITE else -white_score


def move_order_score(board: chess.Board, move: chess.Move) -> int:
    """Order forcing moves first without pruning any legal move."""
    score = 0
    if board.is_capture(move):
        victim = board.piece_at(move.to_square)
        if board.is_en_passant(move):
            victim_value = MATERIAL[chess.PAWN]
        else:
            victim_value = MATERIAL.get(victim.piece_type, 0) if victim else 0
        attacker = board.piece_at(move.from_square)
        attacker_value = MATERIAL.get(attacker.piece_type, 0) if attacker else 0
        score += 10_000 + 10 * victim_value - attacker_value
    if move.promotion:
        score += 8_000 + MATERIAL.get(move.promotion, 0)
    board.push(move)
    if board.is_check():
        score += 2_000
    board.pop()
    return score


@dataclass
class SearchResult:
    score: int
    pv: list[chess.Move]
    nodes: int


class Searcher:
    def __init__(self) -> None:
        self.nodes = 0
        self.stop = False
        self.deadline: float | None = None

    def should_stop(self) -> bool:
        if self.stop:
            return True
        if self.deadline is not None and time.monotonic() >= self.deadline:
            self.stop = True
        return self.stop

    def ordered_moves(self, board: chess.Board) -> list[chess.Move]:
        moves = list(board.legal_moves)
        return sorted(moves, key=lambda m: move_order_score(board, m), reverse=True)

    def quiescence(self, board: chess.Board, alpha: int, beta: int, ply: int) -> int:
        self.nodes += 1
        if self.should_stop():
            return evaluate(board)
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            if outcome.winner is None:
                return 0
            return MATE - ply if outcome.winner == board.turn else -MATE + ply

        in_check = board.is_check()
        stand_pat = -MATE if in_check else evaluate(board)
        if not in_check:
            if stand_pat >= beta:
                return beta
            alpha = max(alpha, stand_pat)

        moves = self.ordered_moves(board)
        if not in_check:
            moves = [m for m in moves if board.is_capture(m) or m.promotion]
        for move in moves:
            board.push(move)
            score = -self.quiescence(board, -beta, -alpha, ply + 1)
            board.pop()
            if self.should_stop():
                return alpha
            if score >= beta:
                return beta
            alpha = max(alpha, score)
        return alpha

    def negamax(
        self, board: chess.Board, depth: int, alpha: int, beta: int, ply: int
    ) -> tuple[int, list[chess.Move]]:
        self.nodes += 1
        if self.should_stop():
            return evaluate(board), []
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            if outcome.winner is None:
                return 0, []
            return (MATE - ply if outcome.winner == board.turn else -MATE + ply), []
        if depth <= 0:
            return self.quiescence(board, alpha, beta, ply), []

        best_score = -MATE
        best_pv: list[chess.Move] = []
        for move in self.ordered_moves(board):
            board.push(move)
            score, child_pv = self.negamax(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()
            score = -score
            if score > best_score:
                best_score = score
                best_pv = [move] + child_pv
            alpha = max(alpha, score)
            if alpha >= beta or self.should_stop():
                break
        return best_score, best_pv

    def search(self, board: chess.Board, depth: int, movetime_ms: int | None = None) -> SearchResult:
        self.nodes = 0
        self.stop = False
        self.deadline = time.monotonic() + movetime_ms / 1000 if movetime_ms else None
        score, pv = self.negamax(board, max(1, depth), -MATE, MATE, 0)
        return SearchResult(score, pv, self.nodes)


class UCIEngine:
    def __init__(self) -> None:
        self.board = chess.Board()
        self.searcher = Searcher()
        self.multipv = 1

    def send(self, message: str) -> None:
        print(message, flush=True)

    def set_position(self, tokens: list[str]) -> None:
        if not tokens:
            return
        if tokens[0] == "startpos":
            board = chess.Board()
            rest = tokens[1:]
        elif tokens[0] == "fen":
            try:
                moves_at = tokens.index("moves")
                fen = " ".join(tokens[1:moves_at])
                rest = tokens[moves_at + 1:]
            except ValueError:
                fen = " ".join(tokens[1:])
                rest = []
            board = chess.Board(fen)
        else:
            return
        for token in rest:
            move = board.parse_uci(token)
            board.push(move)
        self.board = board

    def go(self, tokens: list[str]) -> None:
        depth = 4
        movetime = None
        if "depth" in tokens:
            try:
                depth = max(1, min(30, int(tokens[tokens.index("depth") + 1])))
            except (ValueError, IndexError):
                pass
        if "movetime" in tokens:
            try:
                movetime = max(1, int(tokens[tokens.index("movetime") + 1]))
            except (ValueError, IndexError):
                pass

        self.searcher.nodes = 0
        self.searcher.stop = False
        self.searcher.deadline = (
            time.monotonic() + movetime / 1000 if movetime is not None else None
        )
        root_moves = self.searcher.ordered_moves(self.board)
        if not root_moves:
            self.send("bestmove 0000")
            return

        # MultiPV is deliberately capped at 20. Each root move is searched
        # independently so displayed candidate scores use a full window.
        candidates: list[tuple[int, chess.Move, list[chess.Move], int]] = []
        for move in root_moves:
            if self.searcher.should_stop():
                break
            self.board.push(move)
            score, child_pv = self.searcher.negamax(
                self.board, max(0, depth - 1), -MATE, MATE, 1
            )
            self.board.pop()
            candidates.append((-score, move, [move] + child_pv, self.searcher.nodes))
        candidates.sort(key=lambda item: item[0], reverse=True)
        if not candidates:
            self.send("bestmove 0000")
            return

        for rank, (score, move, pv, nodes) in enumerate(candidates[:self.multipv], 1):
            pv_text = " ".join(m.uci() for m in pv)
            self.send(
                f"info depth {depth} multipv {rank} score cp {score} "
                f"nodes {self.searcher.nodes} pv {pv_text}"
            )
        self.send(f"bestmove {candidates[0][1].uci()}")

    def loop(self) -> None:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            command, args = parts[0], parts[1:]
            try:
                if command == "uci":
                    self.send("id name Our First Calculation Engine")
                    self.send("id author newvexom25")
                    self.send('option name MultiPV type spin default 1 min 1 max 20')
                    self.send("uciok")
                elif command == "isready":
                    self.send("readyok")
                elif command == "ucinewgame":
                    self.board = chess.Board()
                    self.searcher = Searcher()
                elif command == "setoption":
                    if "name" in args and "value" in args:
                        name_i, value_i = args.index("name"), args.index("value")
                        name = " ".join(args[name_i + 1:value_i])
                        value = args[value_i + 1]
                        if name.lower() == "multipv":
                            self.multipv = max(1, min(20, int(value)))
                elif command == "position":
                    self.set_position(args)
                elif command == "go":
                    self.go(args)
                elif command == "stop":
                    self.searcher.stop = True
                elif command == "quit":
                    break
                elif command == "d":
                    self.send(str(self.board))
            except (ValueError, IndexError) as exc:
                self.send(f"info string command error: {exc}")


if __name__ == "__main__":
    UCIEngine().loop()
