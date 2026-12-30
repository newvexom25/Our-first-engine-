"""Calculation-first chess engine.

The evaluator uses terminal outcomes and material only. The branch layer keeps
up to 20 reply continuations for every legal root move; it does not prune a
root move because of its immediate material result.
"""
from __future__ import annotations

import sys
import time
import threading
from dataclasses import dataclass
from typing import Optional

import chess

MATE = 100_000
MATERIAL = {
    chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 320,
    chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0,
}


def evaluate(board: chess.Board) -> int:
    """Material score from the side-to-move perspective, with rule outcomes."""
    outcome = board.outcome(claim_draw=True)
    if outcome is not None:
        if outcome.winner is None:
            return 0
        return MATE if outcome.winner == board.turn else -MATE
    white = sum(len(board.pieces(pt, chess.WHITE)) * v for pt, v in MATERIAL.items())
    black = sum(len(board.pieces(pt, chess.BLACK)) * v for pt, v in MATERIAL.items())
    score = white - black
    return score if board.turn == chess.WHITE else -score


def move_order_score(board: chess.Board, move: chess.Move) -> int:
    """Ordering hint only; it never decides whether a legal move is searched."""
    score = 0
    if board.is_capture(move):
        victim = chess.PAWN if board.is_en_passant(move) else (
            board.piece_type_at(move.to_square) or chess.PAWN
        )
        attacker = board.piece_type_at(move.from_square) or chess.PAWN
        score += 10_000 + 10 * MATERIAL[victim] - MATERIAL[attacker]
    if move.promotion:
        score += 8_000 + MATERIAL[move.promotion]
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


@dataclass
class Branch:
    score: int
    pv: list[chess.Move]


@dataclass
class RootBranches:
    move: chess.Move
    branches: list[Branch]


class Searcher:
    def __init__(self) -> None:
        self.nodes = 0
        self.stop = False
        self.deadline: Optional[float] = None

    def should_stop(self) -> bool:
        if self.stop:
            return True
        if self.deadline is not None and time.monotonic() >= self.deadline:
            self.stop = True
        return self.stop

    def ordered_moves(self, board: chess.Board) -> list[chess.Move]:
        return sorted(list(board.legal_moves),
                      key=lambda m: move_order_score(board, m), reverse=True)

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
        stand = -MATE if in_check else evaluate(board)
        if not in_check:
            if stand >= beta:
                return beta
            alpha = max(alpha, stand)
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

    def negamax(self, board: chess.Board, depth: int, alpha: int,
                beta: int, ply: int) -> tuple[int, list[chess.Move]]:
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

        best, best_pv = -MATE, []
        for move in self.ordered_moves(board):
            board.push(move)
            score, child = self.negamax(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()
            score = -score
            if score > best:
                best, best_pv = score, [move] + child
            alpha = max(alpha, score)
            if alpha >= beta or self.should_stop():
                break
        return best, best_pv

    def root_branches(self, board: chess.Board, depth: int,
                      width: int = 20) -> list[RootBranches]:
        """Keep up to width reply lines separately beneath every legal root move.

        Every legal root move is retained. For each, all legal opponent replies
        are evaluated and the strongest width are kept, plus tactical replies
        (checks, captures, promotions) if they would otherwise be omitted.
        Deeper continuation is searched with negamax.
        """
        roots: list[RootBranches] = []
        for root in self.ordered_moves(board):
            if self.should_stop():
                break
            board.push(root)
            replies = self.ordered_moves(board)
            candidates: list[tuple[int, list[chess.Move], bool]] = []
            if not replies:
                terminal = evaluate(board)
                candidates.append((-terminal, [root], False))
            else:
                for reply in replies:
                    if self.should_stop():
                        break
                    tactical = board.is_capture(reply) or reply.promotion
                    board.push(reply)
                    child_score, child_pv = self.negamax(
                        board, max(0, depth - 2), -MATE, MATE, 2
                    )
                    board.pop()
                    candidates.append((child_score, [root, reply] + child_pv, tactical))
            board.pop()
            candidates.sort(key=lambda x: x[0])  # opponent chooses the worst line for the root player
            kept = candidates[:max(1, width)]
            # Tactical diversity reserve: don't lose every forcing line merely
            # because a shallow material score ranks it below quiet replies.
            for item in candidates:
                if item[2] and item not in kept:
                    if len(kept) < width:
                        kept.append(item)
                    elif width > 1:
                        kept[-1] = item
            kept.sort(key=lambda x: x[0])
            roots.append(RootBranches(root, [Branch(s, pv) for s, pv, _ in kept]))
        return roots

    def search(self, board: chess.Board, depth: int,
               movetime_ms: Optional[int] = None) -> SearchResult:
        self.nodes, self.stop = 0, False
        self.deadline = time.monotonic() + movetime_ms / 1000 if movetime_ms else None
        roots = self.root_branches(board, max(2, depth), width=20)
        if not roots or not roots[0].branches:
            return SearchResult(evaluate(board), [], self.nodes)
        best = max(roots, key=lambda r: r.branches[0].score)
        return SearchResult(best.branches[0].score, best.branches[0].pv, self.nodes)


class UCIEngine:
    def __init__(self) -> None:
        self.board = chess.Board()
        self.searcher = Searcher()
        self.multipv = 1
        self.search_thread: Optional[threading.Thread] = None

    def send(self, message: str) -> None:
        print(message, flush=True)

    def set_position(self, tokens: list[str]) -> None:
        if not tokens:
            return
        if tokens[0] == "startpos":
            board, rest = chess.Board(), tokens[1:]
        elif tokens[0] == "fen":
            try:
                marker = tokens.index("moves")
                fen, rest = " ".join(tokens[1:marker]), tokens[marker + 1:]
            except ValueError:
                fen, rest = " ".join(tokens[1:]), []
            board = chess.Board(fen)
        else:
            raise ValueError("position must use startpos or fen")
        for token in rest:
            move = board.parse_uci(token)
            if move not in board.legal_moves:
                raise ValueError(f"illegal move in position: {token}")
            board.push(move)
        self.board = board

    def finish_search(self) -> None:
        if self.search_thread is not None and self.search_thread.is_alive():
            self.searcher.stop = True
            self.search_thread.join()
        self.search_thread = None

    def go(self, tokens: list[str]) -> None:
        self.finish_search()
        depth, movetime = 4, None
        if "depth" in tokens:
            try:
                depth = max(2, min(12, int(tokens[tokens.index("depth") + 1])))
            except (ValueError, IndexError):
                pass
        if "movetime" in tokens:
            try:
                movetime = max(1, int(tokens[tokens.index("movetime") + 1]))
            except (ValueError, IndexError):
                pass
        self.searcher.nodes, self.searcher.stop = 0, False
        self.searcher.deadline = time.monotonic() + movetime / 1000 if movetime else None
        board = self.board.copy()

        def worker() -> None:
            roots = self.searcher.root_branches(board, depth, width=20)
            roots = [r for r in roots if r.branches]
            if not roots:
                self.send("bestmove 0000")
                return
            roots.sort(key=lambda r: r.branches[0].score, reverse=True)
            for rank, root in enumerate(roots[:self.multipv], 1):
                branch = root.branches[0]
                pv = " ".join(m.uci() for m in branch.pv)
                score = branch.score
                if abs(score) >= MATE - 1000:
                    mate_moves = max(1, (MATE - abs(score) + 1) // 2)
                    score_text = f"score mate {mate_moves if score > 0 else -mate_moves}"
                else:
                    score_text = f"score cp {score}"
                self.send(f"info depth {depth} multipv {rank} nodes {self.searcher.nodes} {score_text} pv {pv}")
            self.send(f"bestmove {roots[0].move.uci()}")

        self.search_thread = threading.Thread(target=worker, daemon=True)
        self.search_thread.start()

    def loop(self) -> None:
        for raw in sys.stdin:
            parts = raw.strip().split()
            if not parts:
                continue
            command, args = parts[0], parts[1:]
            try:
                if command == "uci":
                    self.send("id name Our First Calculation Engine")
                    self.send("id author newvexom25")
                    self.send("option name MultiPV type spin default 1 min 1 max 20")
                    self.send("uciok")
                elif command == "isready":
                    self.send("readyok")
                elif command == "ucinewgame":
                    self.finish_search()
                    self.board, self.searcher = chess.Board(), Searcher()
                elif command == "setoption" and "name" in args and "value" in args:
                    ni, vi = args.index("name"), args.index("value")
                    if " ".join(args[ni + 1:vi]).lower() == "multipv":
                        self.multipv = max(1, min(20, int(args[vi + 1])))
                elif command == "position":
                    self.finish_search()
                    self.set_position(args)
                elif command == "go":
                    self.go(args)
                elif command == "stop":
                    self.finish_search()
                elif command == "quit":
                    self.finish_search()
                    break
                elif command == "d":
                    self.send(str(self.board))
            except (ValueError, IndexError) as exc:
                self.send(f"info string command error: {exc}")


if __name__ == "__main__":
    UCIEngine().loop()
