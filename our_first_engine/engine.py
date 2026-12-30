"""Independent calculation-first chess engine.

The search is custom. python-chess supplies legal move generation and rule
adjudication; evaluation is restricted to terminal outcomes and material.
"""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional

import chess

MATE = 100_000
MAX_QUIESCENCE_PLY = 12
MATERIAL = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 320,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

Candidate = tuple[int, list[chess.Move], bool]


def evaluate(board: chess.Board) -> int:
    """Return a terminal/material score from the side-to-move perspective."""
    outcome = board.outcome(claim_draw=True)
    if outcome is not None:
        if outcome.winner is None:
            return 0
        return MATE if outcome.winner == board.turn else -MATE

    white = sum(len(board.pieces(pt, chess.WHITE)) * value
                for pt, value in MATERIAL.items())
    black = sum(len(board.pieces(pt, chess.BLACK)) * value
                for pt, value in MATERIAL.items())
    score = white - black
    return score if board.turn == chess.WHITE else -score


def move_order_score(board: chess.Board, move: chess.Move) -> int:
    """Ordering hint only; no legal move is removed by this score."""
    score = 0
    if board.is_capture(move):
        victim_type = chess.PAWN if board.is_en_passant(move) else (
            board.piece_type_at(move.to_square) or chess.PAWN
        )
        attacker_type = board.piece_type_at(move.from_square) or chess.PAWN
        score += 10_000 + 10 * MATERIAL[victim_type] - MATERIAL[attacker_type]
    if move.promotion:
        score += 8_000 + MATERIAL[move.promotion]
    board.push(move)
    if board.is_check():
        score += 2_000
    board.pop()
    return score


def select_reply_branches(candidates: list[Candidate], width: int) -> list[Candidate]:
    """Keep strongest opposing replies, reserving forcing tactical lines.

    Scores are from the root player's perspective, so the opponent's strongest
    reply is the lowest score. Tactical replies are checks, captures, or
    promotions. The reserve never grows the set beyond the requested width.
    """
    if width <= 0 or not candidates:
        return []
    ranked = sorted(candidates, key=lambda item: item[0])
    kept = list(ranked[:width])
    for tactical in (item for item in ranked if item[2] and item not in kept):
        replace_at = next(
            (index for index in range(len(kept) - 1, -1, -1)
             if not kept[index][2]),
            None,
        )
        if replace_at is None:
            break
        kept[replace_at] = tactical
    return sorted(kept, key=lambda item: item[0])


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
        return sorted(
            list(board.legal_moves),
            key=lambda move: move_order_score(board, move),
            reverse=True,
        )

    def quiescence(
        self,
        board: chess.Board,
        alpha: int,
        beta: int,
        ply: int,
        qply: int = 0,
    ) -> int:
        self.nodes += 1
        if self.should_stop():
            return evaluate(board)

        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            if outcome.winner is None:
                return 0
            return MATE - ply if outcome.winner == board.turn else -MATE + ply

        if qply >= MAX_QUIESCENCE_PLY:
            return evaluate(board)

        in_check = board.is_check()
        stand_pat = -MATE if in_check else evaluate(board)
        if not in_check:
            if stand_pat >= beta:
                return beta
            alpha = max(alpha, stand_pat)

        moves = self.ordered_moves(board)
        if not in_check:
            moves = [
                move for move in moves
                if board.is_capture(move) or move.promotion
            ]

        for move in moves:
            board.push(move)
            score = -self.quiescence(
                board, -beta, -alpha, ply + 1, qply + 1
            )
            board.pop()
            if self.should_stop():
                return alpha
            if score >= beta:
                return beta
            alpha = max(alpha, score)
        return alpha

    def negamax(
        self,
        board: chess.Board,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
    ) -> tuple[int, list[chess.Move]]:
        self.nodes += 1
        if self.should_stop():
            return evaluate(board), []

        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            if outcome.winner is None:
                return 0, []
            return (
                MATE - ply if outcome.winner == board.turn else -MATE + ply,
                [],
            )

        if depth <= 0:
            return self.quiescence(board, alpha, beta, ply), []

        best_score = -MATE
        best_pv: list[chess.Move] = []
        for move in self.ordered_moves(board):
            board.push(move)
            child_score, child_pv = self.negamax(
                board, depth - 1, -beta, -alpha, ply + 1
            )
            board.pop()
            score = -child_score
            if score > best_score:
                best_score = score
                best_pv = [move] + child_pv
            alpha = max(alpha, score)
            if alpha >= beta or self.should_stop():
                break
        return best_score, best_pv

    def root_branches(
        self,
        board: chess.Board,
        depth: int,
        width: int = 20,
    ) -> list[RootBranches]:
        """Calculate a separate set of up to width replies for every root move.

        Every legal root move is attempted, including material-losing moves.
        For each root move, each legal opponent reply is searched, then the
        opponent's strongest reply lines are retained. Incomplete root sets
        are discarded if a time/stop limit interrupts their calculation.
        """
        roots: list[RootBranches] = []
        if depth <= 1:
            # A genuine one-ply UCI search: evaluate every legal root move
            # from the opponent-to-move position, then convert to root POV.
            for root_move in self.ordered_moves(board):
                if self.should_stop():
                    break
                board.push(root_move)
                score = -evaluate(board)
                board.pop()
                roots.append(RootBranches(root_move, [Branch(score, [root_move])]))
            return roots

        for root_move in self.ordered_moves(board):
            if self.should_stop():
                break

            board.push(root_move)
            replies = self.ordered_moves(board)
            candidates: list[Candidate] = []
            complete = True

            if not replies:
                terminal_score = evaluate(board)
                candidates.append((-terminal_score, [root_move], False))
            else:
                for reply in replies:
                    if self.should_stop():
                        complete = False
                        break
                    tactical = (
                        board.is_capture(reply)
                        or reply.promotion
                        or board.gives_check(reply)
                    )
                    board.push(reply)
                    child_score, child_pv = self.negamax(
                        board, max(0, depth - 2), -MATE, MATE, 2
                    )
                    board.pop()
                    if self.should_stop():
                        complete = False
                        break
                    candidates.append(
                        (child_score, [root_move, reply] + child_pv, tactical)
                    )

            board.pop()
            if not complete:
                break

            selected = select_reply_branches(candidates, width)
            roots.append(
                RootBranches(
                    root_move,
                    [Branch(score, pv) for score, pv, _ in selected],
                )
            )
        return roots

    def search(
        self,
        board: chess.Board,
        depth: int,
        movetime_ms: Optional[int] = None,
    ) -> SearchResult:
        self.nodes = 0
        self.stop = False
        self.deadline = (
            time.monotonic() + movetime_ms / 1000
            if movetime_ms is not None else None
        )
        roots = self.root_branches(board, max(1, depth), width=20)
        valid_roots = [root for root in roots if root.branches]
        if not valid_roots:
            fallback = next(iter(board.legal_moves), None)
            return SearchResult(
                evaluate(board),
                [fallback] if fallback is not None else [],
                self.nodes,
            )
        best = max(valid_roots, key=lambda root: root.branches[0].score)
        branch = best.branches[0]
        return SearchResult(branch.score, branch.pv, self.nodes)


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
            raise ValueError("missing position")
        if tokens[0] == "startpos":
            board, rest = chess.Board(), tokens[1:]
        elif tokens[0] == "fen":
            try:
                moves_at = tokens.index("moves")
                fen = " ".join(tokens[1:moves_at])
                rest = tokens[moves_at + 1:]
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
        thread = self.search_thread
        if thread is not None and thread.is_alive():
            self.searcher.stop = True
            thread.join()
        self.search_thread = None

    @staticmethod
    def _go_integer(tokens: list[str], name: str) -> Optional[int]:
        """Read an integer-valued UCI go parameter, if present and valid."""
        try:
            index = tokens.index(name)
            value = int(tokens[index + 1])
        except (ValueError, IndexError):
            return None
        return max(0, value)

    def parse_go_limits(
        self, tokens: list[str], board: Optional[chess.Board] = None
    ) -> tuple[int, Optional[int]]:
        """Return (depth, movetime_ms) from common UCI go limits.

        Explicit movetime takes precedence. Otherwise, use the clock belonging
        to the side to move, reserving a small safety margin and allocating a
        share of the remaining time plus most of the increment.
        """
        depth_value = self._go_integer(tokens, "depth")
        depth = max(1, min(12, depth_value)) if depth_value is not None else 4

        if "infinite" in tokens:
            return 12, None

        movetime = self._go_integer(tokens, "movetime")
        if movetime is not None:
            return depth, max(1, movetime)

        position = board or self.board
        clock_name = "wtime" if position.turn == chess.WHITE else "btime"
        increment_name = "winc" if position.turn == chess.WHITE else "binc"
        remaining = self._go_integer(tokens, clock_name)
        if remaining is None:
            return depth, None

        increment = self._go_integer(tokens, increment_name) or 0
        moves_to_go = self._go_integer(tokens, "movestogo") or 30
        moves_to_go = max(1, moves_to_go)

        # Keep time in reserve for communication and the next move.
        reserve = max(20, remaining // 20)
        usable = max(1, remaining - reserve)
        allocation = usable // moves_to_go + (increment * 4 // 5)
        return depth, max(1, min(usable, allocation))

    def go(self, tokens: list[str]) -> None:
        self.finish_search()
        depth, movetime = self.parse_go_limits(tokens, self.board)

        self.searcher.nodes = 0
        self.searcher.stop = False
        self.searcher.deadline = (
            time.monotonic() + movetime / 1000 if movetime is not None else None
        )
        board = self.board.copy()
        fallback = next(iter(board.legal_moves), None)

        def worker() -> None:
            expected_roots = board.legal_moves.count()
            completed_roots: list[RootBranches] = []
            completed_depth = 0

            # Iterative deepening preserves the last fully completed result.
            # If stop/time expires during a deeper pass, the partial pass is
            # discarded rather than replacing a valid earlier answer.
            for current_depth in range(1, depth + 1):
                roots = self.searcher.root_branches(board, current_depth, width=20)
                if self.searcher.should_stop() or len(roots) != expected_roots:
                    break
                valid = [root for root in roots if root.branches]
                if not valid:
                    break
                completed_roots = valid
                completed_depth = current_depth
                completed_roots.sort(
                    key=lambda root: root.branches[0].score,
                    reverse=True,
                )
                for rank, root in enumerate(completed_roots[:self.multipv], 1):
                    branch = root.branches[0]
                    pv_text = " ".join(move.uci() for move in branch.pv)
                    score = branch.score
                    if abs(score) >= MATE - 1000:
                        mate_moves = max(1, (MATE - abs(score) + 1) // 2)
                        score_text = f"score mate {mate_moves if score > 0 else -mate_moves}"
                    else:
                        score_text = f"score cp {score}"
                    self.send(
                        f"info depth {completed_depth} multipv {rank} "
                        f"nodes {self.searcher.nodes} {score_text} pv {pv_text}"
                    )

            if not completed_roots:
                self.send(f"bestmove {fallback.uci()}" if fallback else "bestmove 0000")
                return
            self.send(f"bestmove {completed_roots[0].move.uci()}")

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
                    self.board = chess.Board()
                    self.searcher = Searcher()
                elif command == "setoption" and "name" in args and "value" in args:
                    name_at, value_at = args.index("name"), args.index("value")
                    name = " ".join(args[name_at + 1:value_at])
                    value = args[value_at + 1]
                    if name.lower() == "multipv":
                        self.multipv = max(1, min(20, int(value)))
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


def main() -> None:
    UCIEngine().loop()


if __name__ == "__main__":
    main()
