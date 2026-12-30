# Our First Engine

An independent, calculation-first chess engine with a UCI interface. This repository is separate from OpenChess; no OpenChess files or workflows are changed.

## Design principles

- Legal move generation and official chess-rule handling use the established `python-chess` rules library.
- The engine's search is custom: it calculates concrete move continuations using negamax, alpha-beta search, and quiescence.
- No neural network, learned evaluation, or opening book.
- Terminal outcomes and material balance are the current scoring basis. No positional/strategic score is added.
- A legal root move is not discarded because it immediately loses material. Each legal root move gets its own reply-branch set.
- The branch layer keeps up to 20 opponent reply continuations beneath each legal root move and reserves forcing tactical replies (captures and promotions) where possible.
- UCI supports position setup, search depth/time limits, MultiPV, and asynchronous stop handling.

## Current implementation stage

**Search prototype — not a finished or strength-validated engine.** The 20-branch layer currently means up to 20 reply continuations for every legal first move, with deeper lines searched using negamax. It is not yet a full-width 20-branch tree at every ply. The branch policy and performance need further measurement and refinement.

The engine can calculate material consequences and forced terminal outcomes. Without positional evaluation, it cannot reliably rank every quiet position where no forced result is found; material is the transparent fallback in those positions.

## Run

Requires Python 3.10+.

```bash
python -m pip install -r requirements.txt
python -m src.engine
```

The engine communicates over UCI on standard input/output. It is currently a Python program, not a packaged standalone executable.

## Tests

```bash
python -m unittest discover -s tests -v
```

GitHub Actions runs the test suite on pushes and pull requests to `main`.
