# Our First Engine

A calculation-first chess engine. The project is independent from OpenChess and is designed to expose a UCI interface for possible future integration.

## Design principles

- Complete legal chess rules are provided by the well-tested `python-chess` rules library.
- Search is based on explicit move consequences, terminal results, and material balance.
- No neural network, learned evaluation, or opening book.
- Keep up to 20 candidate root moves for analysis; tactical moves are not removed merely because their immediate material balance is unfavorable.
- UCI-compatible interface for chess GUIs.

## Current status

**Foundation in progress.** The first milestone is a working legal-move/search core with tests. Deep search strength and the 20-branch policy will be developed and measured in later milestones.

## Run

Requires Python 3.10+.

```bash
python -m pip install -r requirements.txt
python -m src.engine
```

The engine speaks UCI on standard input/output. In a compatible GUI, select the engine's Python entry point (or package it as an executable later).

## Evaluation limitation

A search that refuses all positional evaluation cannot always distinguish quiet positions when no forced result is found. In those cases this engine uses material as a transparent fallback. Search depth and tactical coverage determine how often concrete outcomes can be established.
