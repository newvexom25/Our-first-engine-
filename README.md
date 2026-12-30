# Our First Engine

An independent, calculation-first chess engine with a UCI interface. This repository is separate from OpenChess; its source code, branches, and workflows are not modified as part of this project.

## Design principles

- Legal move generation, move validation, and official chess-rule adjudication use the established `python-chess` rules library.
- The search algorithm is custom: it calculates move consequences using negamax, alpha-beta search, and quiescence.
- No neural network, learned evaluation, or opening book.
- The current evaluator uses terminal outcomes and material balance only. It does not add positional or strategic scores.
- Every legal first move is considered, including sacrifices and moves with an immediate material loss.
- Beneath each first move, the search retains up to 20 of the opponent's strongest reply lines. Checks, captures, and promotions receive tactical-preservation priority.
- UCI supports engine identification, position setup, depth and movetime limits, side-to-move clock allocation (`wtime`/`btime`, increments, and `movestogo`), MultiPV, stopping, and quitting. Searches use iterative deepening from depth 2 to the requested depth, retaining the last fully completed iteration if a deeper pass is interrupted. `go infinite` currently uses a depth-12 ceiling and can be stopped; it is not yet an unbounded iterative-deepening search.

## Important search limitation

The current 20-branch implementation creates up to 20 reply continuations for each legal first move. Each retained reply is then continued with a principal-variation search. It is **not yet a tree that retains 20 continuations at every later ply**. This distinction matters: the engine is still a prototype, not a completed full-width 20-branch calculator.

Without positional evaluation, the engine cannot reliably rank every quiet position when no forced terminal result appears in the searched lines. Material balance is the transparent fallback. Search strength and tactical reliability have not yet been independently measured.

## Install and run

Requires Python 3.10 or newer.

```bash
python -m pip install .
our-first-engine
```

Alternatively, run directly from the repository:

```bash
python -m pip install -r requirements.txt
python -m our_first_engine.engine
```

The program communicates through UCI on standard input/output. The CI workflow is configured to create standalone desktop executables after the tests pass:
- Windows: `our-first-engine.exe`
- Linux: `our-first-engine`
- macOS: `our-first-engine`

Each executable is built on its matching operating-system runner and uploaded as a separate GitHub Actions artifact. In a UCI-compatible chess GUI, select the executable as an external UCI engine. The current workflow builds for each runner's default architecture; additional architecture targets may be needed for specific devices.

These desktop executables are not Android binaries. Android needs a separate ARM64 build and a host app that can launch a native process. OpenChess's current browser-worker engine importer cannot directly launch this Python UCI process.

## Test

```bash
python -m unittest discover -s tests -v
```

GitHub Actions runs the test suite. Only after the test job succeeds does that workflow build and upload a source archive and Python wheel as downloadable artifacts.
