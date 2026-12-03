# Nonogram Solver

A deterministic nonogram solver written in TypeScript (Node 22, standard
library only). It reads every puzzle in a set and writes one solution grid
per puzzle.

## How it works

1. **Exact line solving** — each row/column is solved by a forward/backward
   dynamic program over the block placements, fixing every cell all
   consistent placements agree on.
2. **Propagation** — line solving is repeated to a fixed point over dirty
   rows and columns.
3. **Probing** — at the root, unknown cells are tried both ways under
   propagation; a value that contradicts is ruled out, and cells both
   trials agree on are fixed.
4. **Depth-first search** — branches on the first unknown cell of the
   most constrained row/column, filled first, with propagation at every
   node. All budgets are counted in work units (line solves, search
   nodes), never wall-clock time, so two runs produce identical bytes.

## Usage

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` reads `<input>/<id>/puzzle.txt` for each instance id and writes
`<output>/<id>/solution.txt` (`#` filled, `.` empty, one line per row).
