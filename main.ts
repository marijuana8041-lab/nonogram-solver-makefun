// Nonogram solver: exact line solving by DP (forward/backward feasibility),
// constraint propagation to a fixed point over dirty lines only, probing,
// and depth-first search branching on whole-line placements of the most
// constrained line (falling back to a single balanced cell).
// Fully deterministic: every budget is counted in work units (line solves,
// search nodes), never wall time, and no clock or randomness is read, so
// two runs write identical bytes.
//
// Usage: node main.ts  (reads $MAKEFUN_INPUT_DIR or /input, writes
// $MAKEFUN_OUTPUT_DIR or /output). Node 22, standard library only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budgets (counted, not timed). The per-puzzle line-solve
// budget depends only on the puzzle's size: mid-size puzzles get enough for
// a full probing pass (the 44x43 practice puzzle needs ~70k), while the
// 60-70-side puzzles get a smaller share, since exhaustive search there
// burns the wall budget without coming close to a solution.
const MAX_LINE_SOLVES_MID = 150000;
const MAX_LINE_SOLVES_BIG = 30000;
const BIG_PUZZLE_CELLS = 2500;
const MAX_SEARCH_NODES_PER_PUZZLE = 100000;
const PLACE_CAP = 24; // branch over a line's placements only when at most this many
const PROBE_WORK_CAP = 150000; // line solves a single probe() call may spend
const PROBE_CELLS_PER_PASS = 100000; // effectively uncapped: a pass must cover every unknown cell
const PROBE_MAX_PASSES = 10;
const PROBE_UNKNOWN_GATE = 200; // probe below the root only near the endgame

type Status = 'solved' | 'stuck' | 'contradiction';

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

class Solver {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
  lineSolves = 0;
  nodes = 0;
  budgetHit = false;
  maxLineSolves: number;
  maxL: number;
  maxK: number;
  // Reused scratch, sized for the largest line in this puzzle.
  eb: Int32Array;
  fb: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  fwdCount: Int32Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  probeWork = 0;

  constructor(p: Puzzle) {
    this.W = p.width;
    this.H = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.maxLineSolves = p.width * p.height <= BIG_PUZZLE_CELLS ? MAX_LINE_SOLVES_MID : MAX_LINE_SOLVES_BIG;
    this.maxL = Math.max(p.width, p.height);
    let mk = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > mk) mk = c.length;
    this.maxK = mk;
    const L = this.maxL;
    this.eb = new Int32Array(L + 1);
    this.fb = new Int32Array(L + 1);
    this.fwd = new Uint8Array((mk + 1) * (L + 1));
    this.bwd = new Uint8Array((mk + 1) * (L + 2));
    this.canEmpty = new Uint8Array(L);
    this.fillMark = new Int32Array(L + 1);
    this.fwdCount = new Int32Array((mk + 1) * (L + 1));
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
  }

  /**
   * Solve one line exactly: via forward/backward DP over the block
   * placements, write into `out` the value every consistent arrangement
   * agrees on (UNKNOWN where they disagree). False when none fits.
   * Leaves the fwd/bwd feasibility tables in scratch for the placement
   * enumerator to reuse.
   */
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const eb = this.eb;
    const fb = this.fb;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const canEmpty = this.canEmpty;
    const fillMark = this.fillMark;
    eb[0] = 0;
    fb[0] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
    }
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) fwd[i] = fb[i] === 0 ? 1 : 0;
    // Boundary cells the DP never writes: no block fits in an empty prefix/suffix.
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && eb[i] - eb[s] === 0) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    const W2 = L + 2;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fb[L] - fb[i] === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && eb[e] - eb[i] === 0) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    for (let c = 0; c < L; c++) {
      canEmpty[c] = 0;
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    for (let i = 0; i <= L; i++) fillMark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (eb[s + len] - eb[s] !== 0) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]!++;
        fillMark[e]!--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c]!;
      const canFill = run > 0;
      const canBeEmpty = canEmpty[c] === 1;
      if (!canFill && !canBeEmpty) return false;
      out[c] = canFill && canBeEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
    }
    return true;
  }

  /** Propagate line solving to a fixed point, in place. Only dirty lines are solved. */
  propagate(grid: Int8Array, dirtyRows?: Uint8Array, dirtyCols?: Uint8Array): Status {
    const { W, H } = this;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    const { rowBuf, rowOut, colBuf, colOut } = this;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          rowBuf[x] = grid[y * W + x];
          if (rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.lineSolves > this.maxLineSolves) {
          this.budgetHit = true;
          return 'stuck';
        }
        if (!this.solveLine(rowBuf, this.rows[y]!, rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (rowOut[x] !== rowBuf[x]) {
            grid[y * W + x] = rowOut[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          colBuf[y] = grid[y * W + x];
          if (colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.lineSolves > this.maxLineSolves) {
          this.budgetHit = true;
          return 'stuck';
        }
        if (!this.solveLine(colBuf, this.cols[x]!, colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (colOut[y] !== colBuf[y]) {
            grid[y * W + x] = colOut[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array): boolean {
    const { W, H } = this;
    for (let y = 0; y < H; y++) {
      if (!this.lineMatches(grid, y * W, 1, W, this.rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!this.lineMatches(grid, x, W, H, this.cols[x]!)) return false;
    }
    return true;
  }

  private lineMatches(grid: Int8Array, start: number, step: number, len: number, clue: number[]): boolean {
    let bi = 0;
    let run = 0;
    for (let i = 0; i < len; i++) {
      if (grid[start + i * step] === FILLED) run++;
      else if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
    if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
    }
    return bi === clue.length;
  }

  countUnknowns(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  /** Count consistent placements of a line, capped at cap+1. */
  countPlacements(line: Int8Array, clue: number[], cap: number): number {
    const L = line.length;
    const k = clue.length;
    const eb = this.eb;
    const fb = this.fb;
    const fc = this.fwdCount;
    eb[0] = 0;
    fb[0] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
    }
    const W1 = L + 1;
    const lim = cap + 1;
    for (let i = 0; i <= L; i++) fc[i] = fb[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) fc[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = fc[base + i - 1]! > 0 && line[i - 1] !== FILLED ? fc[base + i - 1]! : 0;
        const s = i - len;
        if (s >= 0 && eb[i] - eb[s] === 0) {
          if (j === 1) v += fc[s]!;
          else if (s >= 1 && line[s - 1] !== FILLED) v += fc[prev + s - 1]!;
        }
        fc[base + i] = v > lim ? lim : v;
      }
    }
    return fc[k * W1 + L]!;
  }

  /**
   * For each unknown cell of a line, how many consistent placements leave it
   * empty, from capped forward/backward placement counts. Returns
   * { total, emptyCounts }, or null when the line has no consistent
   * placement. Counts are capped, so ratios are approximate for huge counts.
   */
  lineFillRatios(line: Int8Array, clue: number[]): { total: number; emptyCounts: Float64Array } | null {
    const L = line.length;
    const k = clue.length;
    const CAP = 1e9;
    const W1 = L + 1;
    const eb = this.eb;
    const fb = this.fb;
    eb[0] = 0;
    fb[0] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
    }
    const fc = new Float64Array((k + 1) * W1);
    const bc = new Float64Array((k + 1) * W1);
    for (let i = 0; i <= L; i++) fc[i] = fb[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) fc[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = fc[base + i - 1]! > 0 && line[i - 1] !== FILLED ? fc[base + i - 1]! : 0;
        const s = i - len;
        if (s >= 0 && eb[i] - eb[s] === 0) {
          if (j === 1) v += fc[s]!;
          else if (s >= 1 && line[s - 1] !== FILLED) v += fc[prev + s - 1]!;
        }
        fc[base + i] = v > CAP ? CAP : v;
      }
    }
    const total = fc[k * W1 + L]!;
    if (total === 0) return null;
    for (let i = 0; i <= L; i++) bc[k * W1 + i] = fb[L] - fb[i] === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) bc[j * W1 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W1;
      const next = (j + 1) * W1;
      for (let i = L - 1; i >= 0; i--) {
        let v = line[i] !== FILLED && bc[base + i + 1]! > 0 ? bc[base + i + 1]! : 0;
        const e = i + len;
        if (e <= L && eb[e] - eb[i] === 0) {
          if (j === k - 1) v += bc[k * W1 + e]!;
          else if (e < L && line[e] !== FILLED) v += bc[next + e + 1]!;
        }
        bc[base + i] = v > CAP ? CAP : v;
      }
    }
    const emptyCounts = new Float64Array(L);
    for (let c = 0; c < L; c++) {
      if (line[c] !== UNKNOWN) continue;
      let e = 0;
      for (let j = 0; j <= k; j++) {
        e += fc[j * W1 + c]! * bc[j * W1 + c + 1]!;
        if (e > CAP) {
          e = CAP;
          break;
        }
      }
      emptyCounts[c] = e;
    }
    return { total, emptyCounts };
  }

  /**
   * Enumerate all consistent placements of a line (assumes the count is
   * small). Each placement is a full line: FILLED where a block sits,
   * EMPTY elsewhere. Returns null when the count exceeds cap.
   */
  enumeratePlacements(line: Int8Array, clue: number[], cap: number): Int8Array[] | null {
    const L = line.length;
    const k = clue.length;
    const tmp = new Int8Array(L);
    if (!this.solveLine(line, clue, tmp)) return [];
    const { fwd, bwd, eb } = this;
    const W1 = L + 1;
    const W2 = L + 2;
    const out: Int8Array[] = [];
    const cur = new Int8Array(L);
    for (let i = 0; i < L; i++) cur[i] = line[i] === FILLED ? FILLED : EMPTY;
    const rec = (j: number, pos: number): void => {
      if (out.length > cap) return;
      if (j === k) {
        out.push(cur.slice());
        return;
      }
      const len = clue[j]!;
      for (let s = pos; s + len <= L; s++) {
        if (eb[s + len] - eb[s] !== 0) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        let bad = false;
        for (let c = pos; c < s; c++) if (line[c] === FILLED) { bad = true; break; }
        if (bad) continue;
        for (let c = s; c < e; c++) cur[c] = FILLED;
        rec(j + 1, e + 1);
        for (let c = s; c < e; c++) cur[c] = line[c] === FILLED ? FILLED : EMPTY;
        if (out.length > cap) return;
      }
    };
    rec(0, 0);
    return out.length > cap ? null : out;
  }

  /** Trial: set one cell, propagate a copy with only its lines dirty. */
  private trial(grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
    const g = grid.slice();
    g[cell] = value;
    const { W, H } = this;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[Math.floor(cell / W)] = 1;
    dc[cell % W] = 1;
    const status = this.propagate(g, dr, dc);
    return { grid: g, status };
  }

  /**
   * Probing: try unknown cells (most constrained lines first) both ways
   * under propagation. A value that contradicts is ruled out; cells both
   * trials agree on are fixed. Bounded by a work cap per call so a
   * fruitless probe cannot eat the whole search budget.
   */
  probe(grid: Int8Array): Status {
    const startWork = this.lineSolves;
    this.probeWork = 0;
    let status = this.propagate(grid);
    if (status !== 'stuck') return status;
    for (let pass = 0; pass < PROBE_MAX_PASSES; pass++) {
      // Order probe cells by their line's unknown count, ascending.
      const cells = this.probeOrder(grid);
      let moved = false;
      let probed = 0;
      for (const cell of cells) {
        if (probed >= PROBE_CELLS_PER_PASS) break;
        if (grid[cell] !== UNKNOWN) continue;
        probed++;
        if (this.lineSolves - startWork > PROBE_WORK_CAP || this.budgetHit) return 'stuck';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          moved = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          moved = true;
        } else {
          let changed = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            moved = true;
            const r = this.propagate(grid);
            if (r !== 'stuck') return r;
          }
        }
      }
      if (!moved || probed === 0) break;
      const r = this.propagate(grid);
      if (r !== 'stuck') return r;
    }
    return 'stuck';
  }

  /** Unknown cells ordered by their most constrained line first. */
  private probeOrder(grid: Int8Array): number[] {
    const { W, H } = this;
    const lines: { isRow: boolean; idx: number; n: number }[] = [];
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) lines.push({ isRow: true, idx: y, n });
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) lines.push({ isRow: false, idx: x, n });
    }
    lines.sort((a, b) => a.n - b.n || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
    const seen = new Uint8Array(grid.length);
    const out: number[] = [];
    for (const ln of lines) {
      if (ln.isRow) {
        for (let x = 0; x < W; x++) {
          const c = ln.idx * W + x;
          if (grid[c] === UNKNOWN && !seen[c]) { seen[c] = 1; out.push(c); }
        }
      } else {
        for (let y = 0; y < H; y++) {
          const c = y * W + ln.idx;
          if (grid[c] === UNKNOWN && !seen[c]) { seen[c] = 1; out.push(c); }
        }
      }
      if (out.length >= PROBE_CELLS_PER_PASS) break;
    }
    return out;
  }

  /** Pick the branch line: fewest placements among the least-unknown lines. */
  private pickBranchLine(grid: Int8Array): { isRow: boolean; idx: number; count: number; unknowns: number } | null {
    const { W, H } = this;
    const cand: { isRow: boolean; idx: number; unknowns: number }[] = [];
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) cand.push({ isRow: true, idx: y, unknowns: n });
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) cand.push({ isRow: false, idx: x, unknowns: n });
    }
    if (cand.length === 0) return null;
    cand.sort((a, b) => a.unknowns - b.unknowns || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
    let best: { isRow: boolean; idx: number; count: number; unknowns: number } | null = null;
    const tried = Math.min(12, cand.length);
    const buf = new Int8Array(this.maxL);
    for (let t = 0; t < tried; t++) {
      const c = cand[t]!;
      const L = c.isRow ? W : H;
      const clue = c.isRow ? this.rows[c.idx]! : this.cols[c.idx]!;
      for (let i = 0; i < L; i++) buf[i] = c.isRow ? grid[c.idx * W + i] : grid[i * W + c.idx];
      const count = this.countPlacements(buf.subarray(0, L), clue, PLACE_CAP);
      if (!best || count < best.count) best = { isRow: c.isRow, idx: c.idx, count, unknowns: c.unknowns };
      if (count <= 2) break;
    }
    return best;
  }

  /** Depth-first search; dr/dc carry the lines dirtied by the parent's move. */
  search(grid: Int8Array, depth: number, dr?: Uint8Array, dc?: Uint8Array): boolean {
    if (this.budgetHit || this.nodes >= MAX_SEARCH_NODES_PER_PUZZLE) return false;
    this.nodes++;
    const unknowns = this.countUnknowns(grid);
    const status = depth === 0 || unknowns <= PROBE_UNKNOWN_GATE ? this.probe(grid) : this.propagate(grid, dr, dc);
    if (status === 'solved') return true;
    if (status !== 'stuck' || this.budgetHit) return false;
    const branch = this.pickBranchLine(grid);
    if (!branch) return false;
    const { W, H } = this;
    const L = branch.isRow ? W : H;
    const clue = branch.isRow ? this.rows[branch.idx]! : this.cols[branch.idx]!;
    const line = new Int8Array(L);
    for (let i = 0; i < L; i++) line[i] = branch.isRow ? grid[branch.idx * W + i] : grid[i * W + branch.idx];

    if (branch.count >= 2 && branch.count <= PLACE_CAP) {
      const placements = this.enumeratePlacements(line, clue, PLACE_CAP);
      if (placements && placements.length >= 2) {
        for (const pl of placements) {
          const g = grid.slice();
          const cdr = new Uint8Array(H);
          const cdc = new Uint8Array(W);
          if (branch.isRow) {
            cdr[branch.idx] = 1;
            for (let i = 0; i < L; i++) {
              if (pl[i] !== line[i]) cdc[i] = 1;
              g[branch.idx * W + i] = pl[i]!;
            }
          } else {
            cdc[branch.idx] = 1;
            for (let i = 0; i < L; i++) {
              if (pl[i] !== line[i]) cdr[i] = 1;
              g[i * W + branch.idx] = pl[i]!;
            }
          }
          if (this.search(g, depth + 1, cdr, cdc)) {
            grid.set(g);
            return true;
          }
          if (this.budgetHit || this.nodes >= MAX_SEARCH_NODES_PER_PUZZLE) return false;
        }
        return false;
      }
    }
    // Fallback: single-cell branch on the most balanced cell of the line:
    // the unknown cell whose fill ratio is closest to one half, trying the
    // majority value first. That split maximises the information per guess.
    let cell = -1;
    let cellValue = FILLED;
    const ratios = this.lineFillRatios(line, clue);
    if (ratios) {
      let bestScore = Infinity;
      for (let i = 0; i < L; i++) {
        if (line[i] !== UNKNOWN) continue;
        const empty = ratios.emptyCounts[i]!;
        const score = Math.abs(empty * 2 - ratios.total);
        if (score < bestScore) {
          bestScore = score;
          cell = branch.isRow ? branch.idx * W + i : i * W + branch.idx;
          cellValue = empty * 2 < ratios.total ? FILLED : EMPTY;
        }
      }
    } else {
      for (let i = 0; i < L; i++) {
        if (line[i] === UNKNOWN) {
          cell = branch.isRow ? branch.idx * W + i : i * W + branch.idx;
          break;
        }
      }
    }
    if (cell < 0) return false;
    for (const v of cellValue === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED]) {
      const g = grid.slice();
      g[cell] = v;
      const cdr = new Uint8Array(H);
      const cdc = new Uint8Array(W);
      cdr[Math.floor(cell / W)] = 1;
      cdc[cell % W] = 1;
      if (this.search(g, depth + 1, cdr, cdc)) {
        grid.set(g);
        return true;
      }
      if (this.budgetHit || this.nodes >= MAX_SEARCH_NODES_PER_PUZZLE) return false;
    }
    return false;
  }

  solve(): Int8Array {
    const grid = new Int8Array(this.W * this.H);
    this.search(grid, 0);
    return grid;
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
// Write a valid-format placeholder for every instance first, so that even
// if the run is cut short by the wall budget, every instance stays answered.
const puzzles = new Map<string, Puzzle>();
for (const id of ids) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  puzzles.set(id, puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, new Int8Array(puzzle.width * puzzle.height)));
}
for (const id of ids) {
  const puzzle = puzzles.get(id)!;
  const solver = new Solver(puzzle);
  const grid = solver.solve();
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
