// Rubik's Cube solver for make.fun — "Build the best Rubik's Cube solver, 6 December 2026".
// A from-scratch Kociemba two-phase solver in TypeScript, written for this competition.
//
// Reads one scrambled cube per instance from /input/<id>/cube.txt (54-letter facelet
// string, Kociemba order, faces U R F D L B) and writes the solving moves to
// /output/<id>/solution.txt. Deterministic: every search is cut off by a fixed node
// count, never by the clock, so two runs produce identical bytes.
//
// Search strategy: two-phase IDA* (phase 1 reaches the subgroup G1 where every corner
// and edge is oriented and the middle-layer edges sit in the middle layer; phase 2
// solves inside G1). Pruning tables are built at startup by breadth-first search.
// Each cube is solved both as given and inverted (the inverse of a solution for
// the inverted cube solves the cube) and the shorter answer wins. Pass 1
// guarantees a solution; pass 2 spends the remaining node budget looking for a
// strictly shorter one. The node budget is spent on one orientation: measuring
// showed a large budget in a single frame beats splitting it across rotated
// frames, because finding the shortest two-phase solution needs a deep
// phase-1 enumeration.
//
// Run with Node 22+: `node main.ts` (no dependencies, no install step).
// Local run on the practice set:
//   mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// The cube model: cubie form (cp, co, ep, eo), Kociemba facelet order.
// ---------------------------------------------------------------------------

const FACES = 'URFDLB';
const MOVE_NAMES = [
  'U', 'U2', "U'", 'R', 'R2', "R'", 'F', 'F2', "F'",
  'D', 'D2', "D'", 'L', 'L2', "L'", 'B', 'B2', "B'",
];
// Move m = face * 3 + power, face in U R F D L B order, power 0 quarter,
// 1 half, 2 counter-quarter. The six quarter turns, as cubie permutations
// and orientation changes (the competition's own cube definition).
const BASIC_CP = [
  [3, 0, 1, 2, 4, 5, 6, 7],
  [4, 1, 2, 0, 7, 5, 6, 3],
  [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4],
  [0, 2, 6, 3, 4, 1, 5, 7],
  [0, 1, 3, 7, 4, 5, 2, 6],
];
const BASIC_CO = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const BASIC_EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11],
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11],
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const BASIC_EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

// Facelet index of face `face`, position `n` (1..9), in the 54-letter string.
const F = (face: string, n: number): number => 9 * FACES.indexOf(face) + n - 1;
// Corners URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB; edges UR, UF, UL, UB, DR,
// DF, DL, DB, FR, FL, BL, BR. Each entry lists its facelets, the first one
// the U/D facelet of a corner, the primary facelet of an edge.
const CORNER_FACELET = [
  [F('U', 9), F('R', 1), F('F', 3)], [F('U', 7), F('F', 1), F('L', 3)],
  [F('U', 1), F('L', 1), F('B', 3)], [F('U', 3), F('B', 1), F('R', 3)],
  [F('D', 3), F('F', 9), F('R', 7)], [F('D', 1), F('L', 9), F('F', 7)],
  [F('D', 7), F('B', 9), F('L', 7)], [F('D', 9), F('R', 9), F('B', 7)],
];
const EDGE_FACELET = [
  [F('U', 6), F('R', 2)], [F('U', 8), F('F', 2)], [F('U', 4), F('L', 2)], [F('U', 2), F('B', 2)],
  [F('D', 6), F('R', 8)], [F('D', 2), F('F', 8)], [F('D', 4), F('L', 8)], [F('D', 8), F('B', 8)],
  [F('F', 6), F('R', 4)], [F('F', 4), F('L', 6)], [F('B', 6), F('L', 4)], [F('B', 4), F('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

type Cube = { cp: number[]; co: number[]; ep: number[]; eo: number[] };

function solvedCube(): Cube {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

function cloneCube(c: Cube): Cube {
  return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
}

// Parse a 54-letter facelet string into cubie form.
function fromFacelets(s: string): Cube {
  const c = solvedCube();
  for (let i = 0; i < 8; i++) {
    const fl = CORNER_FACELET[i];
    const cols = [s[fl[0]], s[fl[1]], s[fl[2]]];
    let p = -1;
    for (let q = 0; q < 8; q++) {
      const cc = CORNER_COLOR[q];
      if (cols.includes(cc[0]) && cols.includes(cc[1]) && cols.includes(cc[2])) { p = q; break; }
    }
    if (p < 0) throw new Error('bad corner at ' + i);
    c.cp[i] = p;
    // The U/D colour of the piece sits on the U/D facelet only when co is 0.
    const n = CORNER_COLOR[p].indexOf(cols[0]);
    c.co[i] = (3 - n) % 3;
  }
  for (let i = 0; i < 12; i++) {
    const fl = EDGE_FACELET[i];
    const cols = [s[fl[0]], s[fl[1]]];
    let p = -1;
    for (let q = 0; q < 12; q++) {
      const ec = EDGE_COLOR[q];
      if (cols.includes(ec[0]) && cols.includes(ec[1])) { p = q; break; }
    }
    if (p < 0) throw new Error('bad edge at ' + i);
    c.ep[i] = p;
    c.eo[i] = EDGE_COLOR[p].indexOf(cols[0]);
  }
  return c;
}

// Apply move m (0..17) to the cube, in place.
function applyMove(c: Cube, m: number): void {
  const face = (m / 3) | 0;
  const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) {
    const ncp = new Array(8);
    const nco = new Array(8);
    const nep = new Array(12);
    const neo = new Array(12);
    for (let to = 0; to < 8; to++) {
      ncp[to] = c.cp[BASIC_CP[face][to]];
      nco[to] = (c.co[BASIC_CP[face][to]] + BASIC_CO[face][to]) % 3;
    }
    for (let to = 0; to < 12; to++) {
      nep[to] = c.ep[BASIC_EP[face][to]];
      neo[to] = (c.eo[BASIC_EP[face][to]] + BASIC_EO[face][to]) % 2;
    }
    c.cp = ncp; c.co = nco; c.ep = nep; c.eo = neo;
  }
}

function applyMoves(c: Cube, moves: number[]): void {
  for (const m of moves) applyMove(c, m);
}

function isSolved(c: Cube): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// The inverse cube: solving it and inverting the answer solves this cube.
function invertCube(c: Cube): Cube {
  const inv = solvedCube();
  for (let i = 0; i < 8; i++) {
    inv.cp[c.cp[i]] = i;
    inv.co[c.cp[i]] = (3 - c.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    inv.ep[c.ep[i]] = i;
    inv.eo[c.ep[i]] = c.eo[i];
  }
  return inv;
}

// Invert a move list: reverse the order and invert each move.
function invertMoves(moves: number[]): number[] {
  const out: number[] = [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const m = moves[i];
    const face = (m / 3) | 0;
    const p = m % 3;
    out.push(face * 3 + [2, 1, 0][p]);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Coordinates for the two-phase search.
// ---------------------------------------------------------------------------

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

function permIndex(p: number[]): number {
  let idx = 0;
  const n = p.length;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    idx += c * FACT[n - 1 - i];
  }
  return idx;
}

function permFromIndex(idx: number, n: number): number[] {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const p = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = Math.floor(idx / f);
    idx -= q * f;
    p[i] = avail.splice(q, 1)[0];
  }
  return p;
}

// Binomial coefficients C(n, k) for n <= 12, k <= 4.
const CNK: number[][] = [];
for (let n = 0; n <= 12; n++) {
  CNK.push([]);
  for (let k = 0; k <= 4; k++) {
    if (k === 0) CNK[n][k] = 1;
    else if (n < k) CNK[n][k] = 0;
    else if (n === k) CNK[n][k] = 1;
    else CNK[n][k] = CNK[n - 1][k - 1] + CNK[n - 1][k];
  }
}

// Corner orientation: 3^7 = 2187 (the 8th corner follows from the sum).
function twistOf(co: number[]): number {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + co[i];
  return t;
}
function coOfTwist(t: number): number[] {
  const co = new Array(8).fill(0);
  let sum = 0;
  for (let i = 0; i < 7; i++) {
    co[i] = t % 3;
    sum += co[i];
    t = Math.floor(t / 3);
  }
  co[7] = (3 - (sum % 3)) % 3;
  return co;
}

// Edge orientation: 2^11 = 2048.
function flipOf(eo: number[]): number {
  let f = 0;
  for (let i = 10; i >= 0; i--) f = f * 2 + eo[i];
  return f;
}
function eoOfFlip(f: number): number[] {
  const eo = new Array(12).fill(0);
  let sum = 0;
  for (let i = 0; i < 11; i++) {
    eo[i] = f % 2;
    sum += eo[i];
    f = Math.floor(f / 2);
  }
  eo[11] = sum % 2;
  return eo;
}

// UD-slice coordinate: which 4 of the 12 edge positions hold the middle-layer
// edges (FR, FL, BL, BR), ranked as a combination counted from the far end,
// so the solved cube (slice edges in the last four positions) has index 0.
function sliceOf(ep: number[]): number {
  let idx = 0;
  let k = 0;
  for (let pos = 11; pos >= 0; pos--) {
    if (ep[pos] >= 8) {
      k++;
      idx += CNK[11 - pos][k];
    }
  }
  return idx;
}
function epOfSlice(s: number): number[] {
  const r: number[] = [];
  let rem = s;
  for (let k = 4; k >= 1; k--) {
    let v = k - 1;
    while (v + 1 <= 11 && CNK[v + 1][k] <= rem) v++;
    r.unshift(v);
    rem -= CNK[v][k];
  }
  const ep = new Array(12).fill(-1);
  for (let i = 0; i < 4; i++) ep[11 - r[i]] = 8 + i;
  let v = 0;
  for (let i = 0; i < 12; i++) if (ep[i] === -1) ep[i] = v++;
  return ep;
}

// ---------------------------------------------------------------------------
// Move tables, built once at startup from the cubie model.
// ---------------------------------------------------------------------------

function applyMoveCo(co: number[], m: number): number[] {
  const face = (m / 3) | 0;
  const times = (m % 3) + 1;
  let cur = co;
  for (let k = 0; k < times; k++) {
    const nxt = new Array(8);
    for (let to = 0; to < 8; to++) nxt[to] = (cur[BASIC_CP[face][to]] + BASIC_CO[face][to]) % 3;
    cur = nxt;
  }
  return cur;
}

function applyMoveEo(eo: number[], m: number): number[] {
  const face = (m / 3) | 0;
  const times = (m % 3) + 1;
  let cur = eo;
  for (let k = 0; k < times; k++) {
    const nxt = new Array(12);
    for (let to = 0; to < 12; to++) nxt[to] = (cur[BASIC_EP[face][to]] + BASIC_EO[face][to]) % 2;
    cur = nxt;
  }
  return cur;
}

function applyMoveEp(ep: number[], m: number): number[] {
  const face = (m / 3) | 0;
  const times = (m % 3) + 1;
  let cur = ep;
  for (let k = 0; k < times; k++) {
    const nxt = new Array(12);
    for (let to = 0; to < 12; to++) nxt[to] = cur[BASIC_EP[face][to]];
    cur = nxt;
  }
  return cur;
}

function applyMoveCp(cp: number[], m: number): number[] {
  const face = (m / 3) | 0;
  const times = (m % 3) + 1;
  let cur = cp;
  for (let k = 0; k < times; k++) {
    const nxt = new Array(8);
    for (let to = 0; to < 8; to++) nxt[to] = cur[BASIC_CP[face][to]];
    cur = nxt;
  }
  return cur;
}

let TWIST_MOVE: Uint16Array;
let FLIP_MOVE: Uint16Array;
let SLICE_MOVE: Uint16Array;
// Phase-2 moves: U, U2, U', D, D2, D', R2, L2, F2, B2.
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
let CP_MOVE: Uint16Array;
let EP_MOVE: Uint16Array;
let SP_MOVE: Uint8Array;
let FLIP_SLICE: Uint8Array;
let TWIST_SLICE: Uint8Array;
let CP_SLICE: Uint8Array;
let EP_SLICE: Uint8Array;

function buildMoveTables(): void {
  TWIST_MOVE = new Uint16Array(2187 * 18);
  for (let t = 0; t < 2187; t++) {
    const co = coOfTwist(t);
    for (let m = 0; m < 18; m++) TWIST_MOVE[t * 18 + m] = twistOf(applyMoveCo(co, m));
  }
  FLIP_MOVE = new Uint16Array(2048 * 18);
  for (let f = 0; f < 2048; f++) {
    const eo = eoOfFlip(f);
    for (let m = 0; m < 18; m++) FLIP_MOVE[f * 18 + m] = flipOf(applyMoveEo(eo, m));
  }
  SLICE_MOVE = new Uint16Array(495 * 18);
  for (let s = 0; s < 495; s++) {
    const ep = epOfSlice(s);
    for (let m = 0; m < 18; m++) SLICE_MOVE[s * 18 + m] = sliceOf(applyMoveEp(ep, m));
  }
  CP_MOVE = new Uint16Array(40320 * 10);
  EP_MOVE = new Uint16Array(40320 * 10);
  SP_MOVE = new Uint8Array(24 * 10);
  for (let i = 0; i < 40320; i++) {
    const cp = permFromIndex(i, 8);
    const ep8 = permFromIndex(i, 8);
    for (let j = 0; j < 10; j++) {
      const m = P2_MOVES[j];
      CP_MOVE[i * 10 + j] = permIndex(applyMoveCp(cp, m));
      const epFull = ep8.concat([8, 9, 10, 11]);
      EP_MOVE[i * 10 + j] = permIndex(applyMoveEp(epFull, m).slice(0, 8));
    }
  }
  for (let i = 0; i < 24; i++) {
    const sp = permFromIndex(i, 4).map((v) => v + 8);
    for (let j = 0; j < 10; j++) {
      const m = P2_MOVES[j];
      const epFull = [0, 1, 2, 3, 4, 5, 6, 7].concat(sp);
      SP_MOVE[i * 10 + j] = permIndex(applyMoveEp(epFull, m).slice(8).map((v) => v - 8));
    }
  }
}

// Breadth-first pruning table for phase 1: index = coordA * 495 + slice.
function buildPruneP1(useTwist: boolean): Uint8Array {
  const n1 = useTwist ? 2187 : 2048;
  const size = n1 * 495;
  const dist = new Uint8Array(size).fill(255);
  const q = new Int32Array(size);
  const MOVE = useTwist ? TWIST_MOVE : FLIP_MOVE;
  dist[0] = 0;
  q[0] = 0;
  let head = 0;
  let tail = 1;
  while (head < tail) {
    const cur = q[head++];
    const d = dist[cur];
    const a = (cur / 495) | 0;
    const s = cur % 495;
    const base = a * 18;
    const sbase = s * 18;
    for (let m = 0; m < 18; m++) {
      const nxt = MOVE[base + m] * 495 + SLICE_MOVE[sbase + m];
      if (dist[nxt] === 255) {
        dist[nxt] = d + 1;
        q[tail++] = nxt;
      }
    }
  }
  return dist;
}

// Breadth-first pruning table for phase 2: index = perm * 24 + slicePerm.
function buildPruneP2(useCp: boolean): Uint8Array {
  const size = 40320 * 24;
  const dist = new Uint8Array(size).fill(255);
  const q = new Int32Array(size);
  const MOVE = useCp ? CP_MOVE : EP_MOVE;
  dist[0] = 0;
  q[0] = 0;
  let head = 0;
  let tail = 1;
  while (head < tail) {
    const cur = q[head++];
    const d = dist[cur];
    const a = (cur / 24) | 0;
    const s = cur % 24;
    const base = a * 10;
    const sbase = s * 10;
    for (let j = 0; j < 10; j++) {
      const nxt = MOVE[base + j] * 24 + SP_MOVE[sbase + j];
      if (dist[nxt] === 255) {
        dist[nxt] = d + 1;
        q[tail++] = nxt;
      }
    }
  }
  return dist;
}

function buildTables(): void {
  buildMoveTables();
  FLIP_SLICE = buildPruneP1(false);
  TWIST_SLICE = buildPruneP1(true);
  CP_SLICE = buildPruneP2(true);
  EP_SLICE = buildPruneP2(false);
}

// ---------------------------------------------------------------------------
// Two-phase IDA* search. Node-budgeted, never clock-budgeted.
// ---------------------------------------------------------------------------

// Node budget per pass, per direction. Tune here.
const PASS1_NODES = 16000000;
const PASS2_NODES = 4000000;
// Nodes a single G1 state may spend on phase 2 before the search moves on.
const PHASE2_STATE_NODES = 5000;

let gNodes = 0;
let gLimit = 0;
let gAborted = false;
let gBest: number[] | null = null;
let gBestLen = 99;
let gMaxLen = 22;
let gSolved2 = false;
let gNodes2 = 0;
let gPhase2Cut = false;

function dfs2(
  cp: number, ep: number, sp: number, depth: number, target: number,
  prevFace: number, path1: number[], path2: number[],
): void {
  if (gAborted || gPhase2Cut) return;
  gNodes++;
  gNodes2++;
  if (gNodes > gLimit) { gAborted = true; return; }
  if (gNodes2 > PHASE2_STATE_NODES) { gPhase2Cut = true; return; }
  if (cp === 0 && ep === 0 && sp === 0) {
    const total = path1.length + depth;
    if (total < gBestLen) {
      gBestLen = total;
      gBest = path1.concat(path2);
      gMaxLen = total - 1;
    }
    gSolved2 = true;
    return;
  }
  if (depth === target) return;
  const p = Math.max(CP_SLICE[cp * 24 + sp], EP_SLICE[ep * 24 + sp]);
  if (depth + p > target) return;
  for (let j = 0; j < 10; j++) {
    const m = P2_MOVES[j];
    const face = (m / 3) | 0;
    if (face === prevFace) continue;
    path2.push(m);
    dfs2(CP_MOVE[cp * 10 + j], EP_MOVE[ep * 10 + j], SP_MOVE[sp * 10 + j],
      depth + 1, target, face, path1, path2);
    path2.pop();
    if (gAborted || gSolved2 || gPhase2Cut) return;
  }
}

function dfs1(
  twist: number, flip: number, slice: number, depth: number, target: number,
  prevFace: number, path: number[], init: Cube,
): void {
  if (gAborted) return;
  gNodes++;
  if (gNodes > gLimit) { gAborted = true; return; }
  if (depth === target) {
    if (twist === 0 && flip === 0 && slice === 0) {
      // In G1: try phase 2, then backtrack (do not extend phase 1 through G1).
      const c = cloneCube(init);
      applyMoves(c, path);
      const cp = permIndex(c.cp);
      const ep = permIndex(c.ep.slice(0, 8));
      const sp = permIndex(c.ep.slice(8).map((v) => v - 8));
      const lb2 = Math.max(CP_SLICE[cp * 24 + sp], EP_SLICE[ep * 24 + sp]);
      if (depth + lb2 <= gMaxLen) {
        gNodes2 = 0;
        gPhase2Cut = false;
        for (let d2 = lb2; d2 <= gMaxLen - depth; d2++) {
          gSolved2 = false;
          dfs2(cp, ep, sp, 0, d2, -1, path, []);
          if (gAborted || gPhase2Cut) return;
          if (gSolved2) break;
        }
      }
    }
    return;
  }
  const p = Math.max(FLIP_SLICE[flip * 495 + slice], TWIST_SLICE[twist * 495 + slice]);
  if (depth + p > target) return;
  // The total can never beat depth + p, so stop when that cannot improve.
  if (depth + p > gMaxLen) return;
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (face === prevFace) continue;
    path.push(m);
    dfs1(
      TWIST_MOVE[twist * 18 + m], FLIP_MOVE[flip * 18 + m], SLICE_MOVE[slice * 18 + m],
      depth + 1, target, face, path, init,
    );
    path.pop();
    if (gAborted) return;
  }
}

// One two-phase search: phase-1 depth 0..12 in increasing order, so the
// shallowest G1 states (which give the shortest totals) are tried first,
// phase 2 to fit maxLen0. Returns the best solution found within the node
// budget, or null.
function searchCube(init: Cube, maxLen0: number, budget: number): number[] | null {
  gNodes = 0;
  gLimit = budget;
  gAborted = false;
  gBest = null;
  gBestLen = 99;
  gMaxLen = maxLen0;
  const twist = twistOf(init.co);
  const flip = flipOf(init.eo);
  const slice = sliceOf(init.ep);
  const d1max = Math.min(12, maxLen0);
  for (let d1 = 0; d1 <= d1max; d1++) {
    if (gAborted) break;
    dfs1(twist, flip, slice, 0, d1, -1, [], init);
  }
  return gBest;
}

// Solve one cube: pass 1 guarantees a solution, pass 2 improves it; then
// the same on the inverted cube, and the shorter answer wins.
function solveOne(cube: Cube): number[] {
  let best = searchCube(cube, 22, PASS1_NODES);
  if (!best) best = searchCube(cube, 24, PASS1_NODES);
  if (best) {
    const better = searchCube(cube, best.length - 1, PASS2_NODES);
    if (better && better.length < best.length) best = better;
  }
  const inv = invertCube(cube);
  let bestInv = searchCube(inv, 22, PASS1_NODES);
  if (!bestInv) bestInv = searchCube(inv, 24, PASS1_NODES);
  if (bestInv) {
    const better = searchCube(inv, bestInv.length - 1, PASS2_NODES);
    if (better && better.length < bestInv.length) bestInv = better;
  }
  if (bestInv) {
    const invMoves = invertMoves(bestInv);
    if (!best || invMoves.length < best.length) best = invMoves;
  }
  if (!best) throw new Error('no solution found');
  return best;
}

// ---------------------------------------------------------------------------
// Entry point: solve every instance in the input directory.
// ---------------------------------------------------------------------------

function main(): void {
  buildTables();
  const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(IN).sort()) {
    const facelets = readFileSync(join(IN, id, 'cube.txt'), 'utf8').trim();
    const cube = fromFacelets(facelets);
    const moves = solveOne(cube);
    const check = cloneCube(cube);
    applyMoves(check, moves);
    if (!isSolved(check)) throw new Error('verification failed for ' + id);
    mkdirSync(join(OUT, id), { recursive: true });
    writeFileSync(join(OUT, id, 'solution.txt'), moves.map((m) => MOVE_NAMES[m]).join(' ') + '\n');
  }
}

main();
