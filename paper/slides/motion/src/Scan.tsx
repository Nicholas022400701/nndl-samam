import React from 'react';
import {AbsoluteFill, interpolate, useCurrentFrame} from 'remotion';
import {ACC, INK, MONO, PAPER, SANS} from './theme';

// Slide 3: four-direction zigzag (snake) scan over a patch grid; the four scans start from the four corners
// (upstream archi_utils.get_permute_order: four snake scans with corner start points).
// Schematic 6×6 grid; 2 frames per cell, 72 frames per scan, 4 scans = 288 frames + a static tail.
const N = 6;
const CELL = 130;
const GAP = 12;
const PER = 2;
const SCAN_LEN = N * N * PER; // 72

type Cell = {r: number; c: number};
// Snake order: k = 0..3 = top-left horizontal / top-right horizontal / bottom-left vertical / bottom-right vertical
const order = (k: number): Cell[] => {
  const out: Cell[] = [];
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const jj = i % 2 === 0 ? j : N - 1 - j;
      if (k === 0) out.push({r: i, c: jj});
      if (k === 1) out.push({r: i, c: N - 1 - jj});
      if (k === 2) out.push({r: jj, c: i});
      if (k === 3) out.push({r: N - 1 - jj, c: N - 1 - i});
    }
  }
  return out;
};
const LABELS = ['SCAN 1 · top-left · horizontal', 'SCAN 2 · top-right · horizontal', 'SCAN 3 · bottom-left · vertical', 'SCAN 4 · bottom-right · vertical'];

export const Scan: React.FC = () => {
  const frame = useCurrentFrame();
  const k = Math.min(3, Math.floor(frame / SCAN_LEN));
  const local = Math.min(frame - k * SCAN_LEN, SCAN_LEN - 1);
  const head = Math.floor(local / PER);
  const seq = order(k);
  const idxOf = new Map(seq.map((c, i) => [c.r * N + c.c, i]));
  const gx = 120;
  const gy = 90;
  // trail polyline
  const pts = seq.slice(0, head + 1).map((c) => `${gx + c.c * (CELL + GAP) + CELL / 2},${gy + c.r * (CELL + GAP) + CELL / 2}`).join(' ');
  return (
    <AbsoluteFill style={{background: INK, overflow: 'hidden'}}>
      <AbsoluteFill style={{
        backgroundImage: `linear-gradient(rgba(243,240,231,.10) 1px, transparent 1px), linear-gradient(90deg, rgba(243,240,231,.10) 1px, transparent 1px)`,
        backgroundSize: '120px 120px',
      }} />
      {/* grid */}
      {Array.from({length: N * N}).map((_, id) => {
        const r = Math.floor(id / N);
        const c = id % N;
        const i = idxOf.get(id) ?? 999;
        const visited = i <= head;
        const age = head - i; // 0 = head
        const alpha = visited ? interpolate(age, [0, 12], [1, 0.22], {extrapolateRight: 'clamp'}) : 0;
        return (
          <div key={id} style={{
            position: 'absolute', left: gx + c * (CELL + GAP), top: gy + r * (CELL + GAP), width: CELL, height: CELL,
            border: `5px solid ${PAPER}`, boxSizing: 'border-box',
            background: visited ? `rgba(255,230,0,${alpha})` : 'transparent',
          }}>
            {visited && age === 0 && <div style={{position: 'absolute', inset: 14, background: INK}} />}
          </div>
        );
      })}
      <svg style={{position: 'absolute', left: 0, top: 0}} width={1920} height={1080}>
        {head > 0 && <polyline points={pts} fill="none" stroke={PAPER} strokeWidth={6} strokeLinejoin="miter" />}
      </svg>
      {/* right column: one claim + three lines */}
      <div style={{position: 'absolute', left: 1040, top: 100, color: PAPER, fontFamily: SANS, fontWeight: 900}}>
        <div style={{fontSize: 150, lineHeight: 0.95, letterSpacing: '-0.02em'}}>ZIGZAG<br />SCAN</div>
        <div style={{marginTop: 30, display: 'inline-block', background: ACC, color: INK, fontSize: 40, padding: '10px 22px', transform: 'rotate(-2deg)', whiteSpace: 'nowrap'}}>{LABELS[k]}</div>
        <div style={{marginTop: 40, fontFamily: MONO, fontWeight: 700, fontSize: 36, lineHeight: 1.55, whiteSpace: 'nowrap'}}>
          patch → token sequence<br />
          4 directions, one pass each<br />
          state space <span style={{color: ACC}}>O(L)</span> vs attention O(L²)
        </div>
        <div style={{marginTop: 34, display: 'flex', gap: 18}}>
          {[0, 1, 2, 3].map((i) => (
            <div key={i} style={{width: 90, height: 90, border: `6px solid ${PAPER}`, background: i <= k ? ACC : 'transparent', color: INK, fontFamily: MONO, fontWeight: 700, fontSize: 44, display: 'flex', alignItems: 'center', justifyContent: 'center'}}>{i + 1}</div>
          ))}
        </div>
      </div>
      <div style={{position: 'absolute', left: 120, bottom: 40, color: PAPER, fontFamily: MONO, fontWeight: 700, fontSize: 30, opacity: 0.8, whiteSpace: 'nowrap'}}>
        Schematic: 6×6 patch grid · real x8 weights: patch 8, 512² → 64×64 tokens
      </div>
    </AbsoluteFill>
  );
};
