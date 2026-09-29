import React from 'react';
import {AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig, Easing} from 'remotion';
import {ACC, INK, MONO, PAPER, SANS} from './theme';

// Slide 8 attribution chain (12 s): fact bar → four candidates appear one by one, each struck out / boxed with a verdict stamp.
// Wording mirrors slide 8 and Appendix A2 of ../index.html. Sources (same as index.html):
//   fact bar     results/r1/gap_attribution.md §1C (ours − paper, SaMam +0.0797 / +6.04 / +10.38; StyTR² +0.0352 / −4.08 / −5.34)
//   (2)          results/r1/fid_n/README.md §4 + gap_attribution.md §2 (lab-quartz-01 / lab-quartz-03: N_r 40 → 1000, x8 FID / ArtFID highest of four at every N_r)
//   (4)          paper/paper_facts.md §11 D (digit-by-digit check: 0 / 8 cells identical)
//   (3)          gap_attribution.md (lab-quartz-04: public StyleID set @512² still outside tolerance) + protocol_set_512.md (256² variant, post-hoc, needs author confirmation)
//   (1)          results/r3/REPORT_LAB.md §5 (2 same · 6 differ of 8 fields) + war room §7 00:1xZ settled wording (3) (undecided · not required)
const ROWS = [
  {at: 30, title: '(2) FID pool 40 → 1000 images: x8 still highest', verdict: 'ruled out', strike: true},
  {at: 100, title: '(4) Copied from StyleID: 0 / 8 cells identical', verdict: 'ruled out', strike: true},
  {at: 170, title: '(3) Same images as StyleID: 512² still out', verdict: '512² out · 256² variant', strike: true},
  {at: 240, title: '(1) Released weights ≠ paper: 6 of 8 settings differ', verdict: 'undecided · not required', strike: false},
];

const Row: React.FC<{i: number}> = ({i}) => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const r = ROWS[i];
  if (frame < r.at) return null;
  const s = spring({frame: frame - r.at, fps, config: {damping: 16, stiffness: 140}});
  const x = interpolate(s, [0, 1], [-80, 0]);
  const strike = interpolate(frame, [r.at + 34, r.at + 52], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: Easing.bezier(0.7, 0, 0.2, 1)});
  const badge = spring({frame: frame - (r.at + 50), fps, config: {damping: 12, stiffness: 200}});
  const top = 330 + i * 150;
  return (
    <div style={{position: 'absolute', left: 100 + x, top, width: 1720, height: 100, display: 'flex', alignItems: 'center', justifyContent: 'space-between', opacity: s}}>
      <div style={{position: 'relative', display: 'inline-block', fontFamily: SANS, fontWeight: 900, fontSize: 46, color: INK, lineHeight: 1.1, whiteSpace: 'nowrap'}}>
        {r.title}
        {r.strike ? (
          <div style={{position: 'absolute', left: -8, right: -8, top: '50%', height: 10, marginTop: -5, background: INK, transform: `scaleX(${strike})`, transformOrigin: 'left center'}} />
        ) : (
          <div style={{position: 'absolute', left: -16, right: -16, top: -10, bottom: -10, border: `6px dashed ${INK}`, opacity: strike}} />
        )}
      </div>
      {frame >= r.at + 50 && (
        <div style={{transform: `rotate(${r.strike ? -3 : 2}deg) scale(${badge})`, background: r.strike ? INK : ACC, color: r.strike ? PAPER : INK, border: `6px solid ${INK}`, fontFamily: SANS, fontWeight: 900, fontSize: 36, padding: '6px 22px', whiteSpace: 'nowrap', marginLeft: 24}}>{r.verdict}</div>
      )}
    </div>
  );
};

export const Chain: React.FC = () => {
  const frame = useCurrentFrame();
  const factClip = interpolate(frame, [0, 26], [100, 0], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: Easing.bezier(0.7, 0, 0.2, 1)});
  return (
    <AbsoluteFill style={{background: PAPER, overflow: 'hidden'}}>
      <AbsoluteFill style={{
        backgroundImage: `linear-gradient(rgba(10,10,10,.13) 1px, transparent 1px), linear-gradient(90deg, rgba(10,10,10,.13) 1px, transparent 1px)`,
        backgroundSize: '120px 120px',
      }} />
      <AbsoluteFill style={{border: `16px solid ${INK}`}} />
      <div style={{position: 'absolute', left: 100, top: 70, background: INK, color: PAPER, fontFamily: SANS, fontWeight: 900, fontSize: 52, padding: '10px 26px', display: 'inline-block', whiteSpace: 'nowrap'}}>Attribution chain: four candidates, one by one</div>
      {/* fact bar */}
      <div style={{position: 'absolute', left: 100, top: 180, width: 1720, boxSizing: 'border-box', background: ACC, border: `8px solid ${INK}`, padding: '14px 26px', fontFamily: MONO, fontWeight: 700, fontSize: 32, color: INK, whiteSpace: 'nowrap', clipPath: `inset(0 ${factClip}% 0 0)`}}>
        ours − paper · SaMam +0.0797 / +6.04 / +10.38 · StyTR² −5.34 ArtFID → opposite signs
      </div>
      {ROWS.map((_, i) => <Row key={i} i={i} />)}
      {/* source line */}
      <div style={{position: 'absolute', left: 100, bottom: 44, fontFamily: MONO, fontWeight: 700, fontSize: 30, color: INK, opacity: 0.75, whiteSpace: 'nowrap'}}>
        src: results/r1/gap_attribution.md · paper/paper_facts.md · Appendix A2
      </div>
    </AbsoluteFill>
  );
};
