import React from 'react';
import {AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig, Easing} from 'remotion';
import {ACC, INK, MONO, PAPER, SANS} from './theme';

// Page 1 title sequence (8 s): letters drop in → subtitle wipes in → yellow block slides in → three stickers pop → blinking cursor; the last frame is static so the clip can loop
// On-screen text mirrors slide 1 (subtitle) and slide 2 (the three questions R1 / R2 / R3).
const LETTERS = ['S', 'a', 'M', 'a', 'm'];

const Sticker: React.FC<{text: string; at: number; x: number; y: number; rot: number; inv?: boolean}> = ({text, at, x, y, rot, inv}) => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const s = spring({frame: frame - at, fps, config: {damping: 12, stiffness: 180, mass: 0.6}});
  if (frame < at) return null;
  return (
    <div style={{
      position: 'absolute', left: x, top: y, transform: `rotate(${rot}deg) scale(${s})`,
      background: inv ? INK : ACC, color: inv ? PAPER : INK, border: `6px solid ${inv ? PAPER : INK}`,
      fontFamily: SANS, fontWeight: 900, fontSize: 40, padding: '8px 22px', whiteSpace: 'nowrap',
    }}>{text}</div>
  );
};

export const Title: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const subClip = interpolate(frame, [60, 92], [100, 0], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: Easing.bezier(0.7, 0, 0.2, 1)});
  const blockX = interpolate(frame, [80, 112], [700, 0], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: Easing.bezier(0.2, 0.9, 0.2, 1)});
  const cursorOn = frame > 170 && Math.floor((frame - 170) / 15) % 2 === 0;
  return (
    <AbsoluteFill style={{background: INK, overflow: 'hidden'}}>
      <AbsoluteFill style={{
        backgroundImage: `linear-gradient(rgba(243,240,231,.14) 1px, transparent 1px), linear-gradient(90deg, rgba(243,240,231,.14) 1px, transparent 1px)`,
        backgroundSize: '120px 120px',
      }} />
      {/* letters */}
      <div style={{position: 'absolute', left: 80, top: 120, display: 'flex', fontFamily: SANS, fontWeight: 900, fontSize: 470, lineHeight: 0.9, letterSpacing: '-0.03em', color: PAPER}}>
        {LETTERS.map((ch, i) => {
          const at = 10 + i * 7;
          const s = spring({frame: frame - at, fps, config: {damping: 14, stiffness: 160, mass: 0.9}});
          const y = interpolate(s, [0, 1], [-700, 0]);
          const rot = interpolate(s, [0, 1], [-14, 0]);
          return (
            <span key={i} style={{display: 'inline-block', transform: `translateY(${y}px) rotate(${rot}deg)`, color: ch === 'M' ? ACC : PAPER, opacity: frame >= at ? 1 : 0}}>{ch}</span>
          );
        })}
      </div>
      {/* subtitle (same words as slide 1) */}
      <div style={{position: 'absolute', left: 88, top: 640, fontFamily: SANS, fontWeight: 900, fontSize: 58, lineHeight: 1.2, color: PAPER, whiteSpace: 'nowrap', clipPath: `inset(0 ${subClip}% 0 0)`}}>
        Reproduction · Attribution · Ablation · Video / Efficiency
        {/* blinking cursor, inline so it always sits right after the last word */}
        <span style={{display: 'inline-block', width: 44, height: 62, marginLeft: 18, verticalAlign: '-10px', background: PAPER, opacity: cursorOn ? 1 : 0}} />
      </div>
      {/* yellow block */}
      <div style={{position: 'absolute', right: -60 + blockX, bottom: 90, width: 560, height: 170, background: ACC, display: 'flex', alignItems: 'center', paddingLeft: 40, fontFamily: MONO, fontWeight: 700, fontSize: 54, color: INK}}>
        AI3003 · NNDL
      </div>
      {/* stickers = the three questions of slide 2 */}
      <Sticker text="R1 Reproducible?" at={125} x={80} y={830} rot={-3} />
      <Sticker text="R2 What matters?" at={140} x={530} y={850} rot={2} inv />
      <Sticker text="R3 Transferable?" at={155} x={980} y={825} rot={-2} />
    </AbsoluteFill>
  );
};
