import React from 'react';
import {AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig, Easing} from 'remotion';
import {ACC, INK, MONO, PAPER, SANS} from './theme';

// 第 1 页标题序列（8 s）：字母逐个砸入 → 副标题擦入 → 黄块推入 → 三张贴纸弹出 → 光标闪烁，结尾静止可循环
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
      fontFamily: SANS, fontWeight: 900, fontSize: 44, padding: '8px 22px', whiteSpace: 'nowrap',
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
      {/* 字母 */}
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
      {/* 副标题 */}
      <div style={{position: 'absolute', left: 88, top: 640, fontFamily: SANS, fontWeight: 900, fontSize: 96, color: PAPER, letterSpacing: '0.04em', clipPath: `inset(0 ${subClip}% 0 0)`}}>
        复现 · 归因 · 消融 · 视频 / 效率
      </div>
      {/* 黄块 */}
      <div style={{position: 'absolute', right: -60 + blockX, bottom: 90, width: 620, height: 170, background: ACC, display: 'flex', alignItems: 'center', paddingLeft: 40, fontFamily: MONO, fontWeight: 700, fontSize: 54, color: INK}}>
        AI3003 · NNDL
      </div>
      {/* 贴纸 */}
      <Sticker text="R1 复现 · 归因" at={125} x={90} y={830} rot={-3} />
      <Sticker text="R2 消融 · ERF" at={140} x={560} y={850} rot={2} inv />
      <Sticker text="R3 视频 · 效率" at={155} x={1010} y={825} rot={-2} />
      {/* 光标 */}
      <div style={{position: 'absolute', left: 1650, top: 640, width: 60, height: 96, background: PAPER, opacity: cursorOn ? 1 : 0}} />
    </AbsoluteFill>
  );
};
