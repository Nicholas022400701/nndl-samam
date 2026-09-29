import React from 'react';
import {AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig, Easing} from 'remotion';
import {ACC, INK, MONO, PAPER, SANS} from './theme';

// 第 6 页归因链（12 s）：事实条 → 四条候选逐条出现并划除 / 标注 → 管线锚
// 数字来源（与 index.html 同）：results/r1/gap_attribution.md（quartz-01/03/04）、paper/paper_facts.md §11、
// results/r3/REPORT_LAB.md §5（ckpt 计数器）、作战室 §7 00:1xZ 口径（定）③
const ROWS = [
  {at: 30, title: '候选 (2) 三网 FID 排序随参考池翻转？', ev: 'N_r 40→1000：x8 FID 28.40→14.37，LPIPS 0.442–0.449 不动；四网同池 x8 始终最高', verdict: '排除', strike: true},
  {at: 100, title: '候选 (4) 论文基线行抄自 StyleID？', ev: '逐位核：0/8 格相同；两表共有 6 基线 0/24 格相同', verdict: '排除', strike: true},
  {at: 170, title: '候选 (3) 图源 / 评测协议？', ev: 'StyleID 公开集 512²：x8 0.4845/21.33/33.15 否 · StyTR² 否；256² 变体三列入容差、CFSD 不符', verdict: '512² 排除 → 256² 变体', strike: true},
  {at: 240, title: '候选 (1) 发布 x8 ≠ 论文报告的模型？', ev: 'ckpt 计数器 200k / 400k vs 论文 1M：配置差是事实，是否解释差距无法判定', verdict: '未判定 · 非必需', strike: false},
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
    <div style={{position: 'absolute', left: 100 + x, top, width: 1720, opacity: s}}>
      <div style={{position: 'relative', display: 'inline-block', fontFamily: SANS, fontWeight: 900, fontSize: 54, color: INK, lineHeight: 1.1}}>
        {r.title}
        {r.strike ? (
          <div style={{position: 'absolute', left: -8, right: -8, top: '50%', height: 14, background: INK, transform: `scaleX(${strike})`, transformOrigin: 'left center'}} />
        ) : (
          <div style={{position: 'absolute', left: -16, right: -16, top: -10, bottom: -10, border: `6px dashed ${INK}`, opacity: strike}} />
        )}
      </div>
      <div style={{marginTop: 8, fontFamily: MONO, fontWeight: 700, fontSize: 28, color: INK, opacity: interpolate(frame, [r.at + 12, r.at + 30], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'})}}>{r.ev}</div>
      {frame >= r.at + 50 && (
        <div style={{position: 'absolute', right: 20, top: -30, transform: `rotate(${r.strike ? -3 : 2}deg) scale(${badge})`, background: r.strike ? INK : ACC, color: r.strike ? PAPER : INK, border: `6px solid ${INK}`, fontFamily: SANS, fontWeight: 900, fontSize: 40, padding: '6px 22px', whiteSpace: 'nowrap'}}>{r.verdict}</div>
      )}
    </div>
  );
};

export const Chain: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const factClip = interpolate(frame, [0, 26], [100, 0], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: Easing.bezier(0.7, 0, 0.2, 1)});
  const anchor = spring({frame: frame - 300, fps, config: {damping: 14, stiffness: 160}});
  return (
    <AbsoluteFill style={{background: PAPER, overflow: 'hidden'}}>
      <AbsoluteFill style={{
        backgroundImage: `linear-gradient(rgba(10,10,10,.13) 1px, transparent 1px), linear-gradient(90deg, rgba(10,10,10,.13) 1px, transparent 1px)`,
        backgroundSize: '120px 120px',
      }} />
      <AbsoluteFill style={{border: `16px solid ${INK}`}} />
      <div style={{position: 'absolute', left: 100, top: 70, background: INK, color: PAPER, fontFamily: SANS, fontWeight: 900, fontSize: 56, padding: '10px 26px', display: 'inline-block'}}>归因链 · 四条候选逐层排除</div>
      {/* 事实条 */}
      <div style={{position: 'absolute', left: 100, top: 180, width: 1720, background: ACC, border: `8px solid ${INK}`, padding: '14px 26px', fontFamily: MONO, fontWeight: 700, fontSize: 32, color: INK, clipPath: `inset(0 ${factClip}% 0 0)`}}>
        我们 − 论文 · SaMam +0.0797 / +6.04 / +10.38 · StyTR² +0.0352 / −4.08 / −5.34 → 符号相反，不是一个协议偏移
      </div>
      {ROWS.map((_, i) => <Row key={i} i={i} />)}
      {/* 管线锚 */}
      {frame >= 300 && (
        <div style={{position: 'absolute', left: 100, bottom: 50, transform: `scale(${anchor})`, transformOrigin: 'left bottom', background: INK, color: PAPER, border: `8px solid ${INK}`, padding: '14px 26px', fontFamily: MONO, fontWeight: 700, fontSize: 30}}>
          管线锚 · 我们的 StyTR² vs StyleID 自表：LPIPS −0.0000 · CFSD −0.0000 · FID +0.26 · ArtFID +0.40 → 尺子是对的
        </div>
      )}
    </AbsoluteFill>
  );
};
