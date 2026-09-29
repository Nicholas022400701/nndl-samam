import React from 'react';
import {Composition, Series} from 'remotion';
import {Title} from './Title';
import {Scan} from './Scan';
import {Chain} from './Chain';
import {ensureFonts} from './fonts';
import {CHAIN_FRAMES, FPS, H, SCAN_FRAMES, TITLE_FRAMES, W} from './theme';

ensureFonts();

// Deck = 三段顺序拼接（供公开仓库 Actions 分片渲染；本地再按帧区间切成三支 mp4）
export const Deck: React.FC = () => (
  <Series>
    <Series.Sequence durationInFrames={TITLE_FRAMES}><Title /></Series.Sequence>
    <Series.Sequence durationInFrames={SCAN_FRAMES}><Scan /></Series.Sequence>
    <Series.Sequence durationInFrames={CHAIN_FRAMES}><Chain /></Series.Sequence>
  </Series>
);

export const Root: React.FC = () => (
  <>
    <Composition id="Title" component={Title} durationInFrames={TITLE_FRAMES} fps={FPS} width={W} height={H} />
    <Composition id="Scan" component={Scan} durationInFrames={SCAN_FRAMES} fps={FPS} width={W} height={H} />
    <Composition id="Chain" component={Chain} durationInFrames={CHAIN_FRAMES} fps={FPS} width={W} height={H} />
    <Composition id="Deck" component={Deck} durationInFrames={TITLE_FRAMES + SCAN_FRAMES + CHAIN_FRAMES} fps={FPS} width={W} height={H} />
  </>
);
