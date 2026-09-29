import React from 'react';
import {Composition, Series} from 'remotion';
import {Title} from './Title';
import {Scan} from './Scan';
import {Chain} from './Chain';
import {ensureFonts} from './fonts';
import {CHAIN_FRAMES, FPS, H, SCAN_FRAMES, TITLE_FRAMES, W} from './theme';

ensureFonts();

// Deck = the three clips in sequence (rendered in shards by the public render repository, cut into three mp4 files locally by frame range)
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
