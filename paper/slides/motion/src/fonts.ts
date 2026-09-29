import {loadFont} from '@remotion/fonts';
import {staticFile} from 'remotion';

// 字体随源码包一起走（Actions 机器上没有中文字体）：
//  DeckSans = Noto Sans SC Black 子集（OFL）· DeckMono = Liberation Mono Bold（OFL）
let started = false;
export const ensureFonts = () => {
  if (started) return;
  started = true;
  loadFont({family: 'DeckSans', url: staticFile('fonts/DeckSans.otf'), weight: '900'});
  loadFont({family: 'DeckMono', url: staticFile('fonts/DeckMono.ttf'), weight: '700'});
};
