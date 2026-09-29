import {loadFont} from '@remotion/fonts';
import {staticFile} from 'remotion';

// Fonts travel with the source bundle (the render machines have no guaranteed fonts):
//  DeckSans = Noto Sans SC Black, Latin + symbol subset, weight 900 (OFL) · DeckMono = Liberation Mono Bold (OFL)
let started = false;
export const ensureFonts = () => {
  if (started) return;
  started = true;
  loadFont({family: 'DeckSans', url: staticFile('fonts/DeckSans.otf'), weight: '900'});
  loadFont({family: 'DeckMono', url: staticFile('fonts/DeckMono.ttf'), weight: '700'});
};
