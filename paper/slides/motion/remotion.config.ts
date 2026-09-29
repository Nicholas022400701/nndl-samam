import {Config} from '@remotion/cli/config';
// 1920×1080 · 30 fps · H.264，颜色与 deck 一致；chromium 的 --gl 由命令行给（Actions 上 --gl=swangle）
Config.setVideoImageFormat('jpeg');
Config.setJpegQuality(95);
Config.setOverwriteOutput(true);
// 把 tsconfig 直接交给 esbuild：避免 bundler 去 require('typescript') 读 tsconfig（本机 TS 7 预览版无 sys API，会崩）
Config.overrideWebpackConfig((cfg) => {
  const tsconfigRaw = {compilerOptions: {jsx: 'react-jsx', target: 'es2020', module: 'esnext', moduleResolution: 'bundler', strict: true, esModuleInterop: true, skipLibCheck: true}};
  const patch = (u: unknown) => {
    const x = u as {loader?: string; options?: Record<string, unknown>} | undefined;
    if (x && typeof x === 'object' && String(x.loader ?? '').includes('esbuild-loader') && x.options) x.options.tsconfigRaw = tsconfigRaw;
  };
  for (const r of (cfg.module?.rules ?? []) as Array<{use?: unknown}>) {
    if (r && typeof r === 'object') Array.isArray(r.use) ? r.use.forEach(patch) : patch(r.use);
  }
  return cfg;
});
