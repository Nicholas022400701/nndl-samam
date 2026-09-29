import {Config} from '@remotion/cli/config';
// 1920×1080 · 30 fps · H.264, colours identical to the deck; chromium's --gl flag is given on the command line (--gl=swangle on Actions / headless machines)
Config.setVideoImageFormat('jpeg');
Config.setJpegQuality(95);
Config.setOverwriteOutput(true);
// Hand the tsconfig straight to esbuild (tsconfigRaw) so the bundler never require()s 'typescript' to read tsconfig.json (the TypeScript 7 preview has no sys API and would crash); no effect under TypeScript 5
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
