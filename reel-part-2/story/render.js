// node render.js stills 1 5   -> build/s_*.png
// node render.js              -> out/story.mp4
const fs = require('fs'), { spawn, execFileSync } = require('child_process'), { chromium } = require('playwright');
process.chdir(__dirname);
const [mode, ...ts] = process.argv.slice(2), N = 450, w = +process.env.W;
(async () => {
  if (mode != 'stills' && isNaN(w)) {
    fs.mkdirSync('build/f', { recursive: true });
    fs.mkdirSync('out', { recursive: true });
    const r = await Promise.all([0, 1, 2, 3].map(k => new Promise(d => spawn('node', [__filename], { env: { ...process.env, W: k }, stdio: 'inherit' }).on('exit', d))));
    if (r.some(Boolean)) throw Error('worker failed');
    execFileSync('ffmpeg', ['-v', 'error', '-y', '-framerate', '30', '-i', 'build/f/%05d.jpg', '-i', 'build/beat.wav', '-af', 'loudnorm=I=-16:TP=-1.5,aresample=48000',
      '-vf', 'scale=out_range=tv:out_color_matrix=bt709,format=yuv420p', '-t', '15', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv',
      '-c:v', 'libx264', '-crf', '19', '-maxrate', '12M', '-bufsize', '24M', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', 'out/story.mp4'], { stdio: 'inherit' });
    return;
  }
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--allow-file-access-from-files'] });
  const g = await b.newPage({ viewport: { width: 1080, height: 1920 } });
  g.on('pageerror', e => console.log('ERR', e.message, (e.stack || '').split('\n')[1]));
  await g.goto('file://' + __dirname + '/story.html');
  await g.evaluate(() => ready());
  if (mode == 'stills') for (const t of ts) {
    await g.evaluate(t => seek(t), +t);
    await g.screenshot({ path: `build/s_${(+t).toFixed(1).padStart(4, '0')}.png` });
  } else for (let i = w; i < N; i += 4) {
    await g.evaluate(t => seek(t), i / 30);
    await g.screenshot({ path: `build/f/${String(i).padStart(5, '0')}.jpg`, type: 'jpeg', quality: 94 });
  }
  await b.close();
})();
