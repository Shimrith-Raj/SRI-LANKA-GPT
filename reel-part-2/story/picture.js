// node picture.js -> out/story-picture.png (one still that tells the whole story)
const { chromium } = require('playwright');
process.chdir(__dirname);
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--allow-file-access-from-files'] });
  const g = await b.newPage({ viewport: { width: 1080, height: 1920 } });
  g.on('pageerror', e => console.log('ERR', e.message));
  await g.goto('file://' + __dirname + '/story.html');
  await g.evaluate(async () => {
    await ready();
    await seek(9.6);
    const e = SC[2].E, h = e.querySelector('.h'), c = e.querySelector('#pc');
    h.innerHTML = '<span style="font-size:97px">I built SRI-LANKA-GPT.</span><br>Then <span class=y>this happened.</span>';
    h.style.cssText += ';left:120px;top:212px;font-size:112px;line-height:.92';
    c.style.transform = 'scale(.9)';
    c.style.transformOrigin = '0 0';
    c.style.left = '120px';
    c.style.top = '450px';
    // also highlight "A young Sri Lankan developer, Shimrith Raj," (x, y, width in post.png pixels)
    for (const [x, y, w] of [[311, 224, 517], [14, 275, 223]]) {
      const q = e.querySelector('.hl').cloneNode(true), i = q.querySelector('img');
      Object.assign(q.style, { left: x + 'px', top: y + 'px', width: w + 'px' });
      Object.assign(i.style, { left: -x + 'px', top: -y + 'px' });
      e.querySelector('.hl').parentNode.append(q);
    }
    e.querySelectorAll('.hl').forEach(q => q.style.clipPath = 'none');
    const t = document.createElement('div');
    t.className = 'ab';
    t.style.cssText = 'left:120px;top:1682px;width:840px;display:flex;justify-content:space-between;align-items:center;background:var(--y);color:var(--k);border-radius:20px;padding:20px 30px 26px;box-shadow:0 14px 40px rgba(0,0,0,.4)';
    t.innerHTML = '<span style="font-weight:800;font-size:60px;line-height:1">Thank you, Asela sir.</span><span style="font-weight:600;font-size:40px;line-height:1">@_.shimmmyy._</span>';
    e.append(t);
  });
  await g.screenshot({ path: 'out/story-picture.png' });
  await b.close();
})();
