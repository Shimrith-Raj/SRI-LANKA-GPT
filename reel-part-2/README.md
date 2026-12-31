# Reel part 2 (split screen)

Motion graphics on top, talking video below, captions on the seam.

1. Put `talking.mp4` (or `.mov`) and `x_post.png` in `assets/`. Both are git-ignored.
2. Make `script.json` match what was said. `54{fifty four}` means: show `54`, listen for "fifty four".
3. `config.json` (optional): `{"xClear": [[x,y,w,h]], "faceZoom": 1, "faceY": 0.3}`. `xClear` lists the parts of the screenshot to keep sharp, in its own pixels.
4. `pip install pocketsphinx numpy`, then `python timing.py && python beat.py && node render.js` (needs ffmpeg and Playwright). Output: `out/reel-part-2.mp4`.
