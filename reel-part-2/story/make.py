"""Builds story.html + build/story.js from the reel engine: same pieces and motion, full-height 9:16, its own scenes."""
s = open('../reel.js').read()


def cut(a, b, new):
    global s
    i = s.index(a)
    j = s.index(b, i)
    s = s[:i] + new + s[j:]


s = s.replace('PH=1060', 'PH=1920').replace("height:1060px'", "height:1920px'")
cut('const tP2=', 'const wy=', 'const HIT=[[.1,.6],[2.6,1],[4.75,.5],[7.3,.5],[11.6,.9]];CUT.push(0,2.5,4.3,11.4);\n')

# highlighted lines of the post: x, y, w in post.png pixels
hl = ''.join(
    f'<div class="ab hl" style="left:{x}px;top:{y}px;width:{w}px;height:50px;overflow:hidden;border-radius:6px;background:var(--y)">'
    f'<img class=ab src=assets/post.png style="left:{-x}px;top:{-y}px;filter:invert(1) contrast(1.6);mix-blend-mode:multiply"></div>'
    for x, y, w in ((452, 736, 445), (14, 787, 664)))
card = ('<div class="card" id=pc style="left:73px;top:440px;width:934px;height:1334px;background:#000">'
        '<div class=ab style="left:15px;top:8px;width:903px;height:1300px"><img class=ab src=assets/post.png style="left:0;top:0">' + hl + "</div></div>")

cut('const SC=[', 'SC.forEach((s,i)=>{s.a', '''const ISL=(i,o,T)=>{F.isl(i,o,T);o.h*=1+.3*Math.max(0,Math.sin(T*3-A[i][1]*.7))};
const SC=[
{bg:Y,F:ISL,cam:u=>CAM(26-u*.4,.68,-.75+u*.13,0,.5,0,250),h:`<div class="h k" style="left:72px;top:290px;font-size:215px">I built a<br>tiny AI about<br><span class=m>Sri Lanka.</span></div>`,f(T,e){ty($('.h',e),T,-1.2,.012,.4)}},
{bg:M,F:(i,o,T)=>F.wave(i,o,T,{...wm,hit:2.6}),mv:{d:.55,st:.3,hop:4,sw:1.5},cam:u=>CAM(15,.5,.2-u*.05,0,0,1,240),h:`<div class="h w" style="left:72px;top:470px;font-size:300px">Then this<br><span class=y>happened.</span></div>`,f(T,e){slam($('.h',e),T,2.55)}},
{bg:M,F:(i,o,T)=>F.wave(i,o,T,{...wm,hit:7.3}),cam:u=>CAM(15,.5,.11-u*.03,0,0,1,240),h:`<div class="h w" style="left:88px;top:262px;font-size:110px">Then this <span class=y>happened.</span></div>CARD`,
 f(T,e){st($('.h',e),1);const c=$('#pc',e),k=out(p(T,4.35,.7));st(c,T<4.35?0:1,`translateY(${(1-k)*1500}px) rotateX(${(1-k)*30}deg) scale(${.965+.012*p(T,5,6.4)})`);$$('.hl',e).forEach((q,j)=>{q.style.clipPath=`inset(0 ${(1-io(p(T,7.1+j*.4,.45)))*100}% 0 0)`})}},
{bg:Y,F:ISL,mv:{d:.9,st:.5,hop:3,sw:1.6},cam:u=>CAM(27,.7,-.8+u*.17,0,.4,0,130),h:`<div class="h k" style="left:72px;top:290px;font-size:200px">Thank you,<br><span class=m>Asela sir.</span></div><div class="t k" style="left:78px;top:668px;font-size:88px;font-weight:800">Back to building.</div><div class="tag" style="left:72px;top:1450px;font-size:62px;padding:18px 32px 24px">@_.shimmmyy._</div>`,
 f(T,e){ty($('.h',e),T,11.95);up($('.t',e),T,12.6);up($('.tag',e),T,12.9)}}
];
'''.replace('CARD', card))

s = s.replace('const CH=[];{', 'const CH=[];if(0){')
i = s.index('window.ready=')
j = s.index(" $$('.h,.t',scs)", i)
s = s[:i] + "window.ready=async()=>{await Promise.all(['400 40px G','600 40px G','800 40px G'].map(f=>document.fonts.load(f)));\n" + s[j:]
cut('ca.set((pv||s).bg)', ' const q=s.cam(u)', "ca.set((pv||s).bg);cb.set(s.bg);sc.background.lerpColors(ca,cb,io(p(T,s.a-.02,.3)));scr.style.opacity=0;pin.visible=false;\n")
i = s.index(' if(FACE){')
j = s.index(' await Promise.all([...document.images]')
s = s[:i] + s[j:]
s = s.replace('if(n.nodeType!=3)return;', "if(n.nodeType==1&&n.tagName=='SPAN')return split(n);if(n.nodeType!=3)return;")
open('build/story.js', 'w').write(s)

h = open('../index.html').read()
h = (h.replace('url(lib/', 'url(../lib/').replace('src=lib/', 'src=../lib/').replace('height:1060px', 'height:1920px')
      .replace('<div id=face></div><div id=seam></div><div id=cap><div></div></div>', ''))
i = h.index('<script src=build/timing.js>')
h = h[:i] + '<script>const TM={dur:15,words:[],cuts:[]},XPOST="",OLD=null,FACE=null</script><script src=build/story.js></script>\n'
open('story.html', 'w').write(h)
