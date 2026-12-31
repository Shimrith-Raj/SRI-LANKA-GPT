// One set of 5,549 pieces (one per training passage) rearranges into every scene. seek(t) draws any moment.
const V=THREE,N=DOTS.length,PH=1060,W=TM.words,CUT=TM.cuts;
const cl=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),lerp=(a,b,x)=>a+(b-a)*x,p=(T,a,d)=>cl((T-a)/d);
const out=x=>1-Math.pow(1-cl(x),4),io=x=>{x=cl(x);return x<.5?4*x**3:1-Math.pow(-2*x+2,3)/2},back=x=>{x=cl(x);return 1+2.5*(x-1)**3+1.5*(x-1)**2};
const rnd=i=>{const x=Math.sin(i*127.1+11.7)*43758.5453;return x-Math.floor(x)};
const at=(s,w)=>{const f=W.find(q=>q[3]==s&&q[0].toLowerCase().replace(/[.,?:]/g,'')==w);if(!f)throw Error(`word "${w}" not in scene ${s}`);return f[1]};
const Y='#F5B82E',M='#7A1E3A',K='#14110F',WH='#FFF9EC',col=h=>new V.Color(h),cY=col(Y),cM=col(M),cK=col(K),cW=col(WH),T1=col(K);
const $=(s,r)=>r.querySelector(s),$$=(s,r)=>[...r.querySelectorAll(s)];
// ---------- text moves
const st=(e,o,tr)=>{e.style.opacity=o;if(tr!=null)e.style.transform=tr};
const up=(e,T,a,d=.4,y=60)=>{const k=out(p(T,a,d));st(e,T<a?0:cl(k*1.6),`translateY(${(1-k)*y}px)`)};
const ty=(e,T,a,g=.018,d=.5)=>{st(e,T<a?0:1);(e._l||=$$('.L',e)).forEach((l,j)=>{const k=back(p(T,a+j*g,d));st(l,cl(p(T,a+j*g,d*.35)),`translateY(${(1-k)*70}px) rotateX(${(1-k)*-100}deg)`)})};
const slam=(e,T,a,s=2.4)=>{const k=out(p(T,a,.26));st(e,T<a?0:cl(k*2),`scale(${lerp(s,1,k)})`);e.style.filter=k<1?`blur(${(1-k)*14}px)`:''};
const tilt=(e,T,a,r=18)=>{const k=out(p(T,a,.6)),w=Math.sin(T*1.5+r)*2;st(e,T<a?0:cl(k*2),`translateY(${(1-k)*260}px) rotateX(${(1-k)*45}deg) rotateY(${lerp(r,w,k)}deg)`)};
function split(e){[...e.childNodes].forEach(n=>{if(n.nodeType!=3)return;const f=document.createDocumentFragment();n.textContent.split(/( )/).forEach(w=>{if(w==' ')return f.append(' ');const s=document.createElement('span');s.className='wd';s.innerHTML=[...w].map(c=>`<span class=L>${c}</span>`).join('');f.append(s)});n.replaceWith(f)})}
// ---------- island
const LX=l=>WILP[0]+(l-80.03)*(BATTI[0]-WILP[0])/1.66,LZ=l=>WILP[1]+(l-8.45)*(BATTI[1]-WILP[1])/-.73;
const pos=(lon,lat)=>[LX(lon)*10,LZ(lat)*10],ANU=pos(80.40,8.31),ELLA=pos(81.06,6.87);
const HI=[LX(80.72),LZ(6.95)],A=DOTS.map((d,i)=>{const q=((d[0]-HI[0])/.095)**2+((d[1]-HI[1])/.085)**2;return[d[0]*10,d[1]*10,.13+1.3*Math.exp(-q)*(.65+.5*rnd(i+20))+.12*rnd(i+33)]});
const KC=A.map(a=>{let n=0;for(const b of A){const x=b[0]-a[0],z=b[1]-a[1];if(x*x+z*z<.0625)n++}return n}),nm=Math.max(...KC);
const RP=[M,'#8f2a3c','#B8432F','#E8792B','#FFD98A',WH].map(col);
const IC=A.map((a,i)=>{const e=cl((a[2]-.13)/1.45);if(KC[i]/nm<.74)return cK;if(rnd(i+7)<.05&&e<.1)return col('#0b6f66');const q=cl(e*1.7+(rnd(i+91)-.5)*.14)*4.9,f=Math.floor(q);return RP[f].clone().lerp(RP[Math.min(5,f+1)],q-f)});
const r0=10*SP*.53;
// ---------- shapes drawn from a glyph
function glyph(draw,w,h,H,layers){const c=document.createElement('canvas');c.width=w;c.height=h;const g=c.getContext('2d',{willReadFrequently:true});g.textAlign='center';g.textBaseline='middle';draw(g);const D=g.getImageData(0,0,w,h).data;
 const cells=s=>{const o=[];for(let y=s/2;y<h;y+=s)for(let x=s/2;x<w;x+=s)if(D[(Math.floor(y)*w+Math.floor(x))*4+3]>120)o.push([x,y]);return o};
 let lo=2,hi=60;for(let j=0;j<18;j++){const m=(lo+hi)/2;cells(m).length*layers>N?lo=m:hi=m}const u=H/h,s=hi*u,o=[];for(let l=0;l<layers;l++)for(const[x,y]of cells(hi))o.push([(x-w/2)*u,(h-y)*u,(l-(layers-1)/2)*s]);return{o,s}}
let QM,LT;
const F={
 isl:(i,o)=>{o.x=A[i][0];o.z=A[i][1];o.h=A[i][2];o.r=r0;o.c=IC[i]},
 wave:(i,o,T,a)=>{o.x=(i%74-36.5)*.25;o.z=(Math.floor(i/74)-50)*.25+4;o.r=.12;const d=Math.hypot(o.x,o.z-1),w=Math.sin(d*1.4-T*3),q=T>a.hit?Math.max(0,1-Math.abs(d-(T-a.hit)*12)/1.5)*Math.max(0,1-(T-a.hit)/1.2):0;o.h=.3+.24*w+.1*rnd(i)+q*1.3;o.c=T1.clone().set(a.c0).lerp(a.c1,cl(.1*w+rnd(i+3)*.14+q))},
 glyph:(G,i,o,c)=>{const q=G.o[i];if(!q){o.r=0;o.x=0;o.y=2;o.z=0;o.h=.01;o.c=cK;return}o.x=q[0];o.y=q[1];o.z=q[2];o.r=G.s*.53;o.h=G.s*.96;o.c=c(i,q)},
 tiles:(i,o,T,a)=>{const t=Math.floor(i/27);if(t>=200){o.r=0;o.x=rnd(i)*8-4;o.z=0;o.c=cM;o.h=.01;return}const j=i%27,cx=t%20,cz=Math.floor(t/20),k=back(p(T,a+(cx+cz)*.028+rnd(t)*.12,.35));
  o.x=(cx-9.5)*.47+(j<25?(j%5-2)*.078:0);o.z=(cz-4.5)*.47+(j<25?(Math.floor(j/5)-2)*.078:0);o.r=.046*cl(k*3);o.y=(1-k)*3.5;const w=Math.max(0,Math.sin(T*3.4-(cx+cz)*.42));o.h=.16+.32*w*w;o.c=T1.clone().copy(cY).lerp(cW,w*w*.75)},
 bars:(i,o,T,a)=>{const b=i%2,j=Math.floor(i/2),x=j%100,y=Math.floor(j/100);if(y>=26){o.r=0;o.x=0;o.z=0;o.h=.01;o.c=cM;return}
  const z=y%13,l=Math.floor(y/13),v=(b?127:54)/2*io(p(T,a[b],b?1.5:1)),on=x+(z+.5)/13<v+1e-6;o.x=(x-49.5)*.094;o.z=BZ[b]+(z-6)*.094;o.r=.05;o.y=on?l*.32:0;o.h=on?.32:(l?.01:.1);o.c=on?(b?cY:GR):TR},
};
const BZ=[-.05,3.05],GR=col('#B9B2AE'),TR=col('#5d1429');
const CAM=(d,el,az,tx=0,ty=0,tz=0,oy=170)=>({p:[tx+d*Math.cos(el)*Math.sin(az),ty+d*Math.sin(el),tz+d*Math.cos(el)*Math.cos(az)],t:[tx,ty,tz],oy});
// ---------- moments tied to words
const tP2=Math.min(CUT[1]-.95,Math.max(1.9,at(0,'tiny'))),t54=at(4,'54')-.1,t127=at(4,'127')-.1,tA=at(5,'putting')-.1,tX=at(5,'anuradhapura')+.35,tE=tX+.75,tSi=at(6,'sinhala')-.1,tTa=at(6,'tamil')-.1,tKB=at(7,"let's")-.1;
const HIT=[[tP2,.9],[CUT[1]+.1,.4],[CUT[2],.7],[CUT[3],.5],[t54+.9,.5],[t127+1.4,1],[tA+.35,.7],[tX,1],[tE+.5,.7],[tSi,.7],[tTa,.7],[tKB,1]];
const wy={c0:'#e5a51d',c1:cW},wm={c0:'#6b1731',c1:cY};
const SC=[
{bg:Y,F:(i,o,T)=>F.wave(i,o,T,{...wy,hit:T<tP2?.1:tP2}),cam:u=>CAM(13,.5,-.25+u*.08,0,0,1,330),
 h:`<div class="card" id=old style="left:240px;top:236px;width:600px;height:735px"><img id=oi class=ab style="left:-30px;top:-118px;width:660px"></div><div class="h k" id=p2 style="left:120px;top:440px;font-size:330px">Part 2</div>`,
 f(T,e){const k=io(p(T,tP2-.1,.3)),w=Math.sin(T*1.6)*5;$('#oi',e).src=OLD?OLD(T):'';const c=$('#old',e);st(c,1-k,`rotateY(${-9+w}deg) rotateX(3deg) scale(${1+T*.015-k*.4}) translateY(${-k*200}px)`);slam($('#p2',e),T,tP2)}},
{bg:M,F:(i,o,T)=>F.wave(i,o,T,{...wm,hit:at(1,'shared')}),cam:u=>CAM(13,.5,.2-u*.05,0,0,1,330),h:`<div id=xp class="card" style="left:90px;top:252px;width:900px;height:700px;background:#fff">${XPOST}</div>`,
 f(T,e){tilt($('#xp',e),T,CUT[1]+.05,-40);const k=p(T,CUT[1]+.6,CUT[2]-CUT[1]);if(T>CUT[1]+.65)$('#xp',e).style.transform+=` scale(${1+.045*k})`}},
{bg:Y,F:(i,o,T)=>F.glyph(QM,i,o,(i,q)=>q[2]<0?cK:rnd(i)<.1?col('#a23a58'):cM),mv:{d:.9,st:.6,hop:1.5,sw:1.5},cam:u=>CAM(15.2,.1,-.45+Math.sin(u*.9)*.5,-2.95*Math.cos(.0),3.1,0,110),h:`<div class="h k" style="left:72px;top:262px;font-size:205px">Is it<br>actually<br>good?</div>`,f(T,e){ty($('.h',e),T,CUT[2]+.15)}},
{bg:M,F:(i,o,T)=>F.tiles(i,o,T,CUT[3]+.1),mv:{d:.1,st:.02,hop:0,sw:0},cam:u=>CAM(lerp(18.6,17.4,io(u/6)),1.08,Math.sin(u*.6)*.07,0,0,0,205),h:`<div class="h w" style="left:72px;top:258px;font-size:125px">200 unseen questions</div><div class="t y" style="left:74px;top:378px;font-size:72px">fully offline</div>`,
 f(T,e){ty($('.h',e),T,CUT[3]+.1);up($('.t',e),T,Math.min(at(3,'fully')-.1,CUT[4]-1.2))}},
{bg:M,F:(i,o,T)=>F.bars(i,o,T,[t54,t127]),mv:{d:.5,st:.25,hop:.8,sw:0},cam:u=>CAM(17.2,1.02,0,0,0,0,45),h:[0,1].map(b=>`<div class="t w lb" style="left:72px;font-size:66px">${b?'My model':'Original model'}</div><div class="h nb" style="right:72px;font-size:150px;color:${b?Y:'#CFC8C4'}"><span class=n>0</span><span style="font-size:72px;font-weight:600">/200</span></div>`).join(''),
 f(T,e){const L=$$('.lb',e),Q=$$('.nb',e);[t54,t127].forEach((a,b)=>{const y=proj(-4.7,.6,BZ[b]-.65)[1];L[b].style.top=y-88+'px';Q[b].style.top=y-140+'px';up(L[b],T,CUT[4]+.15+b*.12);up(Q[b],T,CUT[4]+.2+b*.12);$('.n',Q[b]).textContent=Math.round((b?127:54)*io(p(T,a,b?1.5:1)))})}},
{bg:Y,F:F.isl,mv:{d:.8,st:.5,hop:2.4,sw:1.2},cam:u=>CAM(lerp(28,27,io(u/5)),1.0,-.12+u*.035,0,0,0,175),h:`<div class="h k" style="left:72px;top:256px;font-size:130px">Still makes mistakes.</div><div class=tag id=l1>Anuradhapura</div><div class=tag id=l2>Ella</div><div class="tag" id=l3 style="background:var(--m)">Nine Arch Bridge</div><svg id=xx width=120 height=120 class=ab><path d="M16 16L104 104M104 16L16 104" stroke=#fff width=30 stroke-width=36 stroke-linecap=round /><path d="M16 16L104 104M104 16L16 104" stroke=#D3122A stroke-width=22 stroke-linecap=round /></svg>`,
 f(T,e){ty($('.h',e),T,CUT[5]+.1);const a=proj(ANU[0],.3,ANU[1]),b=proj(ELLA[0],.6,ELLA[1]),P=proj(pin.position.x,pin.position.y+1.9,pin.position.z),set=(q,x,y)=>{const n=$(q,e);n.style.left=x+'px';n.style.top=y+'px';return n};
  up(set('#l1',a[0]-370,a[1]-40),T,tA+.3,.3,20);up(set('#l2',b[0]+80,b[1]-40),T,tE+.45,.3,20);const n=set('#l3',P[0]+52,P[1]-34);st(n,p(T,tA+.3,.2));const k=back(p(T,tX,.25)),x=set('#xx',a[0]-60,a[1]-60);st(x,T<tX?0:1,`scale(${lerp(2.2,1,k)})`)}},
{bg:M,F:(i,o,T)=>{F.glyph(LT,i,o,(i,q)=>q[0]<0?(rnd(i)<.12?cW:cY):(rnd(i)<.12?cY:cW));if(LT.o[i]){const k=back(p(T,CUT[6]+(LT.o[i][0]<0?.25:.8)+rnd(i)*.3,.5));o.y+=(1-k)*(4+4*rnd(i+5));o.r*=cl(k*4)}},mv:{d:.4,st:.1,hop:0,sw:0},cam:u=>CAM(16.5,.12,-.35+u*.12,0,2.1,0,232),h:`<div class="h w" style="left:72px;top:256px;font-size:128px">Next: more accuracy</div><div class="h y" style="left:72px;top:384px;font-size:128px">Sinhala + Tamil</div>`,
 f(T,e){const h=$$('.h',e);ty(h[0],T,Math.min(at(6,'next')-.1,CUT[7]-1.6));ty(h[1],T,Math.min(tSi,CUT[7]-1.2))}},
{bg:Y,F:(i,o,T)=>{F.isl(i,o,T);o.h*=1+.35*Math.max(0,Math.sin(T*3-A[i][1]*.7))},mv:{d:.9,st:.5,hop:3,sw:1.6},cam:u=>CAM(26,.72,-.9+u*.2,0,.2,0,215),h:`<div class="h k" style="left:72px;top:256px;font-size:190px">Keep building.</div><div class="t m" style="left:76px;top:424px;font-size:82px;font-weight:800">@_.shimmmyy._</div>`,
 f(T,e){ty($('.h',e),T,Math.min(tKB,TM.dur-2.6));up($('.t',e),T,Math.min(tKB+.45,TM.dur-2.2))}}
];
SC.forEach((s,i)=>{s.a=CUT[i];s.b=CUT[i+1]??1e9;s.E=document.createElement('div');s.E.className='sc ab';s.E.style.cssText='inset:0;width:1080px;height:1060px';s.E.innerHTML=s.h;scs.append(s.E)});
$$('.h',scs).forEach(e=>{if(e.id!='p2'&&!e.matches('.nb'))split(e)});
// ---------- 3D
const rn=new V.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});rn.setSize(1080,PH);rn.shadowMap.enabled=true;rn.shadowMap.type=V.PCFSoftShadowMap;gl.append(rn.domElement);
const sc=new V.Scene;sc.background=col(Y);const cm=new V.PerspectiveCamera(35,1080/PH,.1,150);
sc.add(new V.HemisphereLight('#fff','#b08a78',1.75));const sun=new V.DirectionalLight('#fff1d6',2.5);sun.position.set(-9,13,8);sun.castShadow=true;sun.shadow.mapSize.set(2048,2048);Object.assign(sun.shadow.camera,{left:-10,right:10,top:11,bottom:-11,near:1,far:45});sun.shadow.bias=-.0006;sun.shadow.normalBias=.03;sc.add(sun);
const gd=new V.Mesh(new V.PlaneGeometry(200,200),new V.ShadowMaterial({opacity:.28}));gd.rotation.x=-Math.PI/2;gd.receiveShadow=true;sc.add(gd);
const geo=new V.CylinderGeometry(1,1,1,6);geo.translate(0,.5,0);const im=new V.InstancedMesh(geo,new V.MeshLambertMaterial({flatShading:true}),N);im.castShadow=im.receiveShadow=true;im.frustumCulled=false;sc.add(im);
const pin=new V.Group;{const m=new V.MeshLambertMaterial({color:'#D3122A'}),a=new V.Mesh(new V.SphereGeometry(.55,32,24),m),b=new V.Mesh(new V.ConeGeometry(.42,1.3,32),m),c=new V.Mesh(new V.SphereGeometry(.24,24,16),new V.MeshLambertMaterial({color:'#fff'}));a.position.y=1.75;b.position.y=.65;b.rotation.x=Math.PI;c.position.set(0,1.95,.42);pin.add(a,b,c);pin.traverse(q=>q.castShadow=true)}sc.add(pin);
const v3=new V.Vector3;function proj(x,y,z){v3.set(x,y,z).project(cm);return[(v3.x+1)*540,(1-v3.y)*PH/2]}
const Oa={},Ob={},mt=new V.Matrix4,qt=new V.Quaternion,eu=new V.Euler,v1=new V.Vector3,v2=new V.Vector3,ca=col(K),cb=col(K);
const ev=(s,i,o,T)=>{o.y=0;s.F(i,o,T);return o};
// ---------- captions: short chunks, spoken word in yellow
const CH=[];{let q=[];W.forEach((w,i)=>{q.push(i);const len=q.map(j=>W[j][0]).join(' ').length,n=W[i+1];if(/[.,?:]$/.test(w[0])||!n||n[3]!=w[3]||len+1+n[0].length>21){CH.push(q);q=[]}})}
window.ready=async()=>{await Promise.all(['400 40px G','600 40px G','800 40px G'].map(f=>document.fonts.load(f)));await document.fonts.load('800 40px SI','අ');await document.fonts.load('800 40px TA','அ');
 QM=glyph(g=>{g.font='800 1000px G';g.fillText('?',300,480)},600,900,7.4,4);
 LT=glyph(g=>{g.font='800 620px SI';g.fillText('අ',330,340);g.font='800 480px TA';g.fillText('அ',960,340)},1280,640,4.7,3);
 $$('.h,.t',scs).forEach(e=>{const l=e.offsetLeft,w=e.offsetWidth,m=1008-l;if(l>=0&&w>m)e.style.fontSize=Math.floor(parseFloat(getComputedStyle(e).fontSize)*m/w)+'px'})};
window.DUR=TM.dur;
window.seek=async T=>{const n=SC.findIndex(s=>T>=s.a&&T<s.b),s=SC[n],pv=SC[n-1],u=T-s.a;SC.forEach((q,i)=>q.E.style.display=i==n?'':'none');
 const mv=Object.assign({d:.6,st:.35,hop:1.2,sw:0},s.mv),tot=mv.d+mv.st;
 for(let i=0;i<N;i++){const o=ev(s,i,Ob,T);cb.copy(o.c);let k=1,a;if(pv&&u<tot){k=io(p(T,s.a+rnd(i)*mv.st,mv.d));if(k<1){a=ev(pv,i,Oa,T);ca.copy(a.c)}}
  if(k<1){const h=Math.sin(k*3.1416),w=h*mv.sw,g=rnd(i+60)*6.283+k*4;v1.set(lerp(a.x,o.x,k)+Math.cos(g)*w,lerp(a.y,o.y,k)+h*mv.hop*(.4+rnd(i+61)),lerp(a.z,o.z,k)+Math.sin(g)*w);eu.set(h*3,0,h*2);v2.set(lerp(a.r,o.r,k),lerp(a.h,o.h,k),0);cb.lerpColors(ca,cb,k)}
  else{v1.set(o.x,o.y,o.z);eu.set(0,0,0);v2.set(o.r,o.h,0)}v2.x=Math.max(1e-4,v2.x);v2.z=v2.x;v2.y=Math.max(.001,v2.y);mt.compose(v1,qt.setFromEuler(eu),v2);im.setMatrixAt(i,mt);im.setColorAt(i,cb)}
 im.instanceMatrix.needsUpdate=im.instanceColor.needsUpdate=true;
 ca.set((pv||s).bg);cb.set(s.bg);sc.background.lerpColors(ca,cb,io(p(T,s.a-.02,.3)));const css='#'+sc.background.getHexString();scr.style.background=`linear-gradient(${css} 420px,${css}00 560px)`;scr.style.opacity=[1,0,3].includes(n)?0:n==2?0:1;
 pin.visible=n==5&&T>tA;if(pin.visible){const d=back(p(T,tA,.4)),k=io(p(T,tE,.6));pin.position.set(lerp(ANU[0],ELLA[0],k),.25+k*.3+(1-d)*7+Math.sin(k*3.14)*2.6,lerp(ANU[1],ELLA[1],k))}
 const q=s.cam(u);let P=q.p,G=q.t,oy=q.oy;if(pv&&u<.8){const k=io(u/.8),a=pv.cam(T-pv.a);P=P.map((v,j)=>lerp(a.p[j],v,k));G=G.map((v,j)=>lerp(a.t[j],v,k));oy=lerp(a.oy,oy,k)}
 let sx=0,sy=0,z=1;HIT.forEach(([t,m])=>{const d=T-t;if(d>=0&&d<.5){const e=Math.exp(-d*9)*m;sx+=Math.sin(d*70)*9*e;sy+=Math.cos(d*83)*10*e;z-=.03*e}});
 cm.position.set(...P);cm.lookAt(...G);cm.fov=35*z;cm.setViewOffset(1080,PH,sx,-oy+sy,1080,PH);cm.updateProjectionMatrix();cm.updateMatrixWorld();rn.render(sc,cm);scs.style.transform=`translate(${-sx*.6}px,${-sy*.6}px)`;
 s.f(T,s.E);
 if(FACE){const src=FACE(T);let g=$('img',face);if(!g){face.innerHTML='<img>';g=$('img',face)}g.src=src}else if(!face.innerHTML)face.innerHTML=`<svg width=1080 height=860><g fill=none stroke=#7d726b stroke-width=6 stroke-dasharray="22 18"><ellipse cx=540 cy=350 rx=155 ry=200 /><path d="M180 860C190 660 350 610 540 610S890 660 900 860"/></g><text x=540 y=345 fill=#FFF9EC font-family=G font-size=58 font-weight=800 text-anchor=middle>You, talking</text><text x=540 y=405 fill=#b9aea6 font-family=G font-size=40 text-anchor=middle>talking.mp4</text></svg>`;
 const g=[...CH].reverse().find(g=>T>=W[g[0]][1]-.05),d=cap.firstElementChild,lt=g&&g==CH.at(-1)&&T>W[g.at(-1)][2]+.6;cap.style.display=g&&!lt?'':'none';
 if(g){d.innerHTML=g.map(i=>T>=W[i][1]-.03&&!(W[i+1]&&T>=W[i+1][1]-.03)?`<i>${W[i][0]}</i>`:W[i][0]).join(' ');d.style.transform=`translateY(-50%) scale(${.88+.12*back(p(T,W[g[0]][1]-.05,.16))})`}
 await Promise.all([...document.images].filter(i=>i.src&&i.offsetParent).map(i=>i.decode().catch(()=>{})))};
