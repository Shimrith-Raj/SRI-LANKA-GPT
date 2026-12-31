"""Work out when each word is said -> build/timing.json
With assets/talking.* (or voiceover.*): offline forced alignment (pocketsphinx, nothing uploaded).
Without: evenly paced from the script's time table."""
import json,re,subprocess,glob,os
os.chdir(os.path.dirname(os.path.abspath(__file__)));os.makedirs('build',exist_ok=True)
S=json.load(open('script.json'));words=[]
for si,s in enumerate(S):
    for m in re.finditer(r'([^\s{]+)(?:\{([^}]*)\})?',s['text']):
        spoken=re.findall(r"[a-z']+",(m[2] or m[1]).lower().replace('-',' '))
        words.append(dict(w=m[1],sc=si,say=spoken))
src=next((f for k in('talking','voiceover') for f in sorted(glob.glob(f'assets/{k}.*'))),None)
SAY={'sri':['S R IY','SH R IY'],'lanka':['L AA NG K AH','L AE NG K AH'],'ai':['EY AY'],'asela':['AH S EY L AH','AA S EH L AH','AH S EH L AH'],'sinhala':['S IH N HH AH L AH','S IH NG HH AH L AH','S IH N HH AA L AH'],
 'tamil':['T AE M IH L','T AH M IH L'],'anuradhapura':['AH N UH R AA D AH P UH R AH','AH N UW R AA D AH P UW R AH','AA N UH R AA DH AH P UH R AH'],'advisory':['AE D V AY Z ER IY']}
trim=0
if src:
    import numpy as np
    from pocketsphinx import Decoder
    pcm=subprocess.check_output(['ffmpeg','-v','error','-i',src,'-vn','-af','highpass=f=80,loudnorm=I=-18','-ar','16000','-ac','1','-f','s16le','-'])
    def align(ws,a=0,b=None,beams=((1e-48,7e-29),(1e-150,1e-120))):
        """exact word times for ws inside seconds a..b, or None"""
        toks=[(x,w) for w in ws for x in w['say']];chunk=pcm[int(a*16000)*2:(int(b*16000)*2 if b else None)]
        for bm,wb in beams:
            d=Decoder(samprate=16000,lm=None,loglevel='FATAL',beam=bm,pbeam=bm,wbeam=wb)
            for k,v in SAY.items():
                for i,p in enumerate(v): d.add_word(k if i==0 and d.lookup_word(k) is None else f'{k}({i+7})',p,True)
            miss=[x for x,_ in toks if d.lookup_word(x) is None]
            if miss: raise SystemExit(f'No pronunciation for {miss}: add them to SAY in timing.py')
            d.set_align_text(' '.join(x for x,_ in toks));d.start_utt();d.process_raw(chunk,full_utt=True);d.end_utt()
            seg=[s for s in (d.seg() or []) if not re.match(r'<|\[|\+|\(',s.word)]
            if len(seg)==len(toks):
                for w in ws: w.pop('t',None)
                for s,(x,w) in zip(seg,toks): w.setdefault('t',a+s.start_frame/100);w['e']=a+s.end_frame/100
                return True
    if not align(words):
        # sentence by sentence: put each sentence break on the pause that best fits its expected length
        x=np.frombuffer(pcm,'<i2').astype(float);n=len(x)//160;db=20*np.log10(np.sqrt((x[:n*160].reshape(n,160)**2).mean(1))+1)
        loud=db>np.percentile(db,95)-28;idx=np.flatnonzero(loud);on,off=idx[0]/100,(idx[-1]+1)/100
        gaps=[(on,on)]+[(p/100,q/100) for p,q in zip(idx[:-1]+1,idx[1:]) if q-p>=12]+[(off,off)]
        sents=[];cur=[]
        for w in words:
            cur.append(w)
            if re.search(r'[.?!]$',w['w']): sents.append(cur);cur=[]
        if cur: sents.append(cur)
        size=[sum(len(t)*.5+1.2 for w in q for t in w['say']) for q in sents];talk=lambda i,j:gaps[j][0]-gaps[i][1]
        rate=(off-on-sum(sorted((g[1]-g[0] for g in gaps),reverse=True)[:len(sents)-1]))/sum(size)
        G=len(gaps);cost=np.full((len(sents)+1,G),1e9);back=np.zeros_like(cost,int);cost[0,0]=0
        for k,z in enumerate(size):
            for j in range(1,G):
                for i in range(j):
                    if cost[k,i]<1e9 and talk(i,j)>.15:
                        c=cost[k,i]+np.log(talk(i,j)/(rate*z))**2*z-.6*min(gaps[j][1]-gaps[j][0],.6)
                        if c<cost[k+1,j]: cost[k+1,j]=c;back[k+1,j]=i
        if cost[-1,-1]>=1e9: raise SystemExit('Could not find the sentences in the recording. Leave a short pause between sentences, and check script.json matches what was said.')
        j=G-1;cut=[j]
        for k in range(len(sents),0,-1): j=back[k,j];cut.append(j)
        cut.reverse();bad=[]
        for q,i,j in zip(sents,cut,cut[1:]):
            a,b=gaps[i][1],gaps[j][0]
            if not align(q,max(0,a-.1),b+.1):
                bad.append(' '.join(w['w'] for w in q));L=[sum(len(t)*.5+1.2 for t in w['say']) for w in q];t=a
                for w,l in zip(q,L): w['t']=t;t+=l/sum(L)*(b-a);w['e']=t
        print('matched sentence by sentence;',len(sents)-len(bad),'of',len(sents),'exact')
        for q in bad: print('! paced evenly, check captions here:',q)
    trim=max(0,words[0]['t']-.25)
    for w in words: w['t']-=trim;w['e']-=trim
    dur=words[-1]['e']+1.8
else:
    for si,s in enumerate(S):
        W=[w for w in words if w['sc']==si];L=[sum(len(x)*.5+1.2 for x in w['say'])+(2.2 if re.search(r'[.,?:]$',w['w']) else 0) for w in W]
        a=s['start']+.12;span=min(s['end']-s['start']-.35,sum(L)*.105);t=a
        for w,l in zip(W,L): w['t']=t;t+=l/sum(L)*span;w['e']=t
    dur=45
cuts=[0]+[round(next(w['t'] for w in words if w['sc']==i)-.1,3) for i in range(1,len(S))]
out=dict(src=src,trim=round(trim,3),dur=round(dur,3),cuts=cuts,words=[[w['w'],round(w['t'],3),round(w['e'],3),w['sc']] for w in words])
json.dump(out,open('build/timing.json','w'),ensure_ascii=False);open('build/timing.js','w').write('const TM='+json.dumps(out,ensure_ascii=False)+';')
print('source:',src or 'NONE (script timings)','| length',out['dur'],'| cuts',cuts)
