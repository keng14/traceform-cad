"""Offline font exemplars. Only normalized binary glyphs are stored when Teach is clicked."""
import base64,json,math
from pathlib import Path
import cv2 as cv
import numpy as np

STORE=Path(__file__).parent/'font-examples.json'
def load():
    return json.loads(STORE.read_text(encoding='utf-8')) if STORE.exists() else []
def decode(code):
    a=np.frombuffer(base64.b64decode(code,validate=True),np.uint8)
    if len(a)!=144:raise ValueError('Invalid font sample.')
    return np.unpackbits(a).astype(np.float32)
def save(data):
    if data.get('clear'):
        rows=[]
    else:
        s=data['sample'];word=data['word'].strip()
        if not 1<=len(word)<=96 or len(s)>65:raise ValueError('Check sample text.')
        for code in s:decode(code)
        rows=[r for r in load() if r['sample'][0]!=s[0]]
        rows.append(dict(word=word,sample=s))
    tmp=STORE.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
    tmp.replace(STORE)
    return dict(count=len(rows))

def exemplar(img):
    def norm(a):
        x,y,w,h=cv.boundingRect(a)
        if not w or not h:return None
        f=min(46/w,22/h)
        w1,h1=max(1,round(w*f)),max(1,round(h*f))
        b=np.zeros((24,48),np.uint8)
        x1,y1=(48-w1)//2,(24-h1)//2
        b[y1:y1+h1,x1:x1+w1]=cv.resize(a[y:y+h,x:x+w]*255,(w1,h1),interpolation=cv.INTER_AREA)>105
        return base64.b64encode(np.packbits(b).tobytes()).decode()
    a=np.uint8(img<178)
    if not a.any() or a.mean()>.84:return []
    runs=np.flatnonzero(np.diff(np.r_[0,a.any(axis=0),0].astype(int))).reshape(-1,2)
    parts=[]
    if len(runs)<=64:
        for l,r in runs:
            if a[:,l:r].sum()>=2:parts.append(norm(a[:,l:r]))
    return [norm(a)]+parts

class Matcher:
    def __init__(self):
        samples=load()
        self.words=[];self.letters=[]
        for row in samples:
            word=row['word'];full,*glyphs=row['sample']
            self.words.append((decode(full),word))
            chars=word.replace(' ','')
            if len(chars)==len(glyphs):
                self.letters.extend((decode(g),ch) for g,ch in zip(glyphs,chars))
    def match(self,example):
        if not example or not self.words:return None
        def nearest(q,examples,limit):
            f=decode(q)
            best,code=limit,None
            for v,c in examples:
                score=(2*float(v@f))/max(1,float(v.sum()+f.sum()))
                if score>best:code,best=c,score
            return code
        result=nearest(example[0],self.words,.954)
        if result:return result
        if len(example)<3:return None
        chars=[nearest(g,self.letters,.947) for g in example[1:]]
        return ''.join(chars) if all(chars) else None

