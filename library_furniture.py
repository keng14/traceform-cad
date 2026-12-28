"""User-approved nearest-example furniture library, local to this installation."""
from pathlib import Path
import base64,json
import numpy as np
import peers

STORE=Path(__file__).with_name('furniture-examples.json')
KINDS=('Chair','Table','Bed','Sofa','Counter','Sink','Toilet','Basin')
def load():
    return json.loads(STORE.read_text('utf8')) if STORE.exists() else []

def save(values):
    tmp=STORE.with_suffix('.tmp')
    tmp.write_text(json.dumps(values,separators=(',',':')),'utf8')
    tmp.replace(STORE)

def remember(block):
    kind=block['item']
    if kind not in KINDS:raise ValueError('Choose a furniture type first.')
    template=peers.frame(block)
    if template is None:raise ValueError('Choose a clearer block.')
    _,_,scale,local,_,_=template
    # No raster, labels, world coordinates or inferred peer strokes are stored.
    entry=dict(item=kind,size=(scale/scale.max()).round(5).tolist(),
               lines=[p.round(5).tolist() for p in local])
    values=load()
    if entry not in values:
        if len(values)>=5000:raise ValueError('Template library is full.')
        save(values+[entry])
    return len(load())

def models():
    groups={}
    for entry in load():
        size=np.array(entry['size'])*400
        f=peers.frame(dict(lines=[np.array(line)*size for line in entry['lines']]))
        if f is not None:groups.setdefault(entry['item'],[]).append(f)
    return groups

def region(box):
    x,y,r,b=box
    start=np.floor([x,y]).astype(int)
    w,h=np.ceil([r,b]).astype(int)-start+1
    if min(start)<0 or min(w,h)<1 or max(w,h)>2000:raise ValueError('Invalid block bounds.')
    return start,int(w),int(h)

def prepare(blocks,mask,objects):
    ids={id(o):i for i,o in enumerate(objects,1)}
    for b in blocks:
        if b['type']!='Furniture' or peers.frame(b) is None:continue
        (x,y),w,h=region(b['box'])
        valid=mask[y:y+h,x:x+w]==ids[id(b)]
        if valid.shape==(h,w):
            b['footprint']=base64.b64encode(np.packbits(valid).tobytes()).decode()

def apply(payload):
    source=payload['source']
    if source.get('item') not in KINDS:raise ValueError('Choose a furniture type first.')
    f=peers.frame(source)
    if f is None:raise ValueError('Choose a clearer block.')
    edits=[];matched=0
    for b in payload['targets']:
        if b.get('item')!=source['item'] or not b.get('footprint'):continue
        target=peers.frame(b)
        if target is None:continue
        model=f
        if payload.get('normalize'):
            ratio=np.sqrt(np.prod(target[2])/np.prod(f[2]))
            model=(*f[:2],f[2]*ratio,*f[3:])
        hits=peers.matches(target,[(0,model)])
        if not hits:continue
        matched+=1
        tips=peers.ends(b['lines'])
        if not 2<=len(tips)<=180:continue
        offset,w,h=region(b['box'])
        raw=np.frombuffer(base64.b64decode(b['footprint']),np.uint8)
        owned=np.unpackbits(raw,count=w*h).reshape(h,w)
        links=peers.transfer(b,target,hits,tips,owned,1,payload['texts'],offset)
        if links:edits.append(dict(index=b['index'],lines=links))
    return dict(edits=edits,matched=matched)

def action(payload):
    op=payload.get('op')
    if op=='apply':return apply(payload)
    if op=='remember':return dict(count=remember(payload['source']))
    if op in ('list','remove'):
        entries=load()
        if op=='remove' and payload.get('entry') in entries:
            entries.remove(payload['entry'])
            save(entries)
        return dict(count=len(entries),entries=entries)
    if op=='clear':STORE.unlink(missing_ok=True)
    return dict(count=len(load()))

