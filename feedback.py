"""Offline, reversible example-based learning for classified furniture."""
from contextlib import closing
from pathlib import Path
import json,sqlite3
import cv2 as cv
import numpy as np
import peers
from library_furniture import KINDS

STORE=Path(__file__).with_name('furniture-feedback.sqlite3')

def connect():
    db=sqlite3.connect(STORE,timeout=10)
    db.execute('CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, signature BLOB, aspect REAL, changes TEXT)')
    return db

def describe(f):
    # Rotation-independent lookup key. No page coordinates or OCR values.
    tile=f[4]
    return min(np.packbits(np.rot90(tile,k)).tobytes() for k in range(4)),round(float(min(f[2])/max(f[2])),5)

def example(lines):
    f=peers.frame(dict(lines=lines))
    if f is None:raise ValueError('Choose a clearer block.')
    return [(a*f[2]*(400/max(f[2]))).round(4).tolist() for a in f[3]]

def update(p):
    op=p.get('op','count')
    if op=='count' and not STORE.exists():return dict(count=0)
    with closing(connect()) as db,db:
        if op=='clear':db.execute('DELETE FROM events')
        elif op=='undo':
            db.execute('DELETE FROM events WHERE id=(SELECT MAX(id) FROM events)')
        elif op=='teach':
            f=peers.frame(dict(lines=p['lines']))
            if f is None:raise ValueError('Choose a clearer block.')
            key,aspect=describe(f)
            changes={}
            if 'kind' in p:
                if p['kind'] not in (*KINDS,'','Lines'):raise ValueError('Invalid category')
                changes.update(kind=p['kind'],model=None)
            for channel in ('heal','peer'):
                if isinstance(p.get(channel),bool):
                    changes[channel]=p[channel]
                    if not p[channel]:changes['model']=None
            if p.get('confirmed') and p.get('kind') in KINDS:
                changes['model']=example(p['accepted'])
            if not changes:raise ValueError('Missing decision')
            db.execute('INSERT INTO events(signature,aspect,changes) VALUES(?,?,?)',
                       (key,aspect,json.dumps(changes,separators=(',',':'))))
        return dict(count=db.execute('SELECT COUNT(*) FROM events').fetchone()[0])

def apply(blocks):
    if not STORE.exists():return {},0
    # Latest explicit answer wins for that attribute. Undo restores the prior event.
    cases={}
    with closing(connect()) as db:
        for n,key,a,value in db.execute('SELECT * FROM events ORDER BY id'):
            state=cases.setdefault((key,a),{})
            state.update(json.loads(value),order=n)
    if not cases:return {},0
    known=[]
    for (key,a),state in cases.items():
        tile=np.unpackbits(np.frombuffer(key,np.uint8),count=97*97).reshape(97,97)
        near=cv.dilate(tile,np.ones((5,5),np.uint8))
        known.append((a,tile,near,state))
    models={};applied=0;retain=[]
    for b in blocks:
        if b['type']!='Furniture':
            retain.append(b);continue
        f=peers.frame(b)
        if f is None:
            retain.append(b);continue
        signature,aspect=describe(f)
        tile=f[4]
        near=cv.dilate(tile,np.ones((5,5),np.uint8))
        exact=cases.get((signature,aspect))
        best=(1.,exact['order'],exact) if exact else None
        for ratio,other,halo,state in (() if exact else known):
            if abs(aspect-ratio)>.085:continue
            score=0
            for k in range(4):
                coverage=(tile & np.rot90(halo,k)).sum()/max(1,tile.sum())
                if coverage<.9:continue
                reverse=(near & np.rot90(other,k)).sum()/max(1,other.sum())
                score=max(score,min(coverage,reverse)-abs(aspect-ratio)*.4)
            if score<(.975 if state.get('kind')=='Lines' else .92):continue
            if best is None or (score,state['order'])>best[:2]:best=(score,state['order'],state)
        if best is not None:
            score,_,state=best
            applied+=1
            b['feedbackMatch']=round(float(score),3)
            if 'kind' in state:
                if state['kind']=='Lines':continue
                b['item']=state['kind']
                if b['item']:b['fine']=True
            if not state.get('heal',True):b['skipHeal']=True
            if not state.get('peer',True):b['skipPeer']=True
            if state.get('model') and b.get('item') and not b.get('skipPeer'):
                model=peers.frame(dict(lines=state['model']))
                if model is not None:models[id(b)]=model
        retain.append(b)
    blocks[:]=retain
    return models,applied

