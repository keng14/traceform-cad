"""Offline learning across independent reads of an isolated database."""
from pathlib import Path
import sys,tempfile,copy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import app,feedback,peers
import numpy as np

def item(deg=0,factor=1):
    lines=[[[0,0],[120,0],[120,80],[0,80],[0,0]],[[15,10],[15,70],[105,70],[105,10]],[[10,25],[40,25]],[[70,25],[110,25]]]
    a=np.deg2rad(deg)
    rot=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    shape=[(np.array(line)@rot*factor+[200,180]).tolist() for line in lines]
    pts=np.vstack(shape)
    return dict(type='Furniture',fine=True,item='Table',lines=shape,box=[*pts.min(0),*pts.max(0)])

with tempfile.TemporaryDirectory() as td:
    feedback.STORE=Path(td)/'decisions.sqlite3'
    src=item()
    def record(**changes):
        return feedback.update(dict(op='teach',lines=src['lines'],**changes))
    record(kind='Chair')
    target=item(37,.94)
    before=copy.deepcopy(target)
    assert feedback.apply([target])[1]==1 and target['item']=='Chair'
    assert target['box']==before['box'] and target['lines']==before['lines']
    record(kind='Chair',confirmed=True,accepted=src['lines'][:2]+[[[210,205],[310,205]]])
    pair=[item(90)]
    models,count=feedback.apply(pair)
    assert count==1 and models
    mask=np.ones((400,400),np.uint16)
    peers.recover(pair,mask,pair,[[0,395,395,0,395,'LABEL']],{},False,models)
    assert pair[0]['learnedCount']==1
    record(peer=False,heal=False)
    target=item()
    assert not feedback.apply([target])[0] and target['skipPeer'] and target['skipHeal']
    record(kind='Lines')
    pair=[item()]
    feedback.apply(pair)
    assert not pair
    feedback.update(dict(op='undo'))
    assert feedback.apply([item()])[1]==1
    other=item()
    other['lines']=[[[0,0],[100,0],[0,40],[0,0]]]
    assert feedback.apply([other])[1]==0
    feedback.update(dict(op='clear'))
    assert feedback.apply([item()])[1]==0
    print('Classification, positive repair, rejection, false positive, undo and clear passed.')

