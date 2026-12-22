from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import app,peers
import numpy as np
from copy import deepcopy

def example(deg=0,ratio=1,item='Chair',gap=30):
    base=[[[0,0],[120,0],[120,80],[0,80],[0,0]],[[15,10],[15,70],[105,70],[105,10]],[[10,25],[110,25]]]
    def create(lines,center,angle,scale,kind):
        a=np.deg2rad(angle)
        rotation=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
        moved=[(np.array(line)@rotation*scale+center).tolist() for line in lines]
        points=np.vstack(moved)
        return dict(type='Furniture',fine=True,item=kind,lines=moved,box=[*points.min(0),*points.max(0)])
    donor=create(base,[10,10],0,1,item)
    target=create(base[:-1]+[[[10,25],[60-gap/2,25]],[[60+gap/2,25],[110,25]]],[310,260],deg,ratio,'Chair')
    return [donor,target]

for angle in (0,37,90,180,270):
    pair=example(angle,.91)
    old=deepcopy(pair)
    mask=np.full((550,550),2,np.uint16)
    mask[:130,:150]=1
    peers.recover(pair,mask,pair,[[194,424,340,0,340,'LABEL']])
    assert pair[0]==old[0] and pair[1]['box']==old[1]['box']
    assert pair[1].get('peerCount')==1,angle
    assert pair[1]['lines'][:-1]==old[1]['lines']
    assert pair[1]['lines'][-1]==[old[1]['lines'][-2][-1],old[1]['lines'][-1][0]]
for pair in [example(item='Bed'),example(ratio=.5),example(gap=53)]:
    old=deepcopy(pair)
    peers.recover(pair,mask,pair,[])
    assert old==pair
print('Matched angle, scale, endpoints and negative controls passed')

# Reverse donor stroke order and verify the interior of a rounded repair.
pair=example()
pair[0]['lines'][-1]=[[120,35],[85,35],[78,33],[70,32],[62,33],[55,35],[20,35]]
peers.recover(pair,mask,pair,[[194,424,340,0,340,'LABEL']])
assert pair[1].get('peerCount')==1
line=pair[1]['lines'][-1]
assert len(line)>2 and all(a[0]<b[0] for a,b in zip(line,line[1:]))
print('Reversed curved stroke passed')
import library_furniture as lib
import tempfile
with tempfile.TemporaryDirectory() as folder:
    lib.STORE=Path(folder)/'examples.json'
    pair=example(37,.91)
    for b in pair:
        b['box']=list(map(float,b['box']))
    lib.prepare(pair,mask,pair)
    donor,target=pair
    target['index']=1
    labels=[[194,424,340,0,340,'LABEL']]
    res=lib.apply(dict(source=donor,targets=[target],texts=labels))
    assert len(res['edits'])==1 and res['matched']==1
    assert lib.remember(donor)==lib.remember(donor)==1
    assert lib.STORE.exists()
    peers.recover([target],mask,pair,labels,lib.models(),False)
    assert target['learnedCount']==1
    assert lib.action(dict(op='clear'))['count']==0
print('Template choice, storage, reuse and deletion passed')
