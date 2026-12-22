import sys, math
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'lib')]
import wallnet as wn, shapely as sh, numpy as np
def wall(a,b,t=12,kind='Walls'):
 return dict(type=kind,ids=[],arcs=[],lines=[list(wn.strip(np.array(a),np.array(b),t).exterior.coords)])
def check(bs,expected):
 stats={}
 wn.build(bs,np.zeros((400,400)),7200,stats,[],[])
 lines=[sh.LineString(l) for b in bs if b['type']=='Walls' for l in b['lines']]
 u=sh.union_all(lines)
 assert abs(sum(l.length for l in lines)-u.length)<.0001
 assert expected.equals(u),(expected,u)
 print('OK',stats)
box=sh.box
for end,top in [(95,105),(300,105),(300,20)]:
 check([wall((10,100),(end,100)),wall((100,top),(100,300),10)],box(10,94,max(105,end),106).union(box(95,min(94,top),105,300)).boundary)
door=dict(type='Doors',ids=[],arcs=[[60,100,50,0,math.pi/2]],lines=[[[60,100],[60,50]]])
win=wall((220,100),(280,100),12,'Windows')
check([wall((0,100),(400,100)),wall((0,100),(150,100)),door,win],sh.union_all([box(a,94,b,106).boundary for a,b in [(0,60),(110,220),(280,400)]]).difference(box(220,94,280,106).boundary))

# Two glazed bays between three filled piers, rotated through 90 degrees.
from architecture import facade_bands
image=np.full((120,400),255,dtype=np.uint8)
for x in (10,150,290):
 image[30:60,x:x+55]=0
for y in (39,45,51):
 image[y:y+2,10:345]=0
for gray,axis in ((image,0),(image.T,1)):
 bands=facade_bands(gray,axis,100)
 assert len(bands)==1 and list(bands[0][1])==[(65,150),(205,290)]
 assert all(len(rails)==3 for rails in bands[0][1].values())
image[30:60,65:150]=255
assert not facade_bands(image,0,100)

# A wall loop has an interior ring so hatch leaves the room empty.
walls=[wall((20,20),(280,20)),wall((20,280),(280,280)),wall((20,20),(20,280)),wall((280,20),(280,280))]
wn.build(walls,np.zeros((400,400)),7200,{},[],[])
assert len(walls)==1 and len(walls[0]['faces'])==2
print('Facade and room opening tests passed.')
