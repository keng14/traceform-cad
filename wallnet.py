"""Build one continuous double-line wall outline per connected wall network."""
import math
import numpy as np
import shapely as sh
from shapely.geometry import LineString, Polygon
from collections import defaultdict

def unit(v):
    return v/np.linalg.norm(v)
def strip(p,q,t):
    n=unit(q-p)[::-1]*[-1,1]*t/2
    return Polygon([p+n,q+n,q-n,p-n])
def measured(gray,p,q,d):
    # Recover printed stroke width for walls previously traced as single lines.
    v=unit(q-p);normal=v[::-1]*[-1,1]
    steps=np.arange(-max(3,int(.28*d)),max(3,int(.28*d))+1)
    loc=p+(q-p)*np.linspace(.13,.87,21)[:,None]
    pts=np.rint(loc[:,None,:]+steps[None,:,None]*normal).astype(int)
    h,w=gray.shape
    ink=gray[np.clip(pts[:,:,1],0,h-1),np.clip(pts[:,:,0],0,w-1)]<165
    widths=[]
    for row in ink:
        blanks=steps[~row]
        a=blanks[blanks<0];b=blanks[blanks>0]
        if len(a) and len(b) and row[len(row)//2]:
            widths.append(b[0]-a[-1]-1)
    if len(widths)>=7:return float(np.median(widths))
    return None

def members(geom,kind):
    if geom.geom_type==kind:
        if not geom.is_empty:yield geom
    elif hasattr(geom,'geoms'):
        for g in geom.geoms:yield from members(g,kind)

def build(blocks,gray,mm,stats,paths,straight):
    h,w=gray.shape
    d=max(8,900*w/mm if mm and 2800<mm<400000 else max(w,h)/35)
    walls=[];openings=[];preserve=[];windows=[]
    for b in blocks:
        kind=b['type']
        pts=np.asarray(b['lines'][0],float)
        if kind=='Walls':
            if len(pts)==5:
                p=(pts[0]+pts[3])/2;q=(pts[1]+pts[2])/2
                thickness=math.dist(pts[0],pts[3])
            else:
                p,q=pts[:2];thickness=measured(gray,p,q,d)
            if math.dist(p,q)>1.e-4:walls.append([b,p,q,thickness])
            continue
        preserve.append(b)
        if kind=='Windows':
            windows.append(Polygon(pts))
            openings.append(((pts[0]+pts[3])/2,(pts[1]+pts[2])/2,math.dist(pts[0],pts[3])))
        elif kind=='Doors' and b['arcs']:
            x,y,r,a,z=b['arcs'][0]
            edge=max([[x+r*math.cos(t),y-r*math.sin(t)] for t in (a,z)],key=lambda pt:math.dist(pt,pts[-1]))
            openings.append((np.array([x,y],float),np.array(edge),0))
    if not walls:return paths,straight
    widths=[s[3] for s in walls if s[3] and .06*d<s[3]<.32*d]
    fallback=float(np.median(widths)) if widths else .135*d
    stats['inferred']=sum(s[3] is None for s in walls)
    origins=[];polys=[];axes=[]
    for b,p,q,t in walls:
        t=t or fallback
        origins.append(b);polys.append(strip(p,q,t));axes.append((p,q,t,unit(q-p)))
    index=sh.STRtree(polys)
    links=[]
    # Bring paired perpendicular ends all the way to the outer corner.
    # T contacts stop at the receiving face. True X intersections need no extension.
    for i,(p,q,t,v) in enumerate(axes):
        for j in index.query(polys[i].buffer(.20*d)):
            if j==i:continue
            a,b,s,u=axes[j]
            dot=float(u@v)
            if abs(dot)>.99999:
                if j<i or abs(t-s)>.08*d:continue
                if abs((a-p)@np.array([-v[1],v[0]]))>min(.045*d,min(s,t)*.35):continue
                x,y=min(((x,y) for x in [p,q] for y in [a,b]),key=lambda pair:math.dist(*pair))
                if .001<math.dist(x,y)<min(.16*d,max(s,t)) and (x-y)@(p+q-2*x)>0 and (y-x)@(a+b-2*y)>0:
                    delta=(y-x)@v
                    links.append(strip(x,x+delta*v,min(t,s)))
                continue
            if abs(dot)>.0001:continue
            hit=p+v*((a-p)@v)
            dist=(hit-a)@u
            if dist<-(t/2+.16*d) or dist>math.dist(a,b)+t/2+.16*d:continue
            gap=min(math.dist(hit,a),math.dist(hit,b))
            for x,sign in ((p,-1),(q,1)):
                off=(hit-x)@v*sign
                if not -s/2-.001<=off<=s/2+.16*d:continue
                target=hit+v*sign*(s/2 if gap<t/2+.16*d else -s/2)
                if (target-x)@v*sign>.0001:links.append(strip(x-v*sign*.001,target,t))
    # Boolean subtraction is last, so corner repairs cannot close an opening.
    cutters=list(windows)
    for a,b,t in openings:
        if math.dist(a,b)<.001:continue
        u=unit(b-a);n=np.array([-u[1],u[0]])
        depth=t/2
        for j in index.query(LineString([a,b]).buffer(.35*d)):
            p,q,s,v=axes[j]
            if abs(u@v)<.998:continue
            offset=abs((p-a)@n)
            if offset<=max(s*.8,.11*d):depth=max(depth,offset+s/2)
        cutters.append(strip(a,b,2*(max(depth,d*.09)+.03)))
    precision=.00001
    solid=sh.union_all(polys+links,grid_size=precision)
    voids=sh.union_all(cutters,grid_size=precision)
    surface=sh.difference(solid,voids,grid_size=precision)
    win=sh.union_all(windows,grid_size=precision)
    pieces=[g for g in members(surface,'Polygon') if g.area>max(.05,d*d*.0007)]
    if not pieces:return paths,straight
    parts=sh.STRtree(pieces)
    groups=defaultdict(list)
    # Every replaced source path belongs to exactly one output group.
    for j,poly in enumerate(polys):
        hits=parts.query(poly,predicate='intersects')
        idx=max(hits,key=lambda k:pieces[k].intersection(poly).area) if len(hits) else parts.nearest(poly)
        groups[idx].extend(origins[j]['ids'])
    cleaned=[]
    for i,poly in enumerate(pieces):
        edge=poly.boundary
        if windows:edge=sh.difference(edge,win.boundary,grid_size=precision)
        lines=[]
        for ln in members(sh.line_merge(edge),'LineString'):
            if ln.length<.005:continue
            line=ln.simplify(.00003,preserve_topology=True)
            lines.append([list(pt) for pt in line.coords])
        if lines:cleaned.append(dict(type='Walls',lines=lines,faces=[[list(v) for v in ring.simplify(.00003).coords] for ring in [poly.exterior,*poly.interiors]],arcs=[],ids=groups[i],box=list(poly.bounds)))
    # Trim stray trace fragments inside the rebuilt faces; retain unrelated details.
    owned={i for b in blocks for i in b['ids']}
    remove=sh.union_all([surface,win],grid_size=precision)
    sh.prepare(remove)
    mapping={};new=[];aligned=[];old=set(straight)
    stats['trimmed']=0
    for i,path in enumerate(paths):
        mapping[i]=len(new)
        if i not in owned:
            line=LineString(path)
            if sh.intersects(remove,line):
                rem=line.difference(remove)
                if rem.length<line.length-.00001:
                    stats['trimmed']+=1
                    for frag in members(rem,'LineString'):
                        if frag.length<.045*d:continue
                        if i in old:aligned.append(len(new))
                        new.append([list(p) for p in frag.coords])
                    continue
        if i in old:aligned.append(len(new))
        new.append(path)
    for b in cleaned+preserve:b['ids']=[mapping[i] for i in b['ids']]
    blocks[:]=preserve+cleaned
    stats.update(networks=len(cleaned),links=len(links),openings=len(openings))
    return new,aligned

