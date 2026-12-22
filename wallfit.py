"""Join wall faces while preserving measured widths and fixed opening references."""
import math
import numpy as np

def fit(blocks,gray,width_mm):
    h,w=gray.shape
    unit=900*w/width_mm if width_mm and 2800<width_mm<400000 else max(h,w)/35
    groups=[[],[]]
    stats=dict(joined=0,aligned=0,measured=0,protected=0)
    refs=[[],[]]
    for b in blocks:
        if b['type']=='Doors':
            x,y,r,a,z=b['arcs'][0]
            tip=b['lines'][0][-1]
            ends=[[x+r*math.cos(t),y-r*math.sin(t)] for t in (a,z)]
            jamb=max(ends,key=lambda p:math.dist(p,tip))
            k=int(abs(jamb[1]-y)>abs(jamb[0]-x))
            if abs(jamb[1-k]-[x,y][1-k])<.025*r:
                refs[k].append((*sorted(([x,y][k],jamb[k])),[x,y][1-k],0,'door'))
            stats['protected']+=1
        if b['type'] not in ('Windows','Walls'):continue
        pts=b['lines'][0]
        x,y=pts[0];u,v=pts[1]
        if min(abs(u-x),abs(v-y))>.001:continue
        axis=int(abs(v-y)>abs(u-x))
        l,t,r,bot=b['box']
        lo,hi,p,q=(t,bot,l,r) if axis else (l,r,t,bot)
        if b['type']=='Windows':
            refs[axis].append((lo,hi,(p+q)/2,q-p,'window'))
            stats['protected']+=1
        else:
            groups[axis].append(dict(b=b,a=lo,z=hi,y=(p+q)/2,t=q-p,locked=set()))
    def face_width(wall,img):
        a,z,y,t=[wall[k] for k in ('a','z','y','t')]
        if t<4 or z-a<max(2*t,.7*unit):return
        # Scan across the wall away from corners. Ignore cross-sections
        # contaminated by a column, annotation or a gap.
        low=max(0,round(y-t*.85)); high=min(len(img),round(y+t*.85)+1)
        values=[]
        for x in np.linspace(a+.14*(z-a),z-.14*(z-a),17).round().astype(int):
            if x<0 or x>=img.shape[1]:continue
            strip=img[low:high,x]
            ink=np.flatnonzero(strip<165)
            if len(ink)<2 or ink[0]==0 or ink[-1]>=len(strip)-1:continue
            u,v=ink[0],ink[-1]
            if abs((u+v)/2+low-y)>.17*t:continue
            if np.max(np.diff(ink))>1:
                # For outline drawings, measure from stroke centre to centre.
                edges=np.flatnonzero(np.diff(ink)>1)
                size=(ink[-1]+ink[edges[-1]+1]-ink[edges[0]]-ink[0])/2
            else:size=float(v-u+1)
            if abs(size-t)<max(.65,.105*t):values.append(size)
        if len(values)>=9:
            med=float(np.median(values))
            if np.median(np.abs(np.array(values)-med))<=1:
                wall['t']=med
                stats['measured']+=1
    for k,group in enumerate(groups):
        for line in group:
            a,z,y,t=[line[j] for j in ('a','z','y','t')]
            # Align only to supporting jambs. Opening geometry is read-only.
            nearby=sorted(refs[k],key=lambda v:min(abs(v[0]-z),abs(v[1]-a)))
            for left,right,mid,thick,kind in nearby:
                if abs(mid-y)>max(.085*unit,t*.70):continue
                for edge,target in [('a',right),('z',left)]:
                    if edge in line['locked'] or abs(line[edge]-target)>min(.16*unit,(z-a)*.23):continue
                    if kind=='door' and abs(mid-y)>max(t*.56,.055*unit):continue
                    if kind=='window' and abs(mid-y)>.055*unit:continue
                    if kind=='window':
                        # The wall at both ends of a glazed opening shares its faces.
                        if abs(thick-t)<max(.65,.105*t):line['t']=thick
                        line['y']=mid
                    if abs(line[edge]-target)>.001:stats['joined']+=1
                    line[edge]=target;line['locked'].add(edge)
            if not line['locked']:face_width(line,gray.T if k else gray)
        ordered=sorted(group,key=lambda s:s['a']-s['z'])
        for i,ref in enumerate(ordered):
            for b in ordered[i+1:]:
                if b['locked'] or abs(b['t']-ref['t'])>max(1.7,ref['t']*.18):continue
                gap=max(b['a'],ref['a'])-min(b['z'],ref['z'])
                offset=abs(b['y']-ref['y'])
                if 0<=gap<1.65*unit and .001<offset<min(.048*unit,max(1.5,.25*b['t'])):
                    b['y']=ref['y'];stats['aligned']+=1
    # Determine all junctions from a snapshot so the order of edits cannot
    # turn an L corner into a T junction.
    updates=[]
    for axis,group in enumerate(groups):
        for b in group:
            length=b['z']-b['a']
            for edge,sign in [('a',1),('z',-1)]:
                if edge in b['locked']:continue
                old=b[edge]
                candidates=[]
                for c in groups[1-axis]:
                    half=c['t']/2
                    if abs(c['y']-old)>half+.18*unit:continue
                    near=min(abs(c['a']-b['y']),abs(c['z']-b['y']))
                    margin=max(c['a']-b['y'],b['y']-c['z'])
                    if margin>b['t']/2+.16*unit:continue
                    corner=near<=b['t']/2+.13*unit
                    target=c['y']+sign*half*(-1 if corner and axis==0 else 1)
                    shift=abs(target-old)
                    if shift>min(.21*unit,.30*length):continue
                    # Do not extend any wall face into a door or a window.
                    l,r=sorted((old,target))
                    if any(abs(b['y']-y)<max(.11*unit,b['t']*.66) and min(r,v)-max(l,u)>.01 for u,v,y,th,kind in refs[axis]):continue
                    if any(abs(c['y']-y)<max(.10*unit,c['t']*.6) and u<b['y']<v for u,v,y,th,kind in refs[1-axis]):continue
                    candidates.append((shift+max(margin,0),target))
                if candidates:
                    target=min(candidates)[1]
                    if abs(target-old)>.001:updates.append((b,edge,target))
    for b,edge,target in updates:
        b[edge]=target;stats['joined']+=1
    for k,group in enumerate(groups):
        for b in group:
            a,z,y,t=[b[j] for j in ('a','z','y','t')]
            l=y-t/2;r=y+t/2
            pts=[[a,l],[z,l],[z,r],[a,r],[a,l]] if t else [[a,y],[z,y]]
            b['b']['lines']=[[p[::-1] if k else p for p in pts]]
            b['b']['box']=[l,a,r,z] if k else [a,l,z,r]
    return stats

