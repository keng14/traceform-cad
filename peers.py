"""Transfer only locally missing strokes from matched instances on one sheet."""
from collections import Counter,defaultdict
import math
import cv2 as cv
import numpy as np

def frame(block):
    # Freeze the measured geometry. Reconstructed lines never become templates.
    lines=block['lines'][:len(block['lines'])-block.get('repairs',0)]
    if not lines or sum(map(len,lines))>6000:return
    pts=np.float32([p for line in lines for p in line])
    center,size,angle=cv.minAreaRect(pts)
    if min(size)<16 or max(size)>1400:return
    a=math.radians(angle)
    c,s=math.cos(a),math.sin(a)
    basis=np.array([[c,-s],[s,c]])
    scale=np.array(size)
    local=[(np.asarray(line)-center)@basis/scale for line in lines]
    tile=np.zeros((97,97),np.uint8)
    cv.polylines(tile,[np.rint(line*90+48).astype(np.int32) for line in local],False,1,1)
    near=cv.dilate(tile,cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7)))
    return (np.array(center),basis,scale,local,tile,near)

def matches(target,pool):
    _,_,size,_,tile,near=target
    hits=[]
    for idx,other in pool:
        scale=other[2]
        for k in range(4):
            ratios=size/(scale[::-1] if k%2 else scale)
            if min(ratios)<.76 or max(ratios)>1.32 or max(ratios)/min(ratios)>1.18:continue
            model=np.rot90(other[4],k)
            recall=(tile & np.rot90(other[5],k)).sum()/max(1,tile.sum())
            coverage=(model & near).sum()/max(1,model.sum())
            if recall<.79 or coverage<.69:continue
            score=float(.58*recall+.42*coverage)
            if score>=.81:hits.append((score,idx,k,other))
    return sorted(hits,key=lambda h:-h[0])[:6]

def recover(blocks,mask,objects,texts,library=None,automatic=True,personal=None):
    ids={id(obj):i for i,obj in enumerate(objects,1)}
    groups=defaultdict(list)
    for i,b in enumerate(blocks):
        if not b.get('fine') or not b.get('item') or b['type']!='Furniture':continue
        f=frame(b)
        if f is not None:groups[b['item']].append((i,f))
    for kind,group in groups.items():
        approved=(library or {}).get(kind,[])
        if len(group)<2 and not approved and not personal:continue
        group.sort(key=lambda pair:float(np.prod(pair[1][2])))
        for rank,(i,target) in enumerate(group):
            b=blocks[i]
            if b.get('skipPeer'):continue
            confirmed=(personal or {}).get(id(b))
            # Compare a bounded set of similarly sized instances.
            pool=[e for e in group[max(0,rank-24):rank+25] if e[0]!=i]
            if len(pool)>24:
                pool=sorted(pool,key=lambda e:abs(np.prod(e[1][2])-np.prod(target[2])))[:24]
            tips=ends(b['lines'])
            if not 2<=len(tips)<=180:continue
            hits=matches(target,pool) if automatic else []
            learned=[]
            for exemplar in ([confirmed] if confirmed is not None else [])+approved:
                ratio=np.sqrt(np.prod(target[2])/np.prod(exemplar[2]))
                adapted=(*exemplar[:2],exemplar[2]*ratio,*exemplar[3:])
                learned.extend(matches(target,[(-1,adapted)]))
            learned=sorted((m for m in learned if m[0]>.87),key=lambda m:-m[0])[:4]
            if learned:
                links=transfer(b,target,learned,tips,mask,ids[id(b)],texts)
                if links:
                    b['peerCount']=b['learnedCount']=len(links)
                    b['repairs']=b.get('repairs',0)+len(links)
                    b['lines'].extend(links)
                    continue
            if not hits:continue
            links=transfer(b,target,hits,tips,mask,ids[id(b)],texts)
            if links:
                b['peerCount']=len(links)
                b['repairs']=b.get('repairs',0)+len(links)
                b['lines'].extend(links)

def ends(lines):
    degree=Counter(tuple(p) for line in lines for p in (line[0],line[-1]))
    result=[]
    for line in lines:
        for seq in (line,line[::-1]):
            if degree[tuple(seq[0])]!=1:continue
            p=np.asarray(seq[0],float)
            for q in seq[1:]:
                v=p-q
                if np.linalg.norm(v)>=3:
                    result.append((p,v/np.linalg.norm(v)))
                    break
    return result

def transfer(block,target,hits,tips,mask,owner,texts,offset=(0,0)):
    center,basis,size,_local,_,_=target
    short=min(size)
    tol=max(2.,.037*short)
    x,y,r,b=block['box']
    origin=np.floor([x,y]).astype(int)
    occupied=np.zeros((math.ceil(b)-origin[1]+1,math.ceil(r)-origin[0]+1),np.uint8)
    cv.polylines(occupied,[np.rint(np.array(q)-origin).astype(np.int32) for q in block['lines']],False,1,max(1,round(short*.011)))
    locations=np.array([p for p,v in tips])
    choices={}
    for score,idx,k,donor in hits:
        # Image coordinates have positive Y down, matching np.rot90 above.
        rot=np.linalg.matrix_power(np.array([[0,-1],[1,0]]),k)
        for line in donor[3]:
            pts=(line@rot*size)@basis.T+center
            d=np.diff(pts,axis=0)
            length=np.linalg.norm(d,axis=1)
            dist=np.r_[0,np.cumsum(length)]
            if dist[-1]<4:continue
            lo=pts.min(0)-tol;hi=pts.max(0)+tol
            candidates=np.flatnonzero(((locations>=lo)&(locations<=hi)).all(1))
            if len(candidates)<2:continue
            anchors=[]
            for j in candidates:
                p=locations[j]
                t=np.clip(((p-pts[:-1])*d).sum(1)/np.maximum(length**2,1e-8),0,1)
                delta=np.linalg.norm(pts[:-1]+t[:,None]*d-p,axis=1)
                m=delta.argmin()
                if delta[m]<=tol:anchors.append((dist[m]+length[m]*t[m],j))
            anchors.sort()
            for (start,j),(end,l) in zip(anchors,anchors[1:]):
                span=end-start
                if not max(3,.038*short)<span<.68*short:continue
                p,u=tips[j];q,v=tips[l]
                if np.linalg.norm(q-p)<.62*span:continue
                track=np.linspace(start,end,math.ceil(span)+1)
                shape=np.column_stack([np.interp(track,dist,col) for col in pts.T])
                # Snap just the new stroke to the actual broken ends.
                shape+=np.linspace(p-shape[0],q-shape[-1],len(shape))
                # Reject retraced outlines and folds, including artifacts
                # from a donor that contains two nearly coincident strokes.
                chord=q-p
                increments=np.diff(shape,axis=0)
                if np.linalg.norm(increments,axis=1).sum()>1.42*np.linalg.norm(chord):continue
                if ((increments@chord)<-.05*np.linalg.norm(chord)).mean()>.08:continue
                step=max(2,min(len(shape)//2,round(.07*short)))
                if min((shape[step]-p)@u,(shape[-1-step]-q)@v)<.69*step:continue
                if np.any(shape<[x-1e-6,y-1e-6]) or np.any(shape>[r+1e-6,b+1e-6]):continue
                xx,yy=np.rint(shape).astype(int).T
                if np.any(mask[yy-offset[1],xx-offset[0]]!=owner):continue
                hidden=False
                for tx,ty,h,a,w,_ in texts:
                    if not tx-h-span-w<p[0]<tx+h+span+w:continue
                    c,s=math.cos(a),math.sin(a)
                    along,across=((shape-[tx,ty])@np.array([[c,s],[-s,c]])).T
                    if ((along>=-2)&(along<=w+2)&(across>=-h-2)&(across<=2)).mean()>.23:
                        hidden=True;break
                if not hidden and (span>.35*short or score<.87):continue
                key=tuple(sorted((j,l)))
                if key not in choices:choices[key]=(score,shape if j<l else shape[::-1])
    taken=set();links=[]
    for (j,l),(score,shape) in sorted(choices.items(),key=lambda pair:-pair[1][0]):
        if j in taken or l in taken:continue
        xx,yy=np.rint(shape-origin).astype(int).T
        d=max(1,min(len(xx)//4,round(.015*short)))
        if occupied[yy[d:-d],xx[d:-d]].mean()>.12:continue
        simplified=cv.approxPolyDP(np.float32(shape),.45,False).reshape(-1,2).tolist()
        simplified[0]=tips[j][0].tolist();simplified[-1]=tips[l][0].tolist()
        links.append(simplified)
        cv.polylines(occupied,[np.column_stack([xx,yy]).astype(np.int32)],False,1,2)
        taken.update([j,l])
    return links

