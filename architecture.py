"""Floor-plan analysis. Coordinates are in the same plane as the recognized text."""
from collections import defaultdict
import math
import cv2 as cv
import numpy as np
from rebuild import runs

def swings(gray, paths, unit, calibrated):
    # Build candidate hinges from straight leaves, then check both sides for
    # a continuous swing arc, clear sector and open doorway.
    h,w=gray.shape
    basis=[(math.cos(j*math.pi/4),math.sin(j*math.pi/4)) for j in range(8)]
    features=set()
    lo,hi=(.54,1.48) if calibrated else (.26,3.6)
    def consider(x,y,u,v):
        r=math.hypot(u-x,v-y)
        if not lo*unit<r<hi*unit or r<13:return
        angle=math.atan2(v-y,u-x)*4/math.pi
        j=round(angle)
        if abs(angle-j)>.153:return
        for i,jj,kk in [(x,y,j%8),(u,v,(j+4)%8)]:
            features.add((round(i),round(jj),round(r),kk))
    for path in paths:
        for p,q in zip(path,path[1:]):consider(*p,*q)
    small=min(1,3100/max(h,w))
    img=cv.resize(gray,None,fx=small,fy=small,interpolation=cv.INTER_AREA)
    segments=cv.createLineSegmentDetector(cv.LSD_REFINE_NONE).detect(img)[0]
    if segments is not None:
        for x,y,u,v in (segments.reshape(-1,4)/small).tolist():consider(x,y,u,v)
    if not features:return []
    # Test several radii at both ends of each segment.
    data=np.array(sorted(features),dtype=np.float32)
    if len(data)>40000:data=data[::math.ceil(len(data)/40000)]
    found=[]
    dist=cv.distanceTransform(np.uint8(gray>192),cv.DIST_L2,3)
    basis=np.float32(basis)
    for start in range(0,len(data),1800):
        seeds=data[start:start+1800]
        x,y,r,j=np.repeat(seeds,12,axis=0).T
        signs=np.tile(np.array([1,-1]*6,np.float32),len(seeds))
        rad=r*np.tile(np.repeat(np.float32([1,.94,1.06,1.13,.88,1.22]),2),len(seeds))
        ux,uy=basis[j.astype(int)].T
        vx,vy=-uy*signs,ux*signs
        def sample(du,dv):
            k=rad[:,None]
            xx=np.rint(x[:,None]+k*(ux[:,None]*du+vx[:,None]*dv)).astype(np.int32)
            yy=np.rint(y[:,None]+k*(uy[:,None]*du+vy[:,None]*dv)).astype(np.int32)
            return dist[np.clip(yy,0,h-1),np.clip(xx,0,w-1)]/k
        theta=np.linspace(.09,math.pi/2-.09,23,dtype=np.float32)
        cs,sn=np.cos(theta),np.sin(theta)
        curve=sample(cs,sn)
        support=(curve<.035).mean(1)
        t=np.linspace(.18,.82,14,dtype=np.float32)
        gap=(sample(0,t)>.075).mean(1)
        center=(sample(.67*cs,.67*sn)>.095).mean(1)
        outside=(sample(1.19*cs,1.19*sn)>.038).mean(1)
        leaf=(sample(t,0)<.034).mean(1)
        corners=(sample(.85,.85)>.025).ravel()
        # At least one jamb should continue away from the opening.
        wall=np.maximum((sample(0,-t*.65)<.08).mean(1),(sample(0,1+t*.65)<.08).mean(1))
        good=(support>=.78)&(gap>.61)&(center>.65)&(outside>.46)&(leaf>.78)&corners&(wall>.29)
        # A thin sill can span the doorway. Require clear space on both
        # sides of it, with a visible swing, full leaf and strong jamb.
        if not calibrated:
            sides=np.minimum(sample(.11,t),sample(-.11,t))
            sill=(gap<.4)&(support>=.78)&(leaf>.92)&(center>.65)&(wall>.78)&corners&(outside>.55)&(rad>unit*.75)&((sides>.034).mean(1)>.64)
            good|=sill
            gap=np.where(sill,1.,gap)
        score=support+gap*.30+center*.28+leaf*.18+wall*.15+outside*.19-(np.minimum(curve,.12).mean(1)*1.4)
        if not calibrated:score+=.035*sill
        for i in np.flatnonzero(good):
            found.append((float(score[i]),float(x[i]),float(y[i]),float(rad[i]),int(j[i]),int(signs[i])))
    chosen=[]
    for score,x,y,r,j,s in sorted(found,reverse=True):
        ux,uy=basis[j].tolist()
        mid=(x+r*(ux-s*uy)*.48,y+r*(uy+s*ux)*.48)
        if any(math.dist(mid,o[0])<min(r,o[3])*.73 for o in chosen):continue
        angle=(-j*math.pi/4-(math.pi/2 if s==1 else 0))%(2*math.pi)
        chosen.append((mid,x,y,r,ux,uy,angle,score))
        if len(chosen)>=400:break
    return chosen

def strips(ink,d,diagonal=False):
    # Extract long bands in one direction. Split at thickness changes, keeping
    # collinear fragments across short disturbances from intersecting strokes.
    minimum=max(10,int(d*(1.13 if not diagonal else 1.32)))
    bridge=max(3,int(d*.09)//2*2+1)
    mk=cv.morphologyEx(ink,cv.MORPH_CLOSE,np.ones((1,bridge),np.uint8))
    mk=cv.morphologyEx(mk,cv.MORPH_OPEN,np.ones((1,minimum//2*2+1),np.uint8))
    H,W=mk.shape
    components=cv.findContours(mk,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    if len(components)>10000:return []
    lines=[]
    for c in components:
        x,y,w,h=cv.boundingRect(c)
        if w<minimum or h>d*4:continue
        region=mk[y:y+h,x:x+w]
        # Select high-coverage horizontal bands. A column is not a wall.
        for t,b in runs(region.mean(axis=1)>.48):
            if b-t>max(.70*d,10):continue
            wid=b-t
            stripe=region[t:b]
            for l,r in runs(stripe.mean(axis=0)>.33):
                if r-l<minimum*.91:continue
                mid=y+(t+b-1)*.5
                if not (h==1 or stripe[:,l:r].mean()>.57):continue
                lines.append((float(l+x),float(r-1+x),mid,float(wid)))
    return lines

def merge_bands(lines,d,diagonal):
    bands=[]
    for l,r,c,w in sorted(lines,key=lambda s:s[2]):
        near=None
        for j in range(len(bands)-1,-1,-1):
            a,b,m,z,count=bands[j]
            if c-m>.32*d:break
            if min(b,r)-max(a,l)<min(b-a,r-l)*.64:continue
            if c-m<=.245*d and c-m+z/2+w/2<.36*d and abs(l-a)+abs(r-b)<max(.70*d,.28*(r-l)):
                near=j;break
        if near is None:bands.append([l,r,c,w,1])
        else:
            a,b,m,z,count=bands[near]
            low=min(m-z/2,c-w/2);high=max(m+z/2,c+w/2)
            bands[near]=[min(a,l),max(b,r),(low+high)/2,high-low,count+1]
    return bands

def axes(gray,d,calibrated):
    ink=np.uint8(gray<154)
    # Estimate the plotted pen width for plans without dimension text.
    base=gray.shape
    if not calibrated:
        dist=cv.distanceTransform(ink,cv.DIST_L2,3)
        ridges=(dist==cv.dilate(dist,np.ones((3,3),np.uint8)))&(dist>0)
        if not ridges.any():return [[],[]],[[],[]],[]
        pen=2*float(np.median(dist[ridges]))
    else:pen=.065*d
    result=[];fine=[]
    for i in range(2):
        m=ink if i==0 else ink.T
        s=strips(m,d)
        fine.append(s)
        lines=merge_bands(s,d,False)
        keep=[]
        for a,b,c,w,n in lines:
            length=(b-a)/d
            solid=w>max(.13*d,pen*1.6) or n>1
            if length<1.08 or (not solid and length<3.6) or (length<1.54 and n<2 and w<.19*d):continue
            if n<2 and w>.50*d and length<2.1:continue
            keep.append([a,b,c,w,n])
        # Reconcile neighbouring runs onto the same datum without closing door gaps.
        for a in sorted(keep,key=lambda z:z[1]-z[0],reverse=True):
            for b in keep:
                if b is a or b[1]-b[0]>=a[1]-a[0]:continue
                if abs(a[2]-b[2])<.075*d and -.08*d<max(a[0],b[0])-min(a[1],b[1])<d*5:b[2]=a[2]
        result.append(keep)
    # Find perpendicular wall faces near a run end.
    for i in range(2):
        for line in result[i]:
            for k in (0,1):
                matches=[v for v in result[1-i] if abs(v[2]-line[k])<max(d*.13,v[3]*.8) and v[0]-.20*d<=line[2]<=v[1]+.20*d]
                if matches:
                    peer=min(matches,key=lambda a:abs(a[2]-line[k]))
                    line[k]=peer[2]
    # Strong 45-degree partitions stay diagonal. Ignore thin ornamental hatching.
    diag=[]
    size=max(base)
    sc=min(1.,3600/size)
    if d*sc>18 and calibrated:
        H,W=base
        edge=round((W+H)*sc/math.sqrt(2))+4
        tr=cv.getRotationMatrix2D((W/2,H/2),45,sc)
        tr[:,2]+=[edge/2-W/2,edge/2-H/2]
        inv=cv.invertAffineTransform(tr)
        ob=cv.warpAffine(gray,tr,(edge,edge),borderValue=255)
        for i,m in enumerate([ob,ob.T]):
            for a,b,c,w in strips(np.uint8(m<130),d*sc,True):
                if w<.19*d*sc or w>.64*d*sc or (b-a)<1.46*d*sc:continue
                pts=[(inv@([c,t,1] if i else [t,c,1])).tolist() for t in [a,b]]
                diag.append((pts,w/sc))
    return result,fine,diag


def fittings(gray,d,cut=170):
    # A table and its seats form a compact island of ink. Keep the original
    # outlines, including internal loops, rather than substituting stock icons.
    k=max(1,round(d*.045))
    mask=cv.dilate(np.uint8(gray<cut),np.ones((k,k),np.uint8))
    contours,hierarchy=cv.findContours(mask,cv.RETR_CCOMP,cv.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:return []
    result=[]
    for i,c in enumerate(contours):
        if hierarchy[0,i,3]>=0:continue
        x,y,w,h=cv.boundingRect(c)
        if w*h>.085*gray.size:continue
        if min(w,h)<.37*d or max(w,h)>11*d or min(w,h)/max(w,h)<.135:continue
        area=cv.contourArea(c)
        if area<w*h*.28:continue
        child=hierarchy[0,i,2];holes=0;space=0
        while child!=-1:
            inside=cv.contourArea(contours[child])
            if inside>.018*d*d:
                holes+=1;space+=inside
            child=hierarchy[0,child,0]
        if not holes or space<.06*area:continue
        if holes==1 and (max(w,h)>2.75*d or min(w,h)<.42*d or area<.61*w*h):continue
        if min(w,h)>3.8*d and holes<4:continue
        result.append((x,y,w,h,c,holes))
    return sorted(result,key=lambda a: -a[2]*a[3])[:1300]

def window_runs(gray,axis,strip,d):
    a,b,y,w,n=strip
    if w<.072*d or w>.46*d or b-a<.8*d:return []
    m=gray.T if axis else gray
    top,bot=round(y-w/2),round(y+w/2)
    if top<0 or bot>=len(m):return []
    lo,hi=max(0,round(a)),min(round(b),m.shape[1])
    img=m[top:bot+1,lo:hi]
    if min(img.shape)<4:return []
    # Look for glazing between two dark faces, with breaks at perpendicular jambs.
    black=img<146
    t=max(1,int(.23*len(img)))
    edge=black[:t].any(0)&black[-t:].any(0)
    middle=img[t:-t].max(0)>167
    glass=edge & middle
    density=black.mean(0)
    if n==2 and b-a>2.4*d:
        # A third rail running between two jambs identifies a glazed span in
        # an otherwise hollow double-line wall.
        mid=black[round(.37*len(img)):max(round(.64*len(img)),round(.37*len(img))+1)].any(0)
        rails=[]
        for u,v in runs(mid):
            if v-u<.48*d or v-u>5*d or v-u>.83*(hi-lo):continue
            pad=max(2,int(.11*d))
            if max(density[max(0,u-pad):u+pad],default=0)<.72:continue
            if max(density[max(0,v-pad):v+pad],default=0)<.72:continue
            if np.median(density[u:v])>.68:continue
            rails.append((lo+u,lo+v))
        if rails:return rails
    if n>=3:
        # Multi-line drawings have uninterrupted outer rails. Glazing has a
        # different line count from the immediately adjoining wall.
        rails=((~black[:-1])&black[1:]).sum(0)+black[0]
        jambs=runs(density>.88)
        if len(jambs)>=2 and np.median(rails)>=4:
            bounds=[(p+q)//2 for p,q in jambs]
            spans=[]
            for u,v in zip(bounds,bounds[1:]):
                if v-u<d*.32 or v-u>5*d:continue
                tight=rails[u+2:v-2]
                if tight.size and 2.5<np.median(tight)<np.percentile(rails,85)-.49:spans.append([u,v])
            merged=[]
            for p,q in spans:
                if merged and p-merged[-1][1]<.18*d:merged[-1][1]=q
                else:merged.append([p,q])
            return [(p+lo,q+lo) for p,q in merged if q-p>.52*d]
    # For two-rail bands, accept glazing on an exposed facade. Interior
    # cupboards, stair treads and repeated hatch marks also have two rails.
    strip_depth=max(4,round(d*1.8))
    before=m[max(0,top-strip_depth):max(0,top-2),lo:hi]
    after=m[bot+3:bot+strip_depth,lo:hi]
    free=min(np.mean(before<125) if before.size else 0,np.mean(after<125) if after.size else 0)
    if n<3 and (free>.027 or min(np.mean(m[:top,lo:hi]<100) if top else 0,
                                   np.mean(m[bot:,lo:hi]<100) if bot<len(m) else 0)>.017):return []
    if n<3 and hi-lo<2.2*d:return []
    close=max(1,int(.045*d)//2*2+1)
    glass=cv.morphologyEx(np.uint8(glass)[None,:],cv.MORPH_CLOSE,np.ones((1,close),np.uint8))[0]
    spans=[]
    for u,v in runs(glass):
        if not .48*d<v-u<6*d or v-u<2.45*w:continue
        left=density[max(0,u-int(d*.14)):u]
        right=density[v:v+round(d*.14)]
        if not len(left) or not len(right) or min(left.max(),right.max())<.76:continue
        if (b-a)<1.4*d and (v-u)>.85*(b-a):continue
        if np.median(density[u:v])>.89:continue
        # A continuous double line between corners is typically a partition.
        if v-u>.83*(hi-lo) and n<3 and np.median(density[u:v])<.53:continue
        if (v-u)>.88*(hi-lo) and b-a>4*d:continue
        spans.append((u+lo,v+lo))
    return spans

def facade_bands(gray,axis,d):
    """Match repeated masonry piers separated by thin continuous glazing rails."""
    img=gray.T if axis else gray
    h,w=img.shape
    if d<14:return []
    ink=np.uint8(img<155)
    step=max(2,round(.035*d))
    # Sample across the facade. Repeated solid cross sections vote for wall faces.
    votes=defaultdict(list)
    for i in range(0,w,step):
        for top,bot in runs(ink[:,i]):
            if .105*d<bot-top<.58*d:
                votes[round((top+bot)/step),round((bot-top)/step)].append((top,bot))
    output=[]
    for pairs in sorted(votes.values(),key=len,reverse=True)[:120]:
        if len(pairs)*step<1.15*d:break
        top,bot=map(int,np.median(pairs,axis=0))
        y=(top+bot-1)/2
        width=bot-top
        if any(abs(y-row[2])<width*.3 for row,_ in output):continue
        band=ink[top:bot]
        piers=[(a,b) for a,b in runs(band.mean(0)>.88) if b-a>.32*d]
        if len(piers)<2:continue
        spans=[]
        for (u,a),(b,v) in zip(piers,piers[1:]):
            if not .55*d<b-a<4.6*d:continue
            pad=round(.12*(b-a))
            roi=band[:,a+pad:b-pad]
            rails=runs(roi.mean(1)>.74)
            if len(rails)<2 or roi.mean()>.6:continue
            centers=[(l+r-1)/2+top-y for l,r in rails if r-l<.21*width]
            if len(centers)<2 or abs(np.mean(centers))>.23*width:continue
            if np.mean(roi.sum(0)>0)<.95:continue
            spans.append((a,b,centers,u,v))
        if len(spans)<2:
            # A single exterior window can have rails at the wall faces.
            if not spans:continue
            l,r,centers,u,v=spans[0]
            if min(l-u,v-r)<.45*d or r-l<.85*d:continue
            if max(centers)-min(centers)<width*.62:continue
            if not (band[:,l+round(.25*(r-l)):r-round(.25*(r-l))].mean(0)>.78).any():continue
        # Accept a clipped last bay only if its rails match the complete ones.
        a,b,centers,u,v=spans[-1]
        end=v
        if .6*(b-a)<w-v<1.18*(b-a):
            stripe=band[:,v+round(.1*d):w]
            if all(stripe[round(c+y)-top].mean()>.75 for c in centers) and stripe.mean()<.55:
                spans.append((v,w-1,centers,v,w-1));end=w-1
        # Never bridge unverified openings between groups of windows.
        groups=[]
        for a,b,rails,u,v in spans:
            if not groups or groups[-1][0][1]!=v and groups[-1][0][1]<u:
                groups.append(([u,v,y,width,1],{}))
            groups[-1][0][1]=v
            groups[-1][1][a,b]=rails
        output.extend(groups)
    return output


def detect(gray,paths,estimated,vector,outline=False,reserve=None):
    h,w=gray.shape
    if not paths or min(h,w)<45 or not np.any(gray<160):return [],None
    base=max(w,h)
    calibrated=bool(estimated and 2800<estimated<400000)
    d=max(12,900*w/estimated if calibrated else base/32)
    leaves=swings(gray,paths,d,calibrated)
    if not calibrated and (len(leaves)>=2 or (leaves and leaves[0][-1]>1.82)):
        d=max(12,float(np.median([s[3] for s in leaves])))
    elif not calibrated:
        # Without dimension text or a swing radius, infer the working scale
        # from repeated spacings between the longest paired wall faces.
        pairs=[]
        for sheet in [gray,gray.T]:
            bands=[v for v in strips(np.uint8(sheet<160),d) if v[1]-v[0]>.16*base]
            for a,b,c,t in bands[:180]:
                matches=[abs(y-c) for l,r,y,z in bands if max(t*1.8,.003*base)<abs(y-c)<base*.026 and min(r,b)-max(l,a)>.85*max(b-a,r-l)]
                if matches:pairs.append(min(matches))
        if len(pairs)>=4:
            gap=float(np.median(pairs))
            if sum(abs(v/gap-1)<.27 for v in pairs)>=.65*len(pairs):
                d=max(12,min(base*.105,5.*gap))
    candidates=fittings(gray,d)
    mask=np.zeros((h,w),np.uint16)
    objects=[]
    def block(kind,segments,arcs=None):
        if len(objects)>=12000:return 0
        objects.append(dict(type=kind,lines=segments,arcs=arcs or [],ids=[]))
        return len(objects)
    for x,y,b,t,c,holes in candidates:
        block_id=block('Furniture',[])
        if block_id:objects[-1]['extent']=(x,y,x+b,y+t)
        cv.drawContours(mask,[c],-1,block_id,-1)
    if not vector:
        # Recover repeated furniture touching partitions from complete copies.
        ratio=min(1.,1900/max(w,h))
        small=cv.resize(gray,None,fx=ratio,fy=ratio,interpolation=cv.INTER_AREA)
        prototypes=[]
        for x,y,b,t,c,holes in candidates:
            if holes<4 or min(b,t)<d*.72 or max(b,t)<d*1.45:continue
            if any(abs(b-b0)+abs(t-t0)<.19*d for b0,t0 in prototypes):continue
            if len(prototypes)>=16:break
            prototypes.append((b,t))
            ax,ay,bw,bh=[round(v*ratio) for v in (x,y,b,t)]
            templ=small[ay:ay+bh,ax:ax+bw]
            if templ.size<160 or np.std(templ)<10:continue
            fit=cv.matchTemplate(small,templ,cv.TM_CCOEFF_NORMED)
            peaks=np.nonzero((fit>.785)&(fit==cv.dilate(fit,np.ones((11,11),np.uint8))))
            for py,px in list(zip(*peaks))[:200]:
                dx=round(px/ratio);dy=round(py/ratio)
                if dx+b>w or dy+t>h or np.mean(mask[dy:dy+t,dx:dx+b]>0)>.1:continue
                idx=block('Furniture',[])
                cv.drawContours(mask,[c+np.int32([dx-x,dy-y])],-1,idx,-1)
        for x,y,b,t,c,holes in fittings(gray,d,105):
            if holes<3 or max(b,t)<.86*d or min(b,t)>3.7*d or np.mean(mask[y:y+t,x:x+b]>0)>.12:continue
            idx=block('Furniture',[])
            cv.drawContours(mask,[c],-1,idx,-1)
    if reserve:reserve(gray,objects,mask,d)
    construction=gray.copy()
    construction[mask>0]=255
    walls,raw,sloping=axes(construction,d,calibrated)
    # Short parallel strokes against a longer band belong to the same object.
    for axis in (0,1):
        group=walls[axis]
        major=[]
        for record in sorted(group,key=lambda a:a[0]-a[1]):
            a,b,y,thick,n=record
            if any(v[0]-.1*d<=a and b<=v[1]+.1*d and abs(y-v[2])<=max(.05*d,v[3]*.49) for v in major):continue
            major.append(record)
        walls[axis]=major
    # Omit swing impostors on furniture, pillars and dense symbols.
    doors=[]
    for mid,x,y,r,ux,uy,angle,score in leaves:
        if not (0<=mid[0]<w and 0<=mid[1]<h) or mask[int(mid[1]),int(mid[0])]:continue
        if calibrated and r<.59*d:continue
        if score<1.78:continue
        if calibrated and r>1.54*d:continue
        # A door needs evidence at the wall, beyond the swing sector.
        closed=[x+round(math.cos(angle)+math.cos(angle+math.pi/2)-ux,4)*r,y+round(-math.sin(angle)-math.sin(angle+math.pi/2)-uy,4)*r]
        def ink_at(px,py):
            return 0<=px<w-1 and 0<=py<h-1 and construction[round(py),round(px)]<180
        jamb1=sum(ink_at(x+(x-closed[0])*v,y+(y-closed[1])*v) for v in (.18,.25,.38,.50,.64))
        jamb2=sum(ink_at(closed[0]+(closed[0]-x)*v,closed[1]+(closed[1]-y)*v) for v in (.18,.25,.38,.50,.64))
        if max(jamb1,jamb2)<2 and score<2.:
            # Hinges near a wall face may sit just outside the dark band.
            if calibrated or score<1.8:continue
            def supported(px,py):
                return any(ink_at(px+ux*r*t,py+uy*r*t) for t in (-.09,-.055,.055,.09))
            if not all(sum(supported(px+dx*f,py+dy*f) for f in (.15,.25,.34))>=2
                       for px,py,dx,dy in [(x,y,x-closed[0],y-closed[1]),(closed[0],closed[1],closed[0]-x,closed[1]-y)]):continue
        tip=(x+ux*r,y+uy*r)
        if not(0<=tip[0]<w and 0<=tip[1]<h):continue
        if mask[int(tip[1]),int(tip[0])]:continue
        doors.append((x,y,r,ux,uy,angle))
    def tag(p,q,width,idx):
        cv.line(mask,tuple(np.rint(p).astype(int)),tuple(np.rint(q).astype(int)),idx,max(2,round(width)))
    def join_ends(a,b,axis,y,width):
        # Butt adjoining wall faces instead of ending both rectangles at
        # the centre of the join. Keep continuous runs intact at a T.
        end=[a,b]
        for edge,at in enumerate(end):
            peers=[z for z in walls[1-axis] if abs(z[2]-at)<.01 and z[0]-.1*d<=y<=z[1]+.1*d]
            if not peers:continue
            z=max(peers,key=lambda z:z[1]-z[0])
            if z[3]<=.133*d and z[4]<2:continue
            if width<=.133*d:continue
            half=(z[3]-min(.24*z[3],.026*d) if z[4]>1 else z[3])*.5
            corner=min(abs(z[0]-y),abs(z[1]-y))<.01
            change= -half if corner and axis==0 else half
            end[edge]+=change if not edge else -change
        return end if end[1]-end[0]>.2*d else (a,b)
    def beam(p,q,width,paired=False,kind='Walls',rails=None):
        length=math.dist(p,q)
        if length<max(3,.16*d):return
        dx=(q[0]-p[0])/length;dy=(q[1]-p[1])/length
        def at(t,z):return [p[0]+dx*t-dy*z,p[1]+dy*t+dx*z]
        wide=width>.133*d or paired or kind=='Windows'
        if wide:
            half=width/2
            lines=[[at(0,-half),at(length,-half),at(length,half),at(0,half),at(0,-half)]]
            if kind=='Windows':
                for off in rails or [0]:
                    lines.append([at(0,off),at(length,off)])
                for x in (min(.055*d,length*.12),length-min(.055*d,length*.12)):
                    lines.append([at(x,-half),at(x,half)])
        else:lines=[[p,q]]
        idx=block(kind,lines)
        tag(p,q,width+max(2,.048*d),idx)
    for path in paths:
        if len(path)!=2:continue
        p,q=path
        length=math.dist(p,q)
        if length<3.2*d or min(abs(p[0]-q[0]),abs(p[1]-q[1]))<.10*length:continue
        if any(math.dist([(p[0]+q[0])*.5,(p[1]+q[1])*.5],[(u[0]+v[0])*.5,(u[1]+v[1])*.5])<.18*d for (u,v),wt in sloping):continue
        if not all(0<=x<w and 0<=y<h for x,y in (p,q)):continue
        if any(mask[int(p[1]+(q[1]-p[1])*z),int(p[0]+(q[0]-p[0])*z)] for z in (.25,.5,.75)):continue
        if vector and (length>base*.14 or length>5*d):
            beam(p,q,max(2,d*.025))
    for pts,width in sloping:
        if math.dist(*pts)<max(2.15*d,width*4.6):continue
        beam(*pts,width)
    facade={}
    for axis,rows in enumerate(walls):
        for row,spans in facade_bands(gray,axis,d):
            u,v,y,t,n=row
            rows[:]=[r for r in rows if not (abs(r[2]-y)<.65*t and min(v,r[1])-max(u,r[0])>.62*(r[1]-r[0]))]
            rows.append(row)
            facade[id(row)]=spans
        def pos(a,y):return [y,a] if axis else [a,y]
        for row in rows:
            a,b,y,width,n=row
            if b-a<.42*d:continue
            evidence=facade.get(id(row),{})
            intervals=list(evidence) or window_runs(construction,axis,row,d)
            # Narrow openings for side-hung doors must not be bridged.
            cuts=[]
            for x1,y1,r,ux,uy,angle in doors:
                t,f=(y1,x1) if axis else (x1,y1)
                if abs(f-y)>max(width*.75,.13*d) or not a<t<b:continue
                if abs(uy if axis else ux)>.15:continue
                z=round(math.cos(angle)+math.cos(angle+math.pi/2)) if not axis else -round(math.sin(angle)+math.sin(angle+math.pi/2))
                if z and a-.1*d<t+z*r<b+.1*d:cuts.append((min(t,t+z*r),max(t,t+z*r)))
            # Use measured separation for paired wall strokes.
            thickness=max(2,width-min(width*.24,.026*d)) if n>1 else width
            adjusted_a,adjusted_b=join_ends(a,b,axis,y,thickness)
            if intervals and (intervals[0][0]-adjusted_a<.18*d or adjusted_b-intervals[-1][1]<.18*d):
                adjusted_a,adjusted_b=a,b
            intervals=[(l,r) for l,r in intervals if not any(min(r,v)-max(l,u)>.1*d for u,v in cuts)]
            prev=adjusted_a
            for left,right,kind in sorted([(l,r,'Windows') for l,r in intervals]+[(l,r,None) for l,r in cuts]):
                if left<prev-1:continue
                beam(pos(prev,y),pos(left,y),thickness,n>1)
                if kind:beam(pos(left,y),pos(right,y),thickness,True,kind,evidence.get((left,right)))
                prev=right
            if adjusted_b>prev:beam(pos(prev,y),pos(adjusted_b,y),thickness,n>1)
    for x,y,r,ux,uy,angle in doors:
        start=[x,y];tip=[x+ux*r,y+uy*r]
        arc=[x,y,r,angle,angle+math.pi/2]
        idx=block('Doors',[[start,tip]],[arc])
        tag(start,tip,max(4,r*.15),idx)
        pts=[[x+r*math.cos(t),y-r*math.sin(t)] for t in np.linspace(angle,angle+math.pi/2,30)]
        cv.polylines(mask,[np.rint(pts).astype(np.int32)],False,idx,max(4,round(.16*r)))
    return objects,mask


def attach(paths,objects,mask,straight):
    # Keep a reversible link to every source path. Split long runs where a
    # window or a door occupies only part of the original traced geometry.
    if mask is None or not objects:return paths,straight,[]
    h,w=mask.shape
    step=max(2.,max(w,h)/2000)
    new=[];straight_set=set(straight);aligned=[]
    def add(pts,key,i):
        if len(pts)<2 or (len(pts)==2 and pts[0]==pts[1]):return
        if key:objects[key-1]['ids'].append(len(new))
        if i in straight_set:aligned.append(len(new))
        new.append(pts)
    def owner(x,y):
        return int(mask[min(h-1,max(0,round(y))),min(w-1,max(0,round(x)))])
    for i,pts in enumerate(paths):
        stream=[]
        for p,q in zip(pts,pts[1:]):
            length=math.dist(p,q)
            count=max(1,min(2000,math.ceil(length/step)))
            dx=(q[0]-p[0])/count;dy=(q[1]-p[1])/count
            last=None
            for j in range(count):
                key=owner(p[0]+(j+.5)*dx,p[1]+(j+.5)*dy)
                if last!=key:
                    stream.append((key,p if not j else [p[0]+j*dx,p[1]+j*dy]))
                    last=key
        if not stream:continue
        group=stream[0][0];current=[]
        for key,pt in stream:
            if key!=group:
                add(current+[pt],group,i)
                current=[];group=key
            current.append(pt)
        add(current+[pts[-1]],group,i)
    valid=[]
    for item in objects:
        ids=item['ids']
        if not ids:continue
        if item['type']=='Furniture':
            item['lines']=[new[i] for i in ids]
            if sum(len(a)-1 for a in item['lines'])<4:continue
            if not item.get('item') and len(ids)==1 and len(item['lines'][0])<10:continue
        pts=[p for line in item['lines'] for p in line]
        for x,y,r,a,b in item['arcs']:
            pts.extend([[x+r*math.cos(t),y-r*math.sin(t)] for t in np.linspace(a,b,9)])
        x,y=zip(*pts)
        item['box']=[min(x),min(y),max(x),max(y)]
        valid.append(item)
    return new,aligned,valid

