"""Geometric fitting and source-colour sampling for CAD output."""
import math, re
from collections import defaultdict
import cv2 as cv
import numpy as np

def native_dashes(page,ratio):
    result=[]
    for obj in page.get_drawings():
        dash=obj.get('dashes') or ''
        pat=re.search(r'\[([^\]]+)\]',dash)
        if not pat:continue
        seq=[float(a) for a in re.findall(r'[\d.]+',pat.group(1))]
        if not seq or sum(seq)<=0:continue
        for it in obj['items']:
            if it[0]!='l':continue
            pts=[(pt*page.rotation_matrix)*ratio for pt in it[1:3]]
            result.append([*[list(p) for p in pts],sum(seq[:2])*ratio/3])
    return result

def fit_round(pts):
    if len(pts)<6:return None
    p=np.array(pts,dtype=np.float64)
    base=p.mean(axis=0)
    q=p-base
    z=np.column_stack((2*q,np.ones(len(q))))
    coef=np.linalg.lstsq(z,(q*q).sum(axis=1),rcond=None)[0]
    center=base+coef[:2]
    rel=p-center
    distances=np.hypot(rel[:,0],rel[:,1])
    radius=float(distances.mean())
    if radius<2.5 or np.max(abs(distances-radius))>max(.93,.025*radius):return None
    angles=np.unwrap(np.arctan2(-rel[:,1],rel[:,0]))
    start,end=float(angles[0]),float(angles[-1])
    total=abs(end-start)
    turns=abs(np.diff(angles))
    if total<.56 or turns.max()>1.0 or turns.sum()>total+.14:return None
    if total>math.tau+.15:return None
    if total>math.tau-.125 and np.linalg.norm(p[0]-p[-1])<=max(1,radius*.126):
        return ['R',*center.tolist(),radius]
    return ['A',*center.tolist(),radius,min(start,end)%math.tau,max(start,end)%math.tau]

def join_curves(paths):
    # PDF circles often consist of four adjacent cubic Beziers.
    out=[];i=0
    while i<len(paths):
        pts=paths[i];i+=1
        if len(pts)==25:
            while i<len(paths) and len(paths[i])==25 and len(pts)<193 and math.dist(pts[-1],paths[i][0])<.05:
                candidate=pts+paths[i][1:]
                fit=fit_round(candidate)
                if not fit:break
                pts=candidate;i+=1
                if fit[0]=='R':break
        out.append(pts)
    return out

def dash_lines(paths,hints,unit):
    result=[];pool=defaultdict(list);used=set()
    e=max(1.,unit*.00055)
    def key(p,q):return tuple(sorted([(round(p[0]/e),round(p[1]/e)),(round(q[0]/e),round(q[1]/e))]))
    explicit={key(p,q):size for p,q,size in hints}
    for i,path in enumerate(paths):
        if len(path)!=2:continue
        a,b=path
        length=math.dist(a,b)
        if length<1:continue
        match=explicit.get(key(a,b))
        if match:
            result.append(['H',*a,*b,match])
            used.add(i);continue
        if length<max(3,e) or length>unit*.055:continue
        theta=math.atan2(b[1]-a[1],b[0]-a[0])%math.pi
        j=round(math.degrees(theta))%180
        c,s=math.cos(math.radians(j)),math.sin(math.radians(j))
        offset=((a[1]+b[1])*c-(a[0]+b[0])*s)*.5
        x1,x2=sorted((a[0]*c+a[1]*s,b[0]*c+b[1]*s))
        pool[j,round(offset/e)].append((x1,x2,i))
    endpoints=defaultdict(int)
    for path in paths:
        for p in [path[0],path[-1]]:endpoints[tuple(p)]+=1
    for (j,k),line in pool.items():
        if len(line)<4:continue
        line.sort();i=0
        while i+3<len(line):
            l,r,index=line[i];length=r-l
            gap=line[i+1][0]-r
            if not max(1.1,.10*length)<gap<length*2.3:i+=1;continue
            m=i+1
            while m<len(line):
                a,b,idx=line[m]
                if abs((b-a)-length)>max(.18*length,1.8) or abs(a-line[m-1][1]-gap)>max(1.8,gap*.22):break
                m+=1
            if m-i<4:i+=1;continue
            series=line[i:m]
            count=sum(endpoints[tuple(p)]==1 for _,_,idx in series for p in paths[idx])
            if count<len(series)*1.5:i+=1;continue
            c,s=math.cos(math.radians(j)),math.sin(math.radians(j))
            ends=[p for seg in (paths[index],paths[series[-1][2]]) for p in seg]
            ends.sort(key=lambda q:q[0]*c+q[1]*s)
            result.append(['H',*ends[0],*ends[-1],(length+gap)/3])
            used.update(idx for _,_,idx in series)
            i=m
    return [a for i,a in enumerate(paths) if i not in used],result

def align(paths,extra,opts,w,h):
    size=max(w,h)
    snap=opts.get('snap','0')=='1'
    gap=float(opts.get('gap','0.06'))*size/100
    merge=opts.get('merge','1')=='1'
    guides=[sorted({l[0][k] for l in extra['axes'] if l[0][k]==l[1][k]}) for k in (0,1)]
    if snap and any(guides):
        def move(point):
            p=list(point)
            for k in range(2):
                if not guides[k]:continue
                nearest=min(guides[k],key=lambda g:abs(p[k]-g))
                if abs(nearest-p[k])<=size*.00085:p[k]=nearest
            return tuple(p)
        paths=[[move(p) for p in a] for a in paths]
    if not merge:return paths
    bucket=defaultdict(list);other=[];seen=set()
    for a in paths:
        if len(a)<2 or (len(a)==2 and a[0]==a[1]):continue
        points=tuple(tuple(p) for p in a)
        key=min(points,points[::-1])
        if key in seen:continue
        seen.add(key)
        if len(a)==2 and (a[0][0]==a[1][0] or a[0][1]==a[1][1]):
            k=int(a[0][0]==a[1][0])
            bucket[k,a[0][1-k]].append(sorted((a[0][k],a[1][k])))
        else:other.append(a)
    for (k,v),values in bucket.items():
        merged=[]
        for lo,hi in sorted(values):
            if merged and lo<=merged[-1][1]+min(gap,.10*(hi-lo),.10*(merged[-1][1]-merged[-1][0])):
                merged[-1][1]=max(merged[-1][1],hi)
            else:merged.append([lo,hi])
        for l,r in merged:other.append([(v,l),(v,r)] if k else [(l,v),(r,v)])
    return other

def classify(paths,blocks,dashed,colors,w,h,angle):
    # Match coloured geometry to a small set of CAD-compatible hues.
    def shade(line):return 0
    if colors is not None:
        if angle:
            oh,ow=colors.shape[:2]
            colors=cv.warpAffine(colors,cv.getRotationMatrix2D((ow/2,oh/2),angle,1),(ow,oh),borderValue=(255,255,255))
        hsv=cv.cvtColor(colors,cv.COLOR_RGB2HSV)
        arr=np.uint8((hsv[:,:,0].astype(int)+15)%180//30+1)
        arr[(hsv[:,:,1]<65)|(hsv[:,:,2]<45)]=0
        arr=cv.dilate(arr,np.ones((3,3),np.uint8))
        def shade(line):
            H,W=arr.shape
            a,b=line[0],line[-1]
            pixels=[((1-f)*a[0]+f*b[0],(1-f)*a[1]+f*b[1]) for f in (.14,.32,.50,.68,.86)] if len(line)==2 else line[::max(1,len(line)//10)]
            keys=[int(arr[min(H-1,max(0,round(y*H/h))),min(W-1,max(0,round(x*W/w)))]) for x,y in pixels]
            return max(set(keys),key=keys.count)
    shades=[shade(path) for path in paths] if colors is not None else []
    for b in blocks:
        if shades and b['ids']:
            codes=[shades[i] for i in b['ids']]
            b['color']=max(set(codes),key=codes.count)
    curves={}
    for i,path in enumerate(paths):
        if len(path)<6:continue
        fitted=fit_round(path)
        if fitted:curves[i]=fitted
    dashcolors=[shade([d[1:3],d[3:5]]) for d in dashed]
    return dict(curves=curves,dashes=dashed,shades=shades,dashcolors=dashcolors)

