"""Geometric analysis in image coordinates. All tolerances follow the sheet size."""
import math,re
from collections import defaultdict
import numpy as np
import cv2 as cv
import recognize

def deskew(gray,texts):
    h,w=gray.shape
    ratio=min(1.,1800/max(w,h))
    thumb=cv.resize(gray,None,fx=ratio,fy=ratio,interpolation=cv.INTER_AREA)
    edge=cv.Canny(thumb,50,155)
    n=max(thumb.shape)
    lines=cv.HoughLinesP(edge,1,math.pi/1800,max(20,n//20),minLineLength=max(35,n//10),maxLineGap=6)
    if lines is None:return gray,0
    a=[]
    for x,y,u,v in lines.reshape(-1,4):
        angle=(math.degrees(math.atan2(v-y,u-x))+45)%90-45
        if abs(angle)<5:a.append(angle)
    if len(a)<4:return gray,0
    angle=float(np.median(a))
    if abs(angle)<.12 or np.mean(abs(np.array(a)-angle)<.42)<.62:return gray,0
    # Refine the dominant rotation using the longest line segments.
    raw=cv.createLineSegmentDetector().detect(thumb)[0]
    if raw is not None:
        samples=[]
        for x,y,u,v in raw.reshape(-1,4):
            aa=(math.degrees(math.atan2(v-y,u-x))+45)%90-45
            if math.hypot(u-x,v-y)>.07*n and abs(aa-angle)<.6:samples.append(aa)
        if len(samples)>3:angle=float(np.median(samples))
    m=cv.getRotationMatrix2D((w/2,h/2),angle,1)
    for t in texts:
        t[0:2]=(m@[t[0],t[1],1]).tolist()
        t[3]+=math.radians(angle)
    return cv.warpAffine(gray,m,(w,h),flags=cv.INTER_CUBIC,borderValue=255),round(angle,3)

def runs(on):
    return list(zip(np.flatnonzero(np.diff(np.r_[0,on,0].astype('int8'))==1).tolist(),
                    np.flatnonzero(np.diff(np.r_[0,on,0].astype('int8'))==-1).tolist()))

def circle_candidates(ink):
    h,w=ink.shape; size=max(h,w)
    groups=[[],[]]
    for c in cv.findContours(ink,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
        x,y,a,b=cv.boundingRect(c)
        if not max(7,size*.002)<a<size*.031 or not .82<a/b<1.22:continue
        cx=x+a//2;cy=y+b//2
        if .27*h<cy<.73*h and .27*w<cx<.73*w:continue
        ratio=cv.contourArea(c)/(a*b)
        if not .41<ratio<.87:continue
        r=(a+b)*.25
        # A circular rim is required even when a label touches its inside.
        theta=np.arange(36)*math.pi/18
        radii=np.array([.94,1,1.06,1.12,1.18])[:,None]*r
        yy=np.clip(np.rint(cy+radii*np.sin(theta)).astype(int),0,h-1)
        xx=np.clip(np.rint(cx+radii*np.cos(theta)).astype(int),0,w-1)
        if ink[yy,xx].max(axis=0).mean()<.76:continue
        if cy<.27*h or cy>.73*h:groups[0].append((cx,cy,r))
        if cx<.27*w or cx>.73*w:groups[1].append((cy,cx,r))
    return groups

def families(ink,candidates):
    # Work on horizontal chains. Transpose the page to reuse the logic vertically.
    h,w=ink.shape
    result=[]
    for side in (-1,1):
        rows=[]
        for x,y,r in sorted(candidates,key=lambda c:c[1]):
            if (y-h/2)*side<0:continue
            match=next((u for u in rows if abs(y-u[0][1])<r*.40 and .72<r/u[0][2]<1.38),None)
            if match is None: rows.append([(x,y,r)])
            else: match.append((x,y,r))
        for row in sorted(rows,key=len,reverse=True):
            if len(row)<2:break
            r=round(np.median([a[2] for a in row]))
            y=round(np.median([a[1] for a in row]))
            strip=ink[max(0,y+int(1.1*r)):] if side<0 else ink[:max(0,y-int(1.1*r))]
            if len(strip)<20:continue
            profile=strip.mean(axis=0)
            cols=[]
            for l,b in runs(profile>.22):
                if b-l>r*3:continue
                peak=profile[l:b].max()
                if peak<.265:continue
                peaks=runs(profile[l:b]>max(.22,peak*.77))
                u,v=max(peaks,key=lambda ab:(ab[1]-ab[0],-ab[0]))
                l,b=l+u,l+v
                if b-l>r*.72:continue
                x=round((l+b-1)/2)
                if x<r or x>=w-r:continue
                near=any(abs(x-v[0])<r*.36 for v in row)
                if near:
                    x=min(row,key=lambda v:abs(v[0]-x))[0]
                    neck=ink[min(y-side*round(1.4*r),y-side*round(2.25*r)):max(y-side*round(1.4*r),y-side*round(2.25*r)),max(0,x-r):x+r]
                    if neck.size:
                        bounds=[(x-r+u,x-r+v) for u,v in runs(neck.mean(axis=0)>.5) if u<1.25*r and v>.75*r and v-u<.52*r]
                        if bounds:l,b=min(bounds,key=lambda t:abs((t[0]+t[1])/2-x))
                if not near:
                    theta=np.arange(48)*math.pi/24
                    radii=np.arange(.91,1.24,.05)[:,None]*r
                    yy=np.clip(np.rint(y+radii*np.sin(theta)).astype(int),0,h-1)
                    xx=np.clip(np.rint(x+radii*np.cos(theta)).astype(int),0,w-1)
                    if ink[yy,xx].max(axis=0).mean()<.8:continue
                if cols and x-cols[-1][0]<r*2:continue
                cols.append((x,l,b))
            if len(cols)>=2 and (len(cols)>2 or min(y,h-y)<.20*h) and cols[-1][0]-cols[0][0]>.15*w:
                result.append((side,y,r,cols))
                break
    return result

def parse_number(s):
    s=s.strip().replace(' ','').replace('ï¼Œ',',')
    if re.fullmatch(r'\d{1,3}(,\d{3})+',s):s=s.replace(',','')
    if not re.fullmatch(r'\d{2,6}(?:\.\d+)?',s):return None
    return float(s) or None

def intervals(pairs):
    # Infer scale only when several independent spans agree.
    estimates=[v/d for v,d in pairs if v and d>0 and v>=100]
    if len(estimates)<2:return None,0
    k=max(estimates,key=lambda x:sum(abs(x/u-1)<.022 for u in estimates))
    good=[u for u in estimates if abs(u/k-1)<.022]
    if len(good)<2 or len(good)<.64*len(estimates):return None,0
    return float(np.median(good)),len(good)

def extract_grid(gray,threshold,ocr,make_dims,texts):
    ink=np.uint8(gray<min(180,max(128,threshold)))
    groups=circle_candidates(ink)
    circles=[]; axes=[]; badges=[]; dims=[]; taken=set()
    for rot in (0,1):
        g=gray.T if rot else gray
        binary=ink.T if rot else ink
        h,w=g.shape
        def xy(a,b):return [b,a] if rot else [a,b]
        for side,y,r,cols in families(binary,groups[rot]):
            # Find the parallel dimension line closest to the bubbles.
            lo,hi=cols[0][0],cols[-1][0]
            candidates=[]
            for i,j in runs(binary[:,lo:hi].mean(axis=1)>.59):
                mid=(i+j-1)//2
                if r*1.24<(y-mid)*side<r*6.5 and j-i<.65*r:
                    candidates.append((abs(mid-y),mid,i,j))
            if candidates and make_dims:
                _,base,low,high=min(candidates)
                crops=[]; spans=[]
                for (a,_,_),(b,_,_) in zip(cols,cols[1:]):
                    half=int(min(.40*(b-a),r*2.32))
                    x=(a+b)//2
                    t,u=(max(y+int(.36*r),low-int(1.36*r)),low) if side<0 else (high,min(y-int(.36*r),high+int(1.36*r)))
                    t=max(0,t);u=min(h,u)
                    if u-t<5:continue
                    patch=g[t:u,x-half:x+half].copy()
                    spans.append((a,b,t,u,x-half,x+half))
                    if rot:patch=patch[:,::-1]
                    crops.append(patch)
                answers=recognize.read(crops) if ocr else [('',0)]*len(crops)
                if rot and ocr:
                    alt=recognize.read([c[::-1,::-1] for c in crops])
                    answers=[max([v,q],key=lambda a:(parse_number(a[0]) is not None,a[1])) for v,q in zip(answers,alt)]
                found=[]; local_taken=set()
                for (a,b,t,u,l,bx),(s,score) in zip(spans,answers):
                    number=parse_number(s) if score>.70 else None
                    for idx,label in enumerate(texts):
                        tx,ty,sz,ang,length,val=label
                        px,py=xy(tx+length*.5*math.cos(ang),ty-length*.5*math.sin(ang))
                        if l<px<bx and abs(py-base)<1.7*r and parse_number(val):
                            number=parse_number(val);local_taken.add(idx);break
                    found.append(number)
                # Require actual lettering above the baseline. A parallel wall is not a dimension.
                if sum(v is not None for v in found)>=max(1,len(spans)*.40):
                    taken.update(local_taken)

                    for (a,b,t,u,l,bx),value in zip(spans,found):
                        if not value and not (binary[t:u,l:bx].mean()<.38 and len(spans)>2):continue
                        g[low-1:high+1,a:b]=255
                        # The baseline can move a few pixels on a scan.
                        for ra,rb in runs(binary[max(0,base-r//2):base+r//2,a:b].mean(axis=1)>.72):
                            top=max(0,base-r//2)
                            if rb-ra<.38*r:g[top+ra:top+rb,a:b]=255
                        if value:g[t:u,l:bx]=255
                        dims.append([*xy(a,base),*xy(b,base),round(.70*r,3),value])
            crops=[]
            for x,l,b in cols:
                cx,cy=xy(x,y)
                Y,X=np.ogrid[-r:r+1,-r:r+1]
                img=gray[max(0,cy-r):cy+r+1,max(0,cx-r):cx+r+1].copy()
                if img.shape!=(2*r+1,2*r+1):img=np.full((2*r+1,2*r+1),255,np.uint8)
                img[X*X+Y*Y>(r*.94)**2]=255
                crops.append(img)
            answers=recognize.read(crops) if ocr else [('',0)]*len(cols)
            sequence=[]
            for (x,l,b),(s,score) in zip(cols,answers):
                cx,cy=xy(x,y)
                for idx,label in enumerate(texts):
                    tx,ty,sz,ang,length,val=label
                    if math.hypot(tx+length*.5*math.cos(ang)-cx,ty-length*.5*math.sin(ang)-cy)<1.35*r:
                        s,score=val,1.;taken.add(idx);break
                if score!=1 and (not re.fullmatch(r'[\w.\-]{1,5}',s) or score<.53):s=''
                sequence.append([s,score])
            for i,(s,score) in enumerate(sequence):
                if s.islower() and len(s)==1 and sum(t[0].isupper() for t in sequence)>=2:
                    sequence[i]=[s.upper(),min(score,.55)]
                if 0<i<len(sequence)-1 and ocr:
                    prev,nxt=sequence[i-1][0].split('.')[0],sequence[i+1][0].split('.')[0]
                    if prev.isdigit() and nxt.isdigit() and abs(int(nxt)-int(prev))==2 and (not s or score<.83):
                        sequence[i]=[str((int(prev)+int(nxt))//2),.5]
                    elif len(prev)==len(nxt)==1 and prev.isalpha() and nxt.isalpha() and ord(nxt)-ord(prev)==2 and (not s or score<.86) and not ('.' in s):
                        sequence[i]=[chr(ord(prev)+1),.5]
                    elif len(prev)==len(nxt)==1 and prev.isalpha() and ord(nxt)-ord(prev)==1 and (not s or s.endswith('.')) and any(v[0].endswith('.1') for v in sequence):
                        sequence[i]=[prev+'.1',.5]

            for (x,l,b),(s,score) in zip(cols,sequence):
                cx,cy=xy(x,y)
                rr=round(1.08*r)
                circles.append([cx,cy,rr])
                if s:
                    size=r*min(1.12,1.90/len(s))
                    width=size*.76*len(s)
                    badges.append([cx-width/2,cy+size/2,size,0,width,s,score])
                # Unknown text is retained as strokes, so it can be inspected.
                cv.circle(gray,(cx,cy),round(r*1.29) if s else rr,255,-1 if s else max(2,round(.40*r)))
                stroke=b-l
                area=binary[:,l:b].mean(axis=1)>.48
                area=cv.morphologyEx(np.uint8(area).reshape(-1,1),cv.MORPH_CLOSE,np.ones((max(3,r//2*2+1),1),np.uint8))[:,0]
                spans=[(a,e) for a,e in runs(area) if e-a>r*1.7 and (e>y+r if side<0 else a<y-r)]
                if not spans:continue
                start=y-side*rr
                end=max(e for a,e in spans) if side<0 else min(a for a,e in spans)
                if side>0 and any(abs(line[0][rot]-x)<=r*.25 and abs(line[1][rot]-x)<=r*.25 for line in axes):
                    for line in axes:
                        if abs(line[0][rot]-x)<=r*.25 and abs(line[1][rot]-x)<=r*.25:
                            line[1]=xy(x,start)
                else:axes.append([xy(x,start),xy(x,end)])
                # Clear thin grid ink but retain crossing walls.
                for a,e in spans:
                    left=max(0,l-2);right=min(w,b+2)
                    narrow=(binary[a:e,left]==0)|(binary[a:e,right-1]==0)
                    band=g[a:e,left:right]
                    band[narrow]=255
    texts[:]=[t for i,t in enumerate(texts) if i not in taken]
    return axes,circles,badges,dims


def separate_dims(gray,texts,dims,threshold):
    """Recognize isolated dimensions only with two witness marks and numeric text."""
    H,W=gray.shape
    used=[]
    for idx,t in enumerate(texts):
        x,y,size,angle,length,s=t[:6]
        value=parse_number(s)
        if not value or value<100 or size<3:continue
        vertical=abs(math.sin(angle))>.98
        if not vertical and abs(math.cos(angle))<.98:continue
        xx=x+math.cos(angle)*length/2-math.sin(angle)*size/2
        yy=y-math.sin(angle)*length/2-math.cos(angle)*size/2
        a,b=(yy,xx) if vertical else (xx,yy)
        g=gray.T if vertical else gray
        h,w=g.shape
        radius=min(max(round(36*size),w//3),w//2)
        l=max(0,round(a-radius)); r=min(w,round(a+radius))
        top=max(0,round(b-3.4*size)); end=min(h,round(b+3.4*size))
        if r-l<2*length or end-top<2*size:continue
        patch=np.uint8(g[top:end,l:r]<threshold)
        middle=round(a)-l
        margin=max(4,round(length*.75))
        if middle<margin or r-l-middle<margin:continue
        hits=[]
        for first,last in runs(patch[:,middle-margin:middle+margin].mean(axis=1)>.8):
            line=(first+last)//2
            if last-first>.48*size or not .25*size<abs(top+line-b)<2.4*size:continue
            half=max(3,round(size*.75))
            if line<half or line+half>=len(patch):continue
            ticks=runs(patch[line-half:line+half].mean(axis=0)>.71)
            before=[k for k in ticks if k[1]<middle-.51*length]
            after=[k for k in ticks if k[0]>middle+.51*length]
            if not before or not after:continue
            u,v=before[-1],after[0]
            x1,x2=(sum(u)-1)/2,(sum(v)-1)/2
            if abs((x1+x2)/2-middle)>max(.65*size,(x2-x1)*.055):continue
            if x2-x1<1.35*length or patch[line,round(x1):round(x2)].mean()<.89:continue
            hits.append((first,last,line,x1,x2))
        if len(hits)!=1:continue
        first,last,line,x1,x2=hits[0]
        coord=top+line
        u=x1+l;v=x2+l
        # Avoid interpreting a room number between two full-height walls as a dimension.
        if .2*h<coord<.8*h and all(patch[:,round(k)].mean()>.8 for k in (x1,x2)):continue
        pts=[coord,u,coord,v] if vertical else [u,coord,v,coord]
        scale,_=intervals([(d[5],math.hypot(d[2]-d[0],d[3]-d[1])) for d in dims])
        if scale and abs(value/(v-u)/scale-1)>.035:continue
        dims.append(pts+[size,value])
        g[top+first:top+last,round(u)+1:round(v)]=255
        used.append(idx)
    return used

def calibrate(axes,circles,badges,dims):
    def length(d):return math.hypot(d[2]-d[0],d[3]-d[1])
    scale,n=intervals([(d[5],length(d)) for d in dims])
    if scale is None:return None,0
    good=[d for d in dims if d[5] and abs(d[5]/length(d)/scale-1)<.022]
    scale=sum(d[5] for d in good)/sum(length(d) for d in good)
    # Fit each contiguous measured chain to the recognized distances in drawing units.
    for coord in (0,1):
        chains=defaultdict(list)
        for d in good:
            if d[coord+2]>d[coord]:chains[d[1-coord]].append(d)
        for chain in chains.values():
            chain.sort(key=lambda d:d[coord])
            groups=[]
            for d in chain:
                if not groups or groups[-1][-1][coord+2]!=d[coord]:groups.append([])
                groups[-1].append(d)
            for part in groups:
                orig=[part[0][coord]]+[d[coord+2] for d in part]
                pred=np.cumsum([0]+[d[5]/scale for d in part])
                pred+=np.mean(np.array(orig)-pred)
                if np.max(abs(pred-orig))>max(d[4] for d in part)*.55:continue
                for i,d in enumerate(part):
                    d[coord],d[coord+2]=float(pred[i]),float(pred[i+1])
                for old,new in zip(orig,pred.tolist()):
                    for line in axes:
                        if line[0][coord]==old==line[1][coord]:
                            line[0][coord]=line[1][coord]=new
                    for cx in circles:
                        if cx[coord]!=old:continue
                        for item in badges:
                            if math.hypot(item[0]+item[4]/2-cx[0],item[1]-item[2]/2-cx[1])<.2*cx[2]:
                                item[coord]+=new-old
                        cx[coord]=new
    return scale,n

def cleanup(paths,w,h,raster=True,gap=.06):
    # Constrain shared vertices together, keeping intersections connected.
    tolerance=max(w,h)*(.00070 if raster else .00065)
    minimum=max(w,h)*.0045
    groups=[{},{}]
    def root(index,q):
        p=q
        while index.get(p,p)!=p:p=index[p]
        if p!=q:index[q]=p
        return p
    # Eliminate tiny doglegs in long, nearly straight raster strokes. Preserve curves.
    def refine(path):
        if not raster or len(path)<3:return [tuple(p) for p in path]
        if max(max(q)-min(q) for q in zip(*path))<minimum*1.6:
            return [tuple(p) for p in path]
        eps=max(1.,.00025*max(w,h))
        pts=[tuple(p) for p in cv.approxPolyDP(np.float32(path),eps,False).reshape(-1,2).tolist()]
        i=1
        while i<len(pts)-2:
            a,b,c,d=pts[i-1:i+3]
            if math.dist(b,c)<minimum*.48 and min(math.dist(a,b),math.dist(c,d))>minimum*.62:
                if abs(a[0]-b[0])<eps*1.8 and abs(c[1]-d[1])<eps*1.8:
                    pts[i:i+2]=[(b[0],c[1])];continue
                if abs(a[1]-b[1])<eps*1.8 and abs(c[0]-d[0])<eps*1.8:
                    pts[i:i+2]=[(c[0],b[1])];continue
            i+=1
        return pts
    paths=[refine(path) for path in paths]
    for path in paths:
        for a,b in zip(path,path[1:]):
            dx=abs(b[0]-a[0]);dy=abs(b[1]-a[1])
            major=max(dx,dy)
            if major<minimum or min(dx,dy)>min(tolerance*2,major*.045):continue
            k=int(dx>=dy);index=groups[k]
            u,v=root(index,a),root(index,b)
            index[u]=v;index.setdefault(v,v)
    maps=[]
    for k,index in enumerate(groups):
        sets=defaultdict(list)
        for pt in index:sets[root(index,pt)].append(pt[k])
        mean={p:float(np.median(vals)) for p,vals in sets.items() if max(vals)-min(vals)<=tolerance*3}
        maps.append({p:mean.get(root(index,p),p[k]) for p in index})
    seen=set();out=[];fixed=0;straight=[]
    for path in paths:
        pts=[]
        for p in path:
            q=(maps[0].get(p,p[0]),maps[1].get(p,p[1]))
            if not pts or q!=pts[-1]:pts.append(q)
        if len(pts)<2:continue
        if len(pts)==2:
            a,b=pts
            key=tuple(sorted((a,b)))
            if key in seen:continue
            seen.add(key)
            if (a[0]==b[0] or a[1]==b[1]) and math.dist(a,b)>minimum*2:
                straight.append(len(out))
        if pts!=path:fixed+=1
        out.append(pts)
    # Close small gaps only between free endpoints facing each other on the same axis.
    if raster and straight and gap>0:
        degree=defaultdict(int)
        for pts in out:
            for p in (pts[0],pts[-1]):degree[p]+=1
        limit=max(1,max(w,h)*gap/100)
        occupied=set();free={}
        for i in straight:
            a,b=out[i]
            dim=int(a[0]==b[0])
            for point,other in ((a,b),(b,a)):
                if degree[point]!=1:continue
                sign=1 if point[dim]>other[dim] else -1
                cell=math.floor(point[dim]/limit)
                for slot in (cell,cell+sign):
                    j=free.get((dim,point[1-dim],slot,-sign))
                    if j is not None and j not in occupied:
                        left,right=out[j]
                        tip=left if (left[dim]-right[dim])*sign<0 else right
                        if 0<(tip[dim]-point[dim])*sign<=limit:
                            out[i][out[i].index(point)]=tip
                            occupied.update((i,j));fixed+=1
                            break
                free[(dim,point[1-dim],cell,sign)]=i
    return out,straight,fixed

def recover_faint_lines(gray,threshold):
    """Recover coherent light strokes using contrast against the local paper."""
    # Measure ink against nearby paper. Require support along a stroke
    # so low-contrast lettering and furniture survive without lifting flat shadows.
    background=cv.morphologyEx(gray,cv.MORPH_CLOSE,np.ones((9,9),np.uint8))
    contrast=cv.subtract(background,gray)
    candidates=np.uint8((contrast>=12)&(gray>=threshold)&(background>=180))
    support=np.zeros_like(candidates)
    for kernel in (np.ones((1,11),np.uint8),np.ones((11,1),np.uint8),
                   np.eye(11,dtype=np.uint8),np.fliplr(np.eye(11,dtype=np.uint8)).copy()):
        hits=cv.filter2D(candidates,-1,kernel,borderType=cv.BORDER_CONSTANT)
        support[hits>=9]=1
    strong=np.uint8((contrast>=28)&(candidates!=0))
    support|=np.uint8(cv.boxFilter(strong,-1,(5,5),normalize=False)>=8)
    keep=(cv.dilate(support,np.ones((3,3),np.uint8))>0)&(candidates!=0)
    # Follow very pale counter edges when neighbouring pixels support a
    # long horizontal or vertical run. Only promote source ink, never white gaps.
    weak=np.uint8((contrast>=8)&(gray>=threshold)&(background>=190))
    for shape in ((1,61),(61,1)):
        hits=cv.boxFilter(weak,-1,shape,normalize=False,borderType=cv.BORDER_CONSTANT)
        keep|=(hits>=54)&(weak!=0)
    cleaned=gray.copy()
    cleaned[keep]=min(threshold-1,126)
    return cleaned

def process(gray,threshold,texts,opt,vector):
    angle=0
    inverted=False
    if not vector:
        # Detect light-on-dark CAD screenshots using the sheet background.
        small=gray[::max(1,gray.shape[0]//300),::max(1,gray.shape[1]//300)]
        if float(np.median(small))<105 and np.mean(small>150)>.001:
            gray=255-gray;inverted=True
        if opt.get('speckle','auto')!='off' and min(gray.shape)>8:
            # Remove isolated tiny dots before skeletonization.
            mask=np.uint8(gray<threshold)
            contours=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
            if len(contours)>95000:raise ValueError('Very noisy sheet. Crop it or lower the threshold.')
            cutoff=max(1,max(gray.shape)//2000)*(2 if opt.get("speckle")=="strong" else 1)
            tiny=[c for c in contours if max(cv.boundingRect(c)[2:])<=cutoff]
            if tiny:cv.drawContours(gray,tiny,-1,255,cv.FILLED)
    if opt.get('deskew','1')=='1' and not vector:
        gray,angle=deskew(gray,texts)
    if not vector and opt.get("sharpen")=="1":
        gray=cv.addWeighted(gray,1.85,cv.GaussianBlur(gray,(0,0),1.15),-.85,0)
    if not vector and opt.get("thicken")=="1":
        gray=cv.erode(gray,cv.getStructuringElement(cv.MORPH_CROSS,(3,3)))
    if not vector and opt.get('autoThreshold')=='1':
        v,_=cv.threshold(gray,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)
        threshold=max(45,min(239,int(v)+1))
    if not vector and opt.get('faint','1')=='1':
        gray=recover_faint_lines(gray,threshold)
    original=gray.copy()
    axes=[];circles=[];badges=[];dims=[];scores=[];labels=[]
    ocr=opt.get('ocr','1')=='1'
    dim=opt.get('dimensions','1')=='1'
    if opt.get('grid','1')=='1':
        axes,circles,badges,dims=extract_grid(gray,threshold,ocr,dim,texts)
    examples=[]
    if ocr and (not vector or not texts):
        labels,scores,examples=recognize.read_labels(gray,threshold,opt.get('font','1')=='1')
    if dim:
        full=texts+labels
        used=set(separate_dims(gray,full,dims,threshold))
        scores=[v for i,v in enumerate(scores,len(texts)) if i not in used]
        examples=[v for i,v in enumerate(examples,len(texts)) if i not in used]
        labels=[v for i,v in enumerate(labels,len(texts)) if i not in used]
        texts[:]=[v for i,v in enumerate(texts) if i not in used]
    k,n=calibrate(axes,circles,badges,dims)
    extras=dict(inverted=inverted,axes=axes,circles=circles,dims=dims,angle=angle,
                estimated=k*gray.shape[1] if k else None,matches=n,
                sources=['PDF']*len(texts)+['OCR']*len(labels)+['Grid']*len(badges),
                scores=[1.]*len(texts)+scores+[t[-1] for t in badges])
    extras['examples']={i:e for i,e in enumerate(examples,len(texts)) if e}
    texts.extend(labels);texts.extend(t[:6] for t in badges)
    extras['threshold']=threshold
    if not vector and opt.get('batch')!='1':
        import base64
        # Show actual thresholded ink, before OCR, grid removal and vector tracing.
        k=min(1.,3500/max(original.shape))
        proof=cv.resize(np.uint8(original>=threshold)*255,None,fx=k,fy=k,interpolation=cv.INTER_AREA)
        extras['proof']=base64.b64encode(cv.imencode('.png',proof)[1]).decode()
    removed=(gray!=original) if vector else None
    return gray,extras,removed

def retain_vectors(paths,removed):
    """Discard only geometry replaced by a recognized feature."""
    if removed is None or not removed.any():return paths
    mask=cv.dilate(removed.astype('uint8'),np.ones((3,3),np.uint8))
    h,w=mask.shape
    def keep(a):
        # Sample lines and curves; untouched details within an OCR box survive.
        if len(a)==2:
            pts=[(a[0][0]+(a[1][0]-a[0][0])*f,a[0][1]+(a[1][1]-a[0][1])*f) for f in (.1,.25,.4,.6,.75,.9)]
        else:pts=a
        return sum(1 for x,y in pts if 0<=round(x)<w and 0<=round(y)<h and mask[round(y),round(x)])<len(pts)*.66
    return [a for a in paths if keep(a)]



