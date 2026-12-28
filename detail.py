"""Conservative repairs inside fixed furniture block extents, in source pixels."""
from collections import Counter
import math
import cv2 as cv
import numpy as np

def repair(blocks,source,texts,mask,objects,trace=None):
    ids={id(o):i for i,o in enumerate(objects,1)}
    zones=[]
    for x,y,h,a,l,_ in texts:
        c,s=math.cos(a),math.sin(a)
        q=np.array([[x,y],[x+c*l,y-s*l],[x-s*h,y-c*h],[x+c*l-s*h,y-s*l-c*h]])
        zones.append((*q.min(0)-2,*q.max(0)+2))
    for block in blocks:
        if block.get('skipHeal') or block['type']!='Furniture' or not block.get('fine'):continue
        x,y,r,b=block['box']
        left,top,right,bot=math.ceil(x),math.ceil(y),math.floor(r),math.floor(b)
        if min(right-left,bot-top)<12 or (right-left)*(bot-top)>3000000:continue
        region=source[top:bot+1,left:right+1]
        owned=mask[top:bot+1,left:right+1]==ids[id(block)]
        ocr=np.zeros_like(region)
        for u,v,m,n in zones:
            if u<right and m>left and v<bot and n>top:
                cv.rectangle(ocr,(round(u-left),round(v-top)),(round(m-left),round(n-top)),1,-1)
        extra=[]
        if trace and block.get('item'):
            extra=internal_strokes(block['lines'],region,owned,ocr,left,top,trace)
        extra.extend(segments(block['lines']+extra,region,owned,ocr,left,top))
        if extra:
            block['repairs']=len(extra)
            block['lines'].extend(extra)

def segments(paths,img,owned,ocr,left=0,top=0):
    h,w=img.shape
    scale=min(w,h)
    origin=np.array([left,top])
    tol=max(1,min(3,round(.012*scale)))
    drawn=np.zeros_like(img)
    degree=Counter()
    for line in paths:
        cv.polylines(drawn,[np.rint(np.asarray(line)-origin).astype(np.int32)],False,1,1)
        degree.update([tuple(line[0]),tuple(line[-1])])
    # Local contrast rather than a global threshold recovers pale ink.
    dark=cv.subtract(cv.dilate(img,np.ones((9,9),np.uint8)),img)
    ink=np.uint8((dark>=15)&(img<=237)&owned)
    supported=cv.dilate(ink,np.ones((2*tol+1,)*2,np.uint8))
    extra=[]
    def accept(a,b):
        a,b=np.array(a),np.array(b)
        pts=np.rint(np.linspace(a,b,max(3,round(np.linalg.norm(a-b))+1))).astype(int)
        xx,yy=pts.T
        if min(xx)<0 or min(yy)<0 or max(xx)>=w or max(yy)>=h:return False
        if not owned[yy,xx].all():return False
        if drawn[yy[1:-1],xx[1:-1]].mean()>.18:return False
        if len(xx)>6*tol:
            # Do not draw another rail over an existing one or bridge
            # successive letter fragments along the same OCR baseline.
            mid=slice(tol+1,-tol-1)
            near=np.zeros(len(xx[mid]),bool)
            for k in range(-tol,tol+1):
                near|=drawn[np.clip(yy[mid]+k,0,h-1),xx[mid]]>0
                near|=drawn[yy[mid],np.clip(xx[mid]+k,0,w-1)]>0
            if near.mean()>.38:return False
        extra.append([(a+origin).tolist(),(b+origin).tolist()])
        cv.line(drawn,tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)),1,1)
        return True
    # Only connect free ends that face one another. Derive the tangent
    # from a short run to suppress raster stair steps at the endpoint.
    tips=[]
    for path in paths:
        for line in (path,path[::-1]):
            if degree[tuple(line[0])]!=1:continue
            p=np.array(line[0])-origin
            px,py=np.rint(p).astype(int)
            if not (0<=px<w and 0<=py<h):continue
            for pt in line[1:]:
                vec=p-(np.array(pt)-origin)
                length=np.linalg.norm(vec)
                if length>=max(4,3*tol):break
            if length>=max(3,2*tol):tips.append((p,vec/length,length))
    if 1<len(tips)<360:
        pairs=[]
        points=np.array([p for p,_,_ in tips])
        for i,(p,u,l) in enumerate(tips):
            delta=points-p
            distances=np.linalg.norm(delta,axis=1)
            for j in np.flatnonzero((distances>1)&(distances<max(9,.46*scale))):
                if j<=i:continue
                q,v,m=tips[j];gap=distances[j];direction=delta[j]/gap
                if min(direction@u,-direction@v)<(.87 if gap<5*tol else .975):continue
                xx,yy=np.rint(np.linspace(p,q,round(gap)+1)).astype(int).T
                visible=supported[yy,xx].astype(bool)
                text=ocr[yy,xx].astype(bool)
                if gap>6*tol and max(abs(u[0]*delta[j,1]-u[1]*delta[j,0]),abs(v[0]*delta[j,1]-v[1]*delta[j,0]))>2*tol:continue
                if text.mean()>.35:
                    if min(l,m)<max(3*tol,.22*gap):continue
                    # Limit perpendicular drift when the source is hidden.
                    if max(abs(u[0]*delta[j,1]-u[1]*delta[j,0]),abs(v[0]*delta[j,1]-v[1]*delta[j,0]))>2*tol:continue
                    if ocr[yy[0],xx[0]] and ocr[yy[-1],xx[-1]] and max(l,m)<.13*scale:continue
                if visible.mean()<.86:
                    if gap>max(4,.045*scale) and not (text.mean()>.48 and (visible|text).mean()>.96 and min(l,m)>.23*gap):continue
                    if gap>max(6,.09*scale) and visible.mean()<.35:continue
                pairs.append((gap,i,j))
        consumed=set()
        for _,i,j in sorted(pairs):
            if i not in consumed and j not in consumed and accept(tips[i][0],tips[j][0]):
                consumed.update((i,j))
    # Restore missing straight runs only between existing strokes. Ignore
    # isolated hatch/text fragments and parallel pixels of an existing line.
    for vertical in (False,True):
        marks=drawn.T if vertical else drawn
        strong=ink & np.uint8(dark>=32)
        raw=strong.T if vertical else strong
        labels=ocr.T if vertical else ocr
        length=max(8,int(.15*scale))
        strokes=cv.morphologyEx(raw,cv.MORPH_OPEN,np.ones((1,length),np.uint8))
        contours=cv.findContours(strokes,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
        if len(contours)>300:continue
        for c in contours:
            x,y,n,t=cv.boundingRect(c)
            if t>max(5,3*tol) or n<length:continue
            row=y+(t-1)//2
            if labels[row,x:x+n].mean()>.48:continue
            lo=max(0,row-2*tol);hi=row+2*tol+1
            coverage=marks[lo:hi,x:x+n].any(0)
            bounds=np.flatnonzero(np.diff(np.r_[False,~coverage,False].astype(int)))
            for a,b in bounds.reshape(-1,2):
                if b-a<length*.6:continue
                ends=[]
                for pos in (x+a,x+b-1):
                    l=max(0,pos-3*tol)
                    coords=np.argwhere(marks[lo:hi,l:pos+3*tol+1])+[lo,l]
                    if not len(coords):break
                    v,u=min(coords,key=lambda pt:abs(pt[0]-row)*2+abs(pt[1]-pos))
                    ends.append([int(v),int(u)] if vertical else [int(u),int(v)])
                if len(ends)==2 and abs(ends[0][int(not vertical)]-ends[1][int(not vertical)])<=tol:
                    accept(*ends)
    return extra




def internal_strokes(paths,gray,owned,ocr,left,top,trace):
    # Trace narrow intensity minima inside the original footprint. A dark
    # texture can contain several rails merged by the page-wide threshold.
    origin=np.array([left,top])
    drawn=np.zeros_like(gray)
    for path in paths:
        cv.polylines(drawn,[np.rint(np.asarray(path)-origin).astype(np.int32)],False,1,1)
    ink=gray.astype(np.int16)
    ridges=np.zeros_like(owned)
    for radius in (2,4):
        padded=cv.copyMakeBorder(ink,radius,radius,radius,radius,cv.BORDER_REPLICATE)
        h,w=gray.shape
        def offset(dx,dy):
            return padded[radius+dy:radius+dy+h,radius+dx:radius+dx+w]
        for dx,dy in ((1,0),(0,1),(1,1),(1,-1)):
            side=np.minimum(offset(dx*radius,dy*radius),offset(-dx*radius,-dy*radius))
            ridges|=(side-ink>=12)&(ink<=offset(dx,dy))&(ink<offset(-dx,-dy))
    ridges&=owned&(ocr==0)
    if not ridges.any():return []
    padded=np.pad(ridges.astype(np.uint8),2)
    closed=cv.morphologyEx(padded,cv.MORPH_CLOSE,np.ones((2,2),np.uint8))
    ridges=closed[3:3+h,3:3+w].astype(bool)
    ridges&=owned&(ocr==0)
    near=cv.dilate(drawn,np.ones((3,3),np.uint8))
    # Allow the new line to meet an existing one at either end.
    recovered=[]
    for line in trace(np.uint8(~ridges)*255,128,False):
        length=cv.arcLength(np.float32(line),False)
        if length<max(4,min(h,w)*.035):continue
        pixels=np.array(line,dtype=int)
        if near[pixels[:,1],pixels[:,0]].all() and length<7:continue
        points=[]
        for a,b in zip(pixels,pixels[1:]):
            points.extend(np.rint(np.linspace(a,b,max(abs(b-a)),endpoint=False)).astype(int))
        points.append(pixels[-1])
        pts=np.asarray(points)
        missing=near[pts[:,1],pts[:,0]]==0
        for i,j in np.flatnonzero(np.diff(np.r_[False,missing,False].astype(int))).reshape(-1,2):
            if j-i<3:continue
            part=pts[max(0,i-2):j+2]
            curve=cv.approxPolyDP(np.int32(part),.65,False).reshape(-1,2)
            if len(curve)>1:recovered.append((curve+origin).tolist())
    return recovered


