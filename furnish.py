"""Partition touching plan symbols using their printed edges and local context."""
import re, math
import numpy as np
import cv2 as cv
from rebuild import runs

def classify(gray,texts,objects,mask,estimated):
    if mask is None:return
    h,w=gray.shape
    radii=[b['arcs'][0][2] for b in objects if b['type']=='Doors']
    d=float(np.median(radii)) if radii else (900*w/estimated if estimated else max(h,w)/20)
    d=max(14,min(d,max(h,w)/6))
    ink=np.uint8(gray<181)
    pad=max(2,round(.022*d))
    labels=[(x+l/2,y-size/2,re.sub('[^A-Z]','',s.upper())) for x,y,size,ang,l,s in texts if abs(ang)<.01]
    def near(box,names,limit):
        x,y,r,b=box
        return any(any(word in s for word in names) and math.hypot(max(x-u,0,u-r),max(y-v,0,v-b))<limit*d for u,v,s in labels)
    def edges(im):
        opened=cv.morphologyEx(im,cv.MORPH_OPEN,np.ones((1,max(5,round(.46*d))),np.uint8))
        for c in cv.findContours(opened,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
            x,y,l,t=cv.boundingRect(c)
            if t<max(4,.065*d) and l<4*d:yield x,x+l,y+t//2
    axes=[list(edges(im)) for im in (ink,ink.T)]
    features=[]
    for c in cv.findContours(ink,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
        x,y,a,b=cv.boundingRect(c)
        if min(a,b)<.25*d or max(a,b)>3.7*d:continue
        fill=cv.contourArea(c)/(a*b)
        if fill>.48:features.append((x,y,x+a,y+b,fill))
    if len(features)>6000:return
    used=[]
    def claim(kind,box,p=pad):
        x,y,r,b=map(round,box)
        x,y,r,b=max(0,x-p),max(0,y-p),min(w,r+p),min(h,b+p)
        if x>=r or y>=b or len(objects)>=12000:return
        if any(max(0,min(r,R)-max(x,X))*max(0,min(b,B)-max(y,Y))>.42*min((r-x)*(b-y),(R-X)*(B-Y)) for X,Y,R,B in used):return
        view=mask[y:b,x:r]
        ok=np.ones(view.shape,bool)
        for idx in np.unique(view):
            if not idx:continue
            obj=objects[idx-1]
            if obj['type']=='Furniture' and 'item' not in obj:continue
            if obj['type']=='Walls':
                # Thin internal dividers can actually be a backrest or rug.
                pts=np.array(obj['lines'][0])
                margin=max(pad,.13*d) if kind=="Sofa" else pad
                if (np.ptp(pts,axis=0).min()<(.16 if kind=="Sofa" else .06)*d and pts[:,0].min()>=x-margin and pts[:,0].max()<=r+margin
                    and pts[:,1].min()>=y-margin and pts[:,1].max()<=b+margin):
                    view[view==idx]=0
                    continue
            ok[view==idx]=False
        objects.append(dict(type='Furniture',item=kind,lines=[],arcs=[],ids=[]))
        view[ok]=len(objects)
        used.append((x,y,r,b))
    # Find tabletops inside connected groups. Inspect the four strips outside
    # the top, separating seats by whitespace along each edge.
    for obj in list(objects):
        if obj['type']!='Furniture' or 'extent' not in obj:continue
        x,y,r,b=obj.pop('extent')
        if min(r-x,b-y)<1.15*d or max(r-x,b-y)>5.5*d:continue
        roi=ink[y:b,x:r]
        def sides(m):
            n=len(m)
            return [int((i+j-1)/2) for i,j in runs(m.mean(1)>.45) if .09*n<i<.91*n and j-i<.1*d]
        hs,vs=sides(roi),sides(roi.T)
        if len(hs)<2 or len(vs)<2:continue
        l,t,u,v=x+vs[0],y+hs[0],x+vs[-1],y+hs[-1]
        if min(u-l,v-t)<.56*d:continue
        seats=[]
        for X,Y,R,B,vertical in [(l,y,u,t-pad,False),(l,v+pad,u,b,False),(x,t,l-pad,v,True),(u+pad,t,r,v,True)]:
            crop=ink[Y:B,X:R]
            if vertical:crop=crop.T
            if not .24*d<crop.shape[0]<1.15*d:continue
            for a,z in runs(crop.any(0)):
                if not .28*d<z-a<1.15*d:continue
                if crop[:,a:z].any(1).mean()<.7:continue
                seats.append((X,Y+a,R,Y+z) if vertical else (X+a,Y,X+z,B))
        if len(seats)>=3:
            claim('Table',(l,t,u,v))
            for seat in seats:claim('Chair',seat)
    # Beds have a long matching pair of rails, with a pillow pattern at one
    # end. Room text disambiguates nested rugs and wardrobes.
    for i,lines in enumerate(axes):
        def rect(a,b,c,e):return (b,a,e,c) if i else (a,b,c,e)
        if len(lines)>2400:continue
        for a,z,y in lines:
            if not 1.62*d<z-a<3.3*d:continue
            for l,r,v in lines:
                if not .95*d<v-y<min(2.65*d,z-a) or abs(l-a)+abs(r-z)>.32*d:continue
                box=rect(a,y,z,v)
                bedroom=near(box,['BEDROOM','MASTERBED'],.18)
                if not bedroom and (len(features)>800 or not 1.15*d<v-y<2.4*d):continue
                cross=[q for s,e,q in axes[1-i] if a-.06*d<q<z+.06*d and s<y+.08*d and e>v-.08*d]
                if not cross:continue
                pillows=[1 for X,Y,R,B,f in features if box[0]-pad<=X and box[1]-pad<=Y and R<=box[2]+pad and B<=box[3]+pad and max(R-X,B-Y)<1.1*d]
                if bedroom and (pillows or len(cross)>=2):claim('Bed',box)
                elif not bedroom and len(pillows)>=2 and len(cross)>=2:
                    # Without room labels require two adjacent rectangular pillows
                    # at one end and a parallel blanket fold across the mattress.
                    ends=[[],[]]
                    for X,Y,R,B,f in features:
                        if i:X,Y,R,B=Y,X,B,R
                        if f<.8 or not (.3*d<R-X<.8*d and .48*d<B-Y<1.1*d):continue
                        if Y<y-pad or B>v+pad or X<a-pad or R>z+pad:continue
                        if min(X-a,z-R)<.25*d:ends[int(z-R<X-a)].append((Y,B))
                    if any(abs(B-C)<.26*d and B-Y>.32*(v-y) and D-C>.32*(v-y)
                           for group in ends for Y,B in group for C,D in group):claim('Bed',box)
    for x,y,r,b,f in sorted(features,key=lambda a:-(a[2]-a[0])*(a[3]-a[1])):
        box=x,y,r,b
        a,c=sorted((r-x,b-y))
        if near(box,['LIVING','LOUNGE'],2.85):
            if f>.9 and .42*d<a<1.1*d and 1.7*d<c<3.9*d and c>2*a:
                vertical=b-y>r-x
                backs=[q for s,e,q in axes[int(vertical)] if abs(s-(y if vertical else x))<.1*d and abs(e-(b if vertical else r))<.1*d]
                backs=[q for q in backs if (x if vertical else y)-.38*d<q<(r if vertical else b)+.38*d]
                if len(backs)>=2 and max(backs)-min(backs)>.09*d:
                    backs.extend([x,r] if vertical else [y,b])
                    if vertical:claim('Sofa',(min(backs),y,max(backs),b))
                    else:claim('Sofa',(x,min(backs),r,max(backs)))
            elif f>.93 and .63*d<a<.95*d and c<1.14*a and any(abs(Y-y)<.09*d and .85*a<R-X<1.15*a and .8*a<abs(X-x)<1.55*a and F>.82 for X,Y,R,B,F in features):claim("Chair",box)
            elif f>.94 and .58*d<a<1.15*d and 1.05*d<c<1.75*d:claim('Table',box)
        if near(box,['BATH','TOILET','TB','WC','LAV'],1.12) and .3*d<a<.78*d and .48*d<c<1.12*d and .64<f<.91:
            nested=any(x<=X and y<=Y and r>=R and b>=B and .32<(R-X)*(B-Y)/((r-x)*(b-y))<.82 for X,Y,R,B,_ in features)
            if nested:claim('Toilet',box)
            elif f<.8:claim('Basin',box)
        if near(box,['KITCHEN'],1.1) and .52*d<a<.98*d and .92*d<c<1.52*d and f>.93:
            if any(x<=X and y<=Y and r>=R and b>=B and .18<(R-X)*(B-Y)/((r-x)*(b-y))<.7 for X,Y,R,B,_ in features):
                claim('Sink',box)




def restore(paths,objects,mask,attach,gray):
    # Re-split the unsnapped paths at exactly the same ownership boundaries.
    # The cleaned indices still hide the underlying geometry on export.
    copies=[dict(type='Furniture',ids=[],lines=[],arcs=[]) for obj in objects]
    original,_,_=attach(paths,copies,mask,[])
    for b,copy in zip(objects,copies):
        if not b.get('item') or not b['ids']:continue
        detail=[original[j] for j in copy['ids']]
        if sum(len(a)-1 for a in detail)<4:continue
        b['lines']=detail
        b['fine']=True
        x,y=zip(*(p for line in detail for p in line))
        b['box']=[min(x),min(y),max(x),max(y)]

        # Recover a hairline lost by thinning only when the original pixels
        # support the entire rectangular outline. Preserve internal details.
        if b['item']=='Table' and len(detail)==1:
            l,t,r,bottom=map(round,b['box'])
            if min(r-l,bottom-t)<12:continue
            region=gray[t:bottom+1,l:r+1]
            borders=(region[:3].min(0),region[-3:].min(0),region[:,:3].min(1),region[:,-3:].min(1))
            if all((edge<210).mean()>.92 for edge in borders) and all(min(u-l,r-u,v-t,bottom-v)<4 for u,v in detail[0]):
                b['lines']=[[[l,t],[r,t],[r,bottom],[l,bottom],[l,t]]]
