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
            if t<max(4,.12*d) and l<4*d:yield x,x+l,y+t//2
    axes=[list(edges(im)) for im in (ink,ink.T)]
    features=[]
    for c in cv.findContours(ink,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
        x,y,a,b=cv.boundingRect(c)
        if min(a,b)<.14*d or max(a,b)>3.7*d:continue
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
    # Unlabelled rooms: look for repeated cushions or two small pillows
    # aligned at a short end of a larger footprint.
    if len(features)<900:
        for x,y,r,b,f in sorted(features,key=lambda box:-(box[2]-box[0])*(box[3]-box[1])):
            long,short=sorted((r-x,b-y),reverse=True)
            vertical=b-y>r-x
            if not (1.38*d<long<3.35*d and .58*d<short<2.45*d and f>.61):continue
            children=[]
            for X,Y,R,B,F in features:
                if X<x-pad or Y<y-pad or R>r+pad or B>b+pad or F<.62:continue
                if min(R-X,B-Y)<.27*d or max(R-X,B-Y)>1.14*d:continue
                children.append((Y-y,X-x,B-y,R-x) if vertical else (X-x,Y-y,R-x,B-y))
            for A,T,C,E in children:
                for L,U,R,V in children:
                    if abs(T-U)+abs(E-V)<.25*d and abs(C-L)<.18*d and C-A>.23*long and R-L>.23*long and E-T>.39*short and f>.88 and short<1.23*d:
                        claim('Sofa',(x,y,r,b))
                    if short>1.28*d and abs(A-L)+abs(C-R)<.3*d and abs(E-U)<.23*d and min(A,long-C)<.19*d and min(E-T,V-U)>.29*short and C-A<.4*long:
                        claim('Bed',(x,y,r,b))
            # A curved blanket may break the pillow contours. Require a
            # mattress panel plus two head-end rails supported by actual ink.
            if short>1.3*d and long>1.9*d and long<1.65*short:
                for X,Y,R,B,F in features:
                    if vertical:X,Y,R,B=Y,X,B,R
                    left,top=(y,x) if vertical else (x,y)
                    if not (.52*long<R-X<.8*long and .8*short<B-Y<=short and F>.8):continue
                    if abs(Y-top)>.15*short or min(abs(X-left),abs(R-left-long))>.12*long:continue
                    end=left+long if X-left<.12*long else left
                    bands=[v for l,u,v in axes[int(vertical)] if abs(max(l,u)-end)<.14*d and .38*d<u-l<.82*d and top<=v<=top+short]
                    if bands and max(bands)-min(bands)>.52*short:claim('Bed',(x,y,r,b))

        # Separate a tank and bowl from the adjacent basin, even without WC text.
        for x,y,r,b,f in features:
            if not (.32*d<r-x<.65*d and .43*d<b-y<.79*d and .56<f<.9):continue
            tanks=[(X,Y,R,B) for X,Y,R,B,F in features if abs(X-x)+abs(R-r)<.19*d and abs(B-y)<.15*d and .14*d<B-Y<.34*d and F>.68]
            if not tanks:continue
            top=min(t[1] for t in tanks)
            claim('Toilet',(x,top,r,b))
            for X,Y,R,B,F in features:
                if not (.46*d<R-X<.94*d and .31*d<B-Y<.67*d and .54<F<.89):continue
                if min(abs(R-x),abs(X-r))<.52*d and abs(Y-top)<.25*d:
                    claim('Basin',(X,Y,R,B))

        # Dining sets: matching short parallel backrests across the tabletop.
        for orientation,rails in enumerate(axes):
            if len(rails)>500:continue
            def orient(l,t,r,b):
                return (t,l,b,r) if orientation else (l,t,r,b)
            backs=[(l,r,y) for l,r,y in rails if .48*d<r-l<.76*d]
            if len(backs)>140:continue
            for l,r,y in backs:
                matches=[(u,v) for u,v,z in backs if abs(z-y)<.07*d and .04*d<u-r<.28*d]
                for u,v in matches:
                    opposite=[z for a,c,z in backs if 1.18*d<z-y<1.95*d and abs(a-l)+abs(c-r)<.18*d and any(abs(j-u)+abs(k-v)<.18*d and abs(m-z)<.08*d for j,k,m in backs)]
                    if not opposite:continue
                    z=max(opposite)
                    borders=[m for a,c,m in rails if abs(a-l)+abs(c-v)<.28*d and y+.17*d<m<z-.17*d]
                    if len(borders)<2 or max(borders)-min(borders)<.55*d:continue
                    t,b=min(borders),max(borders)
                    if max(t-y,z-b)>.55*d:continue
                    # Match the seat depth on both sides only if a full rail is visible there.
                    expected=z-(t-y)
                    nearby=[m for a,c,m in rails if abs(m-expected)<.09*d and a<=l+.1*d and c>=v-.1*d]
                    if nearby:b=max(b,max(nearby))
                    claim('Table',orient(l,t,v,b))
                    for a,c in ((l,r),(u,v)):
                        claim('Chair',orient(a,y,c,t-pad))
                        claim('Chair',orient(a,b+pad,c,z))
                    for a,c in ((l-.42*d,l-pad),(v+pad,v+.42*d)):
                        X,Y,R,B=map(round,orient(a,t+.05*d,c,b-.05*d))
                        patch=ink[max(0,Y):B,max(0,X):R]
                        if patch.size and .12<patch.mean()<.67 and patch.any(0).mean()>.6 and patch.any(1).mean()>.6:
                            claim('Chair',(X,Y,R,B))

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



def panels(gray,objects,mask,d):
    """Reserve thin outlines of adjoining furniture before wall fitting."""
    h,w=gray.shape
    ink=np.uint8(gray<170)
    cells=[]
    for c in cv.findContours(ink,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
        x,y,a,b=cv.boundingRect(c)
        if min(a,b)>.21*d and max(a,b)<3.8*d and cv.contourArea(c)>.64*a*b:
            cells.append((x,y,x+a,y+b))
    if len(cells)>950:return
    p=max(2,round(.085*d))
    def reserve(kind,box,margin=p):
        x,y,r,b=box
        x,y,r,b=max(0,x-margin),max(0,y-margin),min(w,r+margin),min(h,b+margin)
        patch=mask[y:b,x:r]
        if not patch.size or len(objects)>=11900:return
        if any(i and objects[i-1].get('item') for i in np.unique(patch[p:-p,p:-p])):return
        # Keep thick structural ink available for the wall detector.
        heavy=cv.morphologyEx(np.uint8(gray[y:b,x:r]<112),cv.MORPH_OPEN,np.ones((2*p+1,2*p+1),np.uint8))
        if heavy.mean()>.18:return
        objects.append(dict(type='Furniture',item=kind,lines=[],arcs=[],ids=[]))
        free=heavy==0
        for i in np.unique(patch):
            if i and objects[i-1].get('item'):free[patch==i]=False
        patch[free]=len(objects)
    for swap in (False,True):
        def turn(x,y,r,b):return (y,x,b,r) if swap else (x,y,r,b)
        rows=[turn(*c) for c in cells]
        for x,y,r,b in rows:
            a,t=r-x,b-y
            # Two aligned pillows spanning one short end of a mattress.
            if 1.2*d<a<2.1*d and a<t<1.55*a:
                for sign in (-1,1):
                    pillows=[(l,u,v,z) for l,u,v,z in rows if .3*a<v-l<.54*a and .24*d<z-u<.68*d
                             and (abs(z-y) if sign<0 else abs(u-b))<.16*d and x-p<=l and v<=r+p]
                    for l,u,v,z in pillows:
                        for L,U,V,Z in pillows:
                            if abs(l-x)+abs(V-r)<.22*d and abs(v-L)<.19*d and abs(u-U)+abs(z-Z)<.18*d:
                                reserve('Bed',turn(x,min(u,U,y),r,max(z,Z,b)))
            if 1.6*d<a<3.6*d and .85*d<t<1.65*d:
                seats=[]
                for sign in (-1,1):
                    side=sorted((l,u,v,z) for l,u,v,z in rows if x-p<=l and v<=r+p and .37*d<v-l<.83*d
                                and .25*d<z-u<.73*d and (abs(z-y) if sign<0 else abs(u-b))<.14*d)
                    if len(side)>=2 and all(j[0]>=i[2] for i,j in zip(side,side[1:])):seats.extend(side)
                if len(seats)>=4:
                    reserve('Table',turn(x,y,r,b))
                    for l,u,v,z in seats:
                        reserve('Chair',turn(l,u,v,z))
            # Three cushion panels beside a continuous back rail.
            if .56*d<a<.96*d and .55*d<t<1.04*d:
                stack=sorted((u,z) for l,u,v,z in rows if abs(l-x)+abs(v-r)<.14*d and y<=u<y+2.32*d and .78*t<z-u<1.24*t)
                if len(stack)!=3 or any(abs(i[1]-j[0])>.17*d for i,j in zip(stack,stack[1:])):continue
                end=stack[-1][1]
                plane=ink.T if swap else ink
                rails=[k for k in range(max(0,x-4*p),min(plane.shape[1],r+4*p)) if (k<x-p or k>r+p) and plane[y:end,k].mean()>.88]
                if rails:reserve('Sofa',turn(min(x,*rails),max(0,y-2*p),max(r,*rails),end+2*p))
            # Breakfast bar with a narrow return and a row of stools.
            if .28*d<a<.62*d and 1.2*d<t<2.2*d:
                stools=[(l,u,v,z) for l,u,v,z in rows if .2*d<v-l<.5*d and .25*d<z-u<.68*d and abs(v-x)<.15*d and y-d<u and z<=b+p]
                if len(stools)<3 or max(s[1] for s in stools)-min(s[1] for s in stools)<d:continue
                plane=ink.T if swap else ink
                top=min(s[1] for s in stools)
                edge=[j for j in range(max(0,top-4*p),top) if plane[j,x:r].mean()>.85]
                if not edge:continue
                top=max(edge)
                far=[k for k in range(r+p,min(plane.shape[1],r+round(.75*d))) if plane[top:y,k].mean()>.8]
                if not far:continue
                # Follow the return only when both its bottom and side are printed.
                side=max(far)
                right=side
                bottom=b
                for j in range(y,min(b,plane.shape[0])):
                    if not .95*d<j-top<2.6*d:continue
                    span=plane[j,side:min(plane.shape[1],side+round(2*d))]
                    if span.size<.8*d or span.mean()<.35:continue
                    for k in range(side+round(.8*d),side+len(span)):
                        if span[:k-side].mean()>.93 and plane[top+p:j,k].mean()>.88:
                            if k>right:right,bottom=k,j
                before=len(objects)
                reserve('Counter',turn(x,top,right,b))
                if len(objects)>before and right>side:
                    view=mask.T if swap else mask
                    notch=view[bottom+p:b+p,r+p:right+p]
                    notch[notch==len(objects)]=0
                    rail=view[top-p:top+p,side+p:right+p]
                    rail[rail==len(objects)]=0
                for stool in stools:reserve('Chair',turn(*stool))
