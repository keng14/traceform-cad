"""Local text recognition with the PP-OCRv4 ONNX models shipped by RapidOCR."""
import math, re, unicodedata
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2 as cv

@lru_cache(None)
def model(kind):
    import onnxruntime as ort
    root=Path(__file__).parent/'lib'/'rapidocr_onnxruntime'/'models'
    options=ort.SessionOptions()
    options.intra_op_num_threads=3
    options.inter_op_num_threads=1
    return ort.InferenceSession(str(next(root.glob('*_'+kind+'_*.onnx'))),options,providers=['CPUExecutionProvider'])

def read(crops):
    if not crops:return []
    m=model('rec')
    alphabet=['']+m.get_modelmeta().custom_metadata_map['character'].splitlines()+[' ']
    result=[('',0.)]*len(crops)
    widths=[min(960,max(8,round(48*c.shape[1]/c.shape[0]))) for c in crops]
    indices=sorted(range(len(crops)),key=widths.__getitem__)
    for i in range(0,len(indices),12):
        batch=indices[i:i+12]
        images=np.zeros((len(batch),48,max(80,widths[batch[-1]])),np.float32)
        for j,k in enumerate(batch):
            images[j,:,:widths[k]]=cv.resize(crops[k],(widths[k],48))/127.5-1
        raw=m.run(None,{m.get_inputs()[0].name:np.repeat(images[:,None],3,axis=1)})[0]
        for k,row in zip(batch,raw):
            ids=row.argmax(axis=1)
            keep=np.where((ids!=0)&(ids!=np.r_[0,ids[:-1]]))[0]
            if len(keep):
                result[k]=(unicodedata.normalize('NFKC',''.join(alphabet[ids[j]] for j in keep)).strip(),round(float(row[keep,ids[keep]].mean()),4))
    return result

def detect(gray):
    m=model('det')
    h,w=gray.shape
    # Overlapping tiles preserve small lettering without a page-sized network input.
    ratio=min(1.,3100/max(h,w))
    img=cv.resize(gray,None,fx=ratio,fy=ratio,interpolation=cv.INTER_AREA)
    ht,wd=img.shape
    def cuts(n):
        return np.linspace(0,max(n-1024,0),max(1,math.ceil((n-128)/896))).astype(int)
    boxes=[]
    for y in cuts(ht):
        for x in cuts(wd):
            tile=img[y:y+1024,x:x+1024]
            if (tile<160).mean()<.00025:continue
            th,tw=tile.shape
            buf=np.ones((1,3,math.ceil(th/32)*32,math.ceil(tw/32)*32),np.float32)
            buf[0,:,:th,:tw]=tile.astype(np.float32)/127.5-1
            prob=m.run(None,{m.get_inputs()[0].name:buf})[0][0,0,:th,:tw]
            for c in cv.findContours(np.uint8(prob>.30),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
                a,b,l,t=cv.boundingRect(c)
                if min(t,l)<4 or max(l,t)<11 or cv.contourArea(c)<30:continue
                if (a<3 and x>0) or (b<3 and y>0) or (a+l>tw-3 and x+tw<wd) or (b+t>th-3 and y+th<ht):continue
                if cv.contourArea(c)<.44*l*t:continue
                pad=round(.56*min(t,l))
                x1=max(0,round((a+x-pad)/ratio)); y1=max(0,round((b+y-pad)/ratio))
                x2=min(w,round((a+x+l+pad)/ratio)); y2=min(h,round((b+y+t+pad)/ratio))
                if x2-x1<6 or y2-y1<6:continue
                boxes.append((x1,y1,x2,y2))
    keep=[]
    for a,b,c,d in sorted(boxes,key=lambda q:-(q[2]-q[0])*(q[3]-q[1])):
        if any(max(0,min(c,r)-max(a,l))*max(0,min(d,v)-max(b,t))>.5*(c-a)*(d-b) for l,t,r,v in keep):continue
        keep.append((a,b,c,d))
        if len(keep)>=800:break
    return keep

def read_labels(gray,threshold,use_font=True):
    import lettering
    matcher=lettering.Matcher() if use_font else None
    boxes=detect(gray)
    crops=[]; keys=[]
    for i,(x,y,r,b) in enumerate(boxes):
        patch=gray[y:b,x:r]
        if b-y>1.6*(r-x):
            for turns in (1,3):
                crops.append(np.rot90(patch,turns));keys.append((i,turns))
        else:
            crops.append(patch);keys.append((i,0))
    best={}
    trained={}
    for (i,turns),(text,score),crop in zip(keys,read(crops),crops):
        sample=lettering.exemplar(crop)
        corrected=matcher.match(sample) if matcher else None
        if corrected:
            score=1.;text=corrected
        trained[i,turns]=sample
        if score<.84 or (i in best and best[i][0]>=score):continue
        if not corrected and (len(text)<2 or not any(c.isalnum() for c in text)):continue
        if len(text)<4 and score<.94:continue
        if re.search(r'[\x00-\x1f]',text):continue
        best[i]=(score,text,turns)
    # Re-read clipped room names and detached leading digits with two margins.
    # Only merge text when both crops agree and preserve the original reading.
    retry=[];regions=[]
    for i,(score,text,turns) in best.items():
        if turns or not (re.fullmatch(r'[A-Z]{4,}[0-9A-Z]*',text) or re.match(r'^[.]\d',text)):continue
        x,y,r,b=boxes[i];h=b-y
        if text.startswith('.') and not any(x-h<u<x and abs(v-y)<.4*h and a<=x+.5*h for u,v,a,z in boxes):continue
        for f in (.86,1.23):
            left=max(0,x-round(f*h));right=min(gray.shape[1],r+round(f*h))
            retry.append(gray[y:b,left:right])
        regions.append(i)
    if retry:
        results=read(retry)
        for j,i in enumerate(regions):
            (a,sa),(b,sb)=results[2*j:2*j+2]
            a=a.replace(' ','')
            if min(sa,sb)<.92 or a!=b.replace(' ',''):continue
            score,text,_=best[i]
            x,y,r,z=boxes[i];pad=round(.86*(z-y))
            if text.startswith('.') and a[1:]==text and a[0].isdigit():x=max(0,x-pad)
            elif text.isalpha() and a[:-1]==text and a[-1:].isdigit():r=min(gray.shape[1],r+pad)
            elif a!=text and a.replace('O','0')==text.replace('O','0') and sa>score and re.fullmatch('[A-Z]+[0-9]*',a):pass
            else:continue
            boxes[i]=(x,y,r,z)
            best[i]=(min(sa,sb),a,0)
            trained[i,0]=lettering.exemplar(gray[y:z,x:r])
    labels=[];confidence=[];examples=[]
    for i,(score,text,turns) in best.items():
        x,y,r,b=boxes[i]
        patch=gray[y:b,x:r]
        # Retain ruled walls and borders that pass through a text box.
        ink=np.uint8(patch<max(threshold,195))
        # A glyph stem can span the full crop height. Only preserve rules
        # supported beyond the text box, with no artificial border extension.
        margin=max(3,round(.48*min(ink.shape)))
        left,top=max(0,x-margin),max(0,y-margin)
        context=np.uint8(gray[top:b+margin,left:r+margin]<max(threshold,195))
        lines=np.zeros_like(ink)
        for dx,dy in [(r-x+margin,1),(1,b-y+margin)]:
            ruled=cv.morphologyEx(context,cv.MORPH_OPEN,np.ones((dy|1,dx|1),np.uint8),
                                  borderType=cv.BORDER_CONSTANT,borderValue=0)
            lines|=ruled[y-top:b-top,x-left:r-left]
        letters=ink & (1-lines)
        if not letters.any():continue
        a,t,w,h=cv.boundingRect(letters)
        height,length=(w,h) if turns else (h,w)
        if length<height*.42*len(text) or length>height*1.9*len(text):continue
        x0,y0=x+a,y+t
        if turns==1: label=[x0+w,y0+h,height,math.pi/2,length,text]
        elif turns==3:label=[x0,y0,height,-math.pi/2,length,text]
        else:label=[x0,y0+h,height,0,length,text]
        labels.append(label);confidence.append(score);examples.append(trained[i,turns])
        patch[letters>0]=255
    return labels,confidence,examples

