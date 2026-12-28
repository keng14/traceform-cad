import sys, os, json, tempfile, subprocess, webbrowser, threading, math, io
from pathlib import Path
conversion_lock=threading.Lock()
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'lib'))
import cv2 as cv, numpy as np, pymupdf as pdf
from PIL import Image, ImageOps

import rebuild,base64,architecture,drafting,lettering,batching,shutil,wallfit,wallnet,furnish,detail as furniture_detail,peers,library_furniture,feedback,learning_backup as backups

def trace(gray,threshold,outline):
    mask=np.uint8(gray<threshold)*255
    if max(gray.shape)>4000 and not outline:
        mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3)))
    
    if outline:
        contours=cv.findContours(mask,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]
        if len(contours)>60000: raise ValueError('Too much detail. Crop the image or adjust the threshold.')
        for c in contours:
            if cv.arcLength(c,True)>6:
                a=cv.approxPolyDP(c,0.82,True).reshape(-1,2).tolist()
                if len(a)>2: yield a+[a[0]]
        return
    y,x=np.nonzero(cv.ximgproc.thinning(np.pad(mask,1)))
    if len(x)>985000: raise ValueError('Too much detail. Crop the image or adjust the threshold.')
    points=set(zip(x.tolist(),y.tolist()))
    def neighbors(p):
        i,j=p
        for a,b in ((1,0),(0,1),(-1,0),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)):
            q=i+a,j+b
            if q in points and not(a*b and ((i+a,j) in points or (i,j+b) in points)): yield q
    graph={p:list(neighbors(p)) for p in points}
    junctions={point for point,edges in graph.items() if len(edges)!=2}
    for start in sorted(graph,key=lambda p:(p not in junctions,p[1],p[0])):
        while graph[start]:
            path=[start]
            p=start
            while graph[p]:
                q=graph[p].pop()
                graph[q].remove(p)
                path.append(q)
                if q in junctions or len(graph[q])!=1 or q==start: break
                p=q
            if len(path)>=2:
                yield (cv.approxPolyDP(np.int32(path),0.87,False).reshape(-1,2)-1).tolist()

def vectors(page):
    for d in page.get_drawings():
        for it in d['items']:
            op=it[0]
            if op=='l': a=it[1:3]
            elif op in ('qu','re'):
                r=it[1]
                a=[r.ul,r.ur,r.lr,r.ll,r.ul] if op=='qu' else [r.tl,r.tr,r.br,r.bl,r.tl]
            elif op=='c':
                p,q,r,s=it[1:]
                a=[p*((1-t)**3)+q*(3*t*(1-t)**2)+r*(3*t*t*(1-t))+s*(t**3) for t in (i/24 for i in range(25))]
            else: continue
            yield [list(pt*page.rotation_matrix) for pt in a]
        if d.get('closePath') and d['items'] and all(it[0] in ('l','c') for it in d['items']):
            yield [list(pt*page.rotation_matrix) for pt in (d['items'][-1][-1],d['items'][0][1])]

def labels(page):
    result=[]
    for block in page.get_text('rawdict',flags=0)['blocks']:
        for line in block.get('lines',[]):
            dx,dy=line['dir']
            for span in line['spans']:
                group=[]
                def flush():
                    if not group:return
                    origin=pdf.Point(group[0]['origin'])*page.rotation_matrix
                    a=group[0]['origin']
                    end=group[-1]['origin']
                    size=span['size']
                    length=math.dist(a,end)+size*.50
                    result.append([origin.x,origin.y,size*.65,-math.atan2(dy,dx)-math.radians(page.rotation),length,''.join(c['c'] for c in group)])
                    group.clear()
                for c in span['chars']:
                    if c['c'].isspace(): flush()
                    else: group.append(c)
                flush()
    return result

def convert(data,opt):
    mode=opt.get('mode','auto')
    rgb=None;hints=[];dashes=[]
    hue=opt.get('color','0')=='1'
    native=opt.get('native','1')=='1'
    num=int(opt.get('page',1))
    count=1
    paths=[]; texts=[]; is_vector=False; detail=opt.get("quality","fine")=="fine"; limit=7200 if detail else 2600
    if b'%PDF-' in data[:1024]:
        with pdf.open(stream=data,filetype='pdf') as doc:
            if doc.needs_pass: raise ValueError('Unlock the PDF first.')
            count=len(doc)
            if not 1<=num<=count: raise ValueError('Choose a valid page.')
            page=doc[num-1]
            w,h=page.rect.width,page.rect.height
            mm=w*25.4/72
            if mode in ('auto','vector'):
                paths=list(vectors(page))
                if mode=='auto' and any(i['bbox'] and abs(pdf.Rect(i['bbox']))>w*h*.25 for i in page.get_image_info()): paths=[]
            texts=labels(page)
            is_vector=bool(paths) or mode=='vector'
            ratio=(min(4000,limit) if is_vector else limit)/max(w,h)
            transform=pdf.Matrix(ratio,ratio)
            if hue:
                n=min(1.,2600/limit) if not is_vector else .8
                pix=page.get_pixmap(matrix=pdf.Matrix(ratio*n,ratio*n),colorspace=pdf.csRGB)
                rgb=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,3)
            if native and is_vector:hints=drafting.native_dashes(page,ratio)
            if texts:
                source=page.get_pixmap(matrix=transform,colorspace=pdf.csGRAY)
                source=np.frombuffer(source.samples,np.uint8).reshape(source.height,source.width)
                page.add_redact_annot(page.rect,fill=False)
                page.apply_redactions(images=0,graphics=0,text=0)
            pic=page.get_pixmap(matrix=transform,colorspace=pdf.csGRAY)
            for t in texts:
                for j in (0,1,2,4): t[j]*=ratio
            if is_vector:
                paths=[[[x*ratio,y*ratio] for x,y in line] for line in paths]
            w,h=pic.width,pic.height
            gray=np.frombuffer(pic.samples,np.uint8).reshape(h,w).copy()
            if not texts:source=gray.copy()
    else:
        if mode=='vector': raise ValueError('Vector mode requires a vector PDF.')
        with Image.open(io.BytesIO(data)) as im:
            if im.width*im.height>60000000: raise ValueError('Please use an image under 60 megapixels.')
            im=ImageOps.exif_transpose(im)
            mm=im.width*25.4/(im.info.get('dpi',(96,96))[0] or 96)
            im.thumbnail((limit,limit))
            w,h=im.size
            rgba=im.convert('RGBA')
            if hue:
                color=Image.new("RGB",im.size,"white")
                color.paste(rgba,mask=rgba.getchannel('A'))
                color.thumbnail((2800,2800))
                rgb=np.array(color)
            bg=Image.new('L',im.size,255)
            bg.paste(rgba.convert('L'),mask=rgba.getchannel('A'))
            gray=np.array(bg)
            if detail and max(w,h)<limit:
                gray=cv.resize(gray,None,fx=min(4,limit/max(w,h)),fy=min(4,limit/max(w,h)),interpolation=cv.INTER_CUBIC)
                h,w=gray.shape
            gray=gray.copy()
            source=gray.copy()
    kind='Vector PDF' if is_vector else ('Outlines' if mode=='outline' else 'Centerlines')
    threshold=max(1,min(int(opt.get('threshold',170)),255))
    gray,extra,removed=rebuild.process(gray,threshold,texts,opt,is_vector)
    threshold=extra['threshold']
    if extra['inverted']:source=255-source
    if extra['angle']:
        source=cv.warpAffine(source,cv.getRotationMatrix2D((w/2,h/2),extra['angle'],1),(w,h),borderValue=255)
    if opt.get('batch')!='1':
        preview=cv.resize(source,None,fx=min(1.,3200/max(w,h)),fy=min(1.,3200/max(w,h)),interpolation=cv.INTER_AREA)
        extra['preview']=base64.b64encode(cv.imencode('.jpg',preview,[cv.IMWRITE_JPEG_QUALITY,90])[1]).decode()
    if is_vector:
        paths=rebuild.retain_vectors(paths,removed)
        if native:paths=drafting.join_curves(paths)
    else:paths=trace(gray,threshold,mode=='outline')
    clean=[]
    for a in paths:
        if len(a)>1 and any(pt!=a[0] for pt in a):
            clean.append(a)
            if len(clean)>85000: raise ValueError('Over 85,000 entities. Crop to a smaller area.')
    
    if native:clean,dashes=drafting.dash_lines(clean,hints,max(w,h))
    detail_paths=list(clean) if opt.get('furnish','1')=='1' and opt.get('objects','1')=='1' else []
    extra.update(straight=[],fixed=0)
    if opt.get('straight','1')=='1':
        clean,extra['straight'],extra['fixed']=rebuild.cleanup(clean,w,h,not is_vector,float(opt.get('gap',.06)))
    clean=drafting.align(clean,extra,opt,w,h)
    extra['straight']=[i for i,a in enumerate(clean) if len(a)==2 and (a[0][0]==a[1][0] or a[0][1]==a[1][1])]
    extra['blocks']=[]
    if opt.get('objects','1')=='1' and clean:
        if is_vector:
            # Remove duplicate original grid strokes coinciding with new axes.
            def is_grid(path):
                if len(path)!=2:return False
                p,q=path
                for a,b in extra['axes']:
                    k=int(a[1]==b[1])
                    if max(abs(p[k]-a[k]),abs(q[k]-a[k]))>max(w,h)*.00055:continue
                    if abs(p[1-k]-q[1-k])>.85*abs(a[1-k]-b[1-k]):return True
                return False
            retained=[i for i,path in enumerate(clean) if not is_grid(path)]
            aligned=set(extra['straight'])
            extra['straight']=[j for j,i in enumerate(retained) if i in aligned]
            clean=[clean[i] for i in retained]
        objects,mask=architecture.detect(gray,clean,extra['estimated'],is_vector,mode=='outline',furnish.panels if detail_paths and not is_vector and mode!='outline' else None)
        if opt.get('furnish','1')=='1':
            furnish.classify(gray,texts,objects,mask,extra['estimated'])
        clean,extra['straight'],extra['blocks']=architecture.attach(clean,objects,mask,extra['straight'])
        if detail_paths and any(b['type']=='Furniture' for b in extra['blocks']):
            furnish.restore(detail_paths,objects,mask,architecture.attach,gray)
            learned={}
            if opt.get('feedback','1')=='1':
                learned,extra['feedbackCount']=feedback.apply(extra['blocks'])
            if not is_vector and mode!='outline' and opt.get('heal','1')=='1':
                furniture_detail.repair(extra['blocks'],source,texts,mask,objects,trace)
            if mode!='outline':
                use=opt.get('peers','1')=='1'
                saved=library_furniture.models() if opt.get('learnedPieces','1')=='1' else {}
                if use or saved or learned:peers.recover(extra['blocks'],mask,objects,texts,saved,use,learned)
                if opt.get('batch')!='1':library_furniture.prepare(extra['blocks'],mask,objects)
    if extra['blocks'] and opt.get('corners','1')=='1':
        extra['wallfit']=wallfit.fit(extra['blocks'],gray,extra['estimated'])
    if 'wallfit' in extra and opt.get('network','1')=='1':
        clean,extra['straight']=wallnet.build(extra['blocks'],gray,extra['estimated'],extra['wallfit'],clean,extra['straight'])
    extra.update(drafting.classify(clean,extra['blocks'],dashes,rgb,w,h,extra['angle']))
    if not native:extra['curves']={}
    return dict(hatch=opt.get("hatch")=="1",texts=texts,paths=clean,w=w,h=h,mm=mm,count=count,kind=kind,**extra)

def export(obj,fmt):
    width=float(obj['width'])
    unit=int(obj['unit'])
    if fmt not in ('dwg','dxf') or unit not in (1,4,6) or not 0<width<=1e10: raise ValueError('Check the output settings.')
    k=width/float(obj['w'])
    height=float(obj['h'])*k
    def line(a):
        for x,y in a:
            for v in (float(x)*k,height-float(y)*k):
                if not math.isfinite(v) or abs(v)>1e12: raise ValueError('Invalid dimensions.')
                yield format(v,'.14g')
    straight=set(obj.get('straight',[]))
    categories=('Walls','Doors','Windows','Furniture')
    blocks=[b for b in obj.get('blocks',[]) if b.get('type') in categories]
    hidden={i for b in blocks for i in b['ids']}
    shades=obj.get('shades',[])
    curves={int(i):a for i,a in obj.get('curves',{}).items()}
    def color(code):return '@%d '%int(code) if code else ''
    def shaped(geom,ox=0,oy=None):
        kind,x,y,radius,*ang=geom
        vals=[(x-ox)*k,height-y*k if oy is None else (oy-y)*k,radius*k]+ang
        return kind+' '+' '.join(format(float(u),'.14g') for u in vals)
    allrows=[]
    if obj.get('hatch') in (True,'1'):
        for b in blocks:
            if b['type']!='Walls' or b.get('traced'):continue
            rings=b.get('faces',b['lines'])
            rings=[r for r in rings if len(r)>=4 and r[0]==r[-1]]
            if rings:
                allrows.append('F '+str(len(rings)))
                allrows.extend(' '.join(line(r[:-1])) for r in rings)
    for i,a in enumerate(obj['paths']):
        if i in hidden or len(a)<2:continue
        head=color(shades[i] if shades else 0)
        allrows.append(head+(shaped(curves[i]) if i in curves else ('S ' if i in straight else '')+' '.join(line(a))))
    for i,(_,x,y,u,v,period) in enumerate(obj.get('dashes',[])):
        allrows.append(color(obj['dashcolors'][i])+'H '+' '.join(line([[x,y],[u,v]]))+' '+str(period*k))
    for b in blocks:
        # Each instance gets a local origin and independent definition for BEDIT.
        # A door rotates about its hinge, walls and windows start on their center axis.
        l,t,r,bottom=b['box']
        if b['arcs']:ox,oy=b['arcs'][0][:2]
        elif b['type']=='Furniture':ox,oy=(l+r)/2,(t+bottom)/2
        else:
            shape=b['lines'][0]
            ox,oy=shape[0]
            if len(shape)==5 and shape[0]==shape[-1]:
                ox=(ox+shape[3][0])/2; oy=(oy+shape[3][1])/2
        def num(x):
            x=float(x)
            if not math.isfinite(x) or abs(x)>1e12:raise ValueError('Invalid block geometry.')
            return format(x,'.14g')
        records=[]
        original=b.get('original',b['type'])
        source_ids=b['ids'] if not b.get('fine') and (original=='Furniture' or b.get('traced')) and len(b['ids'])==len(b['lines']) else []
        for j,pts in enumerate(b['lines']):
            if source_ids and source_ids[j] in curves:
                records.append(shaped(curves[source_ids[j]],ox,oy))
            elif len(pts)>1:
                records.append('L '+' '.join(num(z) for x,y in pts for z in ((x-ox)*k,(oy-y)*k)))
        for x,y,radius,start,end in b['arcs']:
            records.append('A '+' '.join(num(z) for z in ((x-ox)*k,(oy-y)*k,radius*k,start%(2*math.pi),end%(2*math.pi))))
        if not records:raise ValueError('Empty block')
        allrows.append(color(b.get('color',0))+'B %d %s %s %d'%(categories.index(b['type']),num(ox*k),num(height-oy*k),len(records)))
        if b['type']=='Furniture' and b.get('item') in ('Table','Chair','Sofa','Bed','Basin','Counter','Sink','Toilet'):
            allrows[-1]+=' '+b['item'].upper()
        allrows.extend(records)
    for a in obj.get('axes',[]):allrows.append('G '+' '.join(line(a)))
    for x,y,r in obj.get("circles",[]):allrows.append(f"C {float(x)*k} {height-float(y)*k} {float(r)*k}")
    dims=obj.get('dims',[])
    for x,y,u,v,sz,_ in dims:
        if (x==u)==(y==v):continue
        allrows.append('D '+' '.join(line([[x,y],[u,v]]))+' '+str(float(sz)*k))
    for i,(x,y,size,angle,length,value) in enumerate(obj.get('texts',[])):
        if not value.strip():continue
        layer=obj['sources'][i] if obj.get('sources') else 'PDF'
        prefix={'Grid':'G ','OCR':'O '}.get(layer,'')
        allrows.append(prefix+'T '+' '.join(format(v,'.14g') for v in (x*k,height-y*k,size*k,angle,length*k))+' '+base64.b64encode(value.encode()).decode())
    rows='\n'.join(allrows)
    if not rows: raise ValueError('No entities.')
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/('drawing.'+fmt)
        subprocess.run([ROOT/'cad'/'Export.exe',path,str(width),str(height),str(unit)],input=rows.encode(),timeout=100,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        return path.read_bytes()

import ipaddress, socket, secrets

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass  # Do not record the session URL or drawing names.
    def authorized(self):
        if self.headers.get('Host')!=self.server.origin[7:] or not self.path.startswith(prefix+'/'):
            return False
        self.path=self.path[len(prefix):]
        return True

    def send(self,b,mime='application/json',code=200):
        self.send_response(code)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(b)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        if not self.authorized():return self.send_error(404)
        if self.path=='/access' and prefix and self.server is not server:
            target=url+prefix+'/'
            qr=cv.QRCodeEncoder_create().encode(target)
            qr=cv.copyMakeBorder(qr,4,4,4,4,cv.BORDER_CONSTANT,value=255)
            image=base64.b64encode(cv.imencode('.png',cv.resize(qr,None,fx=8,fy=8,interpolation=cv.INTER_NEAREST))[1]).decode()
            return self.send(f'''<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
            <title>Traceform · Wi-Fi</title><style>body{{margin:6vh auto;text-align:center;font:16px "Segoe UI",sans-serif;background:#f5f6f8;color:#16243a;max-width:560px;padding:16px}}img{{width:min(330px,95%);border-radius:12px}}a{{overflow-wrap:anywhere;color:#ab3b0a}}p{{line-height:1.6}}</style>
            <h1>Traceform · Wi-Fi</h1><p>สแกนเพื่อเปิดบนมือถือหรือแท็บเล็ตใน Wi-Fi เดียวกัน<br>Scan on a phone or tablet on the same Wi-Fi.</p>
            <img alt="QR" src="data:image/png;base64,{image}"><p>{target}</p><p><a href="./">เปิดบนพีซี / Open on PC</a></p>
            <p>ใช้เฉพาะเครือข่ายที่ไว้ใจได้ ผู้ที่มีลิงก์สามารถใช้แอปและแก้ตัวอย่าง OCR ได้ ปิดหน้าต่างคำสั่งเมื่อเสร็จ<br>Use trusted networks only. HTTP is unencrypted. Anyone with this link can use the converter and change shared OCR examples. Close the command window to stop sharing.</p>'''.encode(),'text/html; charset=utf-8')

        if self.path=='/': self.send((ROOT/'index.html').read_bytes(),'text/html; charset=utf-8')
        elif self.path.startswith('/archive/'):
            if self.headers.get('Host')!=self.server.origin[7:]:return self.send_error(403)
            try:job=batching.get(self.path.split('/')[-1])
            except ValueError:return self.send_error(404)
            if not job.finished:return self.send_error(409)
            self.send_response(200)
            self.send_header('Content-Type','application/zip')
            self.send_header('Content-Disposition','attachment; filename="Traceform-CAD.zip"')
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(job.file.stat().st_size))
            self.end_headers()
            with job.file.open('rb') as src:shutil.copyfileobj(src,self.wfile,1024*512)
        elif self.path=='/sample.pdf': self.send((ROOT/'sample.pdf').read_bytes(),'application/pdf')
        else: self.send_error(404)
    def do_POST(self):
        if not self.authorized():return self.send_error(404)
        if self.headers.get('Origin')!=self.server.origin or self.headers.get('Host')!=self.server.origin[7:]: return self.send_error(403)
        try:
            size=int(self.headers['Content-Length'])
            if not 0<size<=(40 if self.path.startswith("/trace") else 90)*1024*1024: raise ValueError('Choose a nonempty file up to 40 MB.')
            data=self.rfile.read(size)
            u=urlsplit(self.path)
            opt={k:v[0] for k,v in parse_qs(u.query).items()}
            if u.path.startswith('/backup/'):
                if self.client_address[0]!='127.0.0.1':return self.send_error(403)
                chosen=backups.pick_folder(True) if u.path=='/backup/join' else backups.pick_folder() if u.path=='/backup/choose' else None
                with conversion_lock:
                    if u.path=='/backup/export':
                        raw=backups.pack(backups.current())
                    else:
                        if u.path in ('/backup/status','/backup/join','/backup/leave','/backup/pull','/backup/choose','/backup/disconnect','/backup/sync'):
                            if u.path=='/backup/join':
                                if chosen is not None:backups.join(chosen)
                            elif u.path=='/backup/leave':backups.join(None)
                            elif u.path=='/backup/pull':backups.wake.set()
                            elif chosen is not None:backups.select(chosen)
                            if u.path=='/backup/disconnect':backups.select(None)
                            if u.path=='/backup/sync':backups.auto()
                            info=backups.status()
                        elif u.path in ('/backup/preview','/backup/import'):
                            name=opt.get('file')
                            if name:
                                file=next((f for f in backups.snapshots() if f.name==name),None)
                                if not file:raise ValueError('Backup unavailable.')
                                data=file.read_bytes()
                            info=backups.restore(data,opt.get('mode','merge'),u.path.endswith('preview'),None if u.path.endswith('preview') else opt.get('token',''))
                        else:return self.send_error(404)
                        raw=json.dumps(info).encode()
                self.send(raw)
            elif u.path=='/feedback':
                with conversion_lock:
                    request=json.loads(data)
                    if request.get('op') in ('undo','clear'):backups.checkpoint()
                    result=feedback.update(request)
                    if request.get('op') in ('undo','clear','teach'):backups.auto()
                self.send(json.dumps(result).encode())
            elif u.path=='/templates':
                with conversion_lock:
                    request=json.loads(data)
                    if request.get('op') in ('clear','remove'):backups.checkpoint()
                    info=library_furniture.action(request)
                    if request.get('op') in ('remember','clear','remove'):backups.auto()
                self.send(json.dumps(info,allow_nan=False).encode())
            elif u.path=='/font':
                with conversion_lock:
                    values=json.loads(data)
                    if values.get('clear'):backups.checkpoint()
                    info=lettering.save(values) if values else dict(count=len(lettering.load()))
                    if values:backups.auto()
                self.send(json.dumps(info).encode())
            elif u.path=='/jobs/start':self.send(json.dumps(batching.start()).encode())
            elif u.path.startswith('/jobs/'):
                job=batching.get(opt.get('key',''))
                if u.path=='/jobs/add':state=job.append(data,opt,pdf,convert,export,conversion_lock)
                elif u.path=='/jobs/state':state=job.state()
                elif u.path=='/jobs/finish':state=job.finish()
                elif u.path=='/jobs/stop':
                    job.stop=True
                    state=job.state()
                else:return self.send_error(404)
                self.send(json.dumps(state).encode())
            elif u.path=='/trace':
                with conversion_lock:
                    obj=convert(data,opt)
                self.send(json.dumps(obj,allow_nan=False).encode())
            elif u.path in ('/dwg','/dxf'): self.send(export(json.loads(data),u.path[1:]),'application/octet-stream')
            else: self.send_error(404)
        except Exception as e:
            print(repr(e))
            self.send((str(e) if isinstance(e,ValueError) else 'Conversion failed. Check your file and settings.').encode(),'text/plain',400)
if __name__=='__main__':
    backups.initialize()
    def shared_learning():
        while True:
            backups.wake.clear()
            backups.exchange(conversion_lock)
            backups.wake.wait(30)
    threading.Thread(target=shared_learning,daemon=True).start()
    def retry_backups():
        while True:
            threading.Event().wait(30)
            if backups.destination:
                with conversion_lock:backups.sync_external()
    threading.Thread(target=retry_backups,daemon=True).start()
    host='127.0.0.1'
    prefix=''
    if '--lan' in sys.argv:
        private=[ipaddress.ip_network(s) for s in ('10.0.0.0/8','172.16.0.0/12','192.168.0.0/16')]
        ips=[s for s in socket.gethostbyname_ex(socket.gethostname())[2] if any(ipaddress.ip_address(s) in n for n in private)]
        if not ips:sys.exit('Connect to a private Wi-Fi network and try again.')
        host=ips[0]
        if len(ips)>1:
            for i,s in enumerate(ips):print(i+1,s)
            host=ips[int(input('Select Wi-Fi adapter number: '))-1]
        prefix='/'+secrets.token_urlsafe(24)
    server=ThreadingHTTPServer((host,0),Handler)
    url=f'http://{host}:{server.server_port}'
    server.origin=url
    start=url+'/'
    if prefix:
        panel=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        panel.origin=f'http://127.0.0.1:{panel.server_port}'
        threading.Thread(target=panel.serve_forever,daemon=True).start()
        start=panel.origin+prefix+'/access'
    print(start,flush=True)
    if '--test' not in sys.argv and not os.getenv('TRACEFORM_TEST'): webbrowser.open(start)
    server.serve_forever()
