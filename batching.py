"""Serial, disk-backed batch conversion. At most one page is active at once."""
import csv, io, secrets, tempfile, threading, time, zipfile, re
from pathlib import Path
sessions={}
guard=threading.Lock()

class Batch:
    def __init__(self):
        self.temp=tempfile.TemporaryDirectory(prefix='traceform-')
        self.file=Path(self.temp.name)/'drawings.zip'
        self.status='Starting'
        self.ok=self.failed=self.files=0
        self.log=[['File','Page','Output','Drawing width','Scale source','Result']]
        self.time=time.monotonic()
        self.busy=False
        self.stop=False
        self.finished=False
    def state(self):
        return dict(status=self.status,ok=self.ok,failed=self.failed,files=self.files,finished=self.finished,stop=self.stop)
    def append(self,data,opt,pdf,convert,export,lock):
        with guard:
            if self.busy or self.finished or self.stop:raise ValueError('Batch is closed or busy.')
            self.busy=True
        try:
            self.files+=1
            name=re.sub(r'[^\w .()-]+','_',opt.get('name','drawing'))[:130]
            stem=name.rsplit('.',1)[0].strip(' .') or 'plan'
            fmt=opt.get('format','dwg')
            if fmt not in ['dwg','dxf']:raise ValueError('Invalid output format.')
            if data==b'Invalid input':raise ValueError('Empty file or over 40 MB')
            count=1
            if b'%PDF-' in data[:1024]:
                with lock,pdf.open(stream=data,filetype='pdf') as doc:
                    count=len(doc)
                    if doc.needs_pass:raise ValueError('Locked PDF')
            with zipfile.ZipFile(self.file,'a',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
                for page in range(1,count+1):
                    if self.stop:break
                    self.status=f'{name} · page {page} of {count}'
                    dst=f'{self.files:04d}-{stem}-p{page:03d}.{fmt}'
                    try:
                        with lock:
                            obj=convert(data,{**opt,'page':page,'batch':'1'})
                        mm=obj.get('estimated') or obj['mm']
                        unit=int(opt.get('unit',4))
                        width=mm/{1:25.4,4:1,6:1000}[unit]
                        obj.update(width=width,unit=unit)
                        result=export(obj,fmt)
                        z.writestr(dst,result)
                        self.ok+=1
                        self.log.append([name,page,dst,round(width,5),'Detected (verify)' if obj['estimated'] else 'Sheet size (calibrate)','OK'])
                    except Exception as e:
                        self.failed+=1
                        self.log.append([name,page,'','','',str(e)[:170] if isinstance(e,ValueError) else 'Page conversion failed'])
                    finally:
                        obj=result=None
        except Exception as e:
            self.failed+=1
            self.log.append([name,'','','','',str(e)[:170] if isinstance(e,ValueError) else 'File could not be read'])
        finally:
            self.time=time.monotonic()
            self.busy=False
        return self.state()
    def finish(self):
        if self.busy:raise ValueError('Page still in progress.')
        if not self.finished:
            buf=io.StringIO()
            csv.writer(buf).writerows(self.log)
            with zipfile.ZipFile(self.file,'a') as z:z.writestr('conversion-report.csv',buf.getvalue().encode('utf-8-sig'))
            self.status='Stopped' if self.stop else 'Complete'
            self.finished=True
        return self.state()

def expire(key):
    with guard:
        job=sessions.get(key)
        if not job:return
        if not job.busy and time.monotonic()-job.time>3600:
            sessions.pop(key)
            job.temp.cleanup()
            return
    schedule(key)
def schedule(key):
    timer=threading.Timer(3700,expire,(key,))
    timer.daemon=True
    timer.start()

def start():
    with guard:
        if len(sessions)>=50:raise ValueError('Too many open jobs')
        key=secrets.token_hex(16)
        sessions[key]=Batch()
        schedule(key)
        return dict(key=key)
def get(key):
    if key not in sessions:raise ValueError('Queue expired. Run the batch again.')
    job=sessions[key]
    job.time=time.monotonic()
    return job

