"""Versioned logical snapshots. Call under the application's conversion lock."""
import base64,json,hashlib,math,os,tempfile
from pathlib import Path
from datetime import datetime
from contextlib import closing
import feedback,lettering,library_furniture as library

ROOT=Path(__file__).resolve().parent
FOLDER=ROOT.parent/'Traceform-Backups'
VERSION=1
KEEP=20
last_error=False

def encode(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':'),sort_keys=True,allow_nan=False).encode()

def current():
    events=[]
    if feedback.STORE.exists():
        with closing(feedback.connect()) as db:
            for key,aspect,changes in db.execute('SELECT signature,aspect,changes FROM events ORDER BY id'):
                events.append([base64.b64encode(key).decode(),aspect,json.loads(changes)])
    return dict(events=events,templates=library.load(),ocr=lettering.load())

def counts(state):
    return [len(state[k]) for k in ('events','templates','ocr')]

def pack(state):
    return encode(dict(format='Traceform',version=VERSION,created=datetime.now().isoformat(timespec='seconds'),
                       sha256=hashlib.sha256(encode(state)).hexdigest(),data=state))

def require(test):
    if not test:raise ValueError('Invalid backup')

def numeric(v):
    return type(v) in (int,float) and math.isfinite(v)

def lines(paths,limit):
    require(isinstance(paths,list) and paths and sum(map(len,paths))<=6000)
    for line in paths:
        require(isinstance(line,list) and len(line)>=2)
        for pt in line:
            require(isinstance(pt,list) and len(pt)==2 and all(numeric(x) and abs(x)<=limit for x in pt))

def unpack(raw):
    try:
        doc=json.loads(raw)
        require(doc['format']=='Traceform' and doc['version']==VERSION)
        s=doc['data']
        require(doc['sha256']==hashlib.sha256(encode(s)).hexdigest())
        require(set(s)=={'events','templates','ocr'} and all(isinstance(v,list) for v in s.values()))
        require(len(s['templates'])<=5000)
        for row in s['templates']:
            require(set(row)=={'item','size','lines'} and row['item'] in library.KINDS)
            require(len(row['size'])==2 and all(numeric(x) and 0<x<=1 for x in row['size']))
            lines(row['lines'],.51)
        for row in s['ocr']:
            require(set(row)=={'word','sample'} and isinstance(row['word'],str) and 1<=len(row['word'])<=96)
            require(isinstance(row['sample'],list) and 1<=len(row['sample'])<=65)
            for code in row['sample']:lettering.decode(code)
        for key,a,c in s['events']:
            require(len(base64.b64decode(key,validate=True))==1177 and numeric(a) and 0<a<=1)
            require(isinstance(c,dict) and c and set(c)<={'kind','heal','peer','model'})
            if 'kind' in c:require(c['kind'] in (*library.KINDS,'','Lines'))
            for k in ('heal','peer'):
                if k in c:require(type(c[k]) is bool)
            if c.get('model') is not None:lines(c['model'],205)
        return s
    except Exception as exc:raise ValueError('Invalid or incompatible backup.') from exc

def atomic(path,raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    try:tmp.replace(path)
    finally:tmp.unlink(missing_ok=True)

def snapshots():
    return sorted(FOLDER.glob('TF-*.traceform.json'),reverse=True) if FOLDER.exists() else []

def checkpoint(state=None,force=False):
    global last_error
    state=current() if state is None else state
    if not any(counts(state)) and not force:return
    raw=pack(state)
    existing=snapshots()
    if existing:
        try:
            if unpack(existing[0].read_bytes())==state:
                last_error=False
                return
        except ValueError:pass
    atomic(FOLDER/datetime.now().strftime('TF-%Y%m%d-%H%M%S-%f.traceform.json'),raw)
    last_error=False
    for old in snapshots()[KEEP:]:old.unlink(missing_ok=True)

def auto():
    wake.set()
    global last_error
    try:
        checkpoint(force=bool(snapshots()))
        sync_external()
    except Exception:last_error=True

def status():
    return dict(counts=counts(current()),files=[p.name for p in snapshots()[:KEEP]],
                folder=str(FOLDER),warning=last_error,profile=str(PROFILE),
                external=str(destination or ''),pending=pending,source=startup_source,
                team=str(team or ""),teamInfo=team_info,synced=last_synced)

def merge(local,incoming):
    # Keep local decisions for a conflicting signature; accept a strictly
    # longer incoming history when it extends the local history exactly.
    from collections import defaultdict,Counter
    def group(rows):
        result=defaultdict(list)
        for k,a,c in rows:result[k,a].append(c)
        return result
    here,there=group(local['events']),group(incoming['events'])
    rows=local['events'][:]
    seen=Counter()
    for k,a,c in incoming['events']:
        key=k,a
        seen[key]+=1
        if seen[key]<=len(here[key]):continue
        if there[key][:len(here[key])]==here[key]:rows.append([k,a,c])
    def unique(name,key):
        out=[];keys=set()
        for row in local[name]+incoming[name]:
            ident=key(row)
            if ident not in keys:out.append(row);keys.add(ident)
        return out
    templates=unique('templates',encode)
    if len(templates)>5000:raise ValueError('Template library is full.')
    return dict(events=rows,templates=templates,ocr=unique('ocr',lambda r:r['sample'][0]))

def install(state,old):
    # Stage files under a rollback-capable SQLite transaction.
    files=[(library.STORE,'templates'),(lettering.STORE,'ocr')]
    prior={p:p.read_bytes() if p.exists() else None for p,_ in files}
    written=[]
    try:
        with closing(feedback.connect()) as db,db:
            db.execute('DELETE FROM events')
            db.executemany('INSERT INTO events(signature,aspect,changes) VALUES(?,?,?)',
                           ((base64.b64decode(k),a,encode(c).decode()) for k,a,c in state['events']))
            for p,key in files:
                if old[key]!=state[key]:
                    atomic(p,encode(state[key]))
                    written.append(p)
    except Exception:
        for path in written:
            if prior[path] is None:path.unlink(missing_ok=True)
            else:atomic(path,prior[path])
        raise

def restore(raw,mode,preview=False,expected=None):
    incoming=unpack(raw)
    old=current()
    if mode not in ('merge','replace'):raise ValueError('Invalid import mode.')
    result=merge(old,incoming) if mode=='merge' else incoming
    token=hashlib.sha256(encode(old)+raw+mode.encode()).hexdigest()
    if expected is not None and token!=expected:
        raise ValueError('Data changed. Preview again.')
    info=dict(token=token,before=counts(old),incoming=counts(incoming),after=counts(result),changed=result!=old)
    if not preview and result!=old:
        checkpoint(old,force=True)
        install(result,old)
        auto()
    return info



# User-level storage survives replacing the application directory.
PROFILE=None
destination=None
pending=False
startup_source=''
last_synced=''
profile_id=''

def bind(directory):
    feedback.STORE=directory/'furniture-feedback.sqlite3'
    library.STORE=directory/'furniture-examples.json'
    lettering.STORE=directory/'font-examples.json'

def latest(directory):
    if not directory or not directory.is_dir():return None
    for p in sorted(directory.glob('TF-*.traceform.json'),reverse=True):
        try:return unpack(p.read_bytes())
        except (OSError,ValueError):continue

def configure(path):
    atomic(PROFILE/'settings.json',encode(dict(id=profile_id,destination=str(path) if path else '')))

def connected():
    try:
        return bool(destination and (destination/'.traceform-id').read_text('ascii')==profile_id)
    except (OSError,UnicodeError):return False

def sync_external():
    global pending,last_synced
    if not destination:
        pending=False
        return
    pending=True
    try:
        if not connected():return
        local=snapshots()[:KEEP]
        # If startup had neither local stores nor snapshots, a delayed
        # removable disk may be the only remaining recovery source.
        if not local and not any(p.exists() for p in (library.STORE,lettering.STORE,feedback.STORE)):
            state=latest(destination)
            if state is not None and any(counts(state)):
                global startup_source
                install(state,current())
                startup_source='external'
                checkpoint(state)
                local=snapshots()[:KEEP]
        # Mirror each retained version under the unique, marked profile folder.
        for file in reversed(local):
            target=destination/file.name
            if not target.exists() or target.stat().st_size!=file.stat().st_size:
                atomic(target,file.read_bytes())
        for file in sorted(destination.glob('TF-*.traceform.json'),reverse=True)[KEEP:]:
            file.unlink(missing_ok=True)
        last_synced=local[0].name if local else ''
        pending=False
    except (OSError,ValueError):pass

def select(directory):
    global destination,last_synced
    if directory is None:
        configure(None)
        destination=None
        last_synced=''
        sync_external()
        return
    directory=Path(directory).resolve(strict=True)
    if not directory.is_dir():raise ValueError('Folder unavailable.')
    target=directory/('Traceform-Backups-'+profile_id)
    if directory==destination and connected():target=directory
    if target.exists():
        marker=target/'.traceform-id'
        if not marker.exists() or marker.read_text('ascii')!=profile_id:
            raise ValueError('Choose a different folder.')
    else:
        target.mkdir()
        atomic(target/'.traceform-id',profile_id.encode('ascii'))
    checkpoint()
    configure(target)
    destination=target
    last_synced=''
    sync_external()

def initialize(directory=None,legacy=None):
    global PROFILE,FOLDER,destination,profile_id,startup_source,last_synced
    import uuid
    PROFILE=directory or Path.home()/'AppData'/'Local'/'Traceform'
    PROFILE.mkdir(parents=True,exist_ok=True)
    FOLDER=PROFILE/'Backups'
    previous=legacy or ROOT
    config=PROFILE/'settings.json'
    first=not config.exists()
    settings={} if first else json.loads(config.read_text('utf8'))
    profile_id=uuid.UUID(settings['id']).hex if not first else uuid.uuid4().hex
    destination=Path(settings['destination']) if settings.get('destination') else None
    startup_source=last_synced=''
    global team,team_info
    cfg=PROFILE/'team.json'
    saved=json.loads(cfg.read_text('utf8')) if cfg.exists() else ''
    team=Path(saved) if saved else None
    team_info=dict(waiting=True)
    bind(PROFILE)
    files=(feedback.STORE,library.STORE,lettering.STORE)
    if not any(p.exists() for p in files):
        state=latest(FOLDER)
        startup_source='local'
        if state is None and connected():
            state=latest(destination)
            startup_source='external'
        if state is None and first:
            bind(previous)
            try:
                if any(p.exists() for p in (feedback.STORE,library.STORE,lettering.STORE)):
                    state=current()
                    startup_source='previous'
                else:
                    state=latest(previous.parent/'Traceform-Backups')
                    startup_source='previous'
            finally:bind(PROFILE)
        if state is not None and any(counts(state)):
            install(state,current())
        else:startup_source=''
    else:
        live=current()
        if any(counts(live)):startup_source='profile'
        if not all(p.exists() for p in files):
            fallback=latest(FOLDER)
            if fallback is None and connected():fallback=latest(destination)
            if fallback:
                combined=dict(live)
                for key,file in zip(('events','templates','ocr'),files):
                    if not file.exists():combined[key]=fallback[key]
                if combined!=live:
                    install(combined,live)
                    startup_source='local'
    if first:configure(None)
    auto()

def pick_folder(shared=False):
    # The browser never supplies a server-side path. Only a local Windows
    # selection can authorize a new backup destination.
    import ctypes as ct
    from ctypes import wintypes as wt
    class BrowseInfo(ct.Structure):
        _fields_=[('owner',wt.HWND),('root',ct.c_void_p),('name',wt.LPWSTR),
                  ('title',wt.LPCWSTR),('flags',wt.UINT),('callback',ct.c_void_p),
                  ('param',wt.LPARAM),('image',ct.c_int)]
    ole=ct.windll.ole32
    shell=ct.windll.shell32
    dialog=shell.SHBrowseForFolderW
    dialog.restype=ct.c_void_p
    dialog.argtypes=[ct.POINTER(BrowseInfo)]
    shell.SHGetPathFromIDListW.argtypes=[ct.c_void_p,wt.LPWSTR]
    ole.CoTaskMemFree.argtypes=[ct.c_void_p]
    name=ct.create_unicode_buffer(1024)
    path=ct.create_unicode_buffer(1024)
    info=BrowseInfo(None,None,ct.cast(name,wt.LPWSTR),'เลือกโฟลเดอร์ร่วม / Choose shared folder' if shared else 'Traceform • เลือกโฟลเดอร์สำรอง / Choose backup folder',0x51,None,0,0)
    result=ole.CoInitializeEx(None,2)
    try:
        ptr=dialog(ct.byref(info))
        if not ptr:return None
        try:
            if not shell.SHGetPathFromIDListW(ptr,path):raise ValueError('Folder unavailable.')
            return Path(path.value)
        finally:ole.CoTaskMemFree(ptr)
    finally:
        if result in (0,1):ole.CoUninitialize()

# Each Windows profile owns one file. Shared files are never pruned by peers.
team=None
team_info={}
import threading
wake=threading.Event()

def join(directory):
    global team,team_info
    path=None
    if directory:
        path=Path(directory).resolve(strict=True)
        if path.name!='Traceform-Sync':path=path/'Traceform-Sync'
        path.mkdir(exist_ok=True)
        marker=path/('member-'+profile_id)
        atomic(marker,profile_id.encode())
    atomic(PROFILE/'team.json',encode(str(path or '')))
    team=path
    team_info=dict(waiting=True)
    wake.set()

def combine(local,remote,base):
    # Multiset union keeps repeated teaching history without multiplying it
    # when the same snapshot arrives via several computers.
    from collections import Counter
    result={}
    for field,rows in local.items():
        merged=rows[:]
        known=Counter(map(encode,rows))
        prior=Counter(map(encode,base[field]))
        changed={tuple(r[:2]) for r in rows if field=='events' and known[encode(r)]>prior[encode(r)]}
        earlier=[]
        for state in remote:
            seen=Counter()
            concurrent=set(changed)
            if field=='events':
                from collections import defaultdict
                here,there=defaultdict(list),defaultdict(list)
                for r in rows:here[tuple(r[:2])].append(r[2])
                for r in state[field]:there[tuple(r[:2])].append(r[2])
                concurrent.update(k for k,v in here.items() if there[k][:len(v)]!=v)
            for row in state[field]:
                key=encode(row)
                seen[key]+=1
                if seen[key]<=known[key]:continue
                known[key]+=1
                if field=='events' and tuple(row[:2]) in concurrent:earlier.append(row)
                else:merged.append(row)
        result[field]=earlier+merged
    return result

def exchange(lock):
    global team_info
    path=team
    if not path:return
    try:
        if (path/('member-'+profile_id)).read_text('ascii')!=profile_id:raise ValueError()
        mine=path/(profile_id+'.traceform.json')
        previous=None
        peers=[]
        bad=0
        for file in sorted(path.glob('*.traceform.json')):
            try:
                if file.stat().st_size>64*1024*1024:raise ValueError()
                data=unpack(file.read_bytes())
            except (ValueError,OSError):
                bad+=1
                continue
            if file==mine:previous=data
            else:peers.append(data)
        with lock:
            if team!=path:return
            local=current()
            empty={k:[] for k in local}
            base=previous or empty
            result=combine(local,[base]+peers,base)
            raw=pack(result)
            if len(raw)>64*1024*1024:raise ValueError()
            unpack(raw)
            if result!=local:
                checkpoint(local,force=True)
                install(result,local)
                checkpoint(result)
        if team!=path:return
        if previous!=result:
            if (path/('member-'+profile_id)).read_text('ascii')!=profile_id:raise ValueError()
            atomic(mine,raw)
        if team==path:
            team_info=dict(checked=datetime.now().strftime('%H:%M:%S'),peers=len(peers),bad=bad)
    except Exception:
        if team==path:team_info=dict(waiting=True)
