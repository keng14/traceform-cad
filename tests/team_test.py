from backup_test import bk,seed,feedback,library,lettering
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
lock=threading.Lock()
with TemporaryDirectory() as folder:
    root=Path(folder)
    share=root/'OneDrive'
    share.mkdir()
    def pc(name):
        bk.initialize(root/name,root/'empty'/'old')
    def sync():
        bk.exchange(lock)
        assert not bk.team_info.get('waiting'),bk.team_info
    pc('A')
    seed()
    bk.join(share)
    sync()
    pc('B')
    seed()
    bk.join(share)
    sync()
    assert bk.counts(bk.current())==[1,1,1]
    share.rename(root/'offline')
    for name,kind in [('A','Bed'),('B','Chair')]:
        pc(name)
        lines=[[[12,30],[105,30],[105,95],[12,95],[12,30]]]
        feedback.update(dict(op='teach',lines=lines,kind=kind))
        library.remember(dict(item=kind,lines=lines))
        bk.auto()
        bk.exchange(lock)
        assert bk.team_info['waiting']
    (root/'offline').rename(share)
    for name in 'ABABAB':
        pc(name)
        sync()
    assert bk.counts(bk.current())==[3,3,1],bk.counts(bk.current())
    for name,kind in [('A','Bed'),('B','Chair')]:
        pc(name)
        assert bk.current()['events'][-1][2]['kind']==kind
    pc('C')
    bk.join(share)
    (bk.team/'bad.traceform.json').write_bytes(b'bad')
    sync()
    assert bk.team_info['bad']==1
    assert bk.counts(bk.current())==[3,3,1]
    bk.join(None)
    pc('C')
    assert not bk.team
    print('3 PCs, offline changes, conflicts, deduplication, restart, corrupt file and disconnect passed')
