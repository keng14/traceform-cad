import sys,tempfile,base64
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import app,learning_backup as bk,feedback,lettering,library_furniture as library

def select(root):
    root.mkdir(exist_ok=True)
    bk.FOLDER=root/'backups'
    feedback.STORE=root/'feedback.sqlite3'
    library.STORE=root/'templates.json'
    lettering.STORE=root/'ocr.json'

def seed():
    lines=[[[12,30],[105,30],[105,95],[12,95],[12,30]]]
    feedback.update(dict(op='teach',lines=lines,kind='Table',confirmed=True,accepted=lines))
    library.remember(dict(item='Table',lines=lines))
    lettering.save(dict(word='A12',sample=[base64.b64encode(bytes([9])*144).decode()]))

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as td:
        select(Path(td)/'pcA')
        seed()
        bk.auto()
        expected=bk.current()
        raw=bk.snapshots()[0].read_bytes()
        assert bk.counts(expected)==[1,1,1]
        select(Path(td)/'pcB')
        assert bk.restore(raw,'merge',True)['after']==[1,1,1] and bk.counts(bk.current())==[0,0,0]
        bk.restore(raw,'merge')
        assert bk.current()==expected and not bk.restore(raw,'merge')['changed']
        lettering.save(dict(word='B55',sample=expected['ocr'][0]['sample']))
        assert not bk.restore(raw,'merge')['changed']
        bk.restore(raw,'replace')
        assert bk.current()==expected and bk.unpack(bk.snapshots()[1].read_bytes())['ocr'][0]['word']=='B55'
        for bad in [raw[:-18],raw.replace(b'A12',b'B55'),bk.pack(dict(expected,templates=[{}]))]:
            try:bk.restore(bad,'replace')
            except ValueError:pass
            else:raise AssertionError('invalid file accepted')
        assert bk.current()==expected
        for i in range(24):
            lettering.save(dict(word='C'+str(i),sample=expected['ocr'][0]['sample']))
            bk.auto()
        assert len(bk.snapshots())==20
        print('Transfer, preview, duplicate, conflict, replace, validation and retention passed')
