from backup_test import bk,seed,feedback,library,lettering
from pathlib import Path
from tempfile import TemporaryDirectory
with TemporaryDirectory() as folder:
    root=Path(folder)
    old=root/'old'
    old.mkdir()
    bk.bind(old)
    seed()
    before=bk.current()
    profile=root/'profile'
    bk.initialize(profile,old)
    assert bk.current()==before
    drive=root/'OneDrive - Test'
    drive.mkdir()
    bk.select(drive)
    mirror=bk.destination
    assert bk.latest(mirror)==before and not bk.pending
    drive.rename(root/'unplugged')
    lettering.save(dict(word='B',sample=before['ocr'][0]['sample']))
    bk.auto()
    changed=bk.current()
    assert bk.pending and bk.latest(bk.FOLDER)==changed and not drive.exists()
    drive.mkdir()
    bk.sync_external()
    assert bk.pending and not list(drive.iterdir())
    drive.rename(root/'otherDrive')
    (root/'unplugged').rename(drive)
    bk.sync_external()
    assert bk.latest(mirror)==changed and not bk.pending
    bk.initialize(profile,root/'v2')
    assert bk.destination==mirror and bk.current()==changed
    for p in (library.STORE,lettering.STORE,feedback.STORE):
        p.rename(root/p.name)
    bk.initialize(profile,root/'v3')
    assert bk.current()==changed and bk.startup_source=='local'
    for p in (library.STORE,lettering.STORE,feedback.STORE):
        p.rename(root/('second-'+p.name))
    bk.FOLDER.rename(root/'local-old')
    bk.initialize(profile,root/'v4')
    assert bk.current()==changed and bk.startup_source=='external'
    for p in (library.STORE,lettering.STORE,feedback.STORE):
        p.rename(root/('third-'+p.name))
    bk.FOLDER.rename(root/'more-old')
    drive.rename(root/'disconnected')
    bk.initialize(profile,root/'v6')
    assert bk.pending
    (root/'disconnected').rename(drive)
    bk.sync_external()
    assert bk.current()==changed and bk.startup_source=='external'
    library.action({'op':'clear'})
    bk.auto()
    bk.initialize(profile,root/'v5')
    assert not library.load()
    bk.select(None)
    assert not bk.destination and mirror.exists()
    print('Migration, disconnect, wrong drive, reconnect, update, both recovery paths and clear passed')
