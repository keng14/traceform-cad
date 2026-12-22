"""Run with the project Python interpreter after setup."""
from pathlib import Path
import sys, socket
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))

def offline(event,args):
    if event=='socket.connect':
        raise AssertionError('Unexpected outbound connection')
sys.addaudithook(offline)
import app
from recognize import model
for name in ['det','rec']:
    assert model(name)
plan=app.convert((root/'sample.pdf').read_bytes(),dict(mode='auto',quality='fine'))
assert any(b.get('faces') for b in plan['blocks'])
plan.update(width=plan.get('estimated') or plan['mm'],unit=4)
for value in [False,True]:
    plan['hatch']=value
    dxf=app.export(plan,'dxf')
    assert (b'A-WALL-HATCH' in dxf)==value
    assert app.export(plan,'dwg').startswith(b'AC1027')
print('Offline models, PDF conversion and both CAD formats passed.')

