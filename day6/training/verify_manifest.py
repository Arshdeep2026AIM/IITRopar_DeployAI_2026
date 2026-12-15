import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'models'
manifest=json.loads((root/'manifest.json').read_text())
for name,info in manifest.items():
    data=(root/name).read_bytes()
    assert len(data)==info['bytes'] and hashlib.sha256(data).hexdigest()==info['sha256'], f'Mismatch: {name}'
    print('OK',name,info['bytes'])
print('All generated files match the manifest.')
