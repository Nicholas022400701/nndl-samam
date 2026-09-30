"""Locally decrypt authenticated CPU artifacts; never publish plaintext."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import zipfile
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
os.umask(0o077)
key=serialization.load_pem_private_key(Path('/data/optbugs/secrets/cpu_key.pem').read_bytes(),password=None)
src,dest=Path(sys.argv[1]),Path(sys.argv[2])
dest.mkdir(parents=True,exist_ok=True)
def openBox(data,label):
 assert data[:8]==b'CPUBOX1\n'
 size=int.from_bytes(data[8:12],'big')
 assert 0<size<16384
 head=data[12:12+size]; h=json.loads(head)
 assert h['v']==1 and h['cipher']=='AES-256-GCM' and h['wrap']=='RSA-OAEP-SHA256'
 aes=key.decrypt(base64.b64decode(h['key']),padding.OAEP(mgf=padding.MGF1(hashes.SHA256()),algorithm=hashes.SHA256(),label=None))
 plain=AESGCM(aes).decrypt(base64.b64decode(h['nonce']),data[12+size:],head)
 dst=dest/label
 dst.mkdir(exist_ok=True)
 with zipfile.ZipFile(io.BytesIO(plain)) as z:
  for info in z.infolist():
   p=Path(info.filename)
   assert not p.is_absolute() and '..' not in p.parts
   if info.is_dir(): continue
   q=dst/p; q.parent.mkdir(parents=True,exist_ok=True)
   assert not q.exists(),str(q)
   q.write_bytes(z.read(info)); q.chmod(0o444)
 print(label,'authenticated files:',len(z.infolist()),'cipherSha256:',hashlib.sha256(data).hexdigest())
with zipfile.ZipFile(src) as z:
 for name in z.namelist():
  if name.endswith('data.bin'): openBox(z.read(name),Path(name).parent.name or 'part')
  elif name.endswith('.tar'):
   with z.open(name) as stream, tarfile.open(fileobj=stream,mode='r|') as t:
    for item in t:
     if item.isfile() and item.name.endswith('/data.bin'):
      openBox(t.extractfile(item).read(),Path(item.name).parent.name)
