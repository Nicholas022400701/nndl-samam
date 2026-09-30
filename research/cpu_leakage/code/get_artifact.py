import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.request
os.umask(0o077)
a=json.loads(Path(sys.argv[1]).read_text());a=json.loads(a['content'][0]['text'])
out=Path(sys.argv[2]);h=hashlib.sha256()
with urllib.request.urlopen(a['download_url'],timeout=180) as f,out.open('wb') as g:
 while b:=f.read(4*1024*1024): h.update(b);g.write(b)
assert h.hexdigest()==sys.argv[3], 'Artifact digest mismatch'
out.chmod(0o444)
print('Verified artifact bytes:',out.stat().st_size)
