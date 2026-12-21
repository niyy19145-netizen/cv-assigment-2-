from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import urllib.request,time
base='https://huggingface.co/datasets/jeyanthangj2004/Visdrone-raw/resolve/22d60c7fe88b677b66aaecf3646804957ea0ca39/'
def fetch(f):
 p=Path('raw')/f
 if p.exists():return
 p.parent.mkdir(parents=True,exist_ok=True)
 for i in range(4):
  try:
   b=urllib.request.urlopen(base+f,timeout=45).read()
   if f.endswith('.jpg'): assert b.startswith(b'\xff\xd8')
   else: assert b[:1].isdigit()
   p.write_bytes(b)
   return
  except Exception as e:
   if i==3:raise RuntimeError(f'Failed to download {f}. Run again to resume.') from e
   time.sleep(i+1)
if __name__=='__main__':
 paths=Path('split.txt').read_text().splitlines()
 with ThreadPoolExecutor(18) as pool:
  list(pool.map(fetch,[k for f in paths for k in (f,f.replace('images','annotations').replace('.jpg','.txt'))]))
