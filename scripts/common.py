import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def need(x,message):
    if not x:raise ValueError(message)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):return json.loads(path.read_text())
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n")
def safe(root,name):
    p=Path(name);need(not p.is_absolute() and ".." not in p.parts,"unsafe relative path")
    result=root/p
    need(not any(x.is_symlink() for x in [result,*result.parents] if x==root or root in x.parents),"symlink source/output")
    return result
def hashes(root=ROOT):
    result={}
    for p in sorted(root.rglob("*")):
        name=p.relative_to(root)
        if any(v in {".git","build","__pycache__", ".venv"} or v.startswith(".venv-") for v in name.parts):continue
        if name.as_posix()=="SHA256SUMS":continue
        need(not p.is_symlink(),"symlink source file")
        if p.is_file():result[name.as_posix()]=sha(p)
    return result
def verify_hashes(root=ROOT):
    actual=hashes(root)
    expected={line.split(None,1)[1]:line.split()[0] for line in (root/"SHA256SUMS").read_text().splitlines()}
    need(actual==expected,"source checksum/inventory changed; review before intentional make hashes")
    return actual
