"""Build and link-check the deployable export under the /model-based/ prefix."""
import argparse,json,shutil
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin,urlparse,unquote
from common import save
class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        self.links.extend(v for k,v in attrs if k in {"href","src"} and v)
def check(root):
    base="https://example.invalid/model-based/";checked=[]
    for page in root.rglob("*.html"):
        parser=Links();parser.feed(page.read_text())
        here=base+page.relative_to(root).as_posix()
        for href in parser.links:
            url=urlparse(urljoin(here,href))
            if url.netloc!="example.invalid":continue
            if not url.path.startswith("/model-based/"):raise ValueError("link escaped Pages prefix "+href)
            rel=unquote(url.path[len("/model-based/"):]);target=root/rel
            if target.is_dir():target=target/"index.html"
            if not target.is_file():raise ValueError("missing/case-sensitive local link "+href+" in "+str(page))
            checked.append({"page":page.relative_to(root).as_posix(),"href":href})
    return checked
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--export",dest="source",type=Path,required=True);p.add_argument("--outdir",type=Path,required=True);a=p.parse_args()
    if a.outdir.exists():raise ValueError("new deployable site directory required")
    shutil.copytree(a.source,a.outdir,ignore=shutil.ignore_patterns(".git","build","__pycache__"))
    links=check(a.outdir);save(a.outdir.parent/"site-link-report.json",{"prefix":"/model-based/","checked_links":links,"deployment_claimed":False})
    print("MODEL_BASED_SITE_PREVIEW_OK links="+str(len(links))+" deployed=false")
