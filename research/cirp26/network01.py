"""Read-only, cookie-free transport. Never hand external URLs or markup to a live browser."""
from pathlib import Path
import ssl,socket,ipaddress,http.client,hashlib,re,json,time,urllib.parse as url,os,html,io,stat
from html.parser import HTMLParser
from datetime import datetime,timezone
BASE=Path(__file__).resolve().parent
def now():return datetime.now(timezone.utc).isoformat()
def log(file,**d):
    with (BASE/file).open("a",encoding="utf8") as f:
        f.write(json.dumps(dict(at=now(),**d),ensure_ascii=False,allow_nan=False)+"\n")
        f.flush()
        os.fsync(f.fileno())
def safe(raw):
    if not isinstance(raw,str) or len(raw)>1800 or re.search(r'[\x00-\x20\\\x7f]',raw):raise ValueError("invalid URL")
    u=url.urlsplit(raw)
    if u.scheme not in ("http","https") or not u.hostname or u.username!=None or u.password!=None:raise ValueError("not a public URL")
    host=u.hostname.rstrip('.').encode('idna').decode().lower()
    if not re.fullmatch(r'[a-z0-9.-]+\.[a-z]{2,63}',host) or host.endswith((".local",".localhost",".lan",".internal",".home",".test",".onion",".arpa")):raise ValueError("public DNS required")
    if u.port not in (None,443 if u.scheme=="https" else 80):raise ValueError("port")
    decoded=url.unquote(u.path+"?"+u.query).lower()
    if host in ("en.wikipedia.org","zh.wikipedia.org") and u.path=="/w/api.php" and re.fullmatch(r"action=opensearch&search=[a-zA-Z0-9%_-]+&limit=6&format=json",u.query):
        decoded=decoded.replace("action=opensearch","readonly",1)
    if re.search(r'(?:^|[/&?=._-])(logout|signin|signout|login|checkout|purchase|subscribe|unsubscribe|delete|remove|oauth|auth|token|access_token|session|password|key|signature|csrf|api_key|action|admin|redirect)(?:$|[/&?=._-])',decoded):raise ValueError("not a public document")
    return url.urlunsplit((u.scheme,host,url.quote(u.path or '/',safe="/%:,+;@-._~()"),url.quote(u.query,safe="&=:%+,/;()"),''))
def resolve(host,port):
    addrs=socket.getaddrinfo(host,port,socket.AF_INET,socket.SOCK_STREAM)
    for a in addrs:
        ip=ipaddress.ip_address(a[4][0])
        if not ip.is_global or ip.is_multicast or ip.is_reserved or ip.is_loopback or ip.is_link_local or str(ip)=='168.63.129.16':raise PermissionError("nonpublic DNS result")
    return addrs[0][4][0]
class Parser(HTMLParser):
    def __init__(self,base):
        super().__init__();self.base=base;self.parts=[];self.links=[];self.images=[];self.tracks=[];self.title=[];self.desc=[];self.skip=0;self.head=False;self.anchor=None;self.paragraphs=[];self.in_p=False;self.body_links=[];self.comment_depth=0;self.comments=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag in ('script','style','noscript','svg','template','form','iframe'):self.skip+=1
        if self.skip:return
        if tag=='p':self.in_p=True
        if tag in ('article','div','li'):
            if self.comment_depth:self.comment_depth+=1
            elif re.search(r'\b(comment-body|comment-content|comment-text)\b',a.get('class') or ''):self.comment_depth=1
        if tag=='title':self.head=True
        if tag=='meta' and (a.get("name") or a.get("property")) in ('description','og:description'):self.desc.append(a.get("content") or "")
        if tag=='a':self.anchor=None
        if tag in ('a','img','track'):
            x=a.get('href' if tag=='a' else 'src')
            if not x or x.startswith("#"):return
            try:v=safe(url.urljoin(self.base,x))
            except (ValueError,UnicodeError):return
            if tag=='a':self.anchor=[v,'']
            elif tag=='img':self.images.append(v)
            else:self.tracks.append(v)
    def handle_endtag(self,tag):
        if tag in ('script','style','noscript','svg','template','form','iframe'):self.skip=max(0,self.skip-1)
        if tag=='p':self.in_p=False
        if tag in ('article','div','li') and self.comment_depth:self.comment_depth-=1
        if tag=='title':self.head=False
        if tag=='a' and self.anchor:
            if self.anchor[1].strip():
                self.links.append(self.anchor)
                if self.in_p:self.body_links.append(self.anchor)
            self.anchor=None
    def handle_data(self,s):
        if self.skip:return
        t=' '.join(s.split())
        if self.head:self.title.append(t)
        elif t:self.parts.append(t)
        if self.in_p and t:self.paragraphs.append(t)
        if self.comment_depth and t:self.comments.append(t)
        if self.anchor:self.anchor[1]+=t[:120]
class NetworkEnvironmentAdapter:
    def __init__(self,report=lambda x:None):
        self.root=BASE/'workspace'
        self.root.mkdir(exist_ok=True)
        self.blocks=BASE/"access_restrictions.json"
        self.denied=set(json.loads(self.blocks.read_bytes())) if self.blocks.exists() else set()
        self.report=report;self.uid=None;self.calls=0;self.size=0;self.urls=[];self.last={};self.page=None
    def path(self,name):
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}\.(?:txt|md|json|csv|py|png)',name) or re.match(r'(?i)^(con|nul|prn|aux|lpt\d|com\d)\.',name):raise ValueError("restricted workspace")
        p=self.root/name
        if self.root.resolve()!=self.root or p.resolve().parent!=self.root or p.is_symlink() or (p.exists() and p.stat().st_nlink!=1):raise PermissionError("link")
        return p
    def create_file(self,name,text):
        if len(text)>500000:raise ValueError("size")
        with self.path(name).open('x',encoding='utf8') as f:f.write(text)
        return name
    def read_file(self,name):
        p=self.path(name)
        if p.stat().st_size>2_000_000:raise ValueError("size")
        return p.read_text("utf8")
    def edit_file(self,name,text):
        self.read_file(name)
        if len(text)>500000:raise ValueError("size")
        self.path(name).write_text(text,encoding='utf8')
        return name
    def organize_workspace(self):
        return {k:[x.name for x in self.root.glob('*.'+k) if not x.is_symlink()] for k in ('md','txt','py','csv','json','png')}
    def execute_code(self,*args,**kw):raise PermissionError("No verified VM. Execution disabled.")
    def request(self,raw):
        raw=safe(raw)
        for hop in range(4):
            u=url.urlsplit(raw);host=u.hostname;secure=u.scheme=='https';port=443 if secure else 80
            from video09 import accepts
            if not accepts(raw) and (host not in ("en.wikipedia.org","zh.wikipedia.org") or not secure or u.query or not u.path.startswith("/wiki/")):
                raise PermissionError("outside public reading boundary")
            rec=dict(experience_id=self.uid,url=raw,hop=hop,method="GET")
            self.report(raw);self.calls+=1
            start=time.monotonic();sock=None;c=None
            try:
                if host in self.denied:raise PermissionError("host previously denied; review required")
                ip=resolve(host,port)
                rec['address']=ip
                time.sleep(max(0,1.2-(time.monotonic()-self.last.get(host,0))))
                self.last[host]=time.monotonic()
                sock=socket.create_connection((ip,port),timeout=10)
                if secure:sock=ssl.create_default_context().wrap_socket(sock,server_hostname=host)
                if sock.getpeername()[0]!=ip:raise PermissionError("peer changed")
                c=http.client.HTTPConnection(host,port,timeout=10)
                c.sock=sock
                c.request("GET",u.path+("?"+u.query if u.query else ""),headers={"User-Agent":"CHRISTUS-OpenWorld/1.0 (local academic reader)","Accept-Encoding":"identity","Connection":"close"})
                res=c.getresponse()
                rec.update(status=res.status,mime=res.headers.get_content_type())
                if res.status in (301,302,303,307,308):
                    new=safe(url.urljoin(raw,res.getheader('Location','')))
                    if secure and not new.startswith("https:"):raise PermissionError("TLS downgrade")
                    raise PermissionError("redirect not followed in observation")
                if res.status!=200:raise PermissionError("HTTP "+str(res.status))
                if res.headers.get_content_disposition()=="attachment" or res.getheader('Content-Encoding','identity')!='identity':raise ValueError('unsupported transfer')
                if rec['mime'] not in ['text/html','text/plain','text/vtt','application/xhtml+xml','application/json','image/png','image/jpeg','image/webp']:raise ValueError("unsupported content")
                limit=3_000_000;chunks=[];n=0
                while True:
                    if time.monotonic()-start>25:raise TimeoutError('page deadline')
                    chunk=res.read1(65536)
                    if not chunk:break
                    n+=len(chunk)
                    if n>limit:raise ValueError("size limit")
                    chunks.append(chunk)
                data=b''.join(chunks)
                self.size+=n
                rec.update(bytes=n,sha256=hashlib.sha256(data).hexdigest())
                if rec['mime'].startswith("image/"):return raw,data,rec
                text=data.decode(res.headers.get_content_charset() or "utf-8","replace")
                if re.search(r'<title[^>]*>[^<]*(captcha|just a moment|access denied|verify you are human|sign in|登录|安全验证)',text,re.I):raise PermissionError("restricted page")
                return raw,text,rec
            except Exception as exc:
                if rec.get("status") in (401,403,407,429,451) or "restricted" in str(exc):
                    self.denied.add(host)
                    self.blocks.write_text(json.dumps(sorted(self.denied)),"utf8")
                rec["error"]=str(exc);raise
            finally:
                if c:c.close()
                if sock:sock.close()
                rec['seconds']=time.monotonic()-start
                log("OPENWORLD01_NETWORK_LOG.jsonl",**rec)
                self.urls.append(rec)
                self.report(None)
        raise ValueError("redirect limit")
    def search_web(self,query,provider="wiki",locale="zh"):
        if not re.fullmatch(r"[\w\u4e00-\u9fff -]{2,65}",query) or locale not in ('zh','en'):raise ValueError("public term only")
        q=url.quote(query)
        apis={"wiki":f"https://{locale}.wikipedia.org/w/api.php?action=opensearch&search={q}&limit=6&format=json",
          "crossref":f"https://api.crossref.org/works?query={q}&rows=6&select=title,URL,DOI",
          "library":f"https://openlibrary.org/search.json?q={q}&limit=6&fields=key,title"}
        raw,body,meta=self.request(apis[provider])
        data=json.loads(body);links=[]
        if provider=="wiki":links=list(zip(data[3],data[1]))
        if provider=="crossref":links=[(v["URL"],v["title"][0]) for v in data["message"]["items"] if v.get("URL") and v.get("title")]
        if provider=="library":links=[("https://openlibrary.org"+r["key"],r["title"]) for r in data["docs"] if r.get("title")]
        clean=[]
        for href,title in links:
            try:clean.append([safe(href),str(title)[:170]])
            except ValueError:continue
        return dict(url=raw,title=provider+" · "+query,text="\n".join(x[1] for x in clean),links=clean,images=[],proof=meta)
    def open_page(self,raw):
        raw,body,meta=self.request(raw)
        if not isinstance(body,str):raise ValueError("not a document")
        p=Parser(raw);p.feed(body);p.close()
        body_text=" ".join(p.paragraphs)
        text=body_text if len(body_text)>=70 else " ".join(p.desc+p.parts)
        links=[];seen={raw}
        for href,caption in p.body_links+p.links:
            if href not in seen:
                links.append([href,caption[:160]])
                seen.add(href)
        if not text or re.search(r'captcha challenge|verify you are human|enable javascript and cookies to continue',text[:900],re.I):raise ValueError("unavailable or restricted")
        self.offset=0
        self.page=dict(url=raw,title=' '.join(p.title)[:260] or raw,text=text[:60000],links=links[:120],images=list(dict.fromkeys(p.images))[:12],paragraphs=len(p.paragraphs),discussion=p.comments[:50],tracks=p.tracks[:4],description=' '.join(p.desc)[:700],proof=meta)
        return self.page
    def inspect_public_video(self,raw):
        from video09 import accepts,document
        if accepts(raw):return document(self,raw)
        page=self.open_page(raw)
        page["subtitles"]=[]
        for link in page["tracks"][:1]:
            loc,body,rec=self.request(link)
            if rec["mime"]=="text/vtt":page["subtitles"].append(dict(url=loc,text=body[:8000]))
        page["discussion_scope"]="static public comments only, no dynamic loading"
        return page
    def inspect_image(self,raw):
        from PIL import Image
        raw,body,meta=self.request(raw)
        if not isinstance(body,bytes):raise ValueError("not image")
        with Image.open(io.BytesIO(body),formats=['PNG','JPEG','WEBP']) as img:
            if img.width*img.height>8000000:raise ValueError("image size")
            img.thumbnail((256,256))
            import numpy as np
            a=np.asarray(img.convert('RGB'),dtype=float)/255
            stats=dict(luminance=float(a.mean()),contrast=float(a.std()),**dict(zip(["red","green","blue"],a.mean((0,1)).tolist())))
        return dict(url=raw,title="image",text="",features=stats,links=[],images=[],proof=meta)
    def scroll(self,delta):
        self.offset=max(0,min(len(self.page["text"]),getattr(self,"offset",0)+int(delta)))
        return self.reader(self.offset)
    def navigate(self,phrase):
        pos=self.page["text"].lower().find(phrase.lower())
        if pos<0:raise LookupError(phrase)
        self.offset=pos
        return self.reader(pos)
    def screenshot(self,name):
        self.reader(getattr(self,"offset",0),screenshot=name)
        return name
    def reader(self,offset=0,find=None,screenshot=None):
        if not self.page:raise ValueError("no page")
        text=self.page["text"]
        if find:offset=max(0,text.casefold().find(find.casefold()))
        part=text[max(offset,0):max(offset,0)+2300]
        if screenshot:
            os.environ.setdefault("PLAYWRIGHT_NODEJS_PATH",r"SYSTEM_ROOT/Program Files\nodejs\node.exe")
            from playwright.sync_api import sync_playwright
            if not screenshot.endswith('.png'):raise ValueError("png only")
            with sync_playwright() as pw:
                ctx=pw.chromium.launch_persistent_context(str(BASE/'reader-profile'),channel='msedge',headless=True,chromium_sandbox=True,java_script_enabled=False,service_workers="block",offline=True,accept_downloads=False)
                try:
                    ctx.route("**/*",lambda route:route.abort())
                    tab=ctx.new_page()
                    tab.set_content("<meta charset=utf-8><style>body{font:22px/1.6 sans-serif;margin:5%;overflow-wrap:anywhere}</style><h2>"+html.escape(self.page['title'])+"</h2>"+html.escape(part))
                    tab.screenshot(path=str(self.path(screenshot)),full_page=True)
                finally:ctx.close()
        return part


