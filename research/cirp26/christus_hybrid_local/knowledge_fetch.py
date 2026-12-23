"""Acquire one public, attributable source for a topic the Subject chose.

Design rules:
* Several public providers, tried in order, each with its own failure memory
  (the caller records attempts; `skip_hosts` prevents hammering a rate-limited
  provider).
* The licence, retrieval URL, provider, authors/organisation and hash are stored
  next to the file and repeated in the file header.
* Relevance is checked against the **whole** text, not just the first 800 chars.
* Every failure is reported as a failure; nothing is fabricated.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = "ChristusResearch/1.0 (local cognitive subject; research use)"
WIKI_LICENSE = "CC BY-SA 4.0 (Wikimedia); attribution retained in file header"
DEFAULT_DIR = Path(r"RESEARCH_ROOT/Christus_Knowledge")

CATEGORY_HINTS = (
    ("Philosophy", ("哲学", "认识", "伦理", "存在", "意识", "philosoph", "ethic", "epistem")),
    ("Science", ("物理", "化学", "生物", "科学", "能量", "量子", "演化", "physics", "biolog", "scien")),
    ("Human_Society", ("社会", "人类", "文化", "经济", "群体", "societ", "human", "cultur")),
    ("Language", ("语言", "语法", "语义", "文字", "language", "linguist", "semant")),
    ("Programming", ("程序", "算法", "计算", "代码", "program", "algorithm", "comput")),
    ("General", ("家具", "桌子", "椅子", "床", "table", "chair", "furniture")),
)

WIKI_PROVIDERS = (("zh.wikipedia.org", "zh", "wikipedia-zh"),
                  ("en.wikipedia.org", "en", "wikipedia-en"),
                  ("zh.wikibooks.org", "zh", "wikibooks-zh"),
                  ("en.wikibooks.org", "en", "wikibooks-en"))


class SourceError(RuntimeError):
    def __init__(self, message: str, *, http_code: int | None = None,
                 retry_after: float = 0.0, provider: str = ""):
        super().__init__(message)
        self.http_code = http_code
        self.retry_after = retry_after
        self.provider = provider


def _category_for(topic: str) -> str:
    low = topic.lower()
    for name, keys in CATEGORY_HINTS:
        if any(key in low or key in topic for key in keys):
            return name
    return "General"


def _request(url: str, timeout: float = 20.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        retry_after = 0.0
        try:
            retry_after = float(error.headers.get("Retry-After") or 0)
        except Exception:
            retry_after = 0.0
        raise SourceError(f"HTTP {error.code}: {error.reason}", http_code=error.code,
                          retry_after=retry_after) from error
    except urllib.error.URLError as error:
        raise SourceError(f"network: {error.reason}") from error


def _relevant(query: str, title: str, text: str) -> bool:
    """Reject a hit that is not about the query, checking the whole text."""
    q = (query or "").strip().lower()
    if not q:
        return False
    title_low = (title or "").lower()
    body = (text or "").lower()
    if q in title_low or q in body:
        return True
    cjk = [c for c in q if "\u4e00" <= c <= "\u9fff"]
    if cjk:
        needed = max(1, len(set(cjk)) // 2)
        return sum(1 for c in set(cjk) if c in title_low or c in body) >= needed
    words = re.findall(r"[a-z]{3,}", q)
    return any(word in title_low or word in body for word in words)


def _wiki_search(host: str, query: str) -> list[str]:
    url = ("https://%s/w/api.php?action=query&list=search&srsearch=%s"
           "&srlimit=3&format=json&utf8=1" % (host, urllib.parse.quote(query)))
    payload = json.loads(_request(url).decode("utf-8", "replace"))
    return [item["title"] for item in
            (payload.get("query", {}).get("search") or [])]


def _wiki_extract(host: str, title: str) -> tuple[str, str]:
    url = ("https://%s/w/api.php?action=query&prop=extracts&explaintext=1"
           "&redirects=1&format=json&utf8=1&titles=%s"
           % (host, urllib.parse.quote(title)))
    payload = json.loads(_request(url).decode("utf-8", "replace"))
    pages = (payload.get("query", {}) or {}).get("pages") or {}
    for page in pages.values():
        if page.get("extract"):
            return str(page["title"]), str(page["extract"])
    return title, ""


def _to_markdown(text: str) -> str:
    out = []
    for block in text.split("\n"):
        line = block.strip()
        if re.match(r"^=+\s*.+?\s*=+$", line):
            out.append("## " + line.strip("=").strip())
        elif line:
            out.append(line)
    return "\n\n".join(out)


def _openalex(query: str, timeout: float = 20.0) -> dict:
    """Academic metadata + abstract (OpenAlex, CC0 metadata)."""
    url = ("https://api.openalex.org/works?search=%s&per-page=5"
           % urllib.parse.quote(query))
    payload = json.loads(_request(url, timeout=timeout).decode("utf-8", "replace"))
    for work in payload.get("results") or []:
        title = str(work.get("title") or "")
        abstract_index = work.get("abstract_inverted_index") or {}
        words = []
        for word, positions in abstract_index.items():
            for position in positions:
                words.append((int(position), word))
        abstract = " ".join(word for _, word in sorted(words))
        if not title and not abstract:
            continue
        authors = [a.get("author", {}).get("display_name")
                   for a in (work.get("authorships") or [])][:5]
        institutions = []
        for authorship in (work.get("authorships") or [])[:5]:
            for inst in authorship.get("institutions") or []:
                if inst.get("display_name"):
                    institutions.append(inst["display_name"])
        return {"title": title, "text": abstract, "url": work.get("doi")
                or work.get("id") or "", "authors": [a for a in authors if a],
                "institutions": institutions[:3],
                "year": work.get("publication_year"),
                "license": "OpenAlex metadata CC0; abstract text belongs to the publisher",
                "provider": "openalex"}
    raise SourceError("openalex: no usable work", provider="openalex")


def _save(root: Path, query: str, title: str, text: str, url: str, license_text: str,
          provider: str, authors: list[str], institutions: list[str],
          year: int | None) -> dict:
    category = _category_for(query)
    target_dir = root / category
    target_dir.mkdir(parents=True, exist_ok=True)
    body = _to_markdown(text)
    safe = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", title)[:60] or "source"
    md_path = target_dir / f"{safe}.md"
    attribution = ", ".join(authors) if authors else ""
    md_path.write_text(
        "\n".join([
            f"<!-- title: {title} -->",
            f"<!-- url: {url} -->",
            f"<!-- license: {license_text} -->",
            f"<!-- provider: {provider} -->",
            f"<!-- authors: {attribution} -->",
            f"<!-- institutions: {', '.join(institutions)} -->",
            f"<!-- year: {year or ''} -->",
            f"<!-- retrieved_at: {time.strftime('%Y-%m-%dT%H:%M:%S')} -->",
            f"<!-- query: {query} -->",
            f"# {title}", "", body, ""]),
        encoding="utf-8")
    digest = hashlib.sha256(md_path.read_bytes()).hexdigest()
    meta_path = md_path.with_name(md_path.name + ".meta.json")
    meta_path.write_text(json.dumps({
        "title": title, "url": url, "license": license_text, "query": query,
        "provider": provider, "authors": authors, "institutions": institutions,
        "year": year, "retrieved_at": time.time(), "sha256": digest,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "status": "acquired", "path": str(md_path),
            "directory": str(target_dir), "title": title, "url": url,
            "license": license_text, "provider": provider,
            "authors": authors, "institutions": institutions,
            "year": year, "sha256": digest, "chars": len(text)}


def fetch_public_source(query: str, directory: str | Path | None = None,
                        *, timeout: float = 20.0,
                        skip_hosts: set[str] | None = None) -> dict:
    query = (query or "").strip()
    if not query:
        return {"ok": False, "error": "empty query", "status": "no_query",
                "attempts": []}
    root = Path(directory or DEFAULT_DIR)
    skip = {str(h) for h in (skip_hosts or set())}
    attempts: list[dict] = []

    def attempt(provider: str, source_key: str, fn) -> dict | None:
        if source_key in skip:
            attempts.append({"provider": provider, "source_key": source_key,
                             "status": "skipped_backoff", "http_code": None,
                             "error": "source is in backoff", "retry_after": 0})
            return None
        try:
            item = fn()
        except SourceError as error:
            retry = float(error.retry_after or 0)
            if error.http_code == 429:
                retry = retry or 60.0 * (2 ** min(4, len(attempts)))
            attempts.append({"provider": provider, "source_key": source_key,
                             "status": "error", "http_code": error.http_code,
                             "error": str(error)[:300], "retry_after": retry})
            return None
        except Exception as error:  # malformed payload, timeout, ...
            attempts.append({"provider": provider, "source_key": source_key,
                             "status": "error", "http_code": None,
                             "error": f"{type(error).__name__}: {error}"[:300],
                             "retry_after": 0})
            return None
        title, text, url, license_text = item
        if len(text) < 180:
            attempts.append({"provider": provider, "source_key": source_key,
                             "status": "too_short", "http_code": None,
                             "error": f"extract too short ({len(text)} chars)",
                             "retry_after": 0})
            return None
        if not _relevant(query, title, text):
            attempts.append({"provider": provider, "source_key": source_key,
                             "status": "irrelevant", "http_code": None,
                             "error": f"'{title}' is not about '{query}'",
                             "retry_after": 0})
            return None
        return {"title": title, "text": text, "url": url,
                "license": license_text, "source_key": source_key,
                "provider": provider}

    providers = []
    for host, lang, name in WIKI_PROVIDERS:
        def wiki_item(host=host):
            titles = _wiki_search(host, query)
            if not titles:
                raise SourceError("no search result", provider="wikipedia")
            title, text = _wiki_extract(host, titles[0])
            page_url = "https://%s/wiki/%s" % (host, urllib.parse.quote(title))
            return title, text, page_url, WIKI_LICENSE
        providers.append((name, host, wiki_item))

    def openalex_item():
        work = _openalex(query, timeout=timeout)
        if not work.get("url"):
            raise SourceError("openalex: no url", provider="openalex")
        return (work["title"], work["text"], work["url"], work["license"],
                work.get("authors"), work.get("institutions"), work.get("year"))
    # OpenAlex is academic; try it after the encyclopaedic sources.
    for name, host, fn in providers:
        item = attempt(name, host, fn)
        if item:
            return {**_save(root, query, item["title"], item["text"], item["url"],
                            item["license"], item["provider"], [], [], None),
                    "attempts": attempts}
    work_holder: dict = {}

    def openalex_item():
        work = _openalex(query, timeout=timeout)
        work_holder["work"] = work
        return (work["title"], work["text"], work["url"], work["license"])

    item = attempt("openalex", "openalex", openalex_item)
    if item:
        work = work_holder.get("work") or {}
        return {**_save(root, query, work.get("title") or item["title"],
                        work.get("text") or item["text"],
                        work.get("url") or item["url"],
                        work.get("license") or item["license"], "openalex",
                        work.get("authors") or [], work.get("institutions") or [],
                        work.get("year")),
                "attempts": attempts}
    return {"ok": False, "status": "network_unavailable", "query": query,
            "attempts": attempts, "directory": str(root)}
