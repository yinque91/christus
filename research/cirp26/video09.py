"""Public static documents only. No user cookies, browser sessions, login or play APIs."""
import re,urllib.parse as url
ROOTS=('https://tv.cctv.com/','https://www.bilibili.com/','https://www.1905.com/')
RULES={
 'tv.cctv.com':r'/\d{4}/\d{2}/\d{2}/VIDE[a-zA-Z0-9]+\.shtml',
 'www.bilibili.com':r'/video/BV[a-zA-Z0-9]{10}/?',
 'www.1905.com':r'/video/play/\d+\.shtml'}
def accepts(raw):
 try:
  a=url.urlsplit(raw)
  return (a.scheme=='https' and a.netloc in RULES and not a.query and not a.fragment and
          bool(raw in ROOTS or re.fullmatch(RULES[a.netloc],a.path)))
 except ValueError:return False
def links(page):
 seen=set()
 for href,t in page['links']:
  z=url.urlsplit(href)
  if z.query or z.fragment:continue
  if href not in seen and accepts(href) and href not in ROOTS and t.strip():
   seen.add(href)
   yield [href,t.strip()[:100]]
def document(reader,raw):
 if not accepts(raw):raise PermissionError('outside public video documents')
 page=reader.open_page(raw)
 if page['proof']['mime']!='text/html':raise PermissionError('not html')
 if re.search('验证码|访问受限|人机验证|访问异常|安全检查|登录后观看|请先登录|页面不存在|页面不见了|风控校验',page['title']+page['text'][:300]):
  raise PermissionError('restricted document')
 page.update(links=list(links(page)),tracks=[],images=[],media_observed=False,
             scope='public page text only, no playback, audio or dynamic comments')
 if raw in ROOTS and not page['links']:raise ValueError('no static video links')
 if raw not in ROOTS:
  if not page['title'] or page['title']==raw:raise ValueError('missing title')
  page['text']=' '.join([page['title'],page['description']]).strip()
 return page

