"""Resource search & URL policy helper (domestic CN, optional overseas, and child-safe filtering).

Design goals:
- Supports per-member resource policies:
  1. Domestic CN resources (`allow_cn`, default ON): Bilibili, CCTV, Kepu China, Baidu Baike,
     Zhihu, Xigua, Douyin, etc.
  2. Overseas resources (`allow_overseas`, default OFF, marked "需要网络工具"): YouTube,
     Wikipedia, X / Twitter — strictly blocked unless the member explicitly enables overseas access.
  3. Child-safe output restriction (`child_safe_only`): keeps only kid-friendly educational /
     science / encyclopedia / CCTV / Bilibili科普 sources and strips adult/commercial/gossip content.
- Uses lightweight read-only public endpoints with short timeouts and graceful fallback.
"""

from __future__ import annotations

import asyncio
import html
import logging
import re
import uuid
from typing import Any
from urllib.parse import quote, urlparse

import httpx

logger = logging.getLogger("xiaoshu.cn_search")

RESOURCE_SITES_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "bilibili",
        "label": "B站",
        "region": "cn",
        "kind": "video",
        "child_safe": True,
        "domains": ("bilibili.com", "b23.tv"),
        "search_url": "https://search.bilibili.com/all?keyword={q}",
    },
    {
        "id": "cctv",
        "label": "央视网",
        "region": "cn",
        "kind": "video",
        "child_safe": True,
        "domains": ("cctv.com", "cntv.cn"),
        "search_url": "https://search.cctv.com/search.php?qtext={q}&type=video",
    },
    {
        "id": "kepuchina",
        "label": "科普中国",
        "region": "cn",
        "kind": "article",
        "child_safe": True,
        "domains": ("kepuchina.cn",),
        "search_url": "https://www.kepuchina.cn/search?keyword={q}",
    },
    {
        "id": "baike",
        "label": "百度百科",
        "region": "cn",
        "kind": "article",
        "child_safe": True,
        "domains": ("baike.baidu.com",),
        "search_url": "https://baike.baidu.com/search/none?word={q}",
    },
    {
        "id": "zhihu",
        "label": "知乎",
        "region": "cn",
        "kind": "article",
        "child_safe": False,
        "domains": ("zhihu.com",),
        "search_url": "https://www.zhihu.com/search?type=content&q={q}",
    },
    {
        "id": "xigua",
        "label": "西瓜视频",
        "region": "cn",
        "kind": "video",
        "child_safe": False,
        "domains": ("ixigua.com",),
        "search_url": "https://www.ixigua.com/search/{q}/",
    },
    {
        "id": "douyin",
        "label": "抖音",
        "region": "cn",
        "kind": "video",
        "child_safe": False,
        "domains": ("douyin.com",),
        "search_url": "https://www.douyin.com/search/{q}",
    },
    {
        "id": "youtube",
        "label": "YouTube",
        "region": "overseas",
        "kind": "video",
        "child_safe": False,
        "domains": ("youtube.com", "youtu.be", "m.youtube.com"),
        "search_url": "https://www.youtube.com/results?search_query={q}",
    },
    {
        "id": "wikipedia",
        "label": "维基百科",
        "region": "overseas",
        "kind": "article",
        "child_safe": True,
        "domains": ("wikipedia.org", "wikimedia.org"),
        "search_url": "https://zh.wikipedia.org/w/index.php?search={q}",
    },
    {
        "id": "x",
        "label": "X / Twitter",
        "region": "overseas",
        "kind": "article",
        "child_safe": False,
        "domains": ("x.com", "twitter.com", "t.co"),
        "search_url": "https://x.com/search?q={q}",
    },
)

RESOURCE_SITES_BY_ID: dict[str, dict[str, Any]] = {item["id"]: item for item in RESOURCE_SITES_CATALOG}
VALID_CN_RESOURCE_SITES: tuple[str, ...] = tuple(
    item["id"] for item in RESOURCE_SITES_CATALOG if item["region"] == "cn"
)
VALID_OVERSEAS_RESOURCE_SITES: tuple[str, ...] = tuple(
    item["id"] for item in RESOURCE_SITES_CATALOG if item["region"] == "overseas"
)
VALID_ALL_RESOURCE_SITES: tuple[str, ...] = tuple(item["id"] for item in RESOURCE_SITES_CATALOG)
# Backwards-compatible alias kept for existing callers/tests
VALID_CN_VIDEO_SITES = VALID_CN_RESOURCE_SITES

# Overseas or Pad-inaccessible domains that require VPN / network tools on a mainland home Pad.
BLOCKED_OVERSEAS_DOMAINS = (
    "youtube.com",
    "youtu.be",
    "m.youtube.com",
    "x.com",
    "twitter.com",
    "t.co",
    "instagram.com",
    "tiktok.com",
    "facebook.com",
    "fb.com",
    "reddit.com",
    "vimeo.com",
    "twitch.tv",
    "google.com",
    "wikipedia.org",
    "wikimedia.org",
    "quora.com",
    "medium.com",
    "nytimes.com",
    "bbc.com",
    "bbc.co.uk",
    "cnn.com",
    "wsj.com",
    "bloomberg.com",
    "pinterest.com",
    "dailymotion.com",
)

# Child-safe educational / kid-appropriate allowlist when `child_safe_only=True`.
CHILD_SAFE_ALLOWED_DOMAINS = (
    "bilibili.com",
    "b23.tv",
    "cctv.com",
    "cntv.cn",
    "kepuchina.cn",
    "baike.baidu.com",
    "cdstm.cn",
    "cstm.org.cn",
    "edu.cn",
    "gov.cn",
    "wikipedia.org",
    "wikimedia.org",
    "nasa.gov",
    "khanacademy.org",
    "nationalgeographic.com",
)

_CHILD_UNSAFE_TITLE_KEYWORDS = (
    "色情",
    "成人",
    "赌博",
    "博彩",
    "医美",
    "整形",
    "隆胸",
    "抽脂",
    "炒股",
    "股票",
    "期货",
    "币圈",
    "贷款",
    "网贷",
    "借钱",
    "减肥药",
    "相亲",
    "出轨",
    "两性",
    "恐怖",
    "血腥",
    "凶杀",
    "暴力",
    "抽烟",
    "喝酒",
    "酗酒",
)

SITE_LABELS: list[tuple[str, str, str]] = [
    ("bilibili.com", "B站", "video"),
    ("b23.tv", "B站", "video"),
    ("ixigua.com", "西瓜视频", "video"),
    ("douyin.com", "抖音", "video"),
    ("cctv.com", "央视网", "video"),
    ("cntv.cn", "央视网", "video"),
    ("v.qq.com", "腾讯视频", "video"),
    ("iqiyi.com", "爱奇艺", "video"),
    ("youku.com", "优酷", "video"),
    ("zhihu.com", "知乎", "article"),
    ("baike.baidu.com", "百度百科", "article"),
    ("kepuchina.cn", "科普中国", "article"),
    ("dxy.cn", "丁香医生", "article"),
    ("guokr.com", "果壳", "article"),
    ("thepaper.cn", "澎湃新闻", "article"),
    ("news.cn", "新华网", "article"),
    ("people.com.cn", "人民网", "article"),
    ("163.com", "网易", "article"),
    ("sohu.com", "搜狐", "article"),
    ("sina.com.cn", "新浪", "article"),
    ("douban.com", "豆瓣", "article"),
    ("xiaohongshu.com", "小红书", "article"),
    ("csdn.net", "CSDN", "article"),
    ("youtube.com", "YouTube", "video"),
    ("youtu.be", "YouTube", "video"),
    ("wikipedia.org", "维基百科", "article"),
    ("x.com", "X", "article"),
    ("twitter.com", "X", "article"),
]

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9",
}


def _clean_text(raw: str, max_len: int = 80) -> str:
    txt = html.unescape(_TAG_RE.sub("", raw or ""))
    txt = _WS_RE.sub(" ", txt).strip()
    return txt[:max_len]


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def classify_url_region(url: str) -> str:
    """Classify URL as `'cn'`, `'overseas'`, or `'invalid'`."""
    raw = (url or "").strip()
    if not raw:
        return "invalid"
    try:
        parsed = urlparse(raw)
    except Exception:
        return "invalid"
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return "invalid"
    host = parsed.netloc.lower().split(":", 1)[0]
    for overseas in BLOCKED_OVERSEAS_DOMAINS:
        if _host_matches(host, overseas):
            return "overseas"
    return "cn"


def is_pad_accessible_cn_url(url: str) -> bool:
    """Return True iff `url` is a valid http(s) URL outside the overseas domain list."""
    return classify_url_region(url) == "cn"


def match_catalog_site(url: str) -> str | None:
    """Return catalog site id (e.g. 'bilibili', 'youtube') if `url` belongs to a known catalog site."""
    try:
        host = urlparse(url).netloc.lower().split(":", 1)[0]
    except Exception:
        return None
    for item in RESOURCE_SITES_CATALOG:
        for dom in item["domains"]:
            if _host_matches(host, dom):
                return str(item["id"])
    return None


def is_child_safe_url(url: str, title: str = "") -> bool:
    """Check whether a URL + title pass the strict child-safe resource filter."""
    region = classify_url_region(url)
    if region == "invalid":
        return False
    low_title = (title or "").lower()
    if any(kw in low_title for kw in _CHILD_UNSAFE_TITLE_KEYWORDS):
        return False
    try:
        host = urlparse(url).netloc.lower().split(":", 1)[0]
    except Exception:
        return False
    return any(_host_matches(host, dom) for dom in CHILD_SAFE_ALLOWED_DOMAINS)


def infer_site_and_kind(url: str, default_kind: str = "article") -> tuple[str, str]:
    try:
        host = urlparse(url).netloc.lower().split(":", 1)[0]
    except Exception:
        return "网页", default_kind
    for suffix, label, kind in SITE_LABELS:
        if _host_matches(host, suffix):
            return label, kind
    return host.replace("www.", "")[:24] or "网页", default_kind


_BILI_BVID_RE = re.compile(r"bilibili\.com/video/(BV[0-9A-Za-z]{6,20})", re.IGNORECASE)
_YT_ID_RE = re.compile(
    r"(?:youtube\.com/watch\?[^#]*\bv=|youtu\.be/|youtube\.com/shorts/)([0-9A-Za-z_-]{11})",
    re.IGNORECASE,
)


def extract_video_embed_info(url: str) -> tuple[str, str]:
    """Return (embed_url, fallback_thumb_url) for iframe-embeddable videos (Bilibili / YouTube)."""
    raw = str(url or "").strip()
    m_bili = _BILI_BVID_RE.search(raw)
    if m_bili:
        bvid = m_bili.group(1)
        return (
            f"https://player.bilibili.com/player.html?bvid={bvid}&page=1&high_quality=1&danmaku=0",
            "",
        )
    m_yt = _YT_ID_RE.search(raw)
    if m_yt:
        vid = m_yt.group(1)
        return (
            f"https://www.youtube-nocookie.com/embed/{vid}",
            f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
        )
    return "", ""


def _sanitize_thumb_url(raw_thumb: str) -> str:
    s = str(raw_thumb or "").strip()
    if s.startswith("//"):
        s = "https:" + s
    elif s.startswith("http://"):
        s = "https://" + s[len("http://"):]
    if not s.startswith("https://") or len(s) > 400:
        return ""
    return s


def filter_card_links(
    raw_links: Any,
    *,
    max_items: int = 5,
    allow_cn: bool = True,
    allow_overseas: bool = False,
    child_safe_only: bool = False,
    allowed_sites: list[str] | set[str] | None = None,
) -> list[dict[str, str]]:
    """Sanitize and deduplicate card links according to domestic/overseas/child-safe/site rules."""
    if not isinstance(raw_links, list):
        return []
    if not allow_cn and not allow_overseas:
        return []

    site_filter = (
        {str(s).strip().lower() for s in allowed_sites if str(s).strip()}
        if allowed_sites is not None
        else None
    )

    out: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for item in raw_links:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url or url in seen_urls:
            continue
        region = classify_url_region(url)
        if region == "invalid":
            continue
        if region == "cn" and not allow_cn:
            continue
        if region == "overseas" and not allow_overseas:
            continue

        title = _clean_text(str(item.get("title") or ""), max_len=64)
        if not title:
            continue
        if child_safe_only and not is_child_safe_url(url, title):
            continue

        catalog_id = match_catalog_site(url)
        if site_filter is not None and catalog_id is not None and catalog_id not in site_filter:
            continue

        inferred_site, inferred_kind = infer_site_and_kind(url)
        site = _clean_text(str(item.get("site") or inferred_site), max_len=20) or inferred_site
        kind = str(item.get("kind") or inferred_kind).strip().lower()
        if kind not in ("video", "article"):
            kind = inferred_kind
        meta = _clean_text(str(item.get("meta") or ""), max_len=36)
        if region == "overseas" and "网络工具" not in meta:
            meta = f"需网络工具 · {meta}" if meta else "海外站点 · 需网络工具"

        embed_url, fallback_thumb = extract_video_embed_info(url)
        thumb = _sanitize_thumb_url(str(item.get("thumb") or "")) or fallback_thumb

        entry: dict[str, str] = {
            "title": title,
            "url": url,
            "site": site,
            "kind": kind,
            "meta": meta[:36],
            "region": region,
        }
        if thumb:
            entry["thumb"] = thumb
        if embed_url:
            entry["embed_url"] = embed_url
        out.append(entry)
        seen_urls.add(url)
        if len(out) >= max_items:
            break
    return out


def _extract_search_keyword(query: str) -> str:
    """Condense a long spoken question into a crisp search keyword (<= 36 chars)."""
    text = _WS_RE.sub(" ", (query or "").strip())
    # Strip chained conversational fillers from the front (e.g. "你好小树，帮我查一下...")
    text = re.sub(
        r"^(?:(?:你好小树|小树|请问|帮我查一下|帮我查下|帮我找一下|我想问一下|我想知道|你能告诉我|请给我讲讲|推荐一下|推荐几个)[，,、\s]*)+",
        "",
        text,
    )
    text = re.sub(r"[？?！!。，,；;]+$", "", text).strip()
    if len(text) <= 36:
        return text
    first_clause = re.split(r"[。！？!?；;\n]", text)[0].strip()
    if 6 <= len(first_clause) <= 38:
        return first_clause
    return text[:36].strip()


def _bilibili_headers() -> dict[str, str]:
    buvid3 = f"{uuid.uuid4().hex.upper()}infoc"
    return {**_HEADERS, "Referer": "https://www.bilibili.com/", "Cookie": f"buvid3={buvid3}"}


async def search_bilibili_videos(
    query: str,
    *,
    limit: int = 3,
    http_client: httpx.AsyncClient | None = None,
    timeout_s: float = 5.0,
) -> list[dict[str, str]]:
    """Query Bilibili's public video search API for Pad-playable Chinese videos."""
    kw = _extract_search_keyword(query)
    if not kw:
        return []
    url = (
        "https://api.bilibili.com/x/web-interface/search/type"
        f"?search_type=video&keyword={quote(kw)}&page=1&page_size={max(1, min(6, limit))}"
    )
    headers = _bilibili_headers()
    try:
        if http_client is not None:
            resp = await http_client.get(url, headers=headers, timeout=timeout_s)
        else:
            async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
                resp = await client.get(url, headers=headers)
        if resp.status_code != 200:
            return []
        data = resp.json()
        if not isinstance(data, dict) or data.get("code") != 0:
            return []
        items = (data.get("data") or {}).get("result") or []
    except Exception as exc:
        logger.debug("Bilibili search failed for %r: %s", kw, exc)
        return []

    out: list[dict[str, str]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        bvid = str(it.get("bvid") or "").strip()
        arcurl = str(it.get("arcurl") or "").strip()
        video_url = f"https://www.bilibili.com/video/{bvid}" if bvid else arcurl.replace("http://", "https://")
        if not is_pad_accessible_cn_url(video_url):
            continue
        title = _clean_text(str(it.get("title") or ""), max_len=60)
        if not title:
            continue
        author = _clean_text(str(it.get("author") or ""), max_len=16)
        duration = _clean_text(str(it.get("duration") or ""), max_len=10)
        meta_parts = [p for p in (author, duration) if p]
        thumb = _sanitize_thumb_url(str(it.get("pic") or ""))
        embed_url, _ = extract_video_embed_info(video_url)
        rec: dict[str, str] = {
            "title": title,
            "url": video_url,
            "site": "B站",
            "kind": "video",
            "meta": " · ".join(meta_parts),
            "region": "cn",
        }
        if thumb:
            rec["thumb"] = thumb
        if embed_url:
            rec["embed_url"] = embed_url
        out.append(rec)
        if len(out) >= limit:
            break
    return out


async def search_bilibili_articles(
    query: str,
    *,
    limit: int = 3,
    http_client: httpx.AsyncClient | None = None,
    timeout_s: float = 4.5,
) -> list[dict[str, str]]:
    """Query Bilibili's public column/article search API for domestic Chinese explainers."""
    kw = _extract_search_keyword(query)
    if not kw:
        return []
    url = (
        "https://api.bilibili.com/x/web-interface/search/type"
        f"?search_type=article&keyword={quote(kw)}&page=1&page_size={max(1, min(6, limit))}"
    )
    headers = _bilibili_headers()
    try:
        if http_client is not None:
            resp = await http_client.get(url, headers=headers, timeout=timeout_s)
        else:
            async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
                resp = await client.get(url, headers=headers)
        if resp.status_code != 200:
            return []
        data = resp.json()
        if not isinstance(data, dict) or data.get("code") != 0:
            return []
        items = (data.get("data") or {}).get("result") or []
    except Exception as exc:
        logger.debug("Bilibili article search failed for %r: %s", kw, exc)
        return []

    out: list[dict[str, str]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        cv_id = str(it.get("id") or "").strip()
        if not cv_id.isdigit():
            continue
        article_url = f"https://www.bilibili.com/read/cv{cv_id}"
        title = _clean_text(str(it.get("title") or ""), max_len=60)
        if not title:
            continue
        desc = _clean_text(str(it.get("desc") or ""), max_len=80)
        cat = _clean_text(str(it.get("category_name") or ""), max_len=12)
        out.append(
            {
                "title": title,
                "url": article_url,
                "site": "B站专栏",
                "kind": "article",
                "meta": cat or desc[:24],
                "snippet": desc,
                "region": "cn",
            }
        )
        if len(out) >= limit:
            break
    return out


async def search_so360_articles(
    query: str,
    *,
    limit: int = 4,
    http_client: httpx.AsyncClient | None = None,
    timeout_s: float = 5.0,
) -> list[dict[str, str]]:
    """Query 360 Search (so.com) and extract verified direct mainland CN article links."""
    kw = _extract_search_keyword(query)
    if not kw:
        return []
    url = f"https://www.so.com/s?q={quote(kw)}"
    try:
        if http_client is not None:
            resp = await http_client.get(url, headers=_HEADERS, timeout=timeout_s)
        else:
            async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
                resp = await client.get(url, headers=_HEADERS)
        if resp.status_code != 200 or not resp.text:
            return []
        body = resp.text
    except Exception as exc:
        logger.debug("360 CN search failed for %r: %s", kw, exc)
        return []

    out: list[dict[str, str]] = []
    blocks = re.findall(r'<li[^>]*class="[^"]*res-list[^"]*"[^>]*>(.*?)</li>', body, re.S)
    for block in blocks:
        h3_match = re.search(r"<h3[^>]*>(.*?)</h3>", block, re.S)
        url_match = re.search(r'data-mdurl="(https?://[^"]+)"', block)
        if not h3_match or not url_match:
            continue
        link = html.unescape(url_match.group(1)).strip()
        host = (urlparse(link).hostname or "").lower()
        if any(_host_matches(host, d) for d in ("so.com", "360.cn", "360kan.com")):
            continue
        if not is_pad_accessible_cn_url(link):
            continue
        title = _clean_text(h3_match.group(1), max_len=60)
        if not title or len(title) < 4:
            continue
        site, kind = infer_site_and_kind(link, default_kind="article")
        out.append(
            {
                "title": title,
                "url": link,
                "site": site,
                "kind": kind,
                "meta": "国内直连阅读",
                "region": "cn",
            }
        )
        if len(out) >= limit:
            break
    return out


def _build_site_shortcut_link(site_id: str, kw: str) -> dict[str, str] | None:
    meta_obj = RESOURCE_SITES_BY_ID.get(site_id)
    if not meta_obj:
        return None
    tpl = str(meta_obj.get("search_url") or "")
    if not tpl:
        return None
    url = tpl.format(q=quote(kw))
    label = str(meta_obj["label"])
    kind = str(meta_obj["kind"])
    region = str(meta_obj["region"])
    action = "相关视频" if kind == "video" else "相关内容"
    meta = "海外站点 · 需网络工具" if region == "overseas" else "国内直连"
    return {
        "title": f"在 {label} 查看「{kw[:22]}」{action}",
        "url": url,
        "site": label,
        "kind": kind,
        "meta": meta,
        "region": region,
    }


async def search_cn_knowledge_and_videos(
    query: str,
    *,
    include_web: bool = True,
    include_videos: bool = True,
    preferred_sites: list[str] | None = None,
    resource_sites: list[str] | None = None,
    allow_cn: bool = True,
    allow_overseas: bool = False,
    child_safe_only: bool = False,
    max_videos: int = 2,
    max_articles: int = 3,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Run resource search respecting domestic/overseas/child-safe and per-site checkbox policies."""
    kw = _extract_search_keyword(query)
    if not kw or (not allow_cn and not allow_overseas):
        return {"ok": False, "keyword": kw, "videos": [], "articles": [], "links": []}

    raw_sites = resource_sites if resource_sites is not None else preferred_sites
    if raw_sites is not None:
        selected = [s for s in (str(x).strip().lower() for x in raw_sites) if s in RESOURCE_SITES_BY_ID]
    else:
        selected = [
            s for s in VALID_ALL_RESOURCE_SITES
            if (RESOURCE_SITES_BY_ID[s]["region"] == "cn" and allow_cn)
            or (RESOURCE_SITES_BY_ID[s]["region"] == "overseas" and allow_overseas)
        ]

    # Enforce region & child-safe boundaries on selected sites
    effective_sites = [
        s
        for s in selected
        if (RESOURCE_SITES_BY_ID[s]["region"] == "cn" and allow_cn)
        or (RESOURCE_SITES_BY_ID[s]["region"] == "overseas" and allow_overseas)
    ]
    if child_safe_only:
        effective_sites = [s for s in effective_sites if RESOURCE_SITES_BY_ID[s].get("child_safe")]

    effective_set = set(effective_sites)
    search_kw = f"{kw} 科普" if (child_safe_only and "科普" not in kw and "儿童" not in kw and len(kw) <= 24) else kw

    videos_raw: list[dict[str, str]] = []
    so360_raw: list[dict[str, str]] = []
    articles_pool: list[dict[str, str]] = []

    if allow_cn:
        video_task = (
            search_bilibili_videos(search_kw, limit=max_videos, http_client=http_client)
            if (include_videos and "bilibili" in effective_set)
            else asyncio.sleep(0, result=[])
        )
        web_task = (
            search_so360_articles(search_kw, limit=max_articles + 2, http_client=http_client)
            if include_web
            else asyncio.sleep(0, result=[])
        )
        videos_raw, so360_raw = await asyncio.gather(video_task, web_task)
        articles_pool.extend(so360_raw or [])
        if include_web and "bilibili" in effective_set and len(articles_pool) < max_articles:
            bili_art_raw = await search_bilibili_articles(
                search_kw,
                limit=max_articles - len(articles_pool),
                http_client=http_client,
                timeout_s=2.5,
            )
            articles_pool.extend(bili_art_raw or [])

    videos = filter_card_links(
        list(videos_raw or []),
        max_items=max_videos,
        allow_cn=allow_cn,
        allow_overseas=allow_overseas,
        child_safe_only=child_safe_only,
        allowed_sites=effective_set if effective_set else None,
    )
    articles = filter_card_links(
        articles_pool,
        max_items=max_articles,
        allow_cn=allow_cn,
        allow_overseas=allow_overseas,
        child_safe_only=child_safe_only,
        allowed_sites=effective_set if effective_set else None,
    )

    # Graceful site shortcut fallbacks for checked domestic video/knowledge sites if live API yielded sparse results
    if allow_cn and include_videos and not videos:
        for sid in ("bilibili", "cctv", "xigua", "douyin"):
            if sid in effective_set:
                shortcut = _build_site_shortcut_link(sid, kw)
                if shortcut:
                    videos.append(shortcut)
                if len(videos) >= max_videos:
                    break
    if allow_cn and include_web and not articles:
        for sid in ("kepuchina", "baike", "zhihu"):
            if sid in effective_set:
                shortcut = _build_site_shortcut_link(sid, kw)
                if shortcut:
                    articles.append(shortcut)
                if len(articles) >= min(2, max_articles):
                    break

    # Optional overseas direct links ONLY when member explicitly enabled `allow_overseas=True`
    overseas_links: list[dict[str, str]] = []
    if allow_overseas:
        for sid in ("youtube", "wikipedia", "x"):
            if sid not in effective_set:
                continue
            kind = RESOURCE_SITES_BY_ID[sid]["kind"]
            if kind == "video" and not include_videos:
                continue
            if kind == "article" and not include_web:
                continue
            shortcut = _build_site_shortcut_link(sid, kw)
            if shortcut:
                overseas_links.append(shortcut)

    combined = filter_card_links(
        videos + articles + overseas_links,
        max_items=max_videos + max_articles + (2 if allow_overseas else 0),
        allow_cn=allow_cn,
        allow_overseas=allow_overseas,
        child_safe_only=child_safe_only,
        allowed_sites=effective_set if effective_set else None,
    )
    return {
        "ok": bool(combined),
        "keyword": kw,
        "videos": [x for x in combined if x.get("kind") == "video"],
        "articles": [x for x in combined if x.get("kind") != "video"],
        "links": combined,
    }
