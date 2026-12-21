"""Domestic CN web & video search helper for Pad-accessible recommendations.

Design goals:
- Strictly targets mainland-China-accessible video & knowledge platforms (Bilibili, CCTV,
  Zhihu, Baidu Baike, Kepu China, Xigua, Douyin, etc.).
- Hard-blocks overseas domains that cannot open directly on a home Pad without VPN
  (YouTube, X/Twitter, Instagram, TikTok, Reddit, Google, Wikipedia, Facebook, etc.).
- Uses only lightweight read-only public endpoints with short timeouts and graceful fallback.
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

VALID_CN_VIDEO_SITES = ("bilibili", "cctv", "zhihu", "xigua", "douyin")

# Overseas or Pad-inaccessible domains that must NEVER be recommended on the home Pad.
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

SITE_LABELS: list[tuple[str, str, str]] = [
    ("bilibili.com", "B站", "video"),
    ("b23.tv", "B站", "video"),
    ("ixigua.com", "西瓜视频", "video"),
    ("douyin.com", "抖音", "video"),
    ("cctv.com", "央视网", "video"),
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


def is_pad_accessible_cn_url(url: str) -> bool:
    """Return True iff `url` is a valid http(s) URL outside the blocked overseas domain list."""
    raw = (url or "").strip()
    if not raw:
        return False
    try:
        parsed = urlparse(raw)
    except Exception:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    host = parsed.netloc.lower().split(":", 1)[0]
    for blocked in BLOCKED_OVERSEAS_DOMAINS:
        if host == blocked or host.endswith("." + blocked):
            return False
    return True


def infer_site_and_kind(url: str, default_kind: str = "article") -> tuple[str, str]:
    try:
        host = urlparse(url).netloc.lower().split(":", 1)[0]
    except Exception:
        return "网页", default_kind
    for suffix, label, kind in SITE_LABELS:
        if host == suffix or host.endswith("." + suffix):
            return label, kind
    return host.replace("www.", "")[:24] or "网页", default_kind


def filter_card_links(raw_links: Any, *, max_items: int = 5) -> list[dict[str, str]]:
    """Sanitize and deduplicate card links, strictly blocking YouTube/X/overseas domains."""
    if not isinstance(raw_links, list):
        return []
    out: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for item in raw_links:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not is_pad_accessible_cn_url(url) or url in seen_urls:
            continue
        title = _clean_text(str(item.get("title") or ""), max_len=64)
        if not title:
            continue
        inferred_site, inferred_kind = infer_site_and_kind(url)
        site = _clean_text(str(item.get("site") or inferred_site), max_len=20) or inferred_site
        kind = str(item.get("kind") or inferred_kind).strip().lower()
        if kind not in ("video", "article"):
            kind = inferred_kind
        meta = _clean_text(str(item.get("meta") or ""), max_len=36)
        out.append({"title": title, "url": url, "site": site, "kind": kind, "meta": meta})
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
    # Take first meaningful clause if user asked a multi-sentence question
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
        out.append(
            {
                "title": title,
                "url": video_url,
                "site": "B站",
                "kind": "video",
                "meta": " · ".join(meta_parts),
            }
        )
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
        # Skip 360 internal wrapper pages; keep real destination sites
        if any(host == d or host.endswith("." + d) for d in ("so.com", "360.cn", "360kan.com")):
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
            }
        )
        if len(out) >= limit:
            break
    return out


async def search_cn_knowledge_and_videos(
    query: str,
    *,
    include_web: bool = True,
    include_videos: bool = True,
    preferred_sites: list[str] | None = None,
    max_videos: int = 2,
    max_articles: int = 3,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Run domestic CN video + web search in parallel and return verified Pad-accessible items."""
    kw = _extract_search_keyword(query)
    if not kw:
        return {"ok": False, "keyword": "", "videos": [], "articles": [], "links": []}

    sites = set(preferred_sites or VALID_CN_VIDEO_SITES)
    # Run Bilibili video API and 360 CN web search in parallel (avoid hitting Bilibili's
    # /search/type twice simultaneously, which can trigger Bilibili's concurrent 412 guard).
    video_task = (
        search_bilibili_videos(kw, limit=max_videos, http_client=http_client)
        if (include_videos and ("bilibili" in sites or not sites))
        else asyncio.sleep(0, result=[])
    )
    web_task = (
        search_so360_articles(kw, limit=max_articles, http_client=http_client)
        if include_web
        else asyncio.sleep(0, result=[])
    )

    videos_raw, so360_raw = await asyncio.gather(video_task, web_task)
    videos = list(videos_raw or [])[:max_videos]
    articles_pool = list(so360_raw or [])
    if include_web and len(articles_pool) < max_articles:
        bili_art_raw = await search_bilibili_articles(
            kw,
            limit=max_articles - len(articles_pool),
            http_client=http_client,
            timeout_s=2.5,
        )
        articles_pool.extend(bili_art_raw or [])
    articles = filter_card_links(articles_pool, max_items=max_articles)

    # Graceful domestic search link fallback if live video API was temporarily rate-limited
    if include_videos and not videos:
        videos.append(
            {
                "title": f"在 B站 搜索「{kw[:24]}」相关视频",
                "url": f"https://search.bilibili.com/all?keyword={quote(kw)}",
                "site": "B站搜索",
                "kind": "video",
                "meta": "国内直连可播放",
            }
        )

    combined = filter_card_links(videos + articles, max_items=max_videos + max_articles)
    return {
        "ok": bool(combined),
        "keyword": kw,
        "videos": videos,
        "articles": articles,
        "links": combined,
    }
