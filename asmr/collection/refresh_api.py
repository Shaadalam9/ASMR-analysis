"""Re-retrieve the metadata of known videos through the official YouTube Data API only.

Usage::

    python -m asmr.collection.refresh_api --ids <snapshot.json or ids.txt> --out <folder> [--until 2026-08-31]

The script reads a list of video identifiers, requests their metadata with ``videos.list`` and the channel
statistics with ``channels.list`` (batches of 50, one quota unit per request), and writes ``asmr_results.json``
in the format the analysis reads, plus ``refresh_report.json``. It does not search, scrape or download anything,
and it uses one API key (one API project): it stops when that key's daily quota is used up instead of switching
keys. Records are kept when the title contains the query term, the duration is at least 59 seconds and the
upload date lies inside the study window. Every record carries the time it was retrieved and the source of its
language label.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from langdetect import DetectorFactory, detect

import common
from custom_logger import CustomLogger
from logmod import logs

logger = CustomLogger(__name__)
DetectorFactory.seed = 0

BATCH = 50
MIN_DURATION_S = 59
ISO_DURATION = re.compile(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?$")


def parse_iso_duration(value: Optional[str]) -> Optional[int]:
    """Convert an ISO 8601 duration such as ``PT1H2M3S`` to seconds."""
    if not value:
        return None
    match = ISO_DURATION.match(value)
    if not match:
        return None
    days, hours, minutes, seconds = (int(x) if x else 0 for x in match.groups())
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def to_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def detect_language(text: str) -> Optional[str]:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return detect(text)
    except Exception:  # noqa: BLE001 - langdetect raises on text without features
        return None


def read_ids(path: str) -> List[str]:
    """Read video identifiers from a snapshot JSON (its keys) or a text file (one per line)."""
    with open(path, encoding="utf-8") as handle:
        if path.endswith(".json"):
            return sorted(json.load(handle))
        return sorted({line.strip() for line in handle if line.strip()})


def chunks(items: List[str], size: int) -> Iterable[List[str]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


class QuotaExhausted(RuntimeError):
    pass


def _is_quota_error(exc: HttpError) -> bool:
    text = str(exc)
    return getattr(exc.resp, "status", None) in (403, 429) and any(
        t in text for t in ("quotaExceeded", "dailyLimitExceeded", "rateLimitExceeded", "Quota exceeded"))


def call(request_factory, retries: int = 4) -> Dict[str, Any]:
    """Execute an API request with a few retries on transient errors; stop on quota errors."""
    for attempt in range(retries):
        try:
            return request_factory().execute()
        except HttpError as exc:
            if _is_quota_error(exc):
                raise QuotaExhausted(str(exc)) from exc
            if getattr(exc.resp, "status", None) in (500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise
    return {}


def video_record(item: Dict[str, Any], retrieved_at: str) -> Dict[str, Any]:
    snippet = item.get("snippet", {})
    stats = item.get("statistics", {})
    details = item.get("contentDetails", {})
    title = snippet.get("title") or ""
    description = snippet.get("description") or ""
    language, source = snippet.get("defaultAudioLanguage"), "api:defaultAudioLanguage"
    if not language:
        language, source = snippet.get("defaultLanguage"), "api:defaultLanguage"
    if not language:
        language = detect_language(f"{title} {description}")
        source = "langdetect:title_description" if language else None
    return {
        "title": title,
        "duration": parse_iso_duration(details.get("duration")),
        "channelId": snippet.get("channelId"),
        "author": snippet.get("channelTitle"),
        "views": to_int(stats.get("viewCount")),
        "likes": to_int(stats.get("likeCount")),  # absent when the channel hides likes
        "description": description,
        "uploadDate": snippet.get("publishedAt"),
        "language": language,
        "languageSource": source,
        "metadataCollectedAt": retrieved_at,
        "channel_average_views": None,
        "source": "youtube-data-api-v3:videos.list",
    }


def refresh(ids: List[str], api_key: str, query: str, start: str, until: str) -> tuple[Dict[str, Any], Dict[str, Any]]:
    youtube = build("youtube", "v3", developerKey=api_key, cache_discovery=False)
    records: Dict[str, Dict[str, Any]] = {}
    units = 0
    started = datetime.now(timezone.utc).isoformat()
    for batch in chunks(ids, BATCH):
        response = call(lambda: youtube.videos().list(
            part="snippet,contentDetails,statistics", id=",".join(batch), maxResults=BATCH))
        units += 1
        now = datetime.now(timezone.utc).isoformat()
        for item in response.get("items", []):
            records[item["id"]] = video_record(item, now)
        if units % 200 == 0:
            logger.info("videos.list: {} requests, {} records", units, len(records))

    channel_ids = sorted({r["channelId"] for r in records.values() if r.get("channelId")})
    channel_avg: Dict[str, Optional[float]] = {}
    for batch in chunks(channel_ids, BATCH):
        response = call(lambda: youtube.channels().list(part="statistics", id=",".join(batch), maxResults=BATCH))
        units += 1
        for item in response.get("items", []):
            stats = item.get("statistics", {})
            views, videos = to_int(stats.get("viewCount")), to_int(stats.get("videoCount"))
            channel_avg[item["id"]] = (views / videos) if views is not None and videos else None
    for record in records.values():
        record["channel_average_views"] = channel_avg.get(record.get("channelId"))

    returned = len(records)
    kept: Dict[str, Dict[str, Any]] = {}
    dropped = {"title_without_query": 0, "shorter_than_59s_or_unknown": 0, "outside_window": 0}
    for video_id, record in records.items():
        if query.lower() not in (record["title"] or "").lower():
            dropped["title_without_query"] += 1
        elif not record["duration"] or record["duration"] < MIN_DURATION_S:
            dropped["shorter_than_59s_or_unknown"] += 1
        elif not record["uploadDate"] or not (start <= record["uploadDate"][:10] <= until):
            dropped["outside_window"] += 1
        else:
            kept[video_id] = record
    report = {
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "ids_requested": len(ids),
        "ids_returned_by_api": returned,
        "ids_not_returned (deleted, private or unavailable)": len(ids) - returned,
        "dropped": dropped,
        "kept": len(kept),
        "channels": len(channel_ids),
        "api_requests (quota units)": units,
        "window": [start, until],
        "query": query,
        "method": "YouTube Data API v3 videos.list (snippet, contentDetails, statistics) and channels.list "
                  "(statistics); one API key; no search, scraping or downloads",
    }
    return kept, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ids", required=True, help="snapshot JSON (keys are used) or text file of video ids")
    parser.add_argument("--out", required=True, help="output folder for asmr_results.json and refresh_report.json")
    parser.add_argument("--start", default="2008-01-01", help="first upload date kept (YYYY-MM-DD)")
    parser.add_argument("--until", default="2026-08-31", help="last upload date kept (YYYY-MM-DD)")
    parser.add_argument("--key-index", type=int, default=0, help="which key of secret 'google-api-keys' to use")
    args = parser.parse_args()

    logs(show_level=common.get_configs("logger_level"), show_color=True)
    keys = common.get_secrets("google-api-keys")
    keys = [keys] if isinstance(keys, str) else list(keys)
    api_key = os.environ.get("YOUTUBE_API_KEY") or keys[args.key_index]
    ids = read_ids(args.ids)
    logger.info("Refreshing {} video ids through the YouTube Data API (one key)", len(ids))
    try:
        kept, report = refresh(ids, api_key, common.get_configs("query"), args.start, args.until)
    except QuotaExhausted as exc:
        raise SystemExit(f"Daily quota of this key used up; nothing written. Run again tomorrow. ({exc})")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "asmr_results.json"), "w", encoding="utf-8") as handle:
        json.dump(kept, handle, ensure_ascii=False)
    with open(os.path.join(args.out, "refresh_report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    logger.info("Kept {} of {} videos; report in {}", len(kept), len(ids), args.out)


if __name__ == "__main__":
    main()
