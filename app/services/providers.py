"""Bounded HTTP reads from configured public data providers."""
from __future__ import annotations

import json
import logging
import os
import ssl
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

import httpx


class ProviderError(Exception):
    """A data source was unavailable or returned an unusable payload."""


class ProviderRequestError(ProviderError):
    """A request failed before the provider returned usable data."""


_cache: OrderedDict[tuple, tuple[float, datetime, bytes]] = OrderedDict()
_cache_lock = threading.Lock()
_route_lock = threading.Lock()
_last_route_request: float | None = None
_MAX_BYTES = 2_000_000


def _redact_amap_key(record: logging.LogRecord) -> bool:
    # HTTPX includes the outbound URL in its INFO log, even when the key is a separate request parameter.
    if isinstance(record.args, tuple) and len(record.args) > 1:
        url = record.args[1]
        if isinstance(url, httpx.URL) and url.host == "restapi.amap.com" and "key" in url.params:
            record.args = (record.args[0], url.copy_set_param("key", "REDACTED"), *record.args[2:])
    return True


logging.getLogger("httpx").addFilter(_redact_amap_key)


def fetch(url: str, params: dict, *, ttl: int, routing_demo: bool = False) -> tuple[bytes, datetime]:
    key = (url, tuple(sorted(params.items())))
    with _cache_lock:
        entry = _cache.get(key)
        if entry and entry[0] > time.monotonic():
            _cache.move_to_end(key)
            return entry[2], entry[1]
        _cache.pop(key, None)

    def request() -> bytes:
        headers = {"User-Agent": "CabinPilot/1.0 (local seat-assistant demo)", "Accept-Language": "zh-CN,en;q=0.7"}
        endpoint = urlsplit(url)
        host = endpoint.hostname or "外部服务"
        proxy = (os.getenv("CABINPILOT_SERVICES_PROXY") or "").strip() or None
        if not proxy and endpoint.hostname and not proxy_bypass(endpoint.hostname):
            proxy = getproxies().get(endpoint.scheme)
        ca_file, ca_dir = os.getenv("SSL_CERT_FILE"), os.getenv("SSL_CERT_DIR")
        try:
            verify = ssl.create_default_context(cafile=ca_file or None, capath=ca_dir or None) if ca_file or ca_dir else True
            with httpx.Client(timeout=7, trust_env=False, proxy=proxy, verify=verify) as client:
                with client.stream("GET", url, params=params, headers=headers) as response:
                    response.raise_for_status()
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        body.extend(chunk)
                        if len(body) > _MAX_BYTES:
                            raise ProviderError("上游响应过大")
                    return bytes(body)
        except httpx.HTTPStatusError as exc:
            raise ProviderRequestError(f"{host} 返回 HTTP {exc.response.status_code}") from exc
        except httpx.ProxyError as exc:
            raise ProviderRequestError(f"访问 {host} 时代理连接失败，请检查地图代理地址和端口") from exc
        except httpx.TimeoutException as exc:
            raise ProviderRequestError(f"连接 {host} 超时，请检查网络或地图代理") from exc
        except httpx.ConnectError as exc:
            reason = "HTTPS 证书验证失败" if "CERTIFICATE_VERIFY_FAILED" in str(exc) else "连接失败，请检查网络或地图代理"
            raise ProviderRequestError(f"{host} {reason}") from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"{host} 请求中断") from exc
        except (ImportError, OSError, ValueError) as exc:
            raise ProviderRequestError(f"访问 {host} 的代理或证书配置不可用") from exc

    if routing_demo:
        global _last_route_request
        with _route_lock:
            if _last_route_request is not None:
                time.sleep(max(0, 1.05 - (time.monotonic() - _last_route_request)))
            _last_route_request = time.monotonic()
            payload = request()
    else:
        payload = request()

    fetched_at = datetime.now(timezone.utc)
    with _cache_lock:
        _cache[key] = (time.monotonic() + ttl, fetched_at, payload)
        _cache.move_to_end(key)
        while len(_cache) > 128:
            _cache.popitem(last=False)
    return payload, fetched_at


def fetch_json(url: str, params: dict, *, ttl: int, routing_demo: bool = False) -> tuple[dict, datetime]:
    payload, fetched_at = fetch(url, params, ttl=ttl, routing_demo=routing_demo)
    try:
        parsed = json.loads(payload)
    except (UnicodeError, ValueError) as exc:
        raise ProviderRequestError(f"{urlsplit(url).hostname} 响应格式异常") from exc
    if not isinstance(parsed, dict):
        raise ProviderRequestError(f"{urlsplit(url).hostname} 响应格式异常")
    return parsed, fetched_at
