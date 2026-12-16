"""
Безпечне завантаження сторінок для гілки фактів (захист від SSRF, CWE-918).

Адреси беруться з видачі пошуку, тобто їх обирає не користувач і не ми. Тому кожен перехід
(початковий і кожне переспрямування) перевіряється так:
  1. схема лише http/https, без логіна в адресі, порт лише 80/443;
  2. ім'я розв'язується в IP, і ВСІ отримані адреси мусять бути публічними (global);
  3. з'єднання йде саме на перевірену IP (а не на ім'я повторно) — це закриває DNS rebinding (CWE-367);
     для HTTPS SNI і перевірка сертифіката лишаються за ім'ям вузла;
  4. переспрямування обробляються вручну, не більше MAX_REDIRECTS;
  5. приймаються лише текстові типи вмісту; розмір обмежений після розпакування.
"""
import ipaddress
import socket
from urllib.parse import urljoin, urlsplit

MAX_REDIRECTS = 5
ALLOWED_PORTS = (80, 443)
ALLOWED_TYPES = ("text/", "application/xhtml+xml", "application/xml")


class UnsafeURL(ValueError):
    """Адресу відхилено політикою безпеки (не мережева помилка)."""


def _embedded_v4(ip):
    """IPv4, вбудована в IPv6 (mapped, 6to4, Teredo, NAT64): перевіряється як окрема адреса."""
    if ip.version != 6:
        return None
    if ip.ipv4_mapped:
        return ip.ipv4_mapped
    if ip.sixtofour:
        return ip.sixtofour
    if ip.teredo:
        return ip.teredo[1]
    if ip in ipaddress.ip_network("64:ff9b::/96"):
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return None


def is_public_ip(value: str) -> bool:
    try:
        ip = ipaddress.ip_address(value.split("%")[0])
    except ValueError:
        return False
    inner = _embedded_v4(ip)
    if inner is not None and not is_public_ip(str(inner)):
        return False
    return ip.is_global and not ip.is_multicast


def validate_url(url: str):
    """-> (scheme, host, port). Кидає UnsafeURL."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise UnsafeURL("некоректна адреса")
    if parts.scheme not in ("http", "https"):
        raise UnsafeURL(f"схема {parts.scheme or '—'} не дозволена")
    if not parts.hostname:
        raise UnsafeURL("в адресі немає вузла")
    if parts.username or parts.password:
        raise UnsafeURL("логін у адресі не дозволений")
    port = port or (443 if parts.scheme == "https" else 80)
    if port not in ALLOWED_PORTS:
        raise UnsafeURL(f"порт {port} не дозволений")
    return parts.scheme, parts.hostname, port


def resolve_public(host: str, port: int, resolver=socket.getaddrinfo) -> list:
    """Усі IP вузла; якщо хоч одна не публічна — відхилення (інакше rebinding між перевіркою й з'єднанням)."""
    try:
        infos = resolver(host, port, type=socket.SOCK_STREAM)
    except OSError as e:
        raise UnsafeURL(f"вузол не розв'язано ({type(e).__name__})")
    ips = list(dict.fromkeys(i[4][0] for i in infos))
    if not ips:
        raise UnsafeURL("вузол не розв'язано")
    bad = [ip for ip in ips if not is_public_ip(ip)]
    if bad:
        raise UnsafeURL(f"адреса веде у непублічну мережу ({bad[0]})")
    return ips


def _text_type(content_type: str) -> bool:
    ct = (content_type or "").split(";")[0].strip().lower()
    return ct.startswith(ALLOWED_TYPES)


def _requests_send(url, scheme, host, port, ip, headers, timeout, max_bytes, ca_bundle=None):
    """Один запит без автоматичних переспрямувань, з'єднання на перевірену IP.
    -> (status, headers, body_bytes, encoding)"""
    import requests
    from requests.adapters import HTTPAdapter

    class Pinned(HTTPAdapter):
        def init_poolmanager(self, connections, maxsize, block=False, **kw):
            if scheme == "https":
                kw.update(server_hostname=host, assert_hostname=host)
            super().init_poolmanager(connections, maxsize, block=block, **kw)

    parts = urlsplit(url)
    target_ip = f"[{ip}]" if ":" in ip else ip
    netloc = f"{target_ip}:{port}" if port not in (80, 443) else target_ip
    pinned_url = parts._replace(netloc=netloc).geturl()
    hdrs = dict(headers, Host=host if port in (80, 443) else f"{host}:{port}")
    with requests.Session() as s:
        s.trust_env = False  # без системних проксі: інакше перевірена IP не та, на яку йде з'єднання
        if ca_bundle:  # лише для тестів із власним сертифікатом
            s.verify = ca_bundle
        s.mount(f"{scheme}://", Pinned())
        r = s.get(pinned_url, headers=hdrs, timeout=timeout, stream=True, allow_redirects=False)
        try:
            if 300 <= r.status_code < 400:
                return r.status_code, r.headers, b"", r.encoding
            r.raise_for_status()
            if not _text_type(r.headers.get("Content-Type", "")):
                raise UnsafeURL(f"тип вмісту {r.headers.get('Content-Type', '—')} не дозволений")
            return r.status_code, r.headers, r.raw.read(max_bytes, decode_content=True), r.encoding
        finally:
            r.close()


def safe_fetch(url: str, headers=None, timeout=15, max_bytes=3_000_000, max_redirects=MAX_REDIRECTS,
               resolver=socket.getaddrinfo, send=_requests_send):
    """-> (кінцева_адреса, текст). Кидає UnsafeURL при порушенні політики."""
    headers = headers or {}
    current = url
    for _ in range(max_redirects + 1):
        scheme, host, port = validate_url(current)
        ip = resolve_public(host, port, resolver)[0]
        status, resp_headers, body, enc = send(current, scheme, host, port, ip, headers, timeout, max_bytes)
        if 300 <= status < 400:
            location = resp_headers.get("Location")
            if not location:
                raise UnsafeURL("переспрямування без Location")
            current = urljoin(current, location)
            continue
        return current, body.decode(enc or "utf-8", errors="replace")
    raise UnsafeURL(f"забагато переспрямувань (більше {max_redirects})")
