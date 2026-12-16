"""
Тести захисту від SSRF без мережі: схеми, приватні/локальні адреси, rebinding, переспрямування, типи вмісту.
Запуск:  python3 test_safe_fetch.py
"""
import os
import socket
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safe_fetch as sf  # noqa: E402
import fact_route as fr  # noqa: E402

FAILS = []


def expect(name, cond, detail=""):
    print(("   ✓ " if cond else "   ✗ ") + name + (f"   [{detail}]" if detail else ""))
    if not cond:
        FAILS.append(name)


def raises(fn):
    try:
        fn()
    except sf.UnsafeURL as e:
        return str(e)
    return None


def resolver_for(table):
    """Підставний getaddrinfo: ім'я -> список IP (або список списків — різні відповіді на кожен виклик)."""
    calls = {}

    def r(host, port, type=0):
        ips = table.get(host)
        if ips is None:
            try:  # IP-літерал розв'язується сам у себе
                socket.inet_pton(socket.AF_INET6 if ":" in host else socket.AF_INET, host)
                ips = [host]
            except OSError:
                raise socket.gaierror("не знайдено")
        if ips and isinstance(ips[0], list):
            n = calls.get(host, 0)
            calls[host] = n + 1
            ips = ips[min(n, len(ips) - 1)]
        return [(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))
                for ip in ips]
    return r


def _ssl_fails(fn):
    import requests
    try:
        fn()
    except requests.exceptions.SSLError:
        return True
    return False


print("S1. Які IP вважаються публічними")
for ip in ("127.0.0.1", "10.0.0.5", "172.16.3.1", "192.168.1.1", "169.254.169.254", "100.64.0.1", "0.0.0.0",
           "224.0.0.1", "::1", "fe80::1", "fc00::1", "fd00:ec2::254", "::ffff:127.0.0.1", "::ffff:169.254.169.254",
           "2002:7f00:0001::", "64:ff9b::7f00:1", "не-ip"):
    expect(f"{ip} відхиляється", not sf.is_public_ip(ip))
for ip in ("8.8.8.8", "93.184.216.34", "2606:4700:4700::1111"):
    expect(f"{ip} дозволений", sf.is_public_ip(ip))

print("S2. Схема, порт, логін")
for u, part in (("file:///etc/passwd", "схема"), ("ftp://example.com/x", "схема"), ("gopher://example.com", "схема"),
                ("http://user:pw@example.com/", "логін"), ("http://example.com:8080/", "порт"),
                ("http://example.com:22/", "порт"), ("http:///x", "вузла"), ("http://[::1/", "некоректна")):
    msg = raises(lambda u=u: sf.validate_url(u))
    expect(f"{u} відхилено", msg is not None and part in msg, str(msg))
expect("http/https на 80/443 проходять", sf.validate_url("https://example.com/a") == ("https", "example.com", 443)
       and sf.validate_url("http://example.com:80/") == ("http", "example.com", 80))

print("S3. Адреси-літерали та імена, що веду́ть у внутрішню мережу")
res = resolver_for({"evil.test": ["127.0.0.1"], "meta.test": ["169.254.169.254"], "mixed.test": ["8.8.8.8", "10.0.0.1"],
                    "ok.test": ["93.184.216.34"]})
for u in ("http://127.0.0.1/", "http://169.254.169.254/latest/meta-data/", "http://[::1]/", "http://evil.test/",
          "http://meta.test/", "http://mixed.test/", "http://0x7f.1/", "http://2130706433/", "http://localhost/"):
    def call(u=u):
        return sf.safe_fetch(u, resolver=res, send=lambda *a: (_ for _ in ()).throw(AssertionError("мережа")))
    msg = None
    try:
        call()
    except sf.UnsafeURL as e:
        msg = str(e)
    except socket.gaierror:
        msg = "gaierror"
    expect(f"{u} не доходить до мережі", msg is not None, str(msg))

print("S4. Переспрямування: на приватну адресу, ланцюжок, ліміт")
pages = {}


def send_factory(routes, seen=None):
    def send(url, scheme, host, port, ip, headers, timeout, max_bytes):
        if seen is not None:
            seen.append((url, ip))
        status, loc, body = routes[url]
        h = {"Location": loc} if loc else {}
        return status, h, body, "utf-8"
    return send


seen = []
routes = {"http://ok.test/a": (302, "http://evil.test/secret", b""), "http://evil.test/secret": (200, None, b"x")}
msg = raises(lambda: sf.safe_fetch("http://ok.test/a", resolver=res, send=send_factory(routes, seen)))
expect("переспрямування на 127.0.0.1 відхилено, друга сторінка не запитана",
       msg is not None and "непублічну" in msg and len(seen) == 1, str(msg))

routes = {"http://ok.test/a": (301, "/b", b""), "http://ok.test/b": (200, None, "привіт".encode())}
seen = []
final, body = sf.safe_fetch("http://ok.test/a", resolver=res, send=send_factory(routes, seen))
expect("відносне переспрямування виконано, з'єднання йде на перевірену IP",
       final == "http://ok.test/b" and body == "привіт" and [ip for _, ip in seen] == ["93.184.216.34"] * 2, str(seen))

routes = {"http://ok.test/a": (302, "file:///etc/passwd", b"")}
msg = raises(lambda: sf.safe_fetch("http://ok.test/a", resolver=res, send=send_factory(routes)))
expect("переспрямування на file:// відхилено", msg is not None and "схема" in msg, str(msg))

routes = {f"http://ok.test/{i}": (302, f"/{i + 1}", b"") for i in range(20)}
msg = raises(lambda: sf.safe_fetch("http://ok.test/0", resolver=res, send=send_factory(routes), max_redirects=3))
expect("забагато переспрямувань", msg is not None and "забагато" in msg, str(msg))

routes = {"http://ok.test/a": (302, None, b"")}
expect("переспрямування без Location", raises(lambda: sf.safe_fetch("http://ok.test/a", resolver=res,
                                                                    send=send_factory(routes))) is not None)

print("S5. DNS rebinding: друга відповідь DNS не використовується")
rebind = resolver_for({"rebind.test": [["93.184.216.34"], ["127.0.0.1"]]})
seen = []
routes = {"http://rebind.test/": (200, None, b"ok")}
sf.safe_fetch("http://rebind.test/", resolver=rebind, send=send_factory(routes, seen))
expect("з'єднання на IP з першої (перевіреної) відповіді", seen == [("http://rebind.test/", "93.184.216.34")], str(seen))

print("S6. Типи вмісту та помилка в тексті для користувача")
expect("text/html і application/xhtml+xml дозволені", sf._text_type("text/html; charset=utf-8")
       and sf._text_type("application/xhtml+xml"))
expect("pdf, зображення, бінарні відхиляються", not any(sf._text_type(t) for t in
       ("application/pdf", "image/png", "application/octet-stream", "")))
reason = fr.fetch_error_reason(sf.UnsafeURL("адреса веде у непублічну мережу (127.0.0.1)"))
expect("причина для користувача згадує політику безпеки", "політикою безпеки" in reason, reason)

print("S7. Справжній резолвер ОС: локальні форми запису адреси")
for u in ("http://localhost/", "http://0x7f.1/", "http://2130706433/", "http://017700000001/", "http://127.1/"):
    msg = raises(lambda u=u: sf.safe_fetch(u, send=lambda *a: (_ for _ in ()).throw(AssertionError("мережа"))))
    expect(f"{u} відхилено", msg is not None, str(msg))

print("S8. Справжній HTTP-шлях (локальний сервер, перевірку IP обходимо лише тут)")
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


class QuietServer(HTTPServer):
    def handle_error(self, request, client_address):  # обрив рукостискання клієнтом у тесті — очікуваний
        pass


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        H.last_host = self.headers.get("Host")
        if self.path == "/redir":
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/")
            self.end_headers()
        elif self.path == "/pdf":
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.end_headers()
            self.wfile.write(b"%PDF")
        else:
            body = ("<p>" + "а" * 100 + "</p>").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)


srv = QuietServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
port = srv.server_address[1]
st, hd, body, enc = sf._requests_send(f"http://site.test:{port}/x", "http", "site.test", port, "127.0.0.1",
                                      {"User-Agent": "t"}, 5, 50)
expect("запит іде на закріплену IP, Host = ім'я вузла", st == 200 and H.last_host == f"site.test:{port}", str(H.last_host))
expect("ліміт розміру діє", len(body) == 50, str(len(body)))
st, hd, body, enc = sf._requests_send(f"http://site.test:{port}/redir", "http", "site.test", port, "127.0.0.1", {}, 5, 50)
expect("переспрямування не виконується автоматично", st == 302 and hd["Location"].startswith("http://169.254"))
expect("PDF відхилено за типом вмісту", raises(lambda: sf._requests_send(
    f"http://site.test:{port}/pdf", "http", "site.test", port, "127.0.0.1", {}, 5, 50)) is not None)
srv.shutdown()

print("S9. HTTPS: з'єднання на IP, але сертифікат перевіряється за ім'ям вузла (потрібен openssl)")
import shutil
import ssl
import subprocess
import tempfile
if shutil.which("openssl"):
    d = tempfile.mkdtemp()
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", d + "/k.pem", "-out",
                    d + "/c.pem", "-days", "2", "-subj", "/CN=site.test", "-addext", "subjectAltName=DNS:site.test"],
                   check=True, capture_output=True)
    tls = QuietServer(("127.0.0.1", 0), H)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(d + "/c.pem", d + "/k.pem")
    tls.socket = ctx.wrap_socket(tls.socket, server_side=True)
    threading.Thread(target=tls.serve_forever, daemon=True).start()
    tport = tls.server_address[1]
    ok = sf._requests_send(f"https://site.test:{tport}/x", "https", "site.test", tport, "127.0.0.1", {}, 5, 100,
                           ca_bundle=d + "/c.pem")
    expect("ім'я збігається з сертифікатом — відповідь отримано", ok[0] == 200)
    expect("чуже ім'я при тій самій IP відхиляється (SSLError)", _ssl_fails(
        lambda: sf._requests_send(f"https://other.test:{tport}/x", "https", "other.test", tport, "127.0.0.1", {}, 5,
                                  100, ca_bundle=d + "/c.pem")))
    tls.shutdown()
else:
    print("   (openssl немає — пропущено)")

print()
print("Підсумок: " + ("усе пройдено" if not FAILS else f"ПРОВАЛЕНО {len(FAILS)}: " + "; ".join(FAILS)))
sys.exit(1 if FAILS else 0)
