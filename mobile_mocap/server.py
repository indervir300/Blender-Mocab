"""Tiny threaded HTTPS + WebSocket server (standard library only).

* GET  /          -> the phone tracker page (web/index.html)
* GET  /<asset>   -> whitelisted static assets from web/ (app.js, app.css, pack.js, worker.js), gzip + cached
* GET  /ws        -> WebSocket; the phone streams one JSON message per video frame
* POST /frame     -> fallback transport if WebSockets are blocked (same JSON)
* GET  /status    -> JSON status

Incoming messages are parsed on the network threads and pushed into a FrameBus.
Blender's main thread drains the bus from a timer, so no bpy calls happen here.
"""

import base64
import collections
import gzip
import hashlib
import json
import os
import socket
import ssl
import struct
import threading
import time

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

# Only these files are ever served (no path traversal possible).
STATIC_FILES = {
    "index.html": "text/html; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "app.css": "text/css; charset=utf-8",
    "pack.js": "text/javascript; charset=utf-8",
    "worker.js": "text/javascript; charset=utf-8",
}
_STATIC_CACHE = {}       # name -> (mtime, raw bytes, gzip bytes)


def _load_static(name):
    path = os.path.join(WEB_DIR, name)
    mtime = os.path.getmtime(path)
    ent = _STATIC_CACHE.get(name)
    if ent is None or ent[0] != mtime:
        with open(path, "rb") as f:
            raw = f.read()
        ent = (mtime, raw, gzip.compress(raw, 6))
        _STATIC_CACHE[name] = ent
    return ent


class FrameBus:
    """Thread-safe queue from network threads to Blender's main thread."""

    def __init__(self, maxlen=4000):
        self._q = collections.deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self.status = {"type": "status"}     # written by Blender, sent to phones
        self.received = 0
        self.last_rx = 0.0
        self.clients = {}                    # id -> description
        self.last_error = ""
        self._rate_t = time.time()
        self._rate_n = 0
        self.rate = 0.0

    def push(self, msg):
        with self._lock:
            self._q.append(msg)
            self.received += 1
            self._rate_n += 1
            now = time.time()
            self.last_rx = now
            if now - self._rate_t >= 1.0:
                self.rate = self._rate_n / (now - self._rate_t)
                self._rate_n = 0
                self._rate_t = now

    def drain(self):
        with self._lock:
            out = list(self._q)
            self._q.clear()
        return out

    def live_rate(self):
        if time.time() - self.last_rx > 1.5:
            return 0.0
        return self.rate


def local_ips():
    ips = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))        # no packet is sent; picks the LAN interface
        ips.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    ips = [ip for ip in ips if not ip.startswith("127.")]
    return ips or ["127.0.0.1"]


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("closed")
        buf.extend(chunk)
    return bytes(buf)


class MocapServer:
    def __init__(self, bus, port=8765, use_https=True, cert=None, key=None):
        self.bus = bus
        self.port = port
        self.use_https = use_https
        self.ctx = None
        if use_https:
            self.ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            self.ctx.load_cert_chain(cert, key)
        self._sock = None
        self._thread = None
        self._running = False
        self._conns = set()
        self._lock = threading.Lock()
        self._next_id = 1
        self.error = ""

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", self.port))
        s.listen(16)
        s.settimeout(0.5)
        self._sock = s
        self._running = True
        self._thread = threading.Thread(target=self._accept_loop, name="MocapServer", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        try:
            self._sock.close()
        except Exception:
            pass
        with self._lock:
            conns = list(self._conns)
        for c in conns:
            try:
                c.close()
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=2.0)

    @property
    def running(self):
        return self._running

    def _accept_loop(self):
        while self._running:
            try:
                conn, addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)   # no Nagle delay on tiny frames
            except OSError:
                pass
            threading.Thread(target=self._handle, args=(conn, addr), daemon=True).start()

    # ------------------------------------------------------------------ connection
    def _handle(self, raw, addr):
        conn = raw
        cid = None
        try:
            raw.settimeout(10)
            first = raw.recv(1, socket.MSG_PEEK)
            if not first:
                return
            is_tls = first[0] == 0x16
            if self.use_https and is_tls:
                conn = self.ctx.wrap_socket(raw, server_side=True)
            elif self.use_https and not is_tls:
                # someone typed http:// -> send them to https://
                req = self._read_request(raw)
                host = (req or {}).get("headers", {}).get("host", "") if req else ""
                host = host.split(":")[0] or "localhost"
                self._send_http(raw, 301, b"", "text/plain",
                                extra="Location: https://%s:%d/\r\n" % (host, self.port))
                return
            with self._lock:
                self._conns.add(conn)
            while self._running:
                req = self._read_request(conn)
                if req is None:
                    return
                path = req["path"].split("?")[0]
                hdr = req["headers"]
                if hdr.get("upgrade", "").lower() == "websocket":
                    cid = self._register_client(addr, hdr)
                    self._websocket(conn, hdr, cid)
                    return
                name = path.lstrip("/") or "index.html"
                if req["method"] == "GET" and name in STATIC_FILES:
                    self._serve_file(conn, name, hdr)
                elif req["method"] == "GET" and path == "/status":
                    self._send_http(conn, 200, json.dumps(self.bus.status).encode(), "application/json")
                elif req["method"] == "POST" and path == "/frame":
                    if cid is None:
                        cid = self._register_client(addr, hdr, "http")
                    self._accept_message(req["body"])
                    self._send_http(conn, 200, json.dumps(self.bus.status).encode(), "application/json")
                elif req["method"] == "GET" and path == "/favicon.ico":
                    self._send_http(conn, 204, b"", "image/x-icon")
                else:
                    self._send_http(conn, 404, b"not found", "text/plain")
                if hdr.get("connection", "").lower() == "close":
                    return
        except (ConnectionError, socket.timeout, ssl.SSLError, OSError):
            pass
        except Exception as ex:   # never let a bad packet kill the server
            self.error = repr(ex)
        finally:
            if cid is not None:
                with self.bus._lock:
                    self.bus.clients.pop(cid, None)
            with self._lock:
                self._conns.discard(conn)
            try:
                conn.close()
            except Exception:
                pass

    def _register_client(self, addr, hdr, kind="ws"):
        with self._lock:
            cid = self._next_id
            self._next_id += 1
        ua = hdr.get("user-agent", "")
        dev = "phone" if ("Mobile" in ua or "Android" in ua or "iPhone" in ua) else "browser"
        with self.bus._lock:
            self.bus.clients[cid] = "%s %s (%s)" % (addr[0], dev, kind)
        return cid

    def _read_request(self, conn):
        data = bytearray()
        while b"\r\n\r\n" not in data:
            chunk = conn.recv(4096)
            if not chunk:
                return None
            data.extend(chunk)
            if len(data) > 65536:
                return None
        head, _, rest = bytes(data).partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        parts = lines[0].split(" ")
        if len(parts) < 2:
            return None
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        length = int(headers.get("content-length", "0") or 0)
        body = bytearray(rest)
        while len(body) < length:
            chunk = conn.recv(min(65536, length - len(body)))
            if not chunk:
                return None
            body.extend(chunk)
        return {"method": parts[0].upper(), "path": parts[1], "headers": headers, "body": bytes(body[:length])}

    def _send_http(self, conn, code, body, ctype, extra=""):
        reason = {200: "OK", 204: "No Content", 301: "Moved Permanently", 404: "Not Found", 304: "Not Modified"}.get(code, "OK")
        head = ("HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %d\r\nCache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n%s\r\n") % (code, reason, ctype, len(body), extra)
        conn.sendall(head.encode("latin-1") + body)

    def _serve_file(self, conn, name, hdr):
        try:
            mtime, raw, gz = _load_static(name)
        except OSError:
            self._send_http(conn, 404, b"not found", "text/plain")
            return
        ctype = STATIC_FILES[name]
        etag = '"%x-%x"' % (int(mtime), len(raw))
        if hdr.get("if-none-match", "") == etag:
            self._send_http(conn, 304, b"", ctype, extra="ETag: %s\r\n" % etag)
            return
        extra = "ETag: %s\r\nVary: Accept-Encoding\r\n" % etag
        if "gzip" in hdr.get("accept-encoding", "") and len(gz) < len(raw):
            self._send_http(conn, 200, gz, ctype, extra=extra + "Content-Encoding: gzip\r\n")
        else:
            self._send_http(conn, 200, raw, ctype, extra=extra)

    def _accept_message(self, payload):
        try:
            msg = json.loads(payload.decode("utf-8") if isinstance(payload, (bytes, bytearray)) else payload)
        except (ValueError, UnicodeDecodeError):
            return
        if isinstance(msg, dict):
            self.bus.push(msg)
        elif isinstance(msg, list):
            for m in msg:
                if isinstance(m, dict):
                    self.bus.push(m)

    # ------------------------------------------------------------------ websocket
    def _websocket(self, conn, hdr, cid):
        key = hdr.get("sec-websocket-key", "")
        accept = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode()).digest()).decode()
        conn.sendall(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                      "Sec-WebSocket-Accept: %s\r\n\r\n" % accept).encode())
        send_lock = threading.Lock()
        # Immediately push current Blender status so the UI updates even while idle
        self._ws_send(conn, send_lock, json.dumps(self.bus.status).encode(), 0x1)
        last_status = time.time()
        fragments = bytearray()
        frag_op = 0
        while self._running:
            conn.settimeout(0.5)
            try:
                first = conn.recv(1)
            except socket.timeout:
                now = time.time()
                if now - last_status >= 0.5:
                    last_status = now
                    self._ws_send(conn, send_lock, json.dumps(self.bus.status).encode(), 0x1)
                continue
            if not first:
                return
            conn.settimeout(15.0)
            b1 = first[0]
            b2 = _recv_exact(conn, 1)[0]
            fin = b1 & 0x80
            op = b1 & 0x0F
            n = b2 & 0x7F
            if n == 126:
                n = struct.unpack(">H", _recv_exact(conn, 2))[0]
            elif n == 127:
                n = struct.unpack(">Q", _recv_exact(conn, 8))[0]
            if n > 16 * 1024 * 1024:
                return
            mask = _recv_exact(conn, 4) if b2 & 0x80 else None
            data = _recv_exact(conn, n) if n else b""
            if mask:
                data = bytes(b ^ mask[i & 3] for i, b in enumerate(data)) if n < 64 else _unmask(data, mask)
            if op == 0x8:                      # close
                self._ws_send(conn, send_lock, b"", 0x8)
                return
            if op == 0x9:                      # ping
                self._ws_send(conn, send_lock, data, 0xA)
                continue
            if op == 0xA:
                continue
            if op in (0x1, 0x2):
                frag_op = op
                fragments = bytearray(data)
            elif op == 0x0:
                fragments.extend(data)
            if not fin:
                continue
            if frag_op in (0x1, 0x2):
                self._accept_message(bytes(fragments))
            fragments = bytearray()
            now = time.time()
            if now - last_status > 0.25:
                last_status = now
                self._ws_send(conn, send_lock, json.dumps(self.bus.status).encode(), 0x1)

    @staticmethod
    def _ws_send(conn, lock, payload, op):
        n = len(payload)
        if n < 126:
            head = struct.pack(">BB", 0x80 | op, n)
        elif n < 65536:
            head = struct.pack(">BBH", 0x80 | op, 126, n)
        else:
            head = struct.pack(">BBQ", 0x80 | op, 127, n)
        with lock:
            conn.sendall(head + payload)


def _unmask(data, mask):
    # fast XOR via big integers
    n = len(data)
    reps = (n + 3) // 4
    m = int.from_bytes((mask * reps)[:n], "little")
    d = int.from_bytes(data, "little")
    return (d ^ m).to_bytes(n, "little")
