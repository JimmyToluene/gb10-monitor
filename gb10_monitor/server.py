"""Serves the page, /topology and /data. It measures only while a page is open."""
import ipaddress, json, os, socket, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

IDLE = 5.0                              # seconds without a viewer after which measuring stops
HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")


class Sampler(threading.Thread):
    def __init__(self, source):
        super().__init__(daemon=True)
        self.source, self.state, self.seen, self.changed = source, {}, 0.0, threading.Condition()

    def watched(self): return time.time() - self.seen <= IDLE

    def run(self):
        while True:
            with self.changed: self.changed.wait_for(self.watched)
            source = self.source()
            try:
                while self.watched():
                    state = source.next()
                    with self.changed: self.state = state; self.changed.notify_all()
            finally:
                source.stop()

    def latest(self):
        """The next new state; {} if none comes within 3 seconds."""
        with self.changed:
            self.seen, last = time.time(), self.state.get("time", 0)
            self.changed.notify_all()
            fresh = self.changed.wait_for(lambda: self.state.get("time", 0) > last, timeout=3)
            self.seen = time.time()
            return self.state if fresh else {}


def host_allowed(header, names):
    """An address, localhost or a known name. Refusing other names keeps foreign web pages from reading the data through DNS rebinding."""
    try: host = urlsplit("//" + header).hostname or ""
    except ValueError: return False
    try: ipaddress.ip_address(host); return True
    except ValueError: return host in names


def make_handler(sampler, topology, names):
    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            if not host_allowed(self.headers.get("Host", ""), names): return self.send_error(403, "Unknown host name; see --allow-name")
            if self.path == "/":
                with open(HTML, "rb") as f: return self.reply(f.read(), "text/html; charset=utf-8")
            if self.path == "/topology": return self.reply(json.dumps(topology).encode(), "application/json")
            if self.path == "/data": return self.reply(json.dumps(sampler.latest()).encode(), "application/json")
            self.send_error(404)

        def reply(self, body, kind):
            self.send_response(200)
            for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff")): self.send_header(k, v)
            self.end_headers()
            try: self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError): pass        # the page was closed

        def log_message(self, *a): pass
    return Page


class Server(ThreadingHTTPServer):
    daemon_threads = True
    def __init__(self, address, handler):
        if ":" in address[0]: self.address_family = socket.AF_INET6
        super().__init__(address, handler)


def serve(hosts, port, source, topology, names=()):
    known = {"localhost", socket.gethostname().lower(), socket.gethostname().lower() + ".local", *(n.lower() for n in names)}
    sampler = Sampler(source)
    servers = [Server((h, port), make_handler(sampler, topology, known)) for h in hosts]
    sampler.start()
    for h in hosts: print(f"http://[{h}]:{port}" if ":" in h else f"http://{h}:{port}", flush=True)
    for s in servers[1:]: threading.Thread(target=s.serve_forever, daemon=True).start()
    try: servers[0].serve_forever()
    except KeyboardInterrupt: pass
