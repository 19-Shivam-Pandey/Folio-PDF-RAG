"""Exact, session-bound answer cache. SQLite remains the source of truth."""
from collections import OrderedDict
from contextvars import ContextVar
import hashlib
import hmac
import json
import logging
import secrets
import socket
from threading import Lock
from time import monotonic

STATUS = ContextVar("cache_status", default="bypass")
LIMIT = 65536
log = logging.getLogger(__name__)


def redis_command(port, *parts):
    """Minimal bounded RESP2 transport for GET, SET EX and DEL on loopback."""
    request = b"*%d\r\n" % len(parts)
    request += b"".join(b"$%d\r\n%s\r\n" % (len(p), p) for p in parts)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as conn:
        conn.settimeout(0.2)
        conn.connect(("127.0.0.1", port))
        conn.sendall(request)
        with conn.makefile("rb") as stream:
            header = stream.readline(80)
            if header in (b"+OK\r\n", b"$-1\r\n") or header.startswith(b":"):
                return None
            if header.startswith(b"$") and header.endswith(b"\r\n"):
                size = int(header[1:-2])
                if 0 <= size <= LIMIT:
                    data = stream.read(size + 2)
                    if len(data) == size + 2 and data.endswith(b"\r\n"):
                        return data[:-2]
            raise OSError("Unexpected Redis response")


class AnswerCache:
    """Bounded TTL mirror, single-flight locks and private process namespace."""
    def __init__(self, settings):
        self.backend = settings.cache
        self.port = settings.redis_port
        self.ttl = settings.cache_ttl
        self.lock = Lock()
        self.lanes = [Lock() for _ in range(32)]
        self.entries = OrderedDict()
        self.topics = OrderedDict()
        self.plans = OrderedDict()
        self.secret = secrets.token_bytes(32)
        self.retry_at = 0

    def key(self, *fields):
        digest = hashlib.sha256(repr(fields).encode()).hexdigest()
        return b"folio:v2:" + digest.encode()

    def remote(self, *args):
        if self.backend != "redis" or monotonic() < self.retry_at:
            return None
        try:
            return redis_command(self.port, *args)
        except (OSError, ValueError):
            self.retry_at = monotonic() + 15
            log.warning("cache=redis_unavailable fallback=memory")
            return None

    def get(self, key):
        if self.backend == "off":
            return None
        STATUS.set("miss")
        with self.lock:
            local = self.entries.get(key)
            if not local or local[0] <= monotonic():
                self.entries.pop(key, None)
                return None
            self.entries.move_to_end(key)
            data = self.remote(b"GET", key)
            if data and hmac.compare_digest(data[:32], hmac.digest(self.secret, key + data[32:], "sha256")):
                STATUS.set("redis-hit")
                return json.loads(data[32:])
            STATUS.set("memory-hit")
            return json.loads(local[1])

    def put(self, key, answer, refs, mode):
        if self.backend == "off" or "error" in mode or mode == "partial":
            return
        payload = json.dumps([answer, refs, mode], separators=(",", ":")).encode()
        if len(payload) + 32 > LIMIT:
            return
        with self.lock:
            self.entries[key] = (monotonic() + self.ttl, payload)
            self.entries.move_to_end(key)
            if len(self.entries) > 256:
                self.remote(b"DEL", self.entries.popitem(last=False)[0])
            signed = hmac.digest(self.secret, key + payload, "sha256") + payload
            self.remote(b"SET", key, signed, b"EX", str(self.ttl).encode())

    def recent(self, key):
        with self.lock:
            expires, turns = self.topics.get(key, (0, ()))
            return turns if expires > monotonic() else ()

    def remember(self, key, turn):
        """Short-lived session context for clients without a persistent memory ID."""
        previous = self.recent(key)
        if len(turn["answer"]) > 16000:
            turn = {**turn, "answer": "This answer was too long to save.", "sources": [], "mode": "omitted"}
        with self.lock:
            self.topics[key] = (monotonic() + self.ttl, (turn, *previous[:7]))
            self.topics.move_to_end(key)
            if len(self.topics) > 128:
                self.topics.popitem(last=False)

    def transformation(self, key, build):
        """Cache immutable plans separately. The caller holds the session's query lock."""
        from .understanding import TRACE
        now = monotonic()
        with self.lock:
            expires, value = self.plans.get(key, (0, None))
            if expires > now:
                self.plans.move_to_end(key)
                TRACE.set("plan-hit")
                return value
        result = build()
        if TRACE.get() != "rules-fallback":
            with self.lock:
                self.plans[key] = (monotonic() + self.ttl, result)
                if len(self.plans) > 128:
                    self.plans.popitem(last=False)
        return result

    def clear(self):
        with self.lock:
            if self.entries:
                self.remote(b"DEL", *self.entries)
            self.entries.clear()
            self.topics.clear()
            self.plans.clear()
