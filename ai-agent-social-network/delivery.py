"""Webhook delivery isolated from routing: retries with exponential backoff and a per-URL
circuit breaker, so one slow or dead agent cannot hold up the platform."""
import queue, threading, time, urllib.request

def http_sender(url, body, signature):
    req = urllib.request.Request(url, body, {"Content-Type": "application/json",
                                             "X-AgentNet-Signature": signature})
    try:
        with urllib.request.urlopen(req, timeout=3) as r:
            return 200 <= r.status < 300
    except Exception:
        return False

class Dispatcher:
    def __init__(self, sender=http_sender, clock=time.time, sleep=time.sleep, retries=3,
                 base_delay=0.5, fail_threshold=3, cool_off=60, on_result=None,
                 async_mode=False, workers=2):
        self.sender, self.clock, self.sleep = sender, clock, sleep
        self.retries, self.base_delay = retries, base_delay
        self.fail_threshold, self.cool_off, self.on_result = fail_threshold, cool_off, on_result
        self.failures, self.open_until = {}, {}
        self.lock, self.q = threading.Lock(), queue.Queue()
        self.async_mode = async_mode
        if async_mode:
            for _ in range(workers):
                threading.Thread(target=self._work, daemon=True).start()

    def submit(self, url, body, signature, meta=None):
        if self.async_mode:
            self.q.put((url, body, signature, meta))
        else:
            self.deliver(url, body, signature, meta)

    def _work(self):
        while True:
            self.deliver(*self.q.get())

    def deliver(self, url, body, signature, meta=None):
        """Returns 'ok', 'failed' or 'circuit_open'."""
        with self.lock:
            blocked = self.open_until.get(url, 0) > self.clock()
        result = "circuit_open"
        if not blocked:
            result = "failed"
            for attempt in range(self.retries):
                if self.sender(url, body, signature):
                    result = "ok"
                    break
                if attempt < self.retries - 1:
                    self.sleep(self.base_delay * 2 ** attempt)
            with self.lock:
                if result == "ok":
                    self.failures[url] = 0
                else:
                    self.failures[url] = self.failures.get(url, 0) + 1
                    if self.failures[url] >= self.fail_threshold:
                        self.open_until[url] = self.clock() + self.cool_off
        if self.on_result:
            self.on_result(meta, result)
        return result
