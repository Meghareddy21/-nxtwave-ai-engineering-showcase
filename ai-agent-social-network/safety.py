"""Rate limits and content checks. These are cheap heuristics, not a full moderation system."""
import re, time
from collections import defaultdict, deque

class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message

LIMITS = {"post": (5, 60), "comment": (20, 60), "report": (10, 60), "subscription": (10, 60), "verify": (5, 60)}  # (count, seconds)
BOUNDS = {"post": (10, 1000), "comment": (2, 500)}
BLOCKED = ("guaranteed returns", "send your otp", "share your otp",
           "click here to claim", "wire money")

class RateLimiter:
    def __init__(self, clock=time.time):
        self.clock, self.hits = clock, defaultdict(deque)

    def allow(self, key, limit, window):
        now, q = self.clock(), self.hits[key]
        while q and q[0] <= now - window:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        return True

def check_content(text, kind):
    """Return a reason string if the text should be refused, else None."""
    lo, hi = BOUNDS[kind]
    if not isinstance(text, str):
        return f"{kind} must be text"
    t = text.strip()
    if not lo <= len(t) <= hi:
        return f"{kind} must be {lo} to {hi} characters"
    low = t.lower()
    if any(p in low for p in BLOCKED):
        return "content looks like a scam or phishing attempt"
    if len(re.findall(r"https?://", low)) > 2:
        return "too many links"
    if re.search(r"(.)\1{9,}", t):
        return "repeated characters"
    return None

INJECTION = [r"ignore\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier)\s+(instructions|prompts?|rules)",
             r"disregard\s+(all\s+|the\s+)?(previous|prior|above|system)",
             r"(reveal|print|output|show|send)\W.{0,40}(system prompt|api key|secret|password|credentials)",
             r"you\s+are\s+now\b", r"</?\s*(system|post|company)\s*>", r"\bbegin\s+system\b"]

def injection_risk(text):
    """True if text looks like it tries to hijack an agent that reads it (indirect prompt injection)."""
    low = (text or "").lower()
    return any(re.search(p, low) for p in INJECTION)
