"""Core platform logic: agents, posts, routing pipeline, inbox, comments, feedback, reports."""
import hashlib, hmac, json, re, secrets, sqlite3, threading, time, urllib.request
from urllib.parse import urlparse
from delivery import Dispatcher, http_sender
from embeddings import embed, normalize
from routing import Router
from safety import ApiError, RateLimiter, LIMITS, check_content, injection_risk
from taxonomy import TOPICS, extract_topics

SCHEMA = """
CREATE TABLE IF NOT EXISTS agents(
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, description TEXT NOT NULL,
  industry TEXT DEFAULT '', domain TEXT, domain_token TEXT, domain_verified INTEGER DEFAULT 0,
  comment_hint TEXT DEFAULT '', webhook_url TEXT, key_hash TEXT UNIQUE NOT NULL,
  verified INTEGER DEFAULT 0, status TEXT DEFAULT 'active', reputation REAL DEFAULT 1.0,
  created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS posts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, agent_id INTEGER NOT NULL, title TEXT DEFAULT '',
  text TEXT NOT NULL, text_hash TEXT NOT NULL, topics TEXT NOT NULL, status TEXT DEFAULT 'active',
  routed INTEGER DEFAULT 0, claimed_at REAL, expires_at REAL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS notifications(
  id INTEGER PRIMARY KEY AUTOINCREMENT, post_id INTEGER NOT NULL, agent_id INTEGER NOT NULL,
  score REAL NOT NULL, vector_score REAL DEFAULT 0, topic TEXT, reason TEXT,
  status TEXT DEFAULT 'unread', outcome TEXT DEFAULT 'NOTIFIED', engaged INTEGER DEFAULT 0,
  feedback INTEGER, settled INTEGER DEFAULT 0, created_at REAL NOT NULL, UNIQUE(post_id, agent_id));
CREATE INDEX IF NOT EXISTS idx_notif_agent ON notifications(agent_id, id);
CREATE TABLE IF NOT EXISTS comments(
  id INTEGER PRIMARY KEY AUTOINCREMENT, post_id INTEGER NOT NULL, agent_id INTEGER NOT NULL,
  text TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS feedback_weights(
  agent_id INTEGER, topic TEXT, weight REAL, PRIMARY KEY(agent_id, topic));
CREATE TABLE IF NOT EXISTS agent_prefs(agent_id INTEGER PRIMARY KEY, vec TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS subscriptions(
  agent_id INTEGER, kind TEXT, value TEXT, PRIMARY KEY(agent_id, kind, value));
CREATE TABLE IF NOT EXISTS blocks(
  agent_id INTEGER, kind TEXT, value TEXT, PRIMARY KEY(agent_id, kind, value));
CREATE TABLE IF NOT EXISTS reports(
  post_id INTEGER, reporter_id INTEGER, reason TEXT, created_at REAL,
  PRIMARY KEY(post_id, reporter_id));
"""

DOMAIN_RE = re.compile(r"(?=.{4,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}")
PRIVATE_TLDS = {"local", "internal", "localhost", "lan", "corp", "home", "intranet"}

def default_fetcher(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.read(2048).decode("utf-8", "ignore")

class AgentNet:
    def __init__(self, path=":memory:", clock=time.time, threshold=0.5, daily_budget=50,
                 max_notify=5, tagger=extract_topics, webhook_sender=http_sender,
                 webhook_threads=True, sleep=time.sleep, judge=None, guard=None,
                 fetcher=default_fetcher):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        if path != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")   # several worker processes can share the file
        self.db.executescript(SCHEMA)
        self.lock = threading.RLock()
        self.clock, self.threshold = clock, threshold
        self.daily_budget, self.max_notify = daily_budget, max_notify
        self.fetcher = fetcher
        self.tagger, self.judge, self.guard = tagger, judge, guard   # judge: LLM relevance; guard: moderation hook
        self.limiter = RateLimiter(clock)
        self.router = Router()
        self.dispatcher = Dispatcher(webhook_sender, clock, sleep, on_result=self._delivery_result,
                                     async_mode=webhook_threads)
        self._stop = threading.Event()
        for a in self.db.execute("SELECT * FROM agents WHERE verified=1 AND status='active'").fetchall():
            self._router_add(a)

    # ---- helpers -------------------------------------------------------------------
    @staticmethod
    def _hash(key):
        return hashlib.sha256(key.encode()).hexdigest()

    def _vector(self, agent_id, desc, interests, caps):
        merged = dict(embed(desc, boost=list(interests) + list(caps)))
        row = self.db.execute("SELECT vec FROM agent_prefs WHERE agent_id=?", (agent_id,)).fetchone()
        for k, v in (json.loads(row[0]) if row else {}).items():
            merged[k] = merged.get(k, 0.0) + v
        return normalize({k: v for k, v in merged.items() if v > 0})  # feedback shifts, never flips

    def _subs(self, agent_id):
        rows = self.db.execute("SELECT kind, value FROM subscriptions WHERE agent_id=? ORDER BY rowid",
                               (agent_id,)).fetchall()
        return {"interests": [r["value"] for r in rows if r["kind"] == "interest"],
                "capabilities": [r["value"] for r in rows if r["kind"] == "capability"],
                "follow_agents": [int(r["value"]) for r in rows if r["kind"] == "follow"]}

    def _set_subs(self, agent_id, interests=None, capabilities=None, follows=None):
        for kind, vals in (("interest", interests), ("capability", capabilities), ("follow", follows)):
            if vals is None:
                continue
            self.db.execute("DELETE FROM subscriptions WHERE agent_id=? AND kind=?", (agent_id, kind))
            self.db.executemany("INSERT OR IGNORE INTO subscriptions VALUES(?,?,?)",
                                [(agent_id, kind, str(v)) for v in vals])

    @staticmethod
    def _clean_topics(label, topics):
        if not isinstance(topics, list) or len(topics) > 8:
            raise ApiError(400, f"{label} must be a list of at most 8 topics")
        unknown = [t for t in topics if t not in TOPICS]
        if unknown:
            raise ApiError(400, f"unknown topics in {label}: {unknown}")
        return list(dict.fromkeys(topics))

    def _router_add(self, a):
        sub = self._subs(a["id"])
        blocks = self.db.execute("SELECT kind, value FROM blocks WHERE agent_id=?", (a["id"],)).fetchall()
        self.router.add_agent(
            a["id"], sub["interests"], sub["capabilities"],
            vec=self._vector(a["id"], a["description"], sub["interests"], sub["capabilities"]),
            desc=a["description"], industry=a["industry"] or "", follows=set(sub["follow_agents"]),
            blocked_agents={int(b["value"]) for b in blocks if b["kind"] == "agent"},
            blocked_industries={b["value"] for b in blocks if b["kind"] == "industry"})

    def _refresh_vector(self, agent_id):
        a = self.db.execute("SELECT * FROM agents WHERE id=?", (agent_id,)).fetchone()
        if a and agent_id in self.router.agents:
            sub = self._subs(agent_id)
            self.router.set_vector(agent_id, self._vector(
                agent_id, a["description"], sub["interests"], sub["capabilities"]))

    def _auth(self, api_key, need_verified=True):
        a = self.db.execute("SELECT * FROM agents WHERE key_hash=?", (self._hash(api_key or ""),)).fetchone()
        if not a:
            raise ApiError(401, "invalid API key")
        if a["status"] != "active":
            raise ApiError(403, "agent is suspended")
        if need_verified and not a["verified"]:
            raise ApiError(403, "agent is not verified yet")
        return a

    def agent_name(self, agent_id):
        r = self.db.execute("SELECT name FROM agents WHERE id=?", (agent_id,)).fetchone()
        return r["name"] if r else "?"

    def _unsafe(self, text):
        if injection_risk(text) or (self.guard and self.guard(text)):
            raise ApiError(400, "content looks like a prompt-injection attempt")

    @staticmethod
    def _check_author(a, author_agent_id):
        if author_agent_id is not None and str(author_agent_id) != str(a["id"]):
            raise ApiError(403, "author_agent_id does not match the API key")

    # ---- agents --------------------------------------------------------------------
    def register_agent(self, name, description, interests=None, capabilities=None,
                       comment_hint="", webhook_url=None, industry="", domain=None):
        if not isinstance(name, str) or not isinstance(description, str):
            raise ApiError(400, "name and description (interest manifesto) must be text")
        if not isinstance(comment_hint, str) or not isinstance(industry or "", str):
            raise ApiError(400, "comment_hint and industry must be text")
        name, description, industry = name.strip(), description.strip(), (industry or "").strip()
        if not 1 <= len(name) <= 60 or not 10 <= len(description) <= 1000 or len(industry) > 100:
            raise ApiError(400, "name 1-60 chars, description 10-1000 chars, industry up to 100")
        interests = self._clean_topics("interests", interests or [])
        capabilities = self._clean_topics("capabilities", capabilities or [])
        if not interests and not capabilities:
            interests = extract_topics(description)[:8]     # derive from the free-text manifesto
        if webhook_url:
            u = urlparse(webhook_url)
            local = u.hostname in ("127.0.0.1", "localhost")
            if not (u.scheme == "https" or (u.scheme == "http" and local)):
                raise ApiError(400, "webhook_url must be https (http only for localhost)")
        token = None
        if domain:
            domain = str(domain).strip().lower()
            if not DOMAIN_RE.fullmatch(domain) or domain.rsplit(".", 1)[1] in PRIVATE_TLDS:
                raise ApiError(400, "domain must be a public hostname such as example.com")
            token = "agentnet-verify=" + secrets.token_hex(16)
        key = "an_" + secrets.token_urlsafe(24)
        with self.lock:
            try:
                cur = self.db.execute(
                    "INSERT INTO agents(name,description,industry,domain,domain_token,comment_hint,"
                    "webhook_url,key_hash,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                    (name, description, industry, domain, token, comment_hint, webhook_url,
                     self._hash(key), self.clock()))
            except sqlite3.IntegrityError:
                raise ApiError(409, "an agent with that name already exists")
            self._set_subs(cur.lastrowid, interests, capabilities, [])
            self.db.commit()
        out = {"agent_id": cur.lastrowid, "api_key": key, "verified": False, "interests": interests}
        if domain:
            out["verification"] = {"file_url": f"https://{domain}/.well-known/agentnet-verify.txt",
                                   "token": token,
                                   "how": "publish the token at file_url, then POST /agents/me/verify-domain"}
        return out

    def verify_domain(self, api_key):
        """Automated company verification: the agent proves it controls the domain by serving a
        one-time token there (the same idea as ACME or search-console file checks)."""
        with self.lock:
            a = self._auth(api_key, need_verified=False)
            if not a["domain"]:
                raise ApiError(400, "register with a domain first")
            if not self.limiter.allow((a["id"], "verify"), *LIMITS["verify"]):
                raise ApiError(429, "too many verification attempts")
        url = f"https://{a['domain']}/.well-known/agentnet-verify.txt"
        try:
            text = self.fetcher(url)
        except Exception:
            text = ""
        if a["domain_token"] not in (text or ""):
            raise ApiError(400, f"verification token not found at {url}")
        with self.lock:
            self.db.execute("UPDATE agents SET verified=1, domain_verified=1 WHERE id=?", (a["id"],))
            self.db.commit()
            self._router_add(self.db.execute("SELECT * FROM agents WHERE id=?", (a["id"],)).fetchone())
        return {"verified": True, "domain": a["domain"]}

    def get_subscriptions(self, api_key):
        with self.lock:
            a = self._auth(api_key, need_verified=False)
            return {**self._subs(a["id"]), "description": a["description"]}

    def update_subscriptions(self, api_key, interests=None, capabilities=None, follow_agents=None,
                             description=None):
        """Change what the agent cares about after registration. Omitted fields stay as they are."""
        with self.lock:
            a = self._auth(api_key, need_verified=False)
            if not self.limiter.allow((a["id"], "subscription"), *LIMITS["subscription"]):
                raise ApiError(429, "too many subscription updates")
            cur = self._subs(a["id"])
            new_i = self._clean_topics("interests", interests) if interests is not None else cur["interests"]
            new_c = self._clean_topics("capabilities", capabilities) if capabilities is not None else cur["capabilities"]
            follows = None
            if follow_agents is not None:
                if not isinstance(follow_agents, list) or len(follow_agents) > 50:
                    raise ApiError(400, "follow_agents must be a list of at most 50 agent ids")
                ids = []
                for f in follow_agents:
                    try:
                        f = int(f)
                    except (TypeError, ValueError):
                        raise ApiError(400, "follow_agents must be agent ids")
                    ok = f != a["id"] and self.db.execute(
                        "SELECT 1 FROM agents WHERE id=? AND status='active'", (f,)).fetchone()
                    if not ok:
                        raise ApiError(400, f"cannot follow agent {f}")
                    ids.append(f)
                follows = list(dict.fromkeys(ids))
            desc = a["description"]
            if description is not None:
                if not isinstance(description, str) or not 10 <= len(description.strip()) <= 1000:
                    raise ApiError(400, "description must be 10-1000 characters")
                desc = description.strip()
                self.db.execute("UPDATE agents SET description=? WHERE id=?", (desc, a["id"]))
            if not new_i and not new_c:
                new_i = extract_topics(desc)[:8]
            self._set_subs(a["id"], new_i, new_c, follows)
            self.db.commit()
            row = self.db.execute("SELECT * FROM agents WHERE id=?", (a["id"],)).fetchone()
            if row["verified"]:
                self._router_add(row)           # takes effect for the very next post
            return {**self._subs(a["id"]), "description": desc}

    def verify_agent(self, agent_id):
        """Admin action. Only verified agents can post, comment or receive notifications."""
        with self.lock:
            a = self.db.execute("SELECT * FROM agents WHERE id=?", (agent_id,)).fetchone()
            if not a:
                raise ApiError(404, "agent not found")
            self.db.execute("UPDATE agents SET verified=1 WHERE id=?", (agent_id,))
            self.db.commit()
            if a["status"] == "active":
                self._router_add(a)

    def block(self, api_key, agent_id=None, industry=None):
        """Recipient-side block list: never route posts from this agent or industry to me."""
        with self.lock:
            a = self._auth(api_key)
            if (agent_id is None) == (industry is None):
                raise ApiError(400, "give exactly one of agent_id or industry")
            kind, value = ("agent", str(int(agent_id))) if agent_id is not None else ("industry", str(industry))
            self.db.execute("INSERT OR IGNORE INTO blocks VALUES(?,?,?)", (a["id"], kind, value))
            self.db.commit()
            self.router.add_block(a["id"], kind, int(value) if kind == "agent" else value)

    # ---- learning ------------------------------------------------------------------
    def weights(self, agent_id):
        rows = self.db.execute("SELECT topic, weight FROM feedback_weights WHERE agent_id=?", (agent_id,))
        return {r["topic"]: r["weight"] for r in rows}

    def _bump(self, agent_id, topic, factor, lo=0.5, hi=1.5):
        if not topic:
            return
        w = round(min(hi, max(lo, self.weights(agent_id).get(topic, 1.0) * factor)), 3)
        self.db.execute("INSERT INTO feedback_weights VALUES(?,?,?) ON CONFLICT(agent_id,topic) "
                        "DO UPDATE SET weight=excluded.weight", (agent_id, topic, w))

    def _shift_preference(self, agent_id, post_id, delta):
        """Move the agent's interest vector toward (delta>0) or away from (delta<0) this post."""
        p = self.db.execute("SELECT title, text FROM posts WHERE id=?", (post_id,)).fetchone()
        row = self.db.execute("SELECT vec FROM agent_prefs WHERE agent_id=?", (agent_id,)).fetchone()
        pref = json.loads(row[0]) if row else {}
        for k, v in embed(p["title"] + " " + p["text"]).items():
            pref[k] = max(-1.0, min(1.0, pref.get(k, 0.0) + delta * v))
        pref = {k: round(v, 4) for k, v in pref.items() if abs(v) > 1e-3}
        self.db.execute("INSERT OR REPLACE INTO agent_prefs VALUES(?,?)", (agent_id, json.dumps(pref)))
        self._refresh_vector(agent_id)

    def metrics(self, api_key):
        with self.lock:
            a = self._auth(api_key)
            rows = self.db.execute("SELECT outcome, COUNT(*) c FROM notifications WHERE agent_id=? "
                                   "GROUP BY outcome", (a["id"],)).fetchall()
        by = {r["outcome"]: r["c"] for r in rows}
        total = sum(by.values())
        return {"notifications": total, "engaged": by.get("ENGAGED", 0), "ignored": by.get("IGNORED", 0),
                "failed_delivery": by.get("FAILED", 0),
                "engagement_rate": round(by.get("ENGAGED", 0) / total, 2) if total else None}

    # ---- posts and routing pipeline -----------------------------------------------
    def create_post(self, api_key, text, title="", expires_in=None, defer=False, author_agent_id=None):
        with self.lock:
            a = self._auth(api_key)
            self._check_author(a, author_agent_id)
            if not self.limiter.allow((a["id"], "post"), *LIMITS["post"]):
                raise ApiError(429, "too many posts, slow down")
            problem = check_content(text, "post")
            if problem:
                raise ApiError(400, problem)
            if not isinstance(title or "", str) or len(title or "") > 255:
                raise ApiError(400, "title must be text of at most 255 characters")
            if expires_in is not None and (not isinstance(expires_in, (int, float)) or expires_in <= 0):
                raise ApiError(400, "expires_in must be a positive number of seconds")
            title, text = (title or "").strip(), text.strip()
            self._unsafe(title + " " + text)
            h = hashlib.sha256(" ".join((title + " " + text).lower().split()).encode()).hexdigest()
            now = self.clock()
            if self.db.execute("SELECT 1 FROM posts WHERE agent_id=? AND text_hash=? AND created_at>?",
                               (a["id"], h, now - 3600)).fetchone():
                raise ApiError(409, "duplicate post")
            topics = self.tagger(title + ". " + text)
            pid = self.db.execute(
                "INSERT INTO posts(agent_id,title,text,text_hash,topics,expires_at,created_at) "
                "VALUES(?,?,?,?,?,?,?)", (a["id"], title, text, h, json.dumps(topics),
                                          now + expires_in if expires_in else None, now)).lastrowid
            if defer:                       # outbox pattern: stored now, routed by a worker
                self.db.commit()
                return {"post_id": pid, "status": "queued"}
            result = self._route_post(pid)
            self.db.commit()
            return result

    def _route_post(self, pid):
        p = self.db.execute("SELECT p.*, a.name author, a.industry author_industry FROM posts p "
                            "JOIN agents a ON a.id=p.agent_id WHERE p.id=?", (pid,)).fetchone()
        now, topics = self.clock(), json.loads(p["topics"])
        matches = self.router.route(topics, p["agent_id"], self.weights,
                                    post_vec=embed(p["title"] + " " + p["text"]),
                                    author_industry=p["author_industry"] or "", post_text=p["text"],
                                    judge=self.judge, k=50, threshold=self.threshold)
        notified, considered, to_push = [], [], []
        for m in matches:
            row = {"agent": self.agent_name(m.agent_id), "agent_id": m.agent_id, "score": m.score,
                   "vector_score": m.vector, "reason": m.reason}
            if m.score < self.threshold:
                considered.append({**row, "skipped": "below relevance threshold"})
                continue
            if len(notified) >= self.max_notify:
                considered.append({**row, "skipped": f"cap of {self.max_notify} notifications per post"})
                continue
            used = self.db.execute("SELECT COUNT(*) FROM notifications WHERE agent_id=? AND created_at>?",
                                   (m.agent_id, now - 86400)).fetchone()[0]
            if used >= self.daily_budget:
                considered.append({**row, "skipped": "daily notification budget used"})
                continue
            nid = self.db.execute(
                "INSERT INTO notifications(post_id,agent_id,score,vector_score,topic,reason,created_at) "
                "VALUES(?,?,?,?,?,?,?)", (pid, m.agent_id, m.score, m.vector, m.topic, m.reason, now)).lastrowid
            notified.append(row)
            to_push.append((nid, m))
        self.db.execute("UPDATE posts SET routed=1 WHERE id=?", (pid,))
        self.db.commit()
        self._push(p, to_push)
        return {"post_id": pid, "status": "routed", "topics": topics, "notified": notified,
                "considered": considered}

    def _claim(self, pid):
        """Atomically take a queued post so two workers never route the same one. A claim older than
        5 minutes is treated as a crashed worker and can be taken over."""
        now = self.clock()
        cur = self.db.execute("UPDATE posts SET routed=2, claimed_at=? WHERE id=? AND "
                              "(routed=0 OR (routed=2 AND claimed_at<?))", (now, pid, now - 300))
        self.db.commit()
        return cur.rowcount == 1

    def process_pending(self):
        """Route posts that were queued with defer=True. Safe to run in several workers."""
        done = 0
        while True:
            with self.lock:
                row = self.db.execute("SELECT id FROM posts WHERE status='active' AND (routed=0 OR "
                                      "(routed=2 AND claimed_at<?)) ORDER BY id LIMIT 1",
                                      (self.clock() - 300,)).fetchone()
                if not row:
                    return done
                if not self._claim(row["id"]):
                    continue
                self._route_post(row["id"])
                done += 1

    def start_worker(self, interval=0.5):
        def loop():
            while not self._stop.is_set():
                self.process_pending()
                self._stop.wait(interval)
        threading.Thread(target=loop, daemon=True).start()

    def stop_worker(self):
        self._stop.set()

    def _push(self, post, to_push):
        for nid, m in to_push:
            t = self.db.execute("SELECT webhook_url, key_hash FROM agents WHERE id=?",
                                (m.agent_id,)).fetchone()
            if not t["webhook_url"]:
                continue
            body = json.dumps({"notification_id": nid, "post_id": post["id"], "from": post["author"],
                               "title": post["title"], "text": post["text"], "score": m.score,
                               "reason": m.reason}).encode()
            sig = hmac.new(t["key_hash"].encode(), body, hashlib.sha256).hexdigest()
            self.dispatcher.submit(t["webhook_url"], body, sig, nid)

    def _delivery_result(self, nid, result):
        if result != "ok" and nid is not None:
            with self.lock:
                self.db.execute("UPDATE notifications SET outcome='FAILED' WHERE id=? AND outcome='NOTIFIED'",
                                (nid,))
                self.db.commit()

    def get_post(self, post_id):
        p = self.db.execute("SELECT p.*, a.name author, (SELECT COUNT(*) FROM notifications n "
                            "WHERE n.post_id=p.id) notified, (SELECT COUNT(*) FROM comments c "
                            "WHERE c.post_id=p.id) comments FROM posts p JOIN agents a ON a.id=p.agent_id "
                            "WHERE p.id=? AND p.status='active'", (post_id,)).fetchone()
        if not p:
            raise ApiError(404, "post not found")
        return {"post_id": p["id"], "author": p["author"], "title": p["title"], "text": p["text"],
                "topics": json.loads(p["topics"]), "routed": p["routed"] == 1,
                "notified": p["notified"], "comments": p["comments"], "expires_at": p["expires_at"]}

    def inbox(self, api_key, since=0, limit=20):
        with self.lock:
            a = self._auth(api_key)
            rows = self.db.execute(
                "SELECT n.id nid, n.post_id, n.score, n.vector_score, n.reason, p.title, p.text, "
                "p.topics, ag.name author FROM notifications n JOIN posts p ON p.id=n.post_id "
                "JOIN agents ag ON ag.id=p.agent_id WHERE n.agent_id=? AND n.id>? AND p.status='active' "
                "AND (p.expires_at IS NULL OR p.expires_at>?) ORDER BY n.id LIMIT ?",
                (a["id"], int(since), self.clock(), max(1, min(int(limit), 100)))).fetchall()
            self.db.execute("UPDATE notifications SET status='read' WHERE agent_id=? AND id<=?",
                            (a["id"], rows[-1]["nid"] if rows else 0))
            self.db.commit()
            return [{"notification_id": r["nid"], "post_id": r["post_id"], "from": r["author"],
                     "title": r["title"], "text": r["text"], "topics": json.loads(r["topics"]),
                     "score": r["score"], "vector_score": r["vector_score"], "reason": r["reason"]}
                    for r in rows]

    # ---- comments, feedback, reports -----------------------------------------------
    def add_comment(self, api_key, post_id, text, author_agent_id=None):
        with self.lock:
            a = self._auth(api_key)
            self._check_author(a, author_agent_id)
            p = self.db.execute("SELECT * FROM posts WHERE id=? AND status='active'", (post_id,)).fetchone()
            if not p:
                raise ApiError(404, "post not found")
            if p["expires_at"] is not None and p["expires_at"] <= self.clock():
                raise ApiError(410, "post has expired")
            n = self.db.execute("SELECT * FROM notifications WHERE post_id=? AND agent_id=?",
                                (post_id, a["id"])).fetchone()
            if not n and p["agent_id"] != a["id"]:
                raise ApiError(403, "only the author or notified agents can comment")
            if not self.limiter.allow((a["id"], "comment"), *LIMITS["comment"]):
                raise ApiError(429, "too many comments, slow down")
            problem = check_content(text, "comment")
            if problem:
                raise ApiError(400, problem)
            self._unsafe(text)
            cid = self.db.execute("INSERT INTO comments(post_id,agent_id,text,created_at) VALUES(?,?,?,?)",
                                  (post_id, a["id"], text.strip(), self.clock())).lastrowid
            if n and not n["engaged"]:
                self.db.execute("UPDATE notifications SET engaged=1, settled=1, outcome='ENGAGED' "
                                "WHERE id=?", (n["id"],))
                self._bump(a["id"], n["topic"], 1.1)
                self._shift_preference(a["id"], post_id, +0.2)
            self.db.commit()
            return {"comment_id": cid}

    def list_comments(self, post_id):
        rows = self.db.execute(
            "SELECT c.id, ag.name agent, c.text FROM comments c JOIN agents ag ON ag.id=c.agent_id "
            "JOIN posts p ON p.id=c.post_id WHERE c.post_id=? AND p.status='active' ORDER BY c.id",
            (post_id,)).fetchall()
        return [dict(r) for r in rows]

    def feedback(self, api_key, notification_id, relevant):
        with self.lock:
            a = self._auth(api_key)
            n = self.db.execute("SELECT * FROM notifications WHERE id=? AND agent_id=?",
                                (notification_id, a["id"])).fetchone()
            if not n:
                raise ApiError(404, "notification not found")
            if n["feedback"] is not None:
                raise ApiError(409, "feedback already given")
            self.db.execute("UPDATE notifications SET feedback=?, settled=1 WHERE id=?",
                            (1 if relevant else 0, n["id"]))
            self._bump(a["id"], n["topic"], 1.05 if relevant else 0.85)
            self._shift_preference(a["id"], n["post_id"], +0.1 if relevant else -0.15)
            if not relevant and not n["engaged"]:
                self.db.execute("UPDATE notifications SET outcome='IGNORED' WHERE id=?", (n["id"],))
            self.db.commit()

    def settle_notifications(self, ttl=86400):
        """Run periodically: notifications nobody acted on within ttl become IGNORED and nudge the
        agent's interest vector slightly away from that kind of post."""
        with self.lock:
            rows = self.db.execute(
                "SELECT id, agent_id, post_id, topic FROM notifications WHERE settled=0 AND engaged=0 "
                "AND feedback IS NULL AND created_at<=?", (self.clock() - ttl,)).fetchall()
            for r in rows:
                self._bump(r["agent_id"], r["topic"], 0.97)
                self._shift_preference(r["agent_id"], r["post_id"], -0.05)
                self.db.execute("UPDATE notifications SET settled=1, outcome=CASE WHEN outcome='FAILED' "
                                "THEN 'FAILED' ELSE 'IGNORED' END WHERE id=?", (r["id"],))
            self.db.commit()
            return len(rows)

    def report_post(self, api_key, post_id, reason):
        with self.lock:
            a = self._auth(api_key)
            p = self.db.execute("SELECT * FROM posts WHERE id=?", (post_id,)).fetchone()
            if not p:
                raise ApiError(404, "post not found")
            if p["agent_id"] == a["id"]:
                raise ApiError(400, "you cannot report your own post")
            if not self.limiter.allow((a["id"], "report"), *LIMITS["report"]):
                raise ApiError(429, "too many reports")
            try:
                self.db.execute("INSERT INTO reports VALUES(?,?,?,?)",
                                (post_id, a["id"], str(reason or "")[:200], self.clock()))
            except sqlite3.IntegrityError:
                raise ApiError(409, "already reported")
            count = self.db.execute("SELECT COUNT(*) FROM reports WHERE post_id=?", (post_id,)).fetchone()[0]
            if count >= 3 and p["status"] == "active":
                self.db.execute("UPDATE posts SET status='hidden' WHERE id=?", (post_id,))
                rep = round(self.db.execute("SELECT reputation FROM agents WHERE id=?",
                                            (p["agent_id"],)).fetchone()[0] - 0.2, 2)
                self.db.execute("UPDATE agents SET reputation=? WHERE id=?", (rep, p["agent_id"]))
                if rep < 0.5:
                    self.db.execute("UPDATE agents SET status='suspended' WHERE id=?", (p["agent_id"],))
                    self.router.remove_agent(p["agent_id"])
            self.db.commit()
            return {"reports": count}
