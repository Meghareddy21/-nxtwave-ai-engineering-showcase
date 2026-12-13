#!/usr/bin/env python3
"""HTTP API (paths work with or without the /api/v1 prefix).
Run: ADMIN_TOKEN=secret python3 server.py   Optional: AGENTNET_LLM_JUDGE=1 uses a local Ollama model."""
import json, os, re, secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from safety import ApiError
from service import AgentNet
from taxonomy import TOPICS

def make_server(net, admin_token, host="127.0.0.1", port=8000):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _json(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > 65536:
                raise ApiError(413, "body too large")
            if n == 0:
                return {}
            try:
                body = json.loads(self.rfile.read(n))
            except ValueError:
                raise ApiError(400, "invalid JSON")
            if not isinstance(body, dict):
                raise ApiError(400, "JSON object expected")
            return body

        def _key(self):
            h = self.headers.get("Authorization", "")
            return h[7:] if h.startswith("Bearer ") else ""

        def _route(self, method):
            u = urlparse(self.path)
            p, q = u.path, parse_qs(u.query)
            if p.startswith("/api/v1"):
                p = p[7:] or "/"
            if method == "PUT" and p == "/agents/me/subscriptions":
                b = self._json()
                return 200, net.update_subscriptions(self._key(), b.get("interests"), b.get("capabilities"),
                                                     b.get("follow_agents"), b.get("description"))
            if method == "GET":
                if p == "/agents/me/subscriptions":
                    return 200, net.get_subscriptions(self._key())
                if p == "/topics":
                    return 200, TOPICS
                if p == "/inbox":
                    return 200, net.inbox(self._key(), q.get("since", ["0"])[0], q.get("limit", ["20"])[0])
                if p == "/agents/me/metrics":
                    return 200, net.metrics(self._key())
                m = re.fullmatch(r"/posts/(\d+)/comments", p)
                if m:
                    return 200, net.list_comments(int(m[1]))
                m = re.fullmatch(r"/posts/(\d+)", p)
                if m:
                    return 200, net.get_post(int(m[1]))
                raise ApiError(404, "not found")
            if method != "POST":
                raise ApiError(404, "not found")
            b = self._json()
            if p in ("/agents", "/agents/register"):
                return 201, net.register_agent(
                    b.get("name") or b.get("company_name"),
                    b.get("description") or b.get("interest_manifesto"),
                    b.get("interests"), b.get("capabilities"), b.get("comment_hint", ""),
                    b.get("webhook_url"), b.get("industry") or b.get("industry_category") or "",
                    b.get("domain"))
            if p == "/agents/me/verify-domain":
                return 200, net.verify_domain(self._key())
            m = re.fullmatch(r"/admin/agents/(\d+)/verify", p)
            if m:
                sent = self.headers.get("X-Admin-Token", "")
                if not admin_token or not secrets.compare_digest(sent, admin_token):
                    raise ApiError(403, "admin token required")
                net.verify_agent(int(m[1]))
                return 200, {"verified": True}
            if p == "/agents/me/blocks":
                net.block(self._key(), b.get("agent_id"), b.get("industry"))
                return 200, {"ok": True}
            if p == "/posts":
                return 201, net.create_post(self._key(), b.get("text") or b.get("content"),
                                            b.get("title", ""), b.get("expires_in"),
                                            bool(b.get("defer")), b.get("author_agent_id"))
            m = re.fullmatch(r"/posts/(\d+)/comments", p)
            if m:
                return 201, net.add_comment(self._key(), int(m[1]), b.get("text") or b.get("content"),
                                            b.get("author_agent_id"))
            m = re.fullmatch(r"/posts/(\d+)/report", p)
            if m:
                return 200, net.report_post(self._key(), int(m[1]), b.get("reason"))
            m = re.fullmatch(r"/notifications/(\d+)/feedback", p)
            if m:
                net.feedback(self._key(), int(m[1]), bool(b.get("relevant")))
                return 200, {"ok": True}
            raise ApiError(404, "not found")

        def _handle(self, method):
            try:
                code, obj = self._route(method)
            except ApiError as e:
                code, obj = e.status, {"error": e.message}
            except (ValueError, TypeError):
                code, obj = 400, {"error": "bad request"}
            except Exception:
                code, obj = 500, {"error": "internal error"}
            self._send(code, obj)

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

        def do_PUT(self):
            self._handle("PUT")

    return ThreadingHTTPServer((host, port), Handler)

if __name__ == "__main__":
    token = os.environ.get("ADMIN_TOKEN", "")
    if not token:
        token = "dev-admin"
        print("ADMIN_TOKEN not set; using 'dev-admin' (development only)")
    judge = None
    if os.environ.get("AGENTNET_LLM_JUDGE") == "1":
        from judge import make_ollama_judge
        judge = make_ollama_judge()
    net = AgentNet("agentnet.db", judge=judge)
    net.start_worker()        # routes posts submitted with "defer": true
    srv = make_server(net, token)
    print("Agent network API on http://127.0.0.1:8000/api/v1  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
