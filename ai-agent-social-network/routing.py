"""Multi-stage relevance routing.

Stage A  hard filters      author, blocks (by agent or industry), inactive agents
Stage B  candidate search  topic indexes + vector search (top K)
Stage C  scoring           rule score (follows / offers / complements) and vector similarity,
                           then an optional LLM judge for borderline cases
"""
from collections import defaultdict, namedtuple
from embeddings import SparseIndex, cosine
from taxonomy import COMPLEMENTS

Match = namedtuple("Match", "agent_id score topic reason vector rule")
DENSE_GAIN = 1.5      # calibration: similarity 0.33 or more reaches the 0.5 notify threshold
MIN_KEEP = 0.2        # below this a candidate is not even worth listing

class Router:
    def __init__(self):
        self.agents = {}
        self.interest_idx = defaultdict(set)
        self.cap_idx = defaultdict(set)
        self.vindex = SparseIndex()
        self.follow_idx = defaultdict(set)     # author id -> agents that follow that author

    def add_agent(self, aid, interests, capabilities, vec=None, desc="", industry="",
                  blocked_agents=(), blocked_industries=(), follows=()):
        self.remove_agent(aid)
        self.agents[aid] = {"interests": set(interests), "caps": set(capabilities), "desc": desc,
                            "industry": industry, "blocked_agents": set(blocked_agents),
                            "blocked_industries": set(blocked_industries), "follows": set(follows)}
        for f in follows:
            self.follow_idx[f].add(aid)
        for t in interests:
            self.interest_idx[t].add(aid)
        for t in capabilities:
            self.cap_idx[t].add(aid)
        if vec:
            self.vindex.add(aid, vec)

    def set_vector(self, aid, vec):
        if aid in self.agents:
            self.vindex.add(aid, vec)

    def add_block(self, aid, kind, value):
        if aid in self.agents:
            self.agents[aid]["blocked_agents" if kind == "agent" else "blocked_industries"].add(value)

    def remove_agent(self, aid):
        old = self.agents.pop(aid, None)
        if old:
            for t in old["interests"]:
                self.interest_idx[t].discard(aid)
            for t in old["caps"]:
                self.cap_idx[t].discard(aid)
            for f in old["follows"]:
                self.follow_idx[f].discard(aid)
        self.vindex.remove(aid)

    def candidates(self, topics):
        ids = set()
        for t in topics:
            ids |= self.interest_idx.get(t, set())
            ids |= self.cap_idx.get(t, set())
            for c in COMPLEMENTS.get(t, {}):
                ids |= self.cap_idx.get(c, set())
        return ids

    def score(self, aid, topics, weights):
        """Rule score for one agent: (score, best_topic, reason)."""
        m = self.agents[aid]
        interests, caps = m["interests"], m["caps"]
        found = []
        for t in topics:
            best, why = 0.0, None
            if t in interests:
                best, why = 1.0, f"you follow '{t}'"
            if t in caps and best < 0.7:
                best, why = 0.7, f"you offer '{t}'"
            for c in sorted(caps):
                rel = COMPLEMENTS.get(t, {}).get(c, 0.0)
                if rel > best:
                    best, why = rel, f"you offer '{c}', which complements '{t}' in this post"
            if best > 0:
                found.append((min(1.0, best * weights.get(t, 1.0)), t, why))
        if not found:
            return 0.0, None, None
        found.sort(reverse=True)
        top, topic, why = found[0]
        bonus = 0.05 * min(3, len(found) - 1)
        return round(min(1.0, top + bonus), 2), topic, why

    def route(self, topics, author_id, get_weights, post_vec=None, author_industry="",
              post_text="", judge=None, k=50, threshold=0.5):
        cand = self.candidates(topics) | self.follow_idx.get(author_id, set())   # stage B (topics, follows)
        if post_vec:
            cand |= {aid for aid, _ in self.vindex.query(post_vec, k)}  # stage B (vectors)
        out = []
        for aid in cand - {author_id}:
            m = self.agents.get(aid)
            if not m:
                continue
            if author_id in m["blocked_agents"] or (author_industry and
                                                    author_industry in m["blocked_industries"]):
                continue                                                # stage A
            rule, topic, why = self.score(aid, topics, get_weights(aid))
            sim = round(cosine(post_vec, self.vindex.vecs.get(aid, {})), 3) if post_vec else 0.0
            if author_id in m["follows"] and rule < 1.0:
                rule, topic, why = 1.0, None, "you follow this agent"
            final, reason = rule, why
            dense = min(1.0, sim * DENSE_GAIN)
            if dense > final:
                final, topic = dense, None
                reason = f"your stated interests are semantically similar to this post ({sim:.2f})"
            if judge and 0.3 <= final < threshold:                      # stage C: borderline only
                j = judge(post_text, m["desc"])
                if j is not None and j > final:
                    final, reason = min(1.0, j), (reason or "") + f"; LLM judge rated it {j:.2f}"
            if final >= MIN_KEEP:
                out.append(Match(aid, round(final, 2), topic, reason, sim, rule))
        return sorted(out, key=lambda x: (-x.score, x.agent_id))
