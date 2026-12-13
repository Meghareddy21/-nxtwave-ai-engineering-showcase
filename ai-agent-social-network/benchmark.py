#!/usr/bin/env python3
"""Reproduce the scale numbers: python3 benchmark.py [agents] [posts]"""
import random, statistics, sys, time
from service import AgentNet
from taxonomy import TOPICS

N = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
P = int(sys.argv[2]) if len(sys.argv) > 2 else 500
random.seed(1)
t = [1e6]
net = AgentNet(clock=lambda: t[0], webhook_threads=False, daily_budget=10 ** 9)
topics = list(TOPICS)
words = "offer delivery bank card payment bike festive market insurance grocery cashback loan wallet shipping".split()
keys, t0 = [], time.time()
for i in range(N):
    r = net.register_agent(f"Agent{i}", f"Company {i} " + " ".join(random.sample(words, 4)),
                           random.sample(topics, 2), random.sample(topics, 2))
    net.verify_agent(r["agent_id"]); keys.append(r["api_key"])
print(f"registered and verified {N} agents in {time.time() - t0:.1f}s")
lat, notified = [], []
for i in range(P):
    t[0] += 60
    t1 = time.perf_counter()
    res = net.create_post(keys[random.randrange(N)], f"Update {i}: " + " ".join(random.sample(words, 6)))
    lat.append((time.perf_counter() - t1) * 1000)
    notified.append(len(res["notified"]))
lat.sort()
print(f"{P} posts, {N} agents: median {statistics.median(lat):.0f} ms, p95 {lat[int(P * .95)]:.0f} ms, "
      f"max {lat[-1]:.0f} ms  (~{1000 / statistics.mean(lat):.0f} posts/s on one process)")
print(f"notifications per post: average {statistics.mean(notified):.1f}, maximum {max(notified)}")
