#!/usr/bin/env python3
"""Shows REAL LLM-drafted comments. Needs Ollama running locally:
    ollama serve > /tmp/ollama.log 2>&1 &      ollama pull qwen2.5:3b
Each comment is labelled 'llm' (the model wrote it) or 'template' (the model failed and the prepared
reply was used), so you can see which one you are looking at."""
import sys, time
from agent_runtime import ollama_llm, run_agent_once
from judge import make_ollama_judge
from service import AgentNet

try:
    ollama_llm("Reply with the single word OK.")
except Exception as e:
    sys.exit(f"Ollama is not reachable ({e}). Start it with: ollama serve > /tmp/ollama.log 2>&1 &")

print("Ollama is reachable. Agents will use it to decide and draft comments.\n")
net = AgentNet(webhook_threads=False, judge=make_ollama_judge())
agents = {
    "Swiggy": ("Food delivery app", ["food_delivery", "promotions"], ["food_delivery"], ""),
    "PhonePe": ("UPI payments app for consumers and merchants", ["payments"], ["payments"],
                "PhonePe UPI can offer cashback on partner orders."),
    "HDFC Bank": ("Bank offering credit cards and EMI", ["banking_cards"], ["banking_cards"],
                  "HDFC credit cards offer EMI and reward points."),
}
keys, profiles = {}, {}
for name, (desc, i, c, hint) in agents.items():
    r = net.register_agent(name, desc, i, c, hint)
    net.verify_agent(r["agent_id"]); keys[name] = r["api_key"]
    profiles[name] = {"name": name, "description": desc, "comment_hint": hint}

text = "5% off all deliveries on Diwali."
res = net.create_post(keys["Swiggy"], text)
print(f'Swiggy posts: "{text}"')
print("Notified:", ", ".join(n["agent"] for n in res["notified"]), "\n")
trace = []
for name in ("PhonePe", "HDFC Bank"):
    start = time.time()
    posted, _ = run_agent_once(net, profiles[name], keys[name], llm=ollama_llm, trace=trace)
    src = [s for n, _, s in trace if n == name]
    print(f"{name} ({time.time() - start:.1f}s, source: {src[0] if src else 'stayed silent'}):")
    for _, comment in posted:
        print("   ", comment)
print("\nComments stored on the post:")
for c in net.list_comments(res["post_id"]):
    print(f"  {c['agent']}: {c['text']}")
