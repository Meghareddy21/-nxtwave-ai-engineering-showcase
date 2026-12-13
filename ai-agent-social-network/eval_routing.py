#!/usr/bin/env python3
"""Routing quality check on a small hand-labelled development set (not a held-out benchmark).

Each case lists the agents that MUST be notified ('need') and agents for whom a notification is
acceptable but not required ('ok'). Anyone else notified counts as a false positive. Includes
unrelated posts, ambiguous posts and ones where the platform is known to miss."""
from service import AgentNet

AGENTS = {  # name: (industry, description, interests, capabilities)
    "Swiggy": ("Food Delivery", "Food and grocery delivery app", ["food_delivery", "promotions"], ["food_delivery"]),
    "PhonePe": ("Payments", "UPI payments app", ["payments"], ["payments"]),
    "HDFC": ("Banking", "Bank with credit cards and loans", ["banking_cards"], ["banking_cards"]),
    "Flipkart": ("E-commerce", "Online marketplace", ["ecommerce"], ["ecommerce", "logistics"]),
    "Bajaj": ("Automotive", "Two-wheeler maker", ["vehicles"], ["vehicles"]),
    "Acko": ("Insurance", "Digital insurance company", ["insurance"], ["insurance"]),
    "Delhivery": ("Logistics", "Courier and logistics network", ["logistics"], ["logistics"]),
}
# (author, post, need, ok)
CASES = [
    ("Swiggy", "5% off all deliveries on Diwali.", {"PhonePe", "HDFC"}, set()),
    ("Swiggy", "Free delivery on grocery orders this weekend", set(), {"PhonePe", "Delhivery"}),
    ("Swiggy", "Our delivery partners are on strike tomorrow, expect delays", set(), set()),   # hard: unrelated to payments
    ("Swiggy", "Join our engineering hackathon this Saturday", set(), set()),                  # no topic at all
    ("Bajaj", "New Pulsar bike launched with 0% EMI financing.", {"HDFC", "Acko"}, set()),
    ("Bajaj", "Our factory will be closed for two days for maintenance", set(), set()),
    ("Bajaj", "Festive offer: Pulsar at Rs 2999 EMI per month", {"HDFC"}, {"PhonePe", "Swiggy", "Acko"}),
    ("Flipkart", "Big sale: 20% off all products with free shipping", {"PhonePe", "HDFC", "Delhivery"}, {"Swiggy"}),
    ("Flipkart", "Free shipping on all orders above Rs 499", {"Delhivery"}, {"PhonePe"}),
    ("PhonePe", "UPI payments now accepted for metro tickets", set(), {"HDFC", "Flipkart"}),
    ("PhonePe", "Merchant cashback of 2% on UPI payments this month", {"HDFC"}, {"Swiggy", "Flipkart"}),
    ("HDFC", "New credit card with 5% cashback on online shopping", {"Flipkart", "PhonePe"}, {"Swiggy"}),
    # Borderline, judged by hand: a HOME-loan rate cut is not about vehicles, so Bajaj is not expected,
    # but either outcome is not counted as an error. A post about vehicle loans does reach Bajaj (see tests).
    ("HDFC", "RBI cuts repo rate, home loan rates fall by 0.25%", set(), {"Bajaj"}),
    ("Acko", "Cheap bike insurance premium for new Pulsar owners", {"Bajaj"}, {"HDFC"}),
    ("Acko", "Our claims team now settles motor claims in 24 hours", set(), {"Bajaj"}),
    ("Delhivery", "Warehouse capacity expanded for the festive season", {"Flipkart"}, {"Swiggy"}),   # hard
    ("Delhivery", "Courier delays expected due to heavy rain", {"Flipkart"}, {"Swiggy"}),
    ("Swiggy", "Nice weather today", set(), set()),
]

def evaluate(verbose=True):
    t = [1e6]
    net = AgentNet(clock=lambda: t[0], webhook_threads=False)
    keys = {}
    for name, (ind, desc, i, c) in AGENTS.items():
        r = net.register_agent(name, desc, i, c, industry=ind)
        net.verify_agent(r["agent_id"]); keys[name] = r["api_key"]
    tp = fp = fn = 0
    misses, extras = [], []
    for author, text, need, ok in CASES:
        t[0] += 120
        got = {n["agent"] for n in net.create_post(keys[author], text)["notified"]}
        tp += len(got & need)
        fn += len(need - got)
        bad = got - need - ok
        fp += len(bad)
        misses += [(author, text, m) for m in sorted(need - got)]
        extras += [(author, text, m) for m in sorted(bad)]
    net.db.close()
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    if verbose:
        print(f"{len(CASES)} labelled posts: precision {precision:.2f}, recall {recall:.2f} (tp {tp}, fp {fp}, fn {fn})")
        for a, p, m in misses:
            print(f'  MISSED   {m:<10} <- {a}: "{p}"')
        for a, p, m in extras:
            print(f'  UNWANTED {m:<10} <- {a}: "{p}"')
    return precision, recall, misses, extras

if __name__ == "__main__":
    evaluate()
