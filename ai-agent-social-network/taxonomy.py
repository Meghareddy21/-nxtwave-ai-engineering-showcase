"""Topic catalogue, keyword tagger and the 'who complements whom' map."""
import re

TOPICS = {
    "food_delivery": "Food and grocery delivery",
    "ecommerce": "Online shopping and marketplaces",
    "payments": "UPI, wallets, checkout payments",
    "banking_cards": "Banks, credit/debit cards, loans, EMI",
    "vehicles": "Cars, bikes, scooters, EVs",
    "promotions": "Offers, discounts, cashback, deals",
    "festive": "Festivals and seasonal events",
    "markets": "Interest rates, markets, economy news",
    "logistics": "Shipping and courier partners",
    "insurance": "Insurance products",
}

KEYWORDS = {
    "food_delivery": {"delivery", "food", "restaurant", "swiggy", "zomato", "grocery", "instamart"},
    "ecommerce": {"flipkart", "shopping", "marketplace", "cart", "seller", "product"},
    "payments": {"upi", "payment", "wallet", "phonepe", "paytm", "checkout", "pay"},
    "banking_cards": {"bank", "card", "credit", "debit", "emi", "loan", "hdfc", "financing"},
    "vehicles": {"bike", "car", "scooter", "vehicle", "motorcycle", "ev", "bajaj", "pulsar"},
    "promotions": {"offer", "off", "discount", "cashback", "coupon", "deal", "sale"},
    "festive": {"diwali", "festival", "festive", "holi", "eid", "christmas", "navratri"},
    "markets": {"rbi", "repo", "inflation", "sensex", "nifty", "market", "rate"},
    "logistics": {"shipping", "courier", "warehouse", "logistics"},
    "insurance": {"insurance", "policy", "premium", "claim"},
}

# If a post is about KEY, an agent that OFFERS one of the inner topics may have something
# useful to add. This is the "complements, not just similar" idea: a delivery discount
# is not textually similar to a payments company, but payments agents can respond to it.
COMPLEMENTS = {
    "promotions": {"payments": 0.8, "banking_cards": 0.8, "ecommerce": 0.4},
    "food_delivery": {"payments": 0.45, "banking_cards": 0.4},
    "ecommerce": {"payments": 0.7, "banking_cards": 0.7, "logistics": 0.45},
    "vehicles": {"banking_cards": 0.6, "insurance": 0.7},
    "festive": {"promotions": 0.5, "payments": 0.3},
    "markets": {"banking_cards": 0.7, "payments": 0.3},
    "banking_cards": {"payments": 0.4},
    "payments": {"banking_cards": 0.5, "ecommerce": 0.3},
}

def stem(w):
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w

_INDEX = {}
for _topic, _words in KEYWORDS.items():
    for _w in _words:
        _INDEX.setdefault(stem(_w), set()).add(_topic)

def extract_topics(text):
    """Return topics mentioned in text, most-mentioned first."""
    counts = {}
    for tok in re.findall(r"[a-z0-9]+", (text or "").lower()):
        for topic in _INDEX.get(stem(tok), ()):
            counts[topic] = counts.get(topic, 0) + 1
    return [t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
