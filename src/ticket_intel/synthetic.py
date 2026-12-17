"""Synthetic customer-support ticket generator.

Produces realistic, noisy support tickets for a fictional Indian D2C
e-commerce + mobile-app business ("ShopNest"). The generator is fully
seeded, so the same seed always yields the same dataset.

Why synthetic? Real support tickets contain personal data and are almost
never published with labels. This generator models the things that make
real tickets hard to classify:

* many phrasings per intent, with optional greetings / sign-offs
* typos, lowercase-only writing, SMS-style abbreviations and a bit of Hinglish
* tickets that mention two topics (e.g. a payment failure *and* a delivery)
* ~4% label noise, the way human agents mis-tag tickets in real help desks
* priority, SLA and resolution time driven by latent factors
  (urgency, sentiment, customer tier, channel), not by the category alone
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

CATEGORIES = [
    "Billing & Payments",
    "Technical Issue",
    "Account & Login",
    "Shipping & Delivery",
    "Refund & Returns",
    "Product Inquiry",
    "Feature Request",
    "Bug Report",
]

PRIORITIES = ["Low", "Medium", "High", "Urgent"]
CHANNELS = ["Email", "Chat", "Web Form", "Phone", "Social Media", "WhatsApp"]
TIERS = ["Free", "Standard", "Premium", "Enterprise"]

# Slot values -------------------------------------------------------------
PRODUCTS = [
    "wireless earbuds", "running shoes", "smart watch", "air fryer", "cotton kurta",
    "laptop backpack", "mixer grinder", "phone case", "yoga mat", "LED desk lamp",
    "bluetooth speaker", "pressure cooker", "denim jacket", "water purifier",
    "office chair", "skincare kit", "trimmer", "power bank", "saree", "tea set",
]
PAY_METHODS = ["UPI", "credit card", "debit card", "net banking", "wallet", "EMI", "COD"]
APP_PARTS = ["checkout page", "cart", "home screen", "search", "order history",
             "wishlist", "payment screen", "notifications", "profile page", "product page"]
DEVICES = ["Android app", "iPhone app", "website", "mobile browser", "tablet app"]
COURIERS = ["BlueDart", "Delhivery", "Ekart", "XpressBees", "India Post", "DTDC"]
CITIES = ["Mumbai", "Delhi", "Bengaluru", "Pune", "Jaipur", "Lucknow", "Kochi",
          "Indore", "Hyderabad", "Chennai", "Kolkata", "Ahmedabad", "Chandigarh"]
FEATURES = ["dark mode", "order tracking on WhatsApp", "split payment", "Hindi language support",
            "saved addresses for gifting", "price drop alerts", "a size guide", "scheduled delivery",
            "invoice download for GST", "family account sharing", "voice search", "compare products"]
ERRORS = ["error 500", "'something went wrong'", "a blank white screen", "an endless loader",
          "'session expired'", "error code PAY_402", "'network error, try again'", "a crash"]

# Templates per category ---------------------------------------------------
# {p}=product {pm}=payment method {a}=amount {o}=order id {d}=device {ap}=app part
# {c}=courier {city}=city {f}=feature {e}=error {n}=number of days
TEMPLATES: dict[str, list[str]] = {
    "Billing & Payments": [
        "I was charged twice for order {o}. Rs {a} got debited two times from my {pm}.",
        "Payment of Rs {a} via {pm} failed but the money was deducted from my account.",
        "My {pm} payment is showing pending for {n} days. Order {o} is still not confirmed.",
        "Why is there an extra charge of Rs {a} on my invoice? I did not opt for any add-on.",
        "Coupon code was applied but final bill still shows full amount Rs {a}.",
        "The GST on my invoice for order {o} is wrong. Please send a corrected bill.",
        "Amount debited Rs {a} through {pm} but order {o} shows payment failed.",
        "I want to change my EMI plan, the interest charged is more than what was shown.",
        "My subscription got auto-renewed and I was billed Rs {a} without any reminder.",
        "Cashback of Rs {a} promised on {pm} payment has not been credited yet.",
        "Unable to pay using {pm}, transaction keeps getting declined at the last step.",
    ],
    "Technical Issue": [
        "The {d} keeps crashing when I open the {ap}.",
        "{d} is very slow, the {ap} takes more than a minute to load.",
        "I get {e} whenever I try to open the {ap} on the {d}.",
        "Images are not loading on the {ap}. Tried clearing cache and reinstalling the {d}.",
        "The {d} is not working after the latest update. It just shows {e}.",
        "Notifications are not coming on my {d} even though they are turned on.",
        "Unable to upload photos for my review, the {d} freezes every time.",
        "The {ap} on the {d} is stuck, nothing happens when I tap on any button.",
        "OTP is not received on my phone so I cannot complete anything on the {d}.",
        "The {d} logs me out automatically and then shows {e}.",
    ],
    "Account & Login": [
        "I cannot log in to my account. It says invalid password even after resetting it.",
        "Forgot password link is not coming to my email. Please help me access my account.",
        "My account has been locked after multiple attempts. How do I unlock it?",
        "I want to change the registered mobile number on my account.",
        "Someone else logged into my account and placed an order {o}. Please secure it.",
        "Please delete my account and all my personal data permanently.",
        "I have two accounts with the same email, can you merge them?",
        "Unable to update my email address in profile, it says email already in use.",
        "My account got blocked without any reason. I have orders pending in it.",
        "Login with Google is not working, it redirects back to the sign in page.",
        "I suspect my account is hacked, my saved addresses and phone number were changed.",
    ],
    "Shipping & Delivery": [
        "My order {o} was supposed to be delivered {n} days ago but it has not arrived.",
        "Tracking for order {o} shows delivered but I never received the {p}.",
        "{c} has not updated tracking for {n} days. Where is my {p}?",
        "The delivery agent from {c} is asking for extra money for delivery in {city}.",
        "I want to change the delivery address for order {o} to {city}.",
        "Order {o} shows out for delivery since {n} days but no one came.",
        "The package arrived damaged, the box of the {p} was completely torn.",
        "Can you deliver order {o} faster? I need the {p} before this weekend.",
        "Is delivery available to my pin code in {city}? It shows not serviceable.",
        "Received someone else's package instead of my {p}. Order {o}.",
        "{c} courier marked my order {o} as undeliverable but I was at home.",
    ],
    "Refund & Returns": [
        "I returned the {p} {n} days ago but still have not received my refund of Rs {a}.",
        "I want to return the {p}, it does not fit. How do I schedule a pickup?",
        "Return pickup for order {o} was cancelled twice by the courier.",
        "Refund was processed to {pm} but the money has not reached my account.",
        "The {p} I received is defective. I want a replacement, not a refund.",
        "Why was my return request for the {p} rejected? The product is unused.",
        "Please refund Rs {a} for the missing item in order {o}.",
        "I cancelled order {o} before shipping, when will I get my Rs {a} back?",
        "Exchange for the {p} in a different size, how long will it take?",
        "Refund status shows completed but bank says no money received for order {o}.",
    ],
    "Product Inquiry": [
        "Is the {p} available in a larger size or another colour?",
        "What is the warranty period for the {p}?",
        "Does the {p} come with an original bill and brand warranty?",
        "Can you tell me the material and care instructions for the {p}?",
        "When will the {p} be back in stock? It has been out of stock for {n} days.",
        "Is the {p} compatible with my existing setup? Please share specifications.",
        "Are there any bank offers on the {p} if I pay with {pm}?",
        "Is the {p} original? The price looks too low compared to other sites.",
        "Do you offer installation for the {p} in {city}?",
        "What is the difference between the two models of {p} listed on the site?",
    ],
    "Feature Request": [
        "It would be great if you could add {f} in the app.",
        "Please add {f}, it will make shopping much easier.",
        "Suggestion: support for {f} on the {d}.",
        "Can you introduce {f}? Other apps already have it.",
        "I would love to see {f}. Currently I have to do it manually.",
        "Requesting {f} for business customers like us.",
        "Any plans to launch {f}? Many of my friends also want it.",
        "Feedback: the {ap} needs {f}.",
    ],
    "Bug Report": [
        "Bug: the price on the {ap} shows Rs {a} but the cart shows a different amount.",
        "Found a bug. Applying a coupon on the {d} removes items from the cart.",
        "The filter on the {ap} does not work, sorting by price shows random order.",
        "Wrong delivery date is displayed on the {ap} for every product.",
        "Bug in {d}: quantity resets to 1 every time I go back to the cart.",
        "Search results show products that are out of stock even with the in-stock filter on.",
        "The {ap} shows another customer's name in the order summary. Looks like a bug.",
        "When I switch language the {ap} text overlaps and buttons are hidden.",
        "The back button on the {d} takes me to the home screen instead of the previous page.",
        "Reproducible bug: adding to wishlist from the {ap} adds a different product.",
    ],
}

OPENERS = ["", "", "", "Hi, ", "Hello team, ", "Dear support, ", "Hi there. ", "Good morning, ",
           "Namaste, ", "Hey, ", "To whom it may concern, "]
CLOSERS = ["", "", "", " Thanks.", " Please help.", " Thank you.", " Regards.",
           " Waiting for your reply.", " Please look into this.", " Kindly resolve asap."]
URGENT_ADD = [" This is urgent!", " I need this resolved today.", " Please treat this as urgent.",
              " This is the third time I am contacting you.", " I will file a complaint in consumer court.",
              " Extremely disappointed, fix this immediately.", " ASAP please!!"]
NEG_ADD = [" Very bad experience.", " Worst service ever.", " I am really frustrated.",
           " Totally unacceptable.", " Not happy at all with ShopNest.", " Pathetic support."]
MILD_URGENT = [" Please resolve this soon.", " Need help quickly.", " Kindly prioritise this.",
               " It is affecting my work.", " Waiting since morning."]
NO_RUSH = [" No rush.", " Whenever you get time.", " Just curious.", " Not urgent."]
POS_ADD = [" Love your app otherwise.", " You guys are usually great.", " Thanks for the quick help last time.",
           " Big fan of ShopNest.", " Keep up the good work."]
HINGLISH = [" Jaldi help karo please.", " Kab tak hoga?", " Bahut problem ho rahi hai.",
            " Kya karna chahiye?", " Please dekh lo."]

ABBREVIATIONS = {"please": "pls", "you": "u", "are": "r", "your": "ur", "because": "bcoz",
                 "message": "msg", "received": "recvd", "account": "acct", "thanks": "thx"}

SUBJECTS = {
    "Billing & Payments": ["Payment issue", "Charged twice", "Invoice problem", "Money deducted", "Billing query"],
    "Technical Issue": ["App not working", "Technical problem", "App crash", "Error on app", "Website slow"],
    "Account & Login": ["Login problem", "Account locked", "Account help", "Cannot sign in", "Security concern"],
    "Shipping & Delivery": ["Where is my order", "Delivery delay", "Order not received", "Courier issue", "Shipping"],
    "Refund & Returns": ["Refund not received", "Return request", "Refund status", "Replacement", "Return pickup"],
    "Product Inquiry": ["Product question", "Query", "Stock availability", "Warranty", "Product details"],
    "Feature Request": ["Suggestion", "Feature request", "Feedback", "Idea", "Request"],
    "Bug Report": ["Bug report", "Found a bug", "Something is wrong", "Glitch", "Issue on app"],
}

# How urgent each category tends to be (latent prior, 0..1)
CATEGORY_URGENCY = {
    "Billing & Payments": 0.62, "Technical Issue": 0.5, "Account & Login": 0.55,
    "Shipping & Delivery": 0.52, "Refund & Returns": 0.5, "Product Inquiry": 0.18,
    "Feature Request": 0.08, "Bug Report": 0.4,
}
TEAM = {
    "Billing & Payments": "Payments Ops", "Technical Issue": "Tech Support L1",
    "Account & Login": "Trust & Safety", "Shipping & Delivery": "Logistics",
    "Refund & Returns": "Returns Desk", "Product Inquiry": "Sales Support",
    "Feature Request": "Product Team", "Bug Report": "Tech Support L2",
}
# Phrases that make a ticket intrinsically more (or less) severe than its category prior
SEVERITY_TERMS = {
    "hacked": 0.3, "someone else logged": 0.3, "charged twice": 0.25, "deducted": 0.2, "debited": 0.2,
    "locked": 0.15, "blocked": 0.15, "never received": 0.2, "damaged": 0.15, "crash": 0.15,
    "another customer": 0.25, "extra money": 0.15, "not arrived": 0.1, "defective": 0.1,
    "suggestion": -0.1, "would be great": -0.1, "colour": -0.1, "warranty": -0.05,
}
SLA_HOURS = {"Urgent": 4, "High": 12, "Medium": 24, "Low": 72}


@dataclass
class GeneratorConfig:
    n_tickets: int = 8000
    seed: int = 42
    label_noise: float = 0.04
    multi_topic_rate: float = 0.12
    start_date: str = "2025-01-01"
    days: int = 365


def _fill(template: str, rng: random.Random) -> str:
    return template.format(
        p=rng.choice(PRODUCTS), pm=rng.choice(PAY_METHODS), a=rng.choice(
            [199, 349, 499, 799, 999, 1299, 1499, 2199, 2999, 4599, 8999, 12499]),
        o=f"SN{rng.randint(1000000, 9999999)}", d=rng.choice(DEVICES), ap=rng.choice(APP_PARTS),
        c=rng.choice(COURIERS), city=rng.choice(CITIES), f=rng.choice(FEATURES),
        e=rng.choice(ERRORS), n=rng.choice([2, 3, 4, 5, 7, 10, 12, 15]),
    )


def _typo(word: str, rng: random.Random) -> str:
    if len(word) < 4:
        return word
    i = rng.randrange(1, len(word) - 1)
    op = rng.random()
    if op < 0.4:  # swap
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op < 0.7:  # drop
        return word[:i] + word[i + 1:]
    return word[:i] + word[i] + word[i:]  # double


def _noisify(text: str, rng: random.Random) -> str:
    words = text.split(" ")
    if rng.random() < 0.25:
        words = [ABBREVIATIONS.get(w.lower(), w) if rng.random() < 0.6 else w for w in words]
    if rng.random() < 0.35:
        words = [_typo(w, rng) if rng.random() < 0.06 else w for w in words]
    text = " ".join(words)
    if rng.random() < 0.15:
        text = text.lower()
    if rng.random() < 0.05:
        text = text.upper()
    return text


def generate_tickets(cfg: GeneratorConfig | None = None) -> pd.DataFrame:
    """Generate a labelled ticket dataset as a DataFrame."""
    cfg = cfg or GeneratorConfig()
    rng = random.Random(cfg.seed)
    nrng = np.random.default_rng(cfg.seed)

    # Imbalanced category mix, like a real help desk
    weights = np.array([0.17, 0.14, 0.11, 0.2, 0.15, 0.1, 0.05, 0.08])
    start = datetime.fromisoformat(cfg.start_date)
    rows = []
    for i in range(cfg.n_tickets):
        cat = nrng.choice(CATEGORIES, p=weights / weights.sum())
        body = _fill(rng.choice(TEMPLATES[cat]), rng)

        second_cat = None
        if rng.random() < cfg.multi_topic_rate:
            second_cat = rng.choice([c for c in CATEGORIES if c != cat])
            extra = _fill(rng.choice(TEMPLATES[second_cat]), rng)
            body += " Also, " + extra[0].lower() + extra[1:]

        tier = nrng.choice(TIERS, p=[0.35, 0.35, 0.22, 0.08])
        channel = nrng.choice(CHANNELS, p=[0.3, 0.25, 0.15, 0.1, 0.08, 0.12])

        # Latent drivers
        prior = CATEGORY_URGENCY[cat] + sum(w for t, w in SEVERITY_TERMS.items() if t in body.lower())
        urgency = float(np.clip(nrng.normal(prior, 0.15), 0, 1))
        sentiment = float(np.clip(nrng.normal(0.1 - 0.6 * urgency, 0.3), -1, 1))

        if urgency > 0.7 and rng.random() < 0.75:
            body += rng.choice(URGENT_ADD)
        elif urgency > 0.5 and rng.random() < 0.5:
            body += rng.choice(MILD_URGENT)
        elif urgency < 0.25 and rng.random() < 0.35:
            body += rng.choice(NO_RUSH)
        if sentiment < -0.35 and rng.random() < 0.65:
            body += rng.choice(NEG_ADD)
        elif sentiment > 0.35 and rng.random() < 0.6:
            body += rng.choice(POS_ADD)
        if rng.random() < 0.06:
            body += rng.choice(HINGLISH)

        text = _noisify(rng.choice(OPENERS) + body + rng.choice(CLOSERS), rng)
        subject = rng.choice(SUBJECTS[cat])
        if rng.random() < 0.2:
            subject = rng.choice(["Help", "Issue", "Urgent", "Complaint", "Query", "Order " + f"SN{rng.randint(1000000, 9999999)}"])

        # Priority from a noisy score
        tier_boost = {"Free": -0.05, "Standard": 0.0, "Premium": 0.07, "Enterprise": 0.15}[tier]
        score = 0.65 * urgency - 0.2 * sentiment + tier_boost + nrng.normal(0, 0.08)
        priority = ("Urgent" if score > 0.62 else "High" if score > 0.45
                    else "Medium" if score > 0.25 else "Low")

        created = start + timedelta(days=int(nrng.integers(0, cfg.days)),
                                    hours=int(nrng.integers(0, 24)), minutes=int(nrng.integers(0, 60)))
        # Resolution time (hours): log-normal, faster for urgent, slower on weekends / email
        base = {"Urgent": 3, "High": 9, "Medium": 20, "Low": 40}[priority]
        ch_mult = {"Chat": 0.7, "Phone": 0.6, "WhatsApp": 0.8, "Email": 1.3,
                   "Web Form": 1.2, "Social Media": 0.9}[channel]
        wk_mult = 1.35 if created.weekday() >= 5 else 1.0
        cat_mult = 1.6 if cat in ("Refund & Returns", "Bug Report") else 1.0
        if second_cat:
            cat_mult *= 1.3
        resolution_h = float(nrng.lognormal(np.log(base * ch_mult * wk_mult * cat_mult), 0.55))
        sla_breached = resolution_h > SLA_HOURS[priority]

        csat = np.clip(round(4.3 + 0.9 * sentiment - (1.1 if sla_breached else 0) + nrng.normal(0, 0.6)), 1, 5)

        label = cat
        if rng.random() < cfg.label_noise:  # human mis-tagging
            label = rng.choice([c for c in CATEGORIES if c != cat])

        rows.append({
            "ticket_id": f"TKT-{100000 + i}",
            "created_at": created,
            "channel": channel,
            "customer_tier": tier,
            "subject": subject,
            "description": text,
            "category": label,
            "secondary_category": second_cat or "",
            "priority": priority,
            "sentiment_score": round(float(sentiment), 3),
            "assigned_team": TEAM[label],
            "resolution_hours": round(resolution_h, 2),
            "sla_hours": SLA_HOURS[priority],
            "sla_breached": bool(sla_breached),
            "csat": int(csat),
        })

    df = pd.DataFrame(rows).sort_values("created_at").reset_index(drop=True)
    return df
