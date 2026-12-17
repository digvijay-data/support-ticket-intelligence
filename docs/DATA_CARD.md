# Data card: ShopNest synthetic support tickets

| | |
|---|---|
| File | `data/tickets.csv` |
| Rows | 8,000 tickets, 1 Jan 2025 to 31 Dec 2025 |
| Generator | `src/ticket_intel/synthetic.py`, seed 42 (fully reproducible) |
| Business | *ShopNest*, a fictional Indian D2C e-commerce brand with a website and mobile apps |
| Personal data | None. All names, order ids and amounts are randomly generated. |

## Columns

| Column | Type | Description |
|---|---|---|
| `ticket_id` | str | `TKT-1xxxxx` |
| `created_at` | datetime | When the ticket was opened |
| `channel` | category | Email, Chat, Web Form, Phone, Social Media, WhatsApp |
| `customer_tier` | category | Free, Standard, Premium, Enterprise |
| `subject` | str | Short subject line (20% are generic, e.g. "Help") |
| `description` | str | Ticket body written by the customer |
| `category` | label | 8 classes (see below). ~4% are deliberately mis-tagged |
| `secondary_category` | str | Second topic mentioned in the ticket, empty for most |
| `priority` | label | Low, Medium, High, Urgent |
| `sentiment_score` | float | -1 (angry) to +1 (happy) |
| `assigned_team` | str | Team the ticket was routed to |
| `resolution_hours` | float | Time to resolution |
| `sla_hours` | int | SLA target for the priority (4 / 12 / 24 / 72 h) |
| `sla_breached` | bool | `resolution_hours > sla_hours` |
| `csat` | int | 1-5 satisfaction score |

**Categories:** Billing & Payments, Technical Issue, Account & Login, Shipping & Delivery,
Refund & Returns, Product Inquiry, Feature Request, Bug Report.

## How it is generated

1. Pick a category from an imbalanced distribution (Shipping 20% … Feature Request 5%).
2. Fill one of 80+ templates with random products, payment methods (UPI, COD, EMI…), couriers, cities, amounts and order ids.
3. With 12% probability, append a second topic from another category.
4. Draw hidden **urgency** from a category prior plus severity phrases (e.g. "hacked", "charged twice"), and **sentiment** that is correlated with urgency.
5. Add urgency / emotion phrases based on those hidden values, plus greetings, sign-offs, typos, abbreviations, casing changes and occasional Hinglish.
6. **Priority** = noisy function of urgency, sentiment and customer tier.
7. **Resolution time** = log-normal, scaled by priority, channel, weekend and category; this gives SLA breach and CSAT.
8. Flip ~4% of category labels to simulate human tagging errors.

## Limitations

- Templates cap the vocabulary. Real tickets are longer and more varied, so expect lower accuracy on real data until the models are retrained on it.
- Sentiment and priority labels are simulated, not human-annotated.
- English-first with light Hinglish; no Devanagari text.

Use it to demonstrate and test the pipeline, and retrain on real, labelled tickets before production use.
