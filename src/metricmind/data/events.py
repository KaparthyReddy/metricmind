"""Planted business events. The generator bakes each of them into the data, the documents
(batch 3) explain them, and the evaluation suite checks that the agents can find and explain
them. Keeping them in one place keeps data, documents and tests consistent."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

START = date(2023, 1, 1)
END = date(2025, 12, 31)          # the warehouse "as of" date

# EMEA online checkout outage (incident INC-2417) and the weeks after it
OUTAGE = (date(2025, 8, 12), date(2025, 8, 26))
OUTAGE_FACTOR = 0.45              # online orders in EMEA during the outage
RECOVERY = (date(2025, 8, 27), date(2025, 9, 2))
RECOVERY_FACTOR = 0.80

# Outerwear sizing-chart error: returns triple for items sold in this window
OUTERWEAR_SPIKE = (date(2025, 1, 2), date(2025, 2, 28))
OUTERWEAR_RETURN_MULT = 3.0

# Black Friday weekends: 30% off everything, 1.8x demand
BLACK_FRIDAY = [
    (date(2023, 11, 24), date(2023, 11, 27)),
    (date(2024, 11, 29), date(2024, 12, 2)),
    (date(2025, 11, 28), date(2025, 12, 1)),
]
BF_DISCOUNT = 0.30
BF_DEMAND = 1.8

# Summer sale every year, 1-14 July: at least 15% off
SUMMER_SALE_DISCOUNT = 0.15

# Marketplace channel launch dates by region
MARKETPLACE_LAUNCH = {
    "APAC": date(2024, 4, 1),
    "NA": date(2024, 9, 1),
    "EMEA": date(2024, 9, 1),
    "LATAM": date(2024, 9, 1),
}

# EMEA electronics supply delay in December 2024: fewer sales, more stockouts
SUPPLY_DELAY = (date(2024, 12, 2), date(2024, 12, 31))
SUPPLY_DROP = 0.30
SUPPLY_STOCKOUT_P = 0.35


def in_window(d: date, start: date, end: date) -> bool:
    return start <= d <= end


def in_black_friday(d: date) -> bool:
    return any(in_window(d, s, e) for s, e in BLACK_FRIDAY)


def in_summer_sale(d: date) -> bool:
    return d.month == 7 and d.day <= 14


@dataclass(frozen=True)
class PlantedEvent:
    id: str
    title: str
    start: date
    end: date
    scope: dict
    effect: str
    doc: str                      # id of the document that explains it


EVENTS = [
    PlantedEvent("EVT-OUTAGE-EMEA", "EMEA online checkout outage (INC-2417)", OUTAGE[0], OUTAGE[1],
                 {"region": "EMEA", "channel": "online"}, "online orders down 55%", "postmortem-inc-2417"),
    PlantedEvent("EVT-RECOVERY-EMEA", "EMEA online partial recovery", RECOVERY[0], RECOVERY[1],
                 {"region": "EMEA", "channel": "online"}, "online orders down 20%", "postmortem-inc-2417"),
    PlantedEvent("EVT-OUTERWEAR-RETURNS", "Outerwear sizing chart error", OUTERWEAR_SPIKE[0], OUTERWEAR_SPIKE[1],
                 {"category": "Outerwear"}, "return probability tripled, mostly 'wrong_size'", "quality-memo-outerwear-sizing"),
    PlantedEvent("EVT-BF-2023", "Black Friday 2023", BLACK_FRIDAY[0][0], BLACK_FRIDAY[0][1],
                 {}, "30% discount, demand x1.8", "discount-policy"),
    PlantedEvent("EVT-BF-2024", "Black Friday 2024", BLACK_FRIDAY[1][0], BLACK_FRIDAY[1][1],
                 {}, "30% discount, demand x1.8", "discount-policy"),
    PlantedEvent("EVT-BF-2025", "Black Friday 2025", BLACK_FRIDAY[2][0], BLACK_FRIDAY[2][1],
                 {}, "30% discount, demand x1.8", "discount-policy"),
    PlantedEvent("EVT-MARKETPLACE-APAC", "Marketplace launch in APAC", MARKETPLACE_LAUNCH["APAC"], END,
                 {"region": "APAC", "channel": "marketplace"}, "new channel, 12% share", "marketplace-launch-memo"),
    PlantedEvent("EVT-MARKETPLACE-GLOBAL", "Marketplace launch in NA, EMEA and LATAM", MARKETPLACE_LAUNCH["NA"], END,
                 {"channel": "marketplace"}, "new channel, 12% share", "marketplace-launch-memo"),
    PlantedEvent("EVT-SUPPLY-EMEA", "EMEA electronics supply delay", SUPPLY_DELAY[0], SUPPLY_DELAY[1],
                 {"region": "EMEA", "category": "Electronics"}, "stockouts up, sales down", "supply-delay-dec-2024"),
]
