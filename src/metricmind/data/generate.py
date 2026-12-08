"""Deterministic synthetic retail warehouse (DuckDB).

Three years of daily sales for 40 stores in 4 regions, with weekly and yearly seasonality,
growth, channels, promotions, returns, weekly inventory snapshots and daily marketing spend,
plus the planted events from events.py. Same seed + scale = same data. `scale` multiplies the
business volume (1.0 is about 440k order lines; 0.25 is a fast test size)."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import events as ev

GENERATOR_VERSION = "1"
EPOCH_ORD = date(1970, 1, 1).toordinal()

REGION_COUNTRIES = {
    "NA": {"US": 8, "CA": 3},
    "EMEA": {"UK": 4, "DE": 4, "FR": 3, "AE": 2},
    "APAC": {"JP": 4, "AU": 3, "IN": 3, "SG": 2},
    "LATAM": {"BR": 2, "MX": 2},
}
COUNTRY_MULT = {"US": 1.3, "CA": 0.9, "UK": 1.1, "DE": 1.0, "FR": 0.9, "AE": 0.8,
                "JP": 1.1, "AU": 0.8, "IN": 0.9, "SG": 0.7, "BR": 0.8, "MX": 0.7}
CITIES = {
    "US": ["New York", "Chicago", "Austin", "Seattle", "Denver", "Atlanta", "Boston", "Los Angeles"],
    "CA": ["Toronto", "Vancouver", "Montreal"],
    "UK": ["London", "Manchester", "Leeds", "Glasgow"],
    "DE": ["Berlin", "Munich", "Hamburg", "Cologne"],
    "FR": ["Paris", "Lyon", "Marseille"],
    "AE": ["Dubai", "Abu Dhabi"],
    "JP": ["Tokyo", "Osaka", "Nagoya", "Fukuoka"],
    "AU": ["Sydney", "Melbourne", "Brisbane"],
    "IN": ["Mumbai", "Bengaluru", "Delhi"],
    "SG": ["Singapore", "Jurong"],
    "BR": ["Sao Paulo", "Rio"],
    "MX": ["Mexico City", "Guadalajara"],
}
SUFFIX = ["Central", "Mall", "High Street", "Plaza", "Harbor", "Park"]
FORMATS = ["flagship", "standard", "outlet"]
FORMAT_MULT = {"flagship": 1.6, "standard": 1.0, "outlet": 0.7}
CHANNELS = ["in_store", "online", "marketplace"]

# category -> (subcategories, base price, brand pool)
CATEGORIES = {
    "Apparel": (["Tops", "Bottoms"], 40, ["Aurora", "Zenith", "Meridian"]),
    "Outerwear": (["Jackets", "Coats"], 160, ["NorthPeak", "Aurora", "Zenith"]),
    "Footwear": (["Sneakers", "Boots"], 90, ["Stride", "Meridian", "Aurora"]),
    "Electronics": (["Audio", "Wearables"], 140, ["Voltix", "Zenith", "Lumen"]),
    "Home": (["Kitchen", "Decor"], 55, ["Hearth", "Lumen", "Meridian"]),
    "Beauty": (["Skincare", "Fragrance"], 30, ["Lumen", "Velour", "Aurora"]),
    "Sports": (["Fitness", "Outdoor"], 70, ["Stride", "NorthPeak", "Voltix"]),
    "Accessories": (["Bags", "Watches"], 85, ["Velour", "Meridian", "Hearth"]),
}
CAT_NAMES = list(CATEGORIES)
CAT_OUTER = CAT_NAMES.index("Outerwear")
CAT_ELEC = CAT_NAMES.index("Electronics")
CAT_APPAREL_LIKE = [CAT_NAMES.index(c) for c in ("Apparel", "Outerwear", "Footwear")]

CAT_SEASON = np.ones((len(CAT_NAMES), 12))
for _m in (11, 12, 1, 2):
    CAT_SEASON[CAT_OUTER, _m - 1] = 1.8
for _m in (3, 10):
    CAT_SEASON[CAT_OUTER, _m - 1] = 1.1
for _m in (5, 6, 7, 8):
    CAT_SEASON[CAT_OUTER, _m - 1] = 0.5
for _m in (4, 5, 6, 7, 8):
    CAT_SEASON[CAT_NAMES.index("Sports"), _m - 1] = 1.3
for _m in (11, 12):
    CAT_SEASON[CAT_ELEC, _m - 1] = 1.5
CAT_SEASON[CAT_NAMES.index("Beauty"), 11] = 1.4
CAT_SEASON[CAT_NAMES.index("Home"), 10] = 1.2

DOW = [0.85, 0.85, 0.90, 0.95, 1.10, 1.25, 1.15]          # Monday .. Sunday
RET_BASE = np.array([0.10, 0.09, 0.12, 0.05, 0.04, 0.03, 0.06, 0.05])
CHAN_RET = np.array([0.6, 1.6, 1.4])
REASONS = ["wrong_size", "defective", "not_as_described", "changed_mind"]
REASON_PROBS = [
    [0.50, 0.10, 0.15, 0.25],     # apparel-like
    [0.05, 0.50, 0.25, 0.20],     # electronics
    [0.05, 0.20, 0.30, 0.45],     # everything else
    [0.85, 0.03, 0.07, 0.05],     # outerwear during the sizing-chart error
]

FIRST = ["Ava", "Liam", "Noah", "Emma", "Mia", "Lucas", "Zoe", "Ethan", "Ivy", "Owen", "Nora", "Leo",
         "Aria", "Ezra", "Maya", "Finn", "Ruby", "Jack", "Lena", "Omar", "Priya", "Hiro", "Sofia", "Diego",
         "Amara", "Chen", "Yara", "Kofi", "Elif", "Arjun"]
LAST = ["Smith", "Garcia", "Khan", "Nguyen", "Muller", "Rossi", "Tanaka", "Silva", "Brown", "Singh",
        "Cohen", "Ivanov", "Lopez", "Wang", "Dubois", "Jones", "Okafor", "Haddad", "Kim", "Patel",
        "Novak", "Larsen", "Costa", "Ali", "Moreau", "Sato", "Reyes", "Fischer", "Murphy", "Park"]

# (channel, campaign, base daily spend at scale 1, CPM, CTR, first day)
CAMPAIGNS = [
    ("online", "search_brand", 2200, 6.0, 0.045, ev.START),
    ("online", "search_generic", 3500, 9.0, 0.022, ev.START),
    ("online", "social_paid", 2700, 7.0, 0.012, ev.START),
    ("online", "email_crm", 750, 1.5, 0.030, ev.START),
    ("marketplace", "marketplace_ads", 1700, 5.0, 0.020, ev.MARKETPLACE_LAUNCH["APAC"]),
    ("in_store", "local_print", 1500, 4.0, 0.003, ev.START),
    ("in_store", "out_of_home", 1200, 3.0, 0.001, ev.START),
]


def _ords_to_dates(ords: np.ndarray) -> pd.Series:
    return pd.to_datetime(np.asarray(ords, dtype="int64") - EPOCH_ORD, unit="D")


# ----------------------------------------------------------------------------- dimensions
def _build_stores(rng: np.random.Generator) -> pd.DataFrame:
    rows, sid = [], 1
    for region, countries in REGION_COUNTRIES.items():
        for country, n in countries.items():
            for k in range(n):
                fmt = FORMATS[sid - 1] if sid <= 3 else str(rng.choice(FORMATS, p=[0.2, 0.55, 0.25]))
                city = CITIES[country][k % len(CITIES[country])]
                base = 6.0 * COUNTRY_MULT[country] * FORMAT_MULT[fmt] * float(rng.lognormal(0, 0.25))
                rows.append(dict(store_id=sid, store_name=f"{city} {SUFFIX[k % len(SUFFIX)]} #{sid}",
                                 region=region, country=country, city=city, store_format=fmt,
                                 opened_date=date(2015, 1, 1) + timedelta(days=int(rng.integers(0, 3000))),
                                 base_orders=base))
                sid += 1
    return pd.DataFrame(rows)


def _build_products(rng: np.random.Generator, n: int = 300) -> tuple[pd.DataFrame, np.ndarray]:
    rows = []
    for pid in range(1, n + 1):
        cat_i = (pid - 1) % len(CAT_NAMES)
        cat = CAT_NAMES[cat_i]
        subs, base_price, brands = CATEGORIES[cat]
        sub = subs[((pid - 1) // len(CAT_NAMES)) % 2]
        brand = brands[int(rng.integers(0, 3))]
        price = round(float(base_price * rng.lognormal(0, 0.35)), 2)
        cost = round(price * float(rng.uniform(0.35, 0.65)), 2)
        rows.append(dict(product_id=pid, sku=f"SKU-{pid:05d}", product_name=f"{brand} {sub} {pid}",
                         category=cat, subcategory=sub, brand=brand, list_price=price, unit_cost=cost,
                         cat_idx=cat_i))
    return pd.DataFrame(rows), rng.lognormal(0, 0.8, size=n)


def _build_customers(rng: np.random.Generator, n: int) -> tuple[pd.DataFrame, np.ndarray]:
    seg = rng.choice(["Consumer", "Premium", "Wholesale"], p=[0.70, 0.22, 0.08], size=n)
    countries = list(COUNTRY_MULT)
    cw = np.array([COUNTRY_MULT[c] for c in countries])
    country = rng.choice(countries, p=cw / cw.sum(), size=n)
    first, last = rng.choice(FIRST, size=n), rng.choice(LAST, size=n)
    signup = [date(2019, 1, 1) + timedelta(days=int(d)) for d in rng.integers(0, 2556, size=n)]
    df = pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "segment": seg,
        "signup_date": signup,
        "city": [CITIES[c][int(rng.integers(0, len(CITIES[c])))] for c in country],
        "country": country,
        "full_name": [f"{f} {l}" for f, l in zip(first, last)],
        "email": [f"{f.lower()}.{l.lower()}{i}@example.com" for i, (f, l) in enumerate(zip(first, last), 1)],
        "phone": [f"+1-555-{int(a)}-{int(b)}" for a, b in zip(rng.integers(100, 999, n), rng.integers(1000, 9999, n))],
    })
    weight = {"Consumer": 1.0, "Premium": 2.0, "Wholesale": 3.0}
    activity = rng.lognormal(0, 1.0, size=n) * np.array([weight[s] for s in seg])
    return df, activity / activity.sum()


# ----------------------------------------------------------------------------- facts
def _generate_sales(rng, stores, products, prod_pop, n_cust, cust_w, scale) -> pd.DataFrame:
    S, P = len(stores), len(products)
    base = stores["base_orders"].to_numpy(dtype=float)
    region = stores["region"].to_numpy()
    is_emea = region == "EMEA"
    launch_ord = np.array([ev.MARKETPLACE_LAUNCH[r].toordinal() for r in region])
    price = products["list_price"].to_numpy()
    cost = products["unit_cost"].to_numpy()
    cat_idx = products["cat_idx"].to_numpy()
    is_elec = cat_idx == CAT_ELEC

    chunks, next_order, next_line = [], 1, 1
    for di in range((ev.END - ev.START).days + 1):
        d = ev.START + timedelta(days=di)
        dord = d.toordinal()
        season = 1.0 + 0.18 * np.sin(2 * np.pi * (d.timetuple().tm_yday - 100) / 365.0)
        if date(d.year, 11, 15) <= d <= date(d.year, 12, 24):
            season += 0.30
        bf = ev.in_black_friday(d)
        demand = season * DOW[d.weekday()] * (1.0 + 0.08 * di / 365.0) * (ev.BF_DEMAND if bf else 1.0)

        ms = np.where(dord >= launch_ord, 0.12, 0.0)
        share = np.stack([0.62 * (1 - ms), 0.38 * (1 - ms), ms], axis=1)
        lam = base[:, None] * share * demand * scale
        if ev.in_window(d, *ev.OUTAGE):
            lam[is_emea, 1] *= ev.OUTAGE_FACTOR
        elif ev.in_window(d, *ev.RECOVERY):
            lam[is_emea, 1] *= ev.RECOVERY_FACTOR

        n = rng.poisson(lam)
        flat = n.ravel()
        total = int(flat.sum())
        if total == 0:
            continue
        cell = np.repeat(np.arange(S * 3), flat)
        o_store, o_chan = cell // 3, cell % 3
        lines_per = rng.choice(4, size=total, p=[0.55, 0.28, 0.12, 0.05]) + 1
        o_cust = rng.choice(n_cust, size=total, p=cust_w)
        order_local = np.repeat(np.arange(total), lines_per)
        L = order_local.size
        l_store, l_chan, l_cust = o_store[order_local], o_chan[order_local], o_cust[order_local] + 1
        pw = prod_pop * CAT_SEASON[cat_idx, d.month - 1]
        l_prod = rng.choice(P, size=L, p=pw / pw.sum())

        keep = np.ones(L, dtype=bool)
        if ev.in_window(d, *ev.SUPPLY_DELAY):
            keep &= ~(is_emea[l_store] & is_elec[l_prod] & (rng.random(L) < ev.SUPPLY_DROP))
        order_local, l_store, l_chan, l_cust, l_prod = (a[keep] for a in (order_local, l_store, l_chan, l_cust, l_prod))
        L = order_local.size
        if L == 0:
            next_order += total
            continue

        qty = rng.choice([1, 2, 3], size=L, p=[0.80, 0.15, 0.05])
        disc = np.where(rng.random(L) < 0.18, rng.choice([0.05, 0.10, 0.15], size=L), 0.0)
        if bf:
            disc = np.full(L, ev.BF_DISCOUNT)
        elif ev.in_summer_sale(d):
            disc = np.maximum(disc, ev.SUMMER_SALE_DISCOUNT)
        gross = np.round(qty * price[l_prod], 2)
        discount = np.round(gross * disc, 2)

        chunks.append(dict(
            order_id=next_order + order_local, line_id=next_line + np.arange(L),
            order_ord=np.full(L, dord), store_id=l_store + 1, product_id=l_prod + 1,
            customer_id=l_cust, chan_idx=l_chan, quantity=qty,
            gross_amount=gross, discount_amount=discount, net_amount=np.round(gross - discount, 2),
            cost_amount=np.round(qty * cost[l_prod], 2)))
        next_order += total
        next_line += L

    return pd.DataFrame({k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]})


def _generate_returns(rng, sales: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    cat = products["cat_idx"].to_numpy()[sales["product_id"].to_numpy() - 1]
    chan = sales["chan_idx"].to_numpy()
    od = sales["order_ord"].to_numpy()
    p = RET_BASE[cat] * CHAN_RET[chan]
    spike = (cat == CAT_OUTER) & (od >= ev.OUTERWEAR_SPIKE[0].toordinal()) & (od <= ev.OUTERWEAR_SPIKE[1].toordinal())
    p = np.where(spike, p * ev.OUTERWEAR_RETURN_MULT, p)
    idx = np.nonzero(rng.random(len(p)) < np.clip(p, 0, 0.9))[0]

    sub = sales.iloc[idx]
    qty = sub["quantity"].to_numpy()
    rq = np.where(rng.random(len(idx)) < 0.7, qty, 1)
    refund = np.round(sub["net_amount"].to_numpy() * rq / qty, 2)
    rdate = np.minimum(od[idx] + rng.integers(3, 31, len(idx)), ev.END.toordinal())

    group = np.where(spike[idx], 3, np.where(np.isin(cat[idx], CAT_APPAREL_LIKE), 0, np.where(cat[idx] == CAT_ELEC, 1, 2)))
    reason = np.empty(len(idx), dtype=int)
    for g, probs in enumerate(REASON_PROBS):
        m = group == g
        reason[m] = rng.choice(4, size=int(m.sum()), p=probs)

    return pd.DataFrame(dict(
        return_id=np.arange(1, len(idx) + 1), order_id=sub["order_id"].to_numpy(),
        line_id=sub["line_id"].to_numpy(), return_ord=rdate, store_id=sub["store_id"].to_numpy(),
        product_id=sub["product_id"].to_numpy(), chan_idx=chan[idx], quantity=rq,
        refund_amount=refund, reason=np.array(REASONS)[reason]))


def _generate_inventory(rng, stores, products, prod_pop) -> pd.DataFrame:
    cat_idx = products["cat_idx"].to_numpy()
    key = np.concatenate([np.nonzero(cat_idx == c)[0][np.argsort(-prod_pop[cat_idx == c])[:8]] for c in range(len(CAT_NAMES))])
    S, K = len(stores), len(key)
    store_mult = stores["base_orders"].to_numpy() / 6.0
    is_emea = (stores["region"].to_numpy() == "EMEA")[:, None]
    elec = (cat_idx[key] == CAT_ELEC)[None, :]

    frames = []
    d = ev.START + timedelta(days=(7 - ev.START.weekday()) % 7)           # first Monday
    while d <= ev.END:
        on_hand = rng.poisson(18 * store_mult[:, None] * np.ones((S, K)))
        p_out = np.full((S, K), 0.03)
        if ev.in_window(d, *ev.SUPPLY_DELAY):
            p_out = np.where(is_emea & elec, ev.SUPPLY_STOCKOUT_P, p_out)
        on_hand[rng.random((S, K)) < p_out] = 0
        frames.append(pd.DataFrame(dict(
            snapshot_ord=d.toordinal(), store_id=np.repeat(np.arange(1, S + 1), K),
            product_id=np.tile(key + 1, S), on_hand_units=on_hand.ravel())))
        d += timedelta(days=7)
    return pd.concat(frames, ignore_index=True)


def _generate_marketing(rng, scale: float) -> pd.DataFrame:
    rows = []
    for di in range((ev.END - ev.START).days + 1):
        d = ev.START + timedelta(days=di)
        season = 1.0 + 0.18 * np.sin(2 * np.pi * (d.timetuple().tm_yday - 100) / 365.0)
        if date(d.year, 11, 15) <= d <= date(d.year, 12, 24):
            season += 0.30
        mult = season * (1.0 + 0.08 * di / 365.0) * (2.0 if ev.in_black_friday(d) else 1.0) * scale
        for chan, camp, base, cpm, ctr, first in CAMPAIGNS:
            if d < first:
                continue
            boost = 2.0 if camp == "marketplace_ads" and d >= ev.MARKETPLACE_LAUNCH["NA"] else 1.0
            spend = base * mult * boost * float(rng.lognormal(0, 0.10))
            impressions = spend / cpm * 1000.0
            clicks = impressions * ctr * float(rng.lognormal(0, 0.08))
            rows.append(dict(ord=d.toordinal(), channel=chan, campaign=camp, spend=round(spend, 2),
                             impressions=int(impressions), clicks=int(clicks)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- warehouse
def _ctas(con: duckdb.DuckDBPyConnection, name: str, df: pd.DataFrame, casts: dict[str, str]) -> None:
    con.register("_src", df)
    cols = ", ".join(f"CAST({c} AS {t}) AS {c}" for c, t in casts.items())
    con.execute(f"CREATE TABLE {name} AS SELECT {cols} FROM _src")
    con.unregister("_src")


def create_warehouse(path: str | Path, *, scale: float = 1.0, seed: int = 42) -> dict[str, int]:
    """Generate the warehouse file and return the row count of every table."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for p in (path, Path(str(path) + ".wal")):
        p.unlink(missing_ok=True)

    rng = np.random.default_rng(seed)
    stores = _build_stores(rng)
    products, prod_pop = _build_products(rng)
    n_cust = max(1500, int(5000 * scale))
    customers, cust_w = _build_customers(rng, n_cust)
    sales = _generate_sales(rng, stores, products, prod_pop, n_cust, cust_w, scale)
    returns = _generate_returns(rng, sales, products)
    inventory = _generate_inventory(rng, stores, products, prod_pop)
    marketing = _generate_marketing(rng, scale)

    chan_names = np.array(CHANNELS)
    sales["order_date"] = _ords_to_dates(sales["order_ord"].to_numpy())
    sales["channel"] = chan_names[sales["chan_idx"].to_numpy()]
    returns["return_date"] = _ords_to_dates(returns["return_ord"].to_numpy())
    returns["channel"] = chan_names[returns["chan_idx"].to_numpy()]
    inventory["snapshot_date"] = _ords_to_dates(inventory["snapshot_ord"].to_numpy())
    marketing["date"] = _ords_to_dates(marketing["ord"].to_numpy())

    con = duckdb.connect(str(path))
    try:
        _ctas(con, "dim_store", stores, dict(store_id="INTEGER", store_name="VARCHAR", region="VARCHAR",
              country="VARCHAR", city="VARCHAR", store_format="VARCHAR", opened_date="DATE"))
        _ctas(con, "dim_product", products, dict(product_id="INTEGER", sku="VARCHAR", product_name="VARCHAR",
              category="VARCHAR", subcategory="VARCHAR", brand="VARCHAR", list_price="DOUBLE", unit_cost="DOUBLE"))
        _ctas(con, "dim_customer", customers, dict(customer_id="INTEGER", segment="VARCHAR", signup_date="DATE",
              city="VARCHAR", country="VARCHAR", full_name="VARCHAR", email="VARCHAR", phone="VARCHAR"))
        _ctas(con, "fact_sales", sales, dict(order_id="BIGINT", line_id="BIGINT", order_date="DATE",
              store_id="INTEGER", product_id="INTEGER", customer_id="INTEGER", channel="VARCHAR",
              quantity="INTEGER", gross_amount="DOUBLE", discount_amount="DOUBLE", net_amount="DOUBLE",
              cost_amount="DOUBLE"))
        _ctas(con, "fact_returns", returns, dict(return_id="BIGINT", order_id="BIGINT", line_id="BIGINT",
              return_date="DATE", store_id="INTEGER", product_id="INTEGER", channel="VARCHAR",
              quantity="INTEGER", refund_amount="DOUBLE", reason="VARCHAR"))
        _ctas(con, "fact_inventory", inventory, dict(snapshot_date="DATE", store_id="INTEGER",
              product_id="INTEGER", on_hand_units="INTEGER"))
        _ctas(con, "fact_marketing", marketing, dict(date="DATE", channel="VARCHAR", campaign="VARCHAR",
              spend="DOUBLE", impressions="BIGINT", clicks="BIGINT"))

        counts = {t: int(con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in
                  ("dim_store", "dim_product", "dim_customer", "fact_sales", "fact_returns",
                   "fact_inventory", "fact_marketing")}
        con.execute("CREATE TABLE meta (key VARCHAR, value VARCHAR)")
        meta = {"as_of": ev.END.isoformat(), "start": ev.START.isoformat(), "seed": str(seed),
                "scale": str(scale), "generator_version": GENERATOR_VERSION}
        meta.update({f"rows_{k}": str(v) for k, v in counts.items()})
        con.executemany("INSERT INTO meta VALUES (?, ?)", list(meta.items()))
    finally:
        con.close()
    return counts
