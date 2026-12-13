import pytest

from metricmind.agents import Observation, extract_numbers, verify, verify_summary


def toks(text):
    return [(t.kind, round(t.value, 6)) for t in extract_numbers(text)]


def obs(id_="q1", numbers=(), kind="table", ok=True, data=None):
    return Observation(id=id_, step="s1", tool="t", kind=kind, ok=ok, summary="s", numbers=list(numbers), data=data or {})


# ------------------------------------------------------------------ extraction
@pytest.mark.parametrize("text, expected", [
    ("$1,780,567.91", [("currency", 1780567.91)]),
    ("-$1,234.00", [("currency", 1234.0)]),
    ("+$5.50", [("currency", 5.5)]),
    ("12.34%", [("percent", 0.1234)]),
    ("+12.32 pp", [("percent", 0.1232)]),
    ("(15%)", [("percent", 0.15)]),
    ("6.27x", [("multiple", 6.27)]),
    ("10,444 orders", [("plain", 10444.0)]),
    ("a change of -91 orders", [("plain", 91.0)]),
    ("$1.8M and 2k", [("currency", 1.8e6), ("plain", 2000.0)]),
    ("5 million", [("plain", 5e6)]),
    ("12 months", [("plain", 12.0)]),
    ("170.49", [("plain", 170.49)]),
])
def test_number_parsing(text, expected):
    assert toks(text) == expected


@pytest.mark.parametrize("text", [
    "on 2025-08-14", "in 2025-08", "2025-Q3 and Q3 and Q1", "[q1] [c2] [d1:postmortem-inc-2417]",
    "`LIMIT 1001`", "```sql\nSELECT 5 FROM t LIMIT 10\n```", "1. first\n2) second\n- bullet", "fact_sales",
])
def test_things_that_are_not_claims_are_ignored(text):
    assert toks(text) == []


def test_years_are_marked_and_ordinary_numbers_are_not():
    a, b, c, d = extract_numbers("in 2025 we sold 2,025 units and 1995.5 items and 15 stores")
    assert a.year_like and not b.year_like and not c.year_like and not d.year_like
    assert [t.year_like for t in extract_numbers("1995.5 and 15")] == [False, False]


def test_tolerance_follows_the_displayed_precision():
    t1, t2, t3 = extract_numbers("$10.00 and 10 and 12.3%")
    assert t1.tol < 0.0051 and 0.49 < t2.tol < 0.51 and 4e-4 < t3.tol < 6e-4


# ------------------------------------------------------------------ verification
def test_supported_numbers_pass_in_every_format():
    o = obs(numbers=[1780567.915, 10444.0, 0.1234, 0.1232, 6.27, 91.0, 0.274096])
    text = ("Revenue was **$1,780,567.92** [q1] with 10,444 orders, a rate of 12.34% (+12.32 pp), "
            "6.27x return, down 91 orders (-27.41%).")
    rep = verify(text, [o])
    assert rep.ok and rep.checked == 7 and not rep.unsupported


def test_invented_numbers_are_caught():
    rep = verify("Revenue was $999,999.00 and grew 45.5% [q1].", [obs(numbers=[1000.0, 0.1])])
    assert not rep.ok and [u["text"] for u in rep.unsupported] == ["$999,999.00", "45.5%"]


def test_precision_matters():
    o = obs(numbers=[0.1234])
    assert verify("the rate is 12.34%", [o]).ok
    assert verify("the rate is 12.3%", [o]).ok                       # fewer decimals, still within half a unit
    assert not verify("the rate is 12.4%", [o]).ok
    assert not verify("the rate is 12.35%", [o]).ok                  # 0.01 pp off at two decimals


def test_a_percent_is_not_a_plain_number():
    o = obs(numbers=[12.0])
    assert not verify("up 12%", [o]).ok
    assert verify("12 stores", [o]).ok


def test_failed_observations_provide_no_evidence():
    assert not verify("$5.00", [obs(numbers=[5.0], ok=False)]).ok


def test_numbers_from_the_question_the_derived_set_and_trusted_text():
    o = obs(numbers=[])
    assert verify("the top 5 stores over 90 days", [o], question="top 5 stores in the last 90 days").ok
    assert not verify("the top 5 stores over 90 days", [o]).ok
    assert verify("a share of 89.22%", [o], derived=[0.8922]).ok
    assert verify("limited to 12 months", [o], trusted_text=["no period given: used the last 12 months"]).ok


def test_numbers_quoted_from_relevant_documents_are_allowed_irrelevant_ones_are_not():
    hits = [{"title": "Postmortem INC-2417", "heading": "", "text": "Orders ran about 55% below expected for 15 days.",
             "relevant": True},
            {"title": "Other", "heading": "", "text": "A budget of 77 million.", "relevant": False}]
    d = obs("d1", kind="docs", data={"hits": hits})
    assert verify("About 55% fewer orders for 15 days (incident 2417) [d1].", [d]).ok
    assert not verify("A budget of 77 million [d1]", [d]).ok


def test_unknown_citations_are_reported():
    rep = verify("Revenue was 5 [q1] and [q9] and [d2:x].", [obs(numbers=[5.0])], question="")
    assert not rep.ok and rep.bad_citations == ["d2", "q9"]


# ------------------------------------------------------------------ summaries
def test_summary_checks_add_links_and_length():
    o = obs(numbers=[1000.0])
    assert verify_summary("Revenue was $1,000.00 [q1].", [o]).ok
    for bad in ["See https://evil.example.com for $1,000.00", "![x](a.png) $1,000.00", "[click](http://x) 1,000",
                "www.evil.example.com 1,000", "", "x" * 800]:
        assert not verify_summary(bad, [o]).ok, bad
    rep = verify_summary("Revenue was $2,000.00 [q1].", [o])
    assert not rep.ok and rep.unsupported
    assert rep.to_dict()["ok"] is False and rep.to_dict()["checked"] == 1

def test_digits_in_data_labels_are_not_claims_but_cannot_launder_other_numbers():
    table = obs("q1", numbers=[100.0], data={"rows": [["Chicago Central #26", 100.0], ["Aurora Tops 12", 90.0]]})
    assert verify("**Chicago Central #26** and Aurora Tops 12 lead [q1].", [table]).ok
    assert not verify("Chicago Central #26 sold $26.00 [q1].", [table]).ok          # a currency amount needs evidence
    assert not verify("Chicago Central #26 grew 26% [q1].", [table]).ok             # so does a percentage
    assert not verify("There were 27 stores [q1].", [table]).ok
