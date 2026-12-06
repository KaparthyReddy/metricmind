from metricmind.data.generate import create_warehouse
from metricmind.warehouse import Warehouse


def q(wh, sql):
    return wh.execute(sql).rows


def test_generation_is_deterministic(tmp_path):
    a, b, c = (tmp_path / n for n in ("a.duckdb", "b.duckdb", "c.duckdb"))
    create_warehouse(a, scale=0.05, seed=3)
    create_warehouse(b, scale=0.05, seed=3)
    create_warehouse(c, scale=0.05, seed=4)
    sig = "SELECT COUNT(*), ROUND(SUM(net_amount), 2) FROM fact_sales"
    assert q(Warehouse(a), sig) == q(Warehouse(b), sig)
    assert q(Warehouse(a), sig) != q(Warehouse(c), sig)


def test_referential_integrity(wh):
    assert q(wh, "SELECT COUNT(*) FROM fact_sales s LEFT JOIN dim_product p USING (product_id) WHERE p.product_id IS NULL")[0][0] == 0
    assert q(wh, "SELECT COUNT(*) FROM fact_sales s LEFT JOIN dim_store p USING (store_id) WHERE p.store_id IS NULL")[0][0] == 0
    assert q(wh, "SELECT COUNT(*) FROM fact_sales s LEFT JOIN dim_customer p USING (customer_id) WHERE p.customer_id IS NULL")[0][0] == 0
    assert q(wh, "SELECT COUNT(*) FROM fact_returns r LEFT JOIN fact_sales s USING (line_id) WHERE s.line_id IS NULL")[0][0] == 0
    assert q(wh, "SELECT COUNT(*) FROM fact_sales WHERE ABS(net_amount - (gross_amount - discount_amount)) > 0.011")[0][0] == 0


def test_pii_columns_exist_in_customers(wh):
    row = q(wh, "SELECT full_name, email, phone FROM dim_customer LIMIT 1")[0]
    assert "@example.com" in row[1] and row[2].startswith("+1-555-")


def test_planted_checkout_outage(wh):
    def orders(a, b):
        return q(wh, f"""SELECT COUNT(DISTINCT s.order_id) FROM fact_sales s JOIN dim_store st USING (store_id)
                         WHERE st.region = 'EMEA' AND s.channel = 'online' AND s.order_date BETWEEN '{a}' AND '{b}'""")[0][0]
    assert orders("2025-08-12", "2025-08-26") < 0.7 * orders("2025-07-28", "2025-08-11")


def test_planted_outerwear_return_spike(wh):
    def rate(a, b):
        return q(wh, f"""SELECT COUNT(r.line_id)::DOUBLE / COUNT(s.line_id) FROM fact_sales s
                         JOIN dim_product p USING (product_id) LEFT JOIN fact_returns r USING (line_id)
                         WHERE p.category = 'Outerwear' AND s.order_date BETWEEN '{a}' AND '{b}'""")[0][0]
    assert rate("2025-01-02", "2025-02-28") > 2 * rate("2024-01-02", "2024-02-28")
    reasons = q(wh, """SELECT r.reason, COUNT(*) FROM fact_returns r JOIN dim_product p USING (product_id)
                       WHERE p.category = 'Outerwear' AND r.return_date BETWEEN '2025-01-15' AND '2025-03-15'
                       GROUP BY 1 ORDER BY 2 DESC""")
    assert reasons[0][0] == "wrong_size"


def test_planted_black_friday_discounts(wh):
    d = q(wh, """SELECT SUM(discount_amount) / SUM(gross_amount) FROM fact_sales
                 WHERE order_date BETWEEN '2025-11-28' AND '2025-12-01'""")[0][0]
    assert 0.28 < d < 0.32
    normal = q(wh, """SELECT SUM(discount_amount) / SUM(gross_amount) FROM fact_sales
                      WHERE order_date BETWEEN '2025-10-01' AND '2025-10-31'""")[0][0]
    assert normal < 0.05


def test_planted_marketplace_launches(wh):
    def n(region, a, b):
        return q(wh, f"""SELECT COUNT(*) FROM fact_sales s JOIN dim_store st USING (store_id)
                         WHERE st.region = '{region}' AND s.channel = 'marketplace' AND s.order_date BETWEEN '{a}' AND '{b}'""")[0][0]
    assert n("APAC", "2023-01-01", "2024-03-31") == 0 and n("APAC", "2024-04-01", "2025-12-31") > 0
    assert n("EMEA", "2023-01-01", "2024-08-31") == 0 and n("EMEA", "2024-09-01", "2025-12-31") > 0


def test_planted_electronics_supply_delay(wh):
    def so(a, b):
        return q(wh, f"""SELECT AVG(CASE WHEN i.on_hand_units = 0 THEN 1.0 ELSE 0.0 END) FROM fact_inventory i
                         JOIN dim_store st USING (store_id) JOIN dim_product p USING (product_id)
                         WHERE st.region = 'EMEA' AND p.category = 'Electronics' AND i.snapshot_date BETWEEN '{a}' AND '{b}'""")[0][0]
    assert so("2024-12-02", "2024-12-31") > 0.2 > so("2024-11-01", "2024-11-30")
