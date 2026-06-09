-- ============================================================
-- queries.sql  |  Retail Demand Forecaster
-- Database: SQLite  |  Table: sales (cleaned Superstore data)
-- All column names are snake_case (see notebook section 4).
-- ============================================================


-- ------------------------------------------------------------
-- Q1. Which product categories generate the most revenue?
--     (Business question 1)
-- ------------------------------------------------------------
SELECT category,
       ROUND(SUM(sales), 2)  AS total_revenue,
       SUM(quantity)         AS total_units,
       ROUND(SUM(profit), 2) AS total_profit
FROM sales
GROUP BY category
ORDER BY total_revenue DESC;
-- Insight: Technology & Furniture lead on revenue, but Furniture's profit is
-- thin -> high sales != high margin. Office Supplies moves the most units.


-- ------------------------------------------------------------
-- Q2. How has monthly sales volume trended over time?
--     (Business question 2)
-- ------------------------------------------------------------
SELECT strftime('%Y-%m', order_date) AS month,
       ROUND(SUM(sales), 2)          AS monthly_revenue,
       SUM(quantity)                 AS monthly_units
FROM sales
GROUP BY month
ORDER BY month;
-- Insight: Clear year-over-year upward trend with strong Q4 (Nov-Dec) holiday
-- spikes. This seasonality justifies using month/quarter as model features.


-- ------------------------------------------------------------
-- Q3. Which branch locations (regions) underperform vs the
--     network average?   (Business question 3)
-- ------------------------------------------------------------
WITH region_sales AS (
    SELECT region, ROUND(SUM(sales), 2) AS region_revenue
    FROM sales
    GROUP BY region
),
net AS (
    SELECT AVG(region_revenue) AS network_avg FROM region_sales
)
SELECT r.region,
       r.region_revenue,
       ROUND((SELECT network_avg FROM net), 2)                    AS network_avg,
       ROUND(r.region_revenue - (SELECT network_avg FROM net), 2) AS diff_from_avg
FROM region_sales r
ORDER BY r.region_revenue ASC;
-- Insight: Regions with a negative diff_from_avg (typically South & Central)
-- sit below the network mean -> the underperformers to investigate first.


-- ------------------------------------------------------------
-- Q4. Which individual cities are the weakest branches?
--     (granular view of business question 3)
-- ------------------------------------------------------------
WITH city_sales AS (
    SELECT city, region, ROUND(SUM(sales), 2) AS revenue
    FROM sales
    GROUP BY city, region
)
SELECT city, region, revenue,
       ROUND((SELECT AVG(revenue) FROM city_sales), 2) AS city_avg
FROM city_sales
WHERE revenue < (SELECT AVG(revenue) FROM city_sales)
ORDER BY revenue ASC
LIMIT 10;
-- Insight: The 10 lowest-revenue cities fall far below the average city --
-- candidates for targeted marketing or a branch-viability review.


-- ------------------------------------------------------------
-- Q5. Revenue by customer segment   (extra insight)
-- ------------------------------------------------------------
SELECT segment,
       ROUND(SUM(sales), 2)     AS revenue,
       COUNT(DISTINCT order_id) AS orders
FROM sales
GROUP BY segment
ORDER BY revenue DESC;
-- Insight: The Consumer segment drives the most revenue and orders -- useful
-- for prioritising retention spend.
