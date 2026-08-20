# Customer Segmentation with K-Means (RFM + Return Rate)

Customer segmentation pipeline using the UCI Online Retail dataset (~540k transactions). Extends standard RFM (Recency, Frequency, Monetary) with a custom **Return Rate** feature to catch high-return behavior that normal RFM misses.

## Overview

Standard RFM analysis finds high-value buyers based on spend and frequency. In e-commerce, that is not enough. Some customers buy a lot and still return most of what they buy, so they look valuable on paper but create high return costs.

This project aggregates transaction logs into **4,338 unique customer profiles** using four metrics:

- **Recency**: days since last purchase
- **Frequency**: number of unique purchase invoices
- **Monetary**: total spend on kept purchases
- **Return Rate**: `(returned quantity / purchased quantity) * 100`

## Dataset

- **Source**: Online Retail Dataset (UCI)
- **Raw size**: 541,909 transactions
- **Columns**: InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country
- **Date range**: Dec 2010 – Dec 2011
- **Final customers used**: 4,338

## Pipeline

1. **Cleaning**
   - drop duplicates
   - treat invoices starting with `C` and negative quantities as returns
   - drop missing `CustomerID`
   - keep only valid purchase and return rows

2. **Feature engineering**
   - calculate return rate per customer
   - build RFM table from purchase history
   - merge both into one customer-level table

3. **Preprocessing**
   - apply `np.log1p` to reduce skew
   - scale features with `StandardScaler`

4. **Clustering**
   - test `K = 2` to `K = 10`
   - use Elbow Method and Silhouette Score
   - choose `K = 4` for better business interpretability

## Why log transform?

Some features were heavily skewed before clustering:

| Feature | Skew before | Skew after `log1p` |
|---|---:|---:|
| Return Rate | 2.78 | 0.77 |
| Recency | 1.25 | -0.38 |
| Frequency | 12.07 | 1.21 |
| Monetary | 19.32 | 0.39 |

Without this step, Monetary would dominate the clustering because its scale is much larger than the other features.

## Results

Final segments with `K = 4`:

| Segment | Customers | Avg Recency | Avg Frequency | Avg Monetary | Avg Return Rate |
|---|---:|---:|---:|---:|---:|
| Champions | 1,149 | 35.6 days | 3.4 | £1,177 | 0.0% |
| Loyal | 773 | 16.6 days | 13.1 | £7,759 | 25.8% |
| Hibernating | 1,557 | 165.3 days | 1.3 | £350 | 0.0% |
| Problematic | 859 | 105.1 days | 2.8 | £1,182 | 66.4% |

### Segment meaning

- **Champions**: recent buyers, moderate spend, almost no returns
- **Loyal**: highest spend and frequency, but higher return rate
- **Hibernating**: inactive for a long time, low value
- **Problematic**: high return rate, expensive to serve

## Business recommendations

- **Champions**: reward with loyalty offers and early access
- **Loyal**: retain them, but improve product fit/quality to reduce returns
- **Hibernating**: low-cost win-back campaigns only
- **Problematic**: check product descriptions, sizing, and return policy

## Project structure

```text
online-retail-customer-segmentation/
├── customer_segment.py
├── requirements.txt
├── README.md
├── elbow.png
├── silhouette.png
└── customer_segments.csv
