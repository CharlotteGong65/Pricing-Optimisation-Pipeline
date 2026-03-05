# Pricing Optimization Pipeline

A pricing optimization pipeline for e-commerce products. It collects historical conversion data from BigQuery, builds price-conversion regression models, and generates Monte Carlo simulations to find optimal pricing scenarios that maximize revenue (conversion rate × AOV).

## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Deployment](#deployment)
- [Pipeline Architecture](#pipeline-architecture)
- [Services Reference](#services-reference)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)

## Installation

### Prerequisites

- Python 3.11+
- Google Cloud BigQuery access with service account credentials
- ~2GB disk space for data and dependencies

### Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/pricing-optimization-pipeline.git
cd pricing-optimization-pipeline

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or: .venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env  # Edit with your BigQuery credentials path
```

## Usage

### Single Mode

Analyze a single region/product combination (saves results to disk):

```bash
python main.py --mode single --region REGION_1 --product ProductA
```

### Multiple Mode

Process multiple region/product combinations interactively (saves results to disk):

```bash
python main.py --mode multiple
```

### Auto Mode

Process all regions and products, saving results to BigQuery (used by cron job):

```bash
python main.py --mode auto
```

### Mode Comparison

| Mode | Description | BigQuery Output | Disk Output |
|------|-------------|-----------------|-------------|
| `single` | One region/product | No | Yes |
| `multiple` | Interactive selection | No | Yes |
| `auto` | All regions/products | Yes | No |

### Arguments

| Argument | Description | Required |
|----------|-------------|----------|
| `--mode` | `single`, `multiple`, or `auto` | Yes |
| `--region` | Region code (as configured in `settings.py`) | Single mode only |
| `--product` | Product type (as configured in `settings.py`) | Single mode only |

### Output Files

After running in single/multiple mode, find results in:

- `data/output/{Region}_{Product}_pricing_simulations_{N}.csv` - All simulations
- `data/output/{Region}_{Product}_pricing_simulations_prices.csv` - Price scenarios
- `data/output/{Region}_{Product}_pricing_simulations_portfolio.csv` - Portfolio data
- `data/others/{Region}_{Product}_config.json` - Generated product configuration
- `data/others/{Region}_{Product}_price_conversion_results.json` - Model coefficients

## Deployment

The pipeline can be deployed on a server and run automatically via cron.

### Cron Schedule

```
0 8 * * 2 /bin/bash /path/to/pricing-optimization-pipeline/run.sh
```

- **Schedule**: Every Tuesday at 8:00 AM
- **Mode**: Auto mode (all regions/products)
- **Output**: Results saved to BigQuery output table

## Pipeline Architecture

The pipeline runs in 5 sequential steps, with an optional 6th step for BigQuery output:

```
┌─────────────────────────────────────────────────────────────────────┐
│                           main.py                                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Step 1: BigQueryService                                            │
│  ├── fetch_historical_items() → ~7k daily rows of price/conversion  │
│  └── fetch_latest_items()     → current prices, COGS, portfolio %   │
│                                                                     │
│  Step 2: RegressionModelService                                     │
│  └── fit() → Elastic Net models per item (slope, intercept, R²)     │
│                                                                     │
│  Step 3: ItemsAnalyzerService                                       │
│  └── analyze() → ProductConfig (ordering, constraints, fixed prices)│
│                                                                     │
│  Step 4: SimulationService                                          │
│  └── generate_samples() → N unique price scenarios                  │
│                                                                     │
│  Step 5: MetricsService                                             │
│  └── run() → Predicted conversions, AOV, scores                     │
│                                                                     │
│  Step 6: BigQueryService.save_results() (auto mode only)            │
│  └── Insert results to output table                                 │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

**Key Design Principle:** Only `main.py` imports services. Services receive data via constructor injection—no cross-service imports.

### BigQuery Tables

**Source Tables (example placeholders):**
- `<PROJECT_ID>.<DATASET_ID>.SRC_PRODUCT_PORTFOLIO` - Historical daily data
- `<PROJECT_ID>.<DATASET_ID>.SRC_SALES_PNL` - COGS / P&L data

**Output Table (example placeholder):**
- `<PROJECT_ID>.<DATASET_ID>.PRICING_RESULTS` - Simulation results (auto mode)

## Services Reference

### BigQueryService

**Location:** `src/services/bigquery_service.py`

Fetches historical and current pricing data from BigQuery, and saves results to the `pricing_results` table.

**Methods:**
- `fetch_historical_items(region, product)` - Daily price and conversion data
- `fetch_latest_items(region, product)` - Current prices, COGS, and portfolio data
- `save_results(final_results)` - Inserts results to `pricing_results` table

### RegressionModelService

**Location:** `src/services/regression_model_service.py`

Builds price-conversion regression models using Elastic Net with time-series cross-validation.

**Model Selection:**
- n ≥ 50 observations: Elastic Net with TimeSeriesSplit CV
- n < 50 observations: Weighted Least Squares (WLS)

**Features engineered:**
- Log transformations: `log_price`, `log_conv`
- Lagged values: 7, 14, 30-day lookbacks
- Rolling statistics: 7/14-day means and std
- Cyclical encoding: month/day-of-week sine/cosine
- Binary flags: `is_weekend`, `is_holiday_season`
- Cross-product: price ratio to hook item, hierarchy position

### ItemsAnalyzerService

**Location:** `src/services/items_analyzer_service.py`

Dynamically generates `ProductConfig` from BigQuery data instead of hardcoding per product type.

**Extracts:**
- Product ordering from current prices
- Equality rules from historical price patterns
- Min prices from COGS with quartile multipliers (1.5-1.7x)
- Max prices from competitor data
- Fixed-price items (hook product, items without models)

### SimulationService

**Location:** `src/services/simulation_service.py`

Generates unique price scenarios via Monte Carlo sampling with strict constraints.

**Enforced Rules:**
1. Hook item has fixed price (first product)
2. Strict ascending price ordering
3. Price ratios within ±0.5 tolerance of current ratios
4. Min prices respected (cost floors)
5. Max prices respected (competitor caps)
6. Valid endings: `.99`, `.49`, or `.95`

### MetricsService

**Location:** `src/services/metrics_service.py`

Applies regression predictions to price simulations and calculates aggregate metrics.

**Calculates:**
- Price change percentages per item
- Predicted conversion changes via regression
- AOV (Average Order Value) = sum(price × quantity × portfolio%)
- Portfolio-weighted conversion rates
- Total score (30% conversion, 70% AOV weight)

## Configuration

### Environment Variables (`.env`)

```env
BIGQUERY_CREDENTIALS_PATH=/path/to/service-account.json
```

### ProductConfig Defaults

Defined in `src/config/product_config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `valid_endings` | `[0.99, 0.49, 0.95]` | Allowed price decimals |
| `min_price_gap` | `0.50` | Minimum gap between products |
| `price_ratio_tolerance` | `0.5` | ±tolerance on price ratio |
| `boundary_tolerance` | `0.52` | Tolerance for min/max boundary |
| `is_equality_allowed` | `True` | Enable equality rules |

### COGS Quartile Multipliers

| Quartile | Range | min_threshold |
|----------|-------|---------------|
| Lower 45% | 0-45% | COGS × 1.7 |
| Middle 10% | 45-55% | COGS × 1.6 |
| Upper 45% | 55-100% | COGS × 1.5 |

## Troubleshooting

### Common Issues

**BigQuery authentication fails:**
- Verify `BIGQUERY_CREDENTIALS_PATH` in `.env` points to valid JSON
- Ensure service account has BigQuery Data Viewer role

**No data returned:**
- Check region code matches BigQuery data
- Verify product type exists in the source BigQuery table

**Too few simulations generated:**
- Price constraints may be too tight (max < min after ordering)
- Check logs for "Could only generate X unique samples" warnings

### Logs

Each service writes to its own log file in `logs/`:

- `logs/pipeline.log` - Main orchestration
- `logs/bigquery_service.log` - Data fetching
- `logs/regression_model_service.log` - Model fitting details
- `logs/items_analyzer_service.log` - Product configuration analysis
- `logs/simulation_service.log` - Sample generation progress
- `logs/metrics_service.log` - Metrics and prediction calculations

---

For AI assistant guidance, see `CLAUDE.md`.
