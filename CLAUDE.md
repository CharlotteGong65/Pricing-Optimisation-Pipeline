# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Pricing Optimization Pipeline** is an end-to-end pricing optimization pipeline for e-commerce products. It collects historical conversion data from BigQuery, dynamically generates product configuration from data, builds price-conversion regression models using Elastic Net with time-series cross-validation, and generates Monte Carlo simulations to optimize revenue (conversion rate × AOV).

## Deployment

The pipeline runs weekly via cron:

```
0 8 * * 2 /bin/bash /path/to/pricing-optimization-pipeline/run.sh
```

- **Schedule**: Every Tuesday at 8:00 AM
- **Mode**: Auto mode (all regions/products)
- **Output**: Results saved to BigQuery output table

## Running the Pipeline

```bash
# Activate virtual environment
source .venv/bin/activate

# Single region/product (saves to disk only)
python main.py --mode single --region REGION_1 --product ProductA

# Multiple regions/products (interactive selection, saves to disk)
python main.py --mode multiple

# Auto mode (all regions/products, saves to BigQuery, no disk)
python main.py --mode auto
```

**Modes:**
| Mode | Description | BigQuery | Disk |
|------|-------------|----------|------|
| `single` | One region/product | No | Yes |
| `multiple` | Interactive selection | No | Yes |
| `auto` | All regions/products | Yes | No |

**Arguments:**
- `--mode`: Required. `single`, `multiple`, or `auto`
- `--region`: Region code (as configured in `settings.py`). Required for single mode
- `--product`: Product type. Required for single mode

## Architecture Overview

### Pipeline Flow (6 Steps)

```
main.py
  │
  ├─> Step 1: BigQueryService
  │     ├─> fetch_historical_items() → hist_items_df (~7k daily rows)
  │     └─> fetch_latest_items()     → latest_items_df (current prices/weights)
  │
  ├─> Step 2: RegressionModelService
  │     └─> fit() → model_results (Elastic Net + WLS per item)
  │
  ├─> Step 3: ItemsAnalyzerService
  │     └─> analyze() → ProductConfig (dynamic from data)
  │
  ├─> Step 4: SimulationService
  │     └─> generate_samples() → simulations_df (N unique price scenarios)
  │
  ├─> Step 5: MetricsService
  │     └─> run() → results_df (predictions + AOV + weighted conversion)
  │
  └─> Step 6: BigQueryService.save_results() → output table (auto mode only)
```

**Key Design Principle:** Only `main.py` imports services. Services receive data via constructor dependency injection—no cross-service imports.

### Service Layer (`src/services/`)

Each service is a class with:

- **Constructor injection**: `config`, `logger`, optionally `product_config`
- **Private methods** (prefixed `_`) for internal logic
- **Public methods** that accept/return DataFrames
- **No file I/O** within services (main.py handles saving)

**Services:**

- `BigQueryService`: Fetches historical/latest data, saves results to `pricing_results` table
- `ItemsAnalyzerService`: Generates `ProductConfig` dynamically from data
- `RegressionModelService`: Builds Elastic Net models with TimeSeriesSplit CV
- `SimulationService`: Generates Monte Carlo price samples with strict constraints
- `MetricsService`: Applies regression predictions, calculates AOV and scores

### BigQuery Tables (anonymized examples)

**Source Tables (placeholders):**
- `<PROJECT_ID>.<DATASET_ID>.SRC_PRODUCT_PORTFOLIO` - Historical daily data
- `<PROJECT_ID>.<DATASET_ID>.SRC_SALES_PNL` - COGS / P&L data

**Output Table (placeholder):**
- `<PROJECT_ID>.<DATASET_ID>.PRICING_RESULTS` - Simulation results (auto mode)

### Configuration Architecture

**Dynamic Configuration** (`ItemsAnalyzerService`):
Configuration is generated from BigQuery data rather than hardcoded:

- **product_order**: From `latest_items_df` (sorted by price ascending)
- **equality_allowed**: From `hist_items_df` (consecutive products with equal prices)
- **quantities**: From `latest_items_df.quantity`
- **portfolio_percentages**: Blended via `_portfolio_percentages_blender()`
- **price_ratios**: From consecutive product price ratios (only ratios > 1.0)
- **fixed_prices**: Hook product, items not in model, zero slope/intercept
- **min_prices**: COGS-based with quartile multipliers (1.5-1.7x)
- **max_prices**: Competitor price caps (or current_price × 1.1 if above competitor)
- **comp_names**: Competitor names per item (from `latest_items_df.comp_names`)
- **comp_prices**: Competitor prices per item (from `latest_items_df.comp_prices`)
- **items**: Item counts per product (from `latest_items_df.items`)
- **orders**: Order counts per product (from `latest_items_df.orders`)

**Static Configuration** (`src/config/product_config.py`):

- `DEFAULT_VALID_ENDINGS`: `[0.99, 0.49, 0.95]`
- `DEFAULT_MIN_PRICE_GAP`: `0.50`
- `DEFAULT_PRICE_RATIO_TOLERANCE`: `0.5`
- `DEFAULT_BOUNDARY_TOLERANCE`: `0.52`
- `IS_EQUALITY_ALLOWED`: `True`
- `MIN_THRESHOLD_RATIO_COGS_*`: `1.5/1.6/1.7` (COGS quartile multipliers)

**Application Settings** (`src/settings/settings.py`):

- Uses **Pydantic BaseSettings** with singleton pattern via `get_settings()`
- Loads from `.env` file (BigQuery credentials, log level, directories)

## Monte Carlo Simulation Rules

The simulation service enforces **6 strict rules**:

1. **Hook Item**: First product in order always at fixed price
2. **Ordering**: Products follow strict ascending price order
3. **Price Ratio**: Ratio between consecutive products ≈ current ratio ± 0.5 tolerance
4. **Min Prices**: Cost floors cannot be violated
5. **Max Prices**: Competitor-based caps (if set)
6. **Valid Endings**: All prices must end in `.99`, `.49`, or `.95`

## Data Flow

```
data/
├── collected/    # Raw BigQuery exports (single/multiple mode)
│   ├── {Region}_{Product}_historical_items.csv
│   └── {Region}_{Product}_latest_items.csv
├── others/       # Configs & model results (JSON)
│   ├── {Region}_{Product}_config.json
│   └── {Region}_{Product}_price_conversion_results.json
└── output/       # Final simulation CSVs
    ├── {Region}_{Product}_pricing_simulations_{N}.csv
    ├── {Region}_{Product}_pricing_simulations_prices.csv
    ├── {Region}_{Product}_pricing_simulations_portfolio.csv
    └── pricing_results.xlsx  # Combined Excel output (multiple mode only)
```

## Type Hints

**Use built-in Python types**, not `typing` module:

- `dict[str, float]`, `list[str]`, `str | None`
- Not: `Dict[str, float]`, `List[str]`, `Optional[str]`

## Code Style

Follow patterns from existing services:

- Docstrings for all classes and public methods
- Dataclasses for configuration objects
- Private methods for internal logic
- Use `@staticmethod` for utilities without instance access
