"""
BigQuery service for fetching items data.

Handles BigQuery client initialization and query execution for
retrieving items data from the data warehouse.
"""

import os
import time
import warnings
from dataclasses import dataclass
from logging import Logger
from pathlib import Path

# Suppress gRPC warnings before imports
os.environ["GRPC_VERBOSITY"] = "NONE"
os.environ["GRPC_TRACE"] = ""
warnings.filterwarnings("ignore", message=".*ALTS creds ignored.*")
warnings.filterwarnings(
    "ignore", message=".*All log messages before absl::InitializeLog.*"
)
warnings.simplefilter(action="ignore", category=FutureWarning)

import pandas as pd
from google.cloud import bigquery
from google.oauth2 import service_account

COMPETITORS_TO_EXCLUDE = [
    "competitor-example.com",  # Replace with actual competitor domains to exclude
]
MAX_DAYS_ACTIVE = 7


@dataclass
class BigQueryConfig:
    """Configuration for BigQuery connection."""

    credentials_path: str


class BigQueryService:
    """
    Service for fetching items data from BigQuery.

    Connects to BigQuery using service account credentials and executes
    queries to retrieve items data.

    Attributes:
        _config: BigQuery configuration with credentials path.
        _logger: Logger instance for logging operations.
        _client: Initialized BigQuery client.
    """

    def __init__(self, config: BigQueryConfig, logger: Logger) -> None:
        """
        Initialize the BigQuery service.

        Args:
            config: BigQuery configuration with credentials path.
            logger: Logger instance for logging operations.
        """
        self._config = config
        self._logger = logger
        self._client = self._init_client()

    def _init_client(self) -> bigquery.Client | None:
        """
        Initialize and return BigQuery client.

        Returns:
            Configured BigQuery client or None if initialization fails.
        """
        credentials_path = Path(self._config.credentials_path)

        if not credentials_path.exists():
            self._logger.error(f"Credentials file not found: {credentials_path}")
            return None

        try:
            credentials = service_account.Credentials.from_service_account_file(
                str(credentials_path)
            )
            client = bigquery.Client(
                credentials=credentials,
            )
            self._logger.info("BigQuery client initialized successfully")
            return client

        except Exception as e:
            self._logger.error(f"Error initializing BigQuery client: {e}")
            return None

    def _execute_query(self, query: str, query_name: str) -> pd.DataFrame:
        """
        Execute a BigQuery query and return results as DataFrame.

        Args:
            query: SQL query string to execute.
            query_name: Descriptive name for logging purposes.

        Returns:
            Query results as pandas DataFrame, or empty DataFrame on error.
        """
        if self._client is None:
            self._logger.error("BigQuery client not initialized")
            raise ValueError("BigQuery client not initialized")

        try:
            self._logger.info(f"Executing query: {query_name}")
            start_time = time.time()

            df = self._client.query(query).to_dataframe()

            elapsed = time.time() - start_time
            self._logger.info(
                f"Query '{query_name}' completed in {elapsed:.2f}s, "
                f"returned {len(df)} rows"
            )
            return df

        except Exception as e:
            self._logger.error(f"Error executing query '{query_name}': {e}")
            raise ValueError(f"Error executing query '{query_name}': {e}")

    def _build_historical_items_query(self, region: str, product: str) -> str:
        """
        Build SQL query for historical items data.

        Args:
            region: Region code.
            product: Product type.

        Returns:
            SQL query string.
        """
        # Handle region code mapping
        # Map region code to the format used in BigQuery (customize as needed)
        query_region = region.upper()

        return f"""
            SELECT
                Item,
                OrderDate,
                MAX(current_sale_price) as current_sale_price,
                MAX(current_shipping_price) as current_shipping_price,
                SUM(impressions) as impressions,
                SUM(Clicks) as clicks,
                SUM(scaled_orders) as orders,
                SUM(Items) as items,
                SAFE_DIVIDE(SUM(scaled_orders), SUM(Clicks)) * 100 as conv_pct_per_order,
                SAFE_DIVIDE(SUM(Items), SUM(Clicks)) * 100 as conv_pct_per_item
            FROM `your-project.your_dataset.ProductPortfolio`
            WHERE 1=1
                AND ((CM_Allocation = 'Google' AND campaign_type IS NOT NULL) OR CM_Allocation IS NULL)
                AND Item IS NOT NULL
                AND Region = "{query_region}"
                AND ProductType = "{product}"
                AND OrderDate < CURRENT_DATE()
            GROUP BY Item, ProductType, OrderDate
            ORDER BY Item, OrderDate DESC
        """

    def _build_latest_items_query(self, region: str, product: str) -> str:
        """
        Build SQL query for latest items data.

        Fetches the latest information per product dynamically, regardless of
        when it was last sold. Only excludes products where current_sale_price_latest
        is always NULL.

        Args:
            region: Region code.
            product: Product type.

        Returns:
            SQL query string.
        """
        region = region.upper()
        # Map region code to the format used in BigQuery (customize as needed)
        region_modified = region
        competitors_to_exclude = ", ".join(
            [f"'{competitor}'" for competitor in COMPETITORS_TO_EXCLUDE]
        )

        return f"""
        WITH latest_date_per_item AS (
            -- Find the most recent date with data for each item (not restricted to last N days)
            SELECT 
                Item,
                MAX(OrderDate) AS latest_date
            FROM `your-project.your_dataset.ProductPortfolio`
            WHERE Region = '{region_modified}'
                AND ProductType = '{product}'
                AND current_sale_price_latest IS NOT NULL
                AND campaign_type IS NOT NULL
                AND OrderDate < CURRENT_DATE()
            GROUP BY Item
        ),
        
        sales_data AS (
            -- For each item, get data from a rolling window ending at its most recent date
            SELECT 
                t.Item,
                MAX(t.current_sale_price_latest) AS current_sale_price,
                MAX(t.current_shipping_price_latest) AS current_shipping_price,
                SUM(t.scaled_orders) AS total_orders,
                SUM(t.items) AS total_quantity,
                COUNT(DISTINCT t.OrderDate) AS days_active,
                SAFE_DIVIDE(SUM(t.items), SUM(t.scaled_orders)) AS avg_quantity,
                AVG((
                    SELECT AVG(comp.sale) 
                    FROM UNNEST([
                        STRUCT(t.competitor1_name AS name, t.competitor1_sale AS sale),
                        STRUCT(t.competitor2_name AS name, t.competitor2_sale AS sale),
                        STRUCT(t.competitor3_name AS name, t.competitor3_sale AS sale)
                    ]) AS comp
                    WHERE comp.sale IS NOT NULL
                    AND (comp.name IS NULL OR LOWER(comp.name) NOT IN (
                        {competitors_to_exclude}
                    ))
                )) AS comp_price,
                ARRAY_CONCAT_AGG(
                    ARRAY(
                        SELECT STRUCT(IFNULL(comp.name, 'Unknown') AS name, comp.sale AS price)
                        FROM UNNEST([
                            STRUCT(t.competitor1_name AS name, t.competitor1_sale AS sale),
                            STRUCT(t.competitor2_name AS name, t.competitor2_sale AS sale),
                            STRUCT(t.competitor3_name AS name, t.competitor3_sale AS sale)
                        ]) AS comp
                        WHERE comp.sale IS NOT NULL
                        AND (comp.name IS NULL OR LOWER(comp.name) NOT IN (
                            {competitors_to_exclude}
                        ))
                    )
                ) AS comp_data_raw
            FROM 
                `your-project.your_dataset.ProductPortfolio` t
            INNER JOIN latest_date_per_item l
                ON t.Item = l.Item
                AND t.OrderDate BETWEEN DATE_SUB(l.latest_date, INTERVAL {MAX_DAYS_ACTIVE} - 1 DAY) AND l.latest_date
            WHERE t.Region = '{region_modified}'
                AND t.ProductType = '{product}'
                AND t.campaign_type IS NOT NULL
            GROUP BY 
                t.Item
        ),
        ordered_comp_pairs AS (
            -- Create ordered distinct pairs once to guarantee name/price alignment
            SELECT 
                s.Item,
                ARRAY(
                    SELECT AS STRUCT name, price
                    FROM (
                        SELECT DISTINCT name, price
                        FROM UNNEST(s.comp_data_raw)
                        ORDER BY name, price
                    )
                ) AS comp_pairs
            FROM sales_data s
        ),
        portfolio AS (
            SELECT 
                s.Item,
                s.avg_quantity,
                s.current_sale_price,
                s.current_shipping_price,
                s.comp_price,
                ARRAY(SELECT c.name FROM UNNEST(ocp.comp_pairs) AS c) AS comp_names,
                ARRAY(SELECT CAST(c.price AS STRING) FROM UNNEST(ocp.comp_pairs) AS c) AS comp_prices,
                s.total_orders,
                s.total_quantity,
                (s.total_quantity / SUM(s.total_quantity) OVER ()) AS portfolio_pct
            FROM sales_data s
            LEFT JOIN ordered_comp_pairs ocp ON s.Item = ocp.Item
        ),

        -- For COGS: find the latest date per item in the PnL table
        PnL_latest_date AS (
            SELECT
                -- Map internal website codes to region identifiers
                -- Replace with your own WebsiteCode-to-region mapping
                CASE CAST(WebsiteCode AS INT64)
                    WHEN 1 THEN 'REGION_1'
                    WHEN 2 THEN 'REGION_2'
                    WHEN 3 THEN 'REGION_3'
                    ELSE 'Other'
                END AS region,
                -- Normalize product type aliases (customize per your schema)
                ProductType AS ProductType,
                -- Normalize item spec identifier (customize per your schema)
                LOWER(ItemSpec) AS Item,
                MAX(CAST(OrderDate AS DATE)) AS latest_date
            FROM `your-project.your_dataset.SaleOrder_ProfitnLoss`
            WHERE CAST(OrderDate AS DATE) < CURRENT_DATE()
                AND OrderNumber NOT LIKE '%R%'
            GROUP BY region, ProductType, Item
        ),

        PnL_raw AS (
            SELECT
                -- Map internal website codes to region identifiers
                -- Replace with your own WebsiteCode-to-region mapping
                CASE CAST(SO.WebsiteCode AS INT64)
                    WHEN 1 THEN 'REGION_1'
                    WHEN 2 THEN 'REGION_2'
                    WHEN 3 THEN 'REGION_3'
                    ELSE 'Other'
                END AS region,
                SO.WebsiteCode,
                CAST(SO.OrderDate AS DATE) AS OrderDate,
                -- Normalize product type aliases (customize per your schema)
                SO.ProductType AS ProductType,
                SO.ProductType AS OriginalProductType,
                LOWER(SO.ItemSpec) AS original_itemspec,
                -- Normalize item spec identifier (customize per your schema)
                LOWER(SO.ItemSpec) AS Item,
                SO.TotalCOGSFinance,
                1 AS rowss
            FROM `your-project.your_dataset.SaleOrder_ProfitnLoss` SO
            INNER JOIN PnL_latest_date pld
                -- Replace with your own WebsiteCode-to-region mapping
                ON CASE CAST(SO.WebsiteCode AS INT64)
                        WHEN 1 THEN 'REGION_1'
                        WHEN 2 THEN 'REGION_2'
                        WHEN 3 THEN 'REGION_3'
                        ELSE 'Other'
                    END = pld.region
                AND SO.ProductType = pld.ProductType
                AND LOWER(SO.ItemSpec) = pld.Item
                AND CAST(SO.OrderDate AS DATE) BETWEEN DATE_SUB(pld.latest_date, INTERVAL {MAX_DAYS_ACTIVE} - 1 DAY) AND pld.latest_date
            WHERE CAST(SO.OrderDate AS DATE) < CURRENT_DATE()
                AND SO.OrderNumber NOT LIKE '%R%'
        ),

        cogs_data AS (
            SELECT
                region,
                ProductType,
                Item,
                -- COGS adjustment multipliers per product type (customize per your products)
                -- Some products have packaging/overhead that requires COGS scaling
                SAFE_DIVIDE(SUM(TotalCOGSFinance), SUM(rowss)) * 0.8 AS ProductCOGS,
                SAFE_DIVIDE(SUM(TotalCOGSFinance), SUM(rowss)) * 0.8 AS min_threshold
            FROM PnL_filtered
            WHERE Item IS NOT NULL
            GROUP BY region, ProductType, Item
        )
        
        SELECT 
            p.Item,
            p.current_sale_price,
            p.current_shipping_price,
            p.avg_quantity AS quantity,
            p.portfolio_pct,
            p.comp_price,
            p.comp_names,
            p.comp_prices,
            c.ProductCOGS,
            c.min_threshold,
            p.total_orders AS orders,
            p.total_quantity AS items
        FROM portfolio p
        LEFT JOIN cogs_data c
            ON LOWER(p.Item) = c.Item
            AND c.region = '{region}'
        WHERE p.current_sale_price IS NOT NULL
        ORDER BY p.current_sale_price ASC
        """

    def fetch_historical_items(
        self,
        region: str,
        product: str,
    ) -> pd.DataFrame:
        """
        Fetch historical items data from BigQuery.

        Args:
            region: Region code.
            product: Product type.

        Returns:
            DataFrame with historical items data including:
            - Item: Product item identifier
            - OrderDate: Date of the data
            - current_sale_price: Current sale price
            - current_shipping_price: Current shipping price
            - impressions: Number of impressions
            - clicks: Number of clicks
            - orders: Number of orders
            - items: Number of items
            - conv_pct_per_order: Conversion rate per order
            - conv_pct_per_item: Conversion rate per item
        """
        self._logger.info(
            f"Fetching historical items data for region={region}, product={product}"
        )

        query = self._build_historical_items_query(region, product)
        df = self._execute_query(query, f"historical_items_{region}_{product}")

        if df.empty:
            self._logger.warning("No data returned from BigQuery for historical items")
        else:
            self._logger.info(f"Fetched historical items data shape: {df.shape}")

        return df

    def fetch_latest_items(self, region: str, product: str) -> pd.DataFrame:
        """
        Fetch latest items data from BigQuery.

        Args:
            region: Region code.
            product: Product type.

        Returns:
            DataFrame with latest items data including:
            - Item: Product item identifier
            - current_sale_price: Current sale price
            - current_shipping_price: Current shipping price
            - quantity: Quantity of the item
            - portfolio_pct: Portfolio percentage of the item
            - comp_price: Average competitor price
            - comp_names: List of competitor names
            - comp_prices: List of competitor prices
            - ProductCOGS: Product cost of goods sold
            - min_threshold: Minimum threshold for the product cost of goods sold
            - items: Total number of items
            - orders: Total number of orders
        """
        self._logger.info(
            f"Fetching latest items data for region={region}, product={product}"
        )

        query = self._build_latest_items_query(region, product)
        df = self._execute_query(query, f"latest_items_{region}_{product}")

        if df.empty:
            self._logger.warning("No data returned from BigQuery for latest items")
        else:
            self._logger.info(f"Fetched latest items data shape: {df.shape}")

        return df

    def save_results(self, final_results: list[dict]) -> None:
        """
        Save the results to BigQuery.

        Args:
            final_results: List of dictionaries with the results to save.
        """
        self._logger.info("Saving results to BigQuery...")

        errors = self._client.insert_rows_json(
            table="your-project.your_dataset.pricing_results",
            json_rows=final_results,
        )
        if errors:
            self._logger.error(f"Errors inserting rows to BigQuery: {errors}")
            raise ValueError(f"Errors inserting rows to BigQuery: {errors}")
        self._logger.info(
            f"Results saved to BigQuery successfully, {len(final_results)} rows saved"
        )
