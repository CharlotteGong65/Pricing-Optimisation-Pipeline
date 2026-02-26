"""
Items analyzer service for extracting product configuration from data.

Analyzes latest and historical items data to generate dynamic product
configuration including product order, equality rules, AOV constants,
and portfolio percentages.
"""

import math
from dataclasses import dataclass
from logging import Logger

import numpy as np
import pandas as pd

from src.config.product_config import (
    ProductConfig,
    VALID_ENDINGS,
    MAX_PRICE_MULTIPLIER,
    MIN_PRICE_GAP,
    MIN_THRESHOLD_RATIO_COGS_LOW,
    MIN_THRESHOLD_RATIO_COGS_MID,
    MIN_THRESHOLD_RATIO_COGS_HIGH,
    GLOBAL_COGS_PRICE_RATIO,
    MIN_RATIO_CURRENT_PRICE,
    MAX_RATIO_CURRENT_PRICE,
    COGS_QUARTILE_LOW,
    COGS_QUARTILE_HIGH,
    PRICE_RATIO_TOLERANCE,
    BOUNDARY_TOLERANCE,
    IS_EQUALITY_ALLOWED,
    HIGHEST_PRODUCT_PRICE_MULTIPLIER,
)
from src.services.regression_model_service import ModelResult


@dataclass
class ItemsAnalyzerConfig:
    """Configuration for items analysis."""

    equality_lookback_days: int = 30
    equality_min_occurrences: int = int(equality_lookback_days / 3) * 2


class ItemsAnalyzerService:
    """
    Service for analyzing items data and generating product configuration.

    Extracts product ordering, equality rules, AOV constants, and other
    configuration from latest and historical items data.

    Attributes:
        _config: Items analyzer configuration.
        _logger: Logger instance for logging operations.
    """

    def __init__(
        self,
        config: ItemsAnalyzerConfig,
        logger: Logger,
    ) -> None:
        """
        Initialize the items analyzer service.

        Args:
            config: Items analyzer configuration.
            logger: Logger instance for logging operations.
        """
        self._config = config
        self._logger = logger

    def _round_to_valid_ending(self, price: float) -> float:
        """
        Round a price to the nearest valid ending.

        Args:
            price: Raw price value to round.

        Returns:
            Price rounded to nearest valid ending (.99, .49, .95, etc.).
        """
        base = int(price)
        valid_endings = VALID_ENDINGS

        # Calculate distances to each valid ending
        endings_this_dollar = [
            base + e for e in valid_endings if base + e >= price - 0.50
        ]
        endings_prev_dollar = [base - 1 + e for e in valid_endings] if base > 0 else []
        endings_next_dollar = [base + 1 + e for e in valid_endings]

        all_endings = endings_prev_dollar + endings_this_dollar + endings_next_dollar

        # Find nearest valid ending
        nearest = min(all_endings, key=lambda x: abs(x - price))
        return round(nearest, 2)

    def _extract_product_order(self, latest_items_df: pd.DataFrame) -> list[str]:
        """
        Extract product order from latest items data.

        Products are ordered by current_sale_price ascending (query already sorts).

        Args:
            latest_items_df: DataFrame from BigQueryService.fetch_latest_items().

        Returns:
            List of product names in price-ascending order.
        """
        # The query already sorts by current_sale_price ASC
        product_order = latest_items_df["Item"].tolist()

        self._logger.info(f"Extracted product order with {len(product_order)} items")

        return product_order

    def _extract_equality_allowed(
        self,
        hist_items_df: pd.DataFrame,
        product_order: list[str],
    ) -> list[int]:
        """
        Determine which products can have equal prices based on historical data.

        Checks if two consecutive products in the order have had equal prices
        at least `equality_min_occurrences` times within the lookback period.

        Args:
            hist_items_df: DataFrame from BigQueryService.fetch_historical_items().
            product_order: List of products in price-ascending order.

        Returns:
            List of indices where equality is allowed with previous.
        """
        equality_allowed: list[int] = []

        # Convert OrderDate to datetime
        df = hist_items_df.copy()
        df["OrderDate"] = pd.to_datetime(df["OrderDate"])

        # Filter to lookback period
        cutoff_date = df["OrderDate"].max() - pd.Timedelta(
            days=self._config.equality_lookback_days
        )
        df = df[df["OrderDate"] >= cutoff_date]

        # Pivot to get prices by date and item
        price_pivot = df.pivot_table(
            index="OrderDate",
            columns="Item",
            values="current_sale_price",
            aggfunc="first",
        )

        # Check each consecutive pair
        for i in range(1, len(product_order)):
            current_item = product_order[i]
            prev_item = product_order[i - 1]

            if current_item not in price_pivot.columns:
                continue
            if prev_item not in price_pivot.columns:
                continue

            # Check if prices were ever equal
            current_prices = price_pivot[current_item]
            prev_prices = price_pivot[prev_item]

            # Find dates where both have prices
            valid_mask = current_prices.notna() & prev_prices.notna()
            if valid_mask.sum() == 0:
                continue

            # Check for equality (with small tolerance for float comparison)
            price_diff = np.abs(current_prices[valid_mask] - prev_prices[valid_mask])
            equality_count = (price_diff < 0.01).sum()

            if equality_count >= self._config.equality_min_occurrences:
                equality_allowed.append(i)
                self._logger.info(
                    f"Equality allowed at index {i}: {current_item} can equal {prev_item} "
                    f"(found {equality_count} occurrences, min required: {self._config.equality_min_occurrences})"
                )

        self._logger.info(
            f"Found {len(equality_allowed)} positions with equality allowed"
        )

        return equality_allowed

    def _extract_quantities(
        self,
        latest_items_df: pd.DataFrame,
    ) -> dict[str, float]:
        """
        Extract quantities from latest items data.

        Args:
            latest_items_df: DataFrame from BigQueryService.fetch_latest_items().

        Returns:
            Dictionary mapping item name -> quantity.
        """
        quantities = {}

        for _, row in latest_items_df.iterrows():
            item = str(row["Item"])
            quantity = float(row["quantity"])
            quantity = round(quantity, 6)
            quantities[item] = quantity

        self._logger.info(f"Extracted quantities for {len(quantities)} items")

        return quantities

    def _extract_portfolio_percentages(
        self,
        latest_items_df: pd.DataFrame,
    ) -> dict[str, float]:
        """
        Extract portfolio percentages from latest items data.

        Args:
            latest_items_df: DataFrame from BigQueryService.fetch_latest_items().

        Returns:
            Dictionary mapping item name -> portfolio percentage.
        """
        portfolio_pcts = {}

        for _, row in latest_items_df.iterrows():
            item = str(row["Item"])
            pct = float(row["adjusted_portfolio_pct"])
            portfolio_pcts[item] = round(pct, 6)

        self._logger.info(
            f"Extracted portfolio percentages for {len(portfolio_pcts)} items"
        )

        return portfolio_pcts

    def _extract_fixed_prices(
        self,
        latest_items_df: pd.DataFrame,
        product_order: list[str],
        max_prices: dict[str, float],
        model_results: dict[str, ModelResult],
    ) -> dict[str, float]:
        """
        Extract fixed prices for items that should not be simulated.

        Includes:
        - Hook product (first/lowest priced item)
        - Items not in model_results (insufficient data, < 30 observations)
        - Items with slope == 0 AND intercept == 0 (no valid model)

        Args:
            latest_items_df: DataFrame from BigQueryService.fetch_latest_items().
            product_order: List of products in price-ascending order.
            max_prices: Dictionary mapping item name -> maximum price.
            model_results: Model results from RegressionModelService.

        Returns:
            Dictionary mapping item name -> fixed price (rounded to valid ending).
        """
        fixed_prices: dict[str, float] = {}

        # Build a lookup for current prices
        price_lookup = dict(
            zip(latest_items_df["Item"], latest_items_df["current_sale_price"])
        )
        max_price_lookup = max_prices.copy()

        for sku in product_order:
            is_hook = sku == product_order[0]
            not_in_model = sku not in model_results
            has_zero_model = False

            if not not_in_model:
                result = model_results[sku]
                has_zero_model = result.slope == 0 and result.intercept == 0

            if is_hook or not_in_model or has_zero_model:
                raw_price = price_lookup.get(sku)
                max_price = max_price_lookup.get(sku)
                if raw_price is None or max_price is None:
                    self._logger.warning(f"Fixed price item {sku} not found in data")
                    continue

                rounded_price = self._round_to_valid_ending(float(raw_price))
                if rounded_price > max_price:
                    rounded_price = self._round_to_valid_ending(max_price)
                fixed_prices[sku] = rounded_price

                reason = (
                    "hook product"
                    if is_hook
                    else (
                        "not in model_results"
                        if not_in_model
                        else "zero slope/intercept"
                    )
                )
                self._logger.info(
                    f"Fixed price: {sku} at {rounded_price} "
                    f"(raw: {raw_price:.2f}, reason: {reason})"
                )

        self._logger.info(f"Extracted {len(fixed_prices)} fixed-price items")

        return fixed_prices

    def _extract_min_prices(
        self,
        latest_items_df: pd.DataFrame,
        product_order: list[str],
        is_max_price_multiplier_applied: bool,
    ) -> dict[str, float]:
        """
        Extract minimum prices for each product based on COGS quartile.

        The min_threshold multiplier varies based on where ProductCOGS falls:
        - Lower 45% quartile (0-45%): ProductCOGS * MIN_THRESHOLD_RATIO_COGS_LOW
        - Middle 10% quartile (45-55%): ProductCOGS * MIN_THRESHOLD_RATIO_COGS_MID
        - Upper 45% quartile (55-100%): ProductCOGS * MIN_THRESHOLD_RATIO_COGS_HIGH

        After initial extraction, ensures min prices are monotonically increasing
        by adjusting any price that breaks the linear increase to the average
        of its neighbors.

        Args:
            latest_items_df: DataFrame from BigQueryService.fetch_latest_items().
            product_order: List of products in price-ascending order.
            is_max_price_multiplier_applied: Boolean indicating if the max price multiplier is applied to the highest product.

        Returns:
            Dictionary mapping item name -> minimum price.
        """
        min_prices = {}

        # Build a lookup for comp and current prices
        cogs_lookup = latest_items_df.set_index("Item")["ProductCOGS"]
        current_prices_lookup = latest_items_df.set_index("Item")["current_sale_price"]
        min_threshold_lookup = latest_items_df.set_index("Item")["min_threshold"]

        # Calculate COGS quartile thresholds (filter out NaN values)
        cogs_values = cogs_lookup.dropna().values
        if len(cogs_values) == 0:
            self._logger.warning(
                "No valid COGS values for min price calculation, using price-based fallback"
            )
            # Fallback: use current_sale_price * GLOBAL_COGS_PRICE_RATIO as proxy
            cogs_values = (
                current_prices_lookup.dropna().values * GLOBAL_COGS_PRICE_RATIO
            )
            if len(cogs_values) == 0:
                self._logger.error("No valid data for min price thresholds")
                raise ValueError("No valid data for min price thresholds")

        lower_cogs_threshold = np.quantile(cogs_values, COGS_QUARTILE_LOW)
        upper_cogs_threshold = np.quantile(cogs_values, COGS_QUARTILE_HIGH)

        for i in range(len(product_order)):
            item = product_order[i]
            cogs = cogs_lookup.get(item)
            current_price = current_prices_lookup.get(item)
            min_threshold = min_threshold_lookup.get(item)
            is_highest_product = i == len(product_order) - 1

            # Determine min_threshold multiplier based on COGS quartile
            if cogs <= lower_cogs_threshold:
                # Lower 45% quartile
                min_price = min_threshold * MIN_THRESHOLD_RATIO_COGS_LOW
            elif cogs <= upper_cogs_threshold:
                # Middle 10% quartile
                min_price = min_threshold * MIN_THRESHOLD_RATIO_COGS_MID
            else:
                # Upper 45% quartile
                min_price = min_threshold * MIN_THRESHOLD_RATIO_COGS_HIGH

            if current_price <= min_price:
                min_price = current_price
                min_price *= MIN_RATIO_CURRENT_PRICE

            if is_highest_product and is_max_price_multiplier_applied:
                min_price = min_price * HIGHEST_PRODUCT_PRICE_MULTIPLIER

            min_prices[item] = math.floor(min_price)

        if len(min_prices) == 0:
            self._logger.warning("No min prices found in data")
            return {}

        # Ensure min prices are monotonically increasing based on product_order
        min_prices = self._ensure_monotonic_increasing(min_prices, product_order)

        self._logger.info(f"Extracted min prices for {len(min_prices)} items")

        return min_prices

    def _extract_max_prices(
        self,
        latest_items_df: pd.DataFrame,
        product_order: list[str],
    ) -> tuple[dict[str, float], bool]:
        """
        Extract maximum prices for each product.

        After initial extraction, ensures max prices are monotonically increasing
        by adjusting any price that breaks the linear increase to the average
        of its neighbors.

        Args:
            latest_items_df: DataFrame from BigQueryService.fetch_latest_items().
            product_order: List of products in price-ascending order.

        Returns:
            Tuple of (max_prices dict, is_max_price_multiplier_applied flag).
        """
        max_prices = {}
        comp_prices_lookup = latest_items_df.set_index("Item")["comp_price"]
        current_prices_lookup = latest_items_df.set_index("Item")["current_sale_price"]
        is_max_price_multiplier_applied = False

        for i in range(len(product_order)):
            item = product_order[i]
            comp_price = comp_prices_lookup.get(item)
            current_price = current_prices_lookup.get(item)
            is_highest_product = i == len(product_order) - 1

            # Skip items with missing price data
            if comp_price is None or pd.isna(comp_price):
                self._logger.warning(f"Missing comp_price for {item}, skipping")
                continue
            if current_price is None or pd.isna(current_price):
                self._logger.warning(f"Missing current_price for {item}, skipping")
                continue

            max_price = comp_price

            if current_price >= max_price:
                max_price = current_price
                max_price *= MAX_RATIO_CURRENT_PRICE

            if is_highest_product and i > 0:
                highest_product_max_price = round(
                    current_price * HIGHEST_PRODUCT_PRICE_MULTIPLIER
                )
                second_highest_product_max_price = max_prices.get(product_order[i - 1])
                if (
                    second_highest_product_max_price is not None
                    and second_highest_product_max_price < highest_product_max_price
                ):
                    is_max_price_multiplier_applied = True
                    max_price = highest_product_max_price

            max_prices[item] = round(max_price)

        if len(max_prices) == 0:
            self._logger.warning("No max prices found in data")
            return {}, False

        # Ensure max prices are monotonically increasing based on product_order
        max_prices = self._ensure_monotonic_increasing(max_prices, product_order)

        self._logger.info(f"Extracted max prices for {len(max_prices)} items")

        self._logger.info(f"is_max_price_multiplier_applied: {is_max_price_multiplier_applied}")

        return max_prices, is_max_price_multiplier_applied

    def _ensure_monotonic_increasing(
        self,
        prices: dict[str, float],
        product_order: list[str],
    ) -> dict[str, float]:
        """
        Ensure prices are monotonically increasing according to product order.

        If a price breaks the linear increase (is >= the next product's price),
        it is adjusted to the average of the prev
        ious and next product's prices.

        Args:
            prices: Dictionary mapping item name -> price.
            product_order: List of products in price-ascending order.

        Returns:
            Dictionary with adjusted prices ensuring monotonic increase.
        """
        # Filter to only products that exist in prices dict
        ordered_products = [p for p in product_order if p in prices]

        if len(ordered_products) <= 1:
            return prices

        adjusted_prices = prices.copy()

        # Multiple passes to handle cascading violations
        max_iterations = len(ordered_products)
        for _ in range(max_iterations):
            changed = False

            for i in range(1, len(ordered_products) - 1):
                prev_product = ordered_products[i - 1]
                curr_product = ordered_products[i]
                next_product = ordered_products[i + 1]

                prev_price = adjusted_prices[prev_product]
                curr_price = adjusted_prices[curr_product]
                next_price = adjusted_prices[next_product]

                # Check if current price breaks monotonic increase
                if curr_price >= next_price or curr_price <= prev_price:
                    new_price = round((prev_price + next_price) / 2)
                    if new_price != curr_price:
                        self._logger.debug(
                            f"Adjusting price for {curr_product}: "
                            f"{curr_price} -> {new_price} (avg of {prev_price} and {next_price})"
                        )
                        adjusted_prices[curr_product] = new_price
                        changed = True

            if not changed:
                break

        return adjusted_prices

    def _extract_product_category(self, item_name: str) -> tuple[str, str]:
        """
        Extract product category and size from item name.

        Args:
            item_name: Product item name (e.g., 'pb_softcover_8x8').

        Returns:
            Tuple of (category, size) - e.g., ('pb_softcover', '8x8').
        """
        parts = item_name.rsplit("_", 1)
        if len(parts) == 2 and "x" in parts[1]:
            return parts[0], parts[1]
        return item_name, ""

    def _extract_price_ratios(
        self,
        latest_items_df: pd.DataFrame,
        fixed_prices: dict[str, float],
        product_order: list[str],
    ) -> dict[int, float]:
        """
        Extract price ratios for consecutive products in the order.

        For each consecutive pair (A, B) where B follows A in product_order,
        calculates Price_B / Price_A. Only includes ratios > 1.0 (i.e., price
        increases). When ratio <= 1.0, falls back to min_price_gap.

        Args:
            latest_items_df: DataFrame with current_sale_price column.
            product_order: List of products in price-ascending order.
            fixed_prices: Dictionary mapping item name -> fixed price.

        Returns:
            Dictionary mapping index i -> price ratio (Price[i] / Price[i-1]).
            Only includes entries where ratio > 1.0.
        """
        price_ratios: dict[int, float] = {}

        # Build price lookup from DataFrame
        price_lookup = dict(
            zip(
                latest_items_df["Item"],
                latest_items_df["current_sale_price"].astype(float),
            )
        )
        fixed_price_lookup = fixed_prices.copy()

        for i in range(1, len(product_order)):
            current_sku = product_order[i]
            prev_sku = product_order[i - 1]

            current_price = fixed_price_lookup.get(
                current_sku, price_lookup.get(current_sku)
            )
            prev_price = price_lookup.get(prev_sku)

            # Skip if price data is missing
            if current_price is None or prev_price is None:
                self._logger.warning(
                    f"Missing price for pair ({prev_sku}, {current_sku}), "
                    "falling back to min_price_gap"
                )
                continue

            # Skip if prev_price is zero or negative (avoid division errors)
            if prev_price <= 0:
                self._logger.warning(
                    f"Invalid price for {prev_sku}: {prev_price}, "
                    "falling back to min_price_gap"
                )
                continue

            ratio = current_price / prev_price

            # Only store ratio if > 1.0 (price increases)
            # Otherwise, fall back to existing min_price_gap behavior
            if ratio > 1.0:
                price_ratios[i] = round(ratio, 4)
                self._logger.info(
                    f"Price ratio at index {i}: {prev_sku} -> {current_sku} = {ratio:.4f}"
                )
            else:
                self._logger.info(
                    f"Price ratio at index {i} is <= 1.0 ({ratio:.4f}), "
                    "will use min_price_gap instead"
                )

        self._logger.info(f"Extracted {len(price_ratios)} valid price ratios")
        return price_ratios

    def _portfolio_percentages_blender(
        self, latest_items_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Adjust portfolio percentages for low-volume SKUs to ensure meaningful AOV contribution.

        Blends raw portfolio percentages with the average:
        - High-volume SKUs: Keep mostly their raw percentage (low blend weight)
        - Low-volume SKUs: Pull toward the average (high blend weight)

        The blend weight is determined by the relative position within the portfolio
        distribution - items in lower percentiles get blended more heavily toward
        the average.

        Formula: adjusted_pct = (1 - blend_weight) * raw_pct + blend_weight * avg_pct

        Args:
            latest_items_df: DataFrame with portfolio_pct column.

        Returns:
            DataFrame with adjusted portfolio_pct values that sum to ~1.
        """
        df = latest_items_df.copy()

        if "portfolio_pct" not in df.columns:
            self._logger.warning("portfolio_pct column not found, skipping blending")
            return df

        raw_pct = df["portfolio_pct"].astype(float)
        n_items = len(raw_pct)

        if n_items == 0:
            self._logger.warning("No items to blend, returning unchanged")
            return df

        # Calculate the average portfolio percentage
        avg_pct = raw_pct.mean()

        # Calculate percentile rank for each item (0 = lowest, 1 = highest)
        # Items with lower portfolio_pct get lower rank
        percentile_rank = raw_pct.rank(pct=True)

        # Blend weight: low-volume items (low percentile) get high blend weight
        # Using a smooth transition: blend_weight = (1 - percentile_rank)^2
        # This gives: bottom items ~1.0 blend, top items ~0.0 blend
        blend_weight = (1 - percentile_rank) ** 2

        # Apply blending formula
        # adjusted = (1 - weight) * raw + weight * average
        adjusted_pct = (1 - blend_weight) * raw_pct + blend_weight * avg_pct

        # Normalize to ensure sum = 1
        total = adjusted_pct.sum()
        if total > 0:
            adjusted_pct = adjusted_pct / total

        # Update the DataFrame
        df["adjusted_portfolio_pct"] = adjusted_pct.round(8)

        # Log the adjustment summary
        original_sum = df["portfolio_pct"].sum()
        adjusted_sum = df["adjusted_portfolio_pct"].sum()
        min_raw = df["portfolio_pct"].min()
        min_adjusted = df["adjusted_portfolio_pct"].min()
        max_raw = df["portfolio_pct"].max()
        max_adjusted = df["adjusted_portfolio_pct"].max()

        self._logger.info(
            f"Portfolio blending complete: "
            f"sum {original_sum:.4f} → {adjusted_sum:.4f}, "
            f"min {min_raw:.6f} → {min_adjusted:.6f}, "
            f"max {max_raw:.4f} → {max_adjusted:.4f}"
        )

        return df

    def _estimate_cogs(self, latest_items_df: pd.DataFrame) -> pd.DataFrame:
        """
        Estimate NaN values for ProductCOGS and min_threshold.

        Args:
            latest_items_df: DataFrame from BigQueryService.fetch_latest_items().

        Returns:
            DataFrame with estimated values for NaN entries.
        """
        # Constants

        df = latest_items_df.copy()

        # Track estimation stats
        estimated_from_ratio = 0
        estimated_from_category = 0
        estimated_from_global = 0

        # Filter out NaN values for quantile calculation
        cogs_values = df["ProductCOGS"].astype(float).dropna().values
        if len(cogs_values) == 0:
            self._logger.warning(
                "No valid COGS values found, using default thresholds based on prices"
            )
            # Fallback: use current_sale_price * GLOBAL_COGS_PRICE_RATIO as proxy
            price_values = df["current_sale_price"].astype(float).dropna().values
            if len(price_values) > 0:
                cogs_values = price_values * GLOBAL_COGS_PRICE_RATIO
            else:
                # Ultimate fallback - can't estimate anything
                self._logger.error("No valid price data to estimate COGS thresholds")
                raise ValueError("No valid price data to estimate COGS thresholds")

        lower_cogs_threshold = np.quantile(cogs_values, COGS_QUARTILE_LOW)
        upper_cogs_threshold = np.quantile(cogs_values, COGS_QUARTILE_HIGH)

        # Step 1: Calculate COGS-to-price ratios for products with known COGS
        df["_category"] = df["Item"].apply(
            lambda x: self._extract_product_category(x)[0]
        )
        df["_size"] = df["Item"].apply(lambda x: self._extract_product_category(x)[1])

        # Only calculate ratio where both COGS and price exist
        valid_mask = df["ProductCOGS"].notna() & (df["current_sale_price"] > 0)
        df.loc[valid_mask, "_cogs_price_ratio"] = (
            df.loc[valid_mask, "ProductCOGS"] / df.loc[valid_mask, "current_sale_price"]
        )

        # Calculate category-level average ratios
        category_ratios = (
            df[valid_mask]
            .groupby("_category")["_cogs_price_ratio"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "ratio", "count": "n"})
        )

        # Global fallback ratio (median of all valid ratios)
        global_ratio = df.loc[valid_mask, "_cogs_price_ratio"].median()
        if pd.isna(global_ratio):
            # Ultimate fallback
            global_ratio = GLOBAL_COGS_PRICE_RATIO
            self._logger.warning(
                "No valid COGS data found, using default COGS/price ratio"
            )

        # Step 2: Estimate missing values row by row
        for idx in df.index:
            cogs = df.at[idx, "ProductCOGS"]
            min_threshold = df.at[idx, "min_threshold"]
            item = df.at[idx, "Item"]
            category = df.at[idx, "_category"]
            price = df.at[idx, "current_sale_price"]

            cogs_is_nan = pd.isna(cogs)
            min_thresh_is_nan = pd.isna(min_threshold)

            if not cogs_is_nan and not min_thresh_is_nan:
                # Both values exist, nothing to do
                continue

            if not cogs_is_nan and min_thresh_is_nan:
                # COGS known, estimate min_threshold
                if cogs <= lower_cogs_threshold:
                    # Lower 45% quartile
                    min_threshold = cogs * MIN_THRESHOLD_RATIO_COGS_LOW
                elif cogs <= upper_cogs_threshold:
                    # Middle 10% quartile
                    min_threshold = cogs * MIN_THRESHOLD_RATIO_COGS_MID
                else:
                    # Upper 45% quartile
                    min_threshold = cogs * MIN_THRESHOLD_RATIO_COGS_HIGH
                df.at[idx, "min_threshold"] = min_threshold
                estimated_from_ratio += 1
                self._logger.info(
                    f"Estimated min_threshold for {item}: {min_threshold:.4f}"
                )

            elif cogs_is_nan and not min_thresh_is_nan:
                # min_threshold known, estimate COGS
                if min_threshold <= lower_cogs_threshold:
                    # Lower 45% quartile
                    estimated_cogs = min_threshold / MIN_THRESHOLD_RATIO_COGS_LOW
                elif min_threshold <= upper_cogs_threshold:
                    # Middle 10% quartile
                    estimated_cogs = min_threshold / MIN_THRESHOLD_RATIO_COGS_MID
                else:
                    # Upper 45% quartile
                    estimated_cogs = min_threshold / MIN_THRESHOLD_RATIO_COGS_HIGH
                df.at[idx, "ProductCOGS"] = estimated_cogs
                estimated_from_ratio += 1
                self._logger.info(
                    f"Estimated ProductCOGS for {item}: {estimated_cogs:.4f}"
                )

            else:
                # Both are NaN - use category-based ratio to estimate COGS first
                if (
                    category in category_ratios.index
                    and category_ratios.at[category, "n"] >= 2
                ):
                    # Use category-specific ratio (requires at least 2 samples)
                    ratio = category_ratios.at[category, "ratio"]
                    estimated_from_category += 1
                    source = f"category '{category}'"
                else:
                    # Fall back to global ratio
                    ratio = global_ratio
                    estimated_from_global += 1
                    source = "global average"

                estimated_cogs = price * ratio
                df.at[idx, "ProductCOGS"] = estimated_cogs

                if estimated_cogs <= lower_cogs_threshold:
                    # Lower 45% quartile
                    estimated_min_threshold = (
                        estimated_cogs * MIN_THRESHOLD_RATIO_COGS_LOW
                    )
                elif estimated_cogs <= upper_cogs_threshold:
                    # Middle 10% quartile
                    estimated_min_threshold = (
                        estimated_cogs * MIN_THRESHOLD_RATIO_COGS_MID
                    )
                else:
                    # Upper 45% quartile
                    estimated_min_threshold = (
                        estimated_cogs * MIN_THRESHOLD_RATIO_COGS_HIGH
                    )

                df.at[idx, "min_threshold"] = estimated_min_threshold

                self._logger.info(
                    f"Estimated both for {item} using {source}: "
                    f"COGS={estimated_cogs:.4f}, min_threshold={estimated_min_threshold:.4f}"
                )

        # Clean up temporary columns
        df = df.drop(
            columns=["_category", "_size", "_cogs_price_ratio"], errors="ignore"
        )

        # Log summary
        total_estimated = (
            estimated_from_ratio + estimated_from_category + estimated_from_global
        )
        if total_estimated > 0:
            self._logger.info(
                f"Estimated {total_estimated} NaN values: "
                f"{estimated_from_ratio} from ratio, "
                f"{estimated_from_category} from category, "
                f"{estimated_from_global} from global average"
            )

        return df

    def _extract_comp_prices(
        self, latest_items_df: pd.DataFrame
    ) -> dict[str, list[float]]:
        """
        Extract competitor prices from latest items data.

        Args:
            latest_items_df: DataFrame from BigQueryService.fetch_latest_items().

        Returns:
            Dictionary mapping item name -> list of competitor prices.
        """
        comp_prices = {}

        for _, row in latest_items_df.iterrows():
            item = str(row["Item"])
            raw_prices = row["comp_prices"]

            if isinstance(raw_prices, list):
                comp_prices[item] = [float(p) for p in raw_prices if p is not None]
            elif isinstance(raw_prices, np.ndarray):
                comp_prices[item] = [float(p) for p in raw_prices if p is not None]
            elif isinstance(raw_prices, str):
                cleaned = raw_prices.strip("[]").replace(",", " ")
                comp_prices[item] = [float(p) for p in cleaned.split() if p.strip()]
            else:
                comp_prices[item] = []

        return comp_prices

    def _extract_comp_names(
        self, latest_items_df: pd.DataFrame
    ) -> dict[str, list[str]]:
        """
        Extract competitor names from latest items data.
        """
        comp_names = {}

        for _, row in latest_items_df.iterrows():
            item = str(row["Item"])
            raw_names = row["comp_names"]

            if isinstance(raw_names, list):
                comp_names[item] = [str(n) for n in raw_names if n is not None]
            elif isinstance(raw_names, np.ndarray):
                comp_names[item] = [str(n) for n in raw_names if n is not None]
            elif isinstance(raw_names, str):
                comp_names[item] = [
                    n.strip() for n in raw_names.split(",") if n.strip()
                ]
            else:
                comp_names[item] = []

        return comp_names

    def _extract_items_and_orders(
        self, latest_items_df: pd.DataFrame
    ) -> tuple[dict[str, int], dict[str, float]]:
        """
        Extract items and orders from latest items data.
        """
        items = {}
        orders = {}

        for _, row in latest_items_df.iterrows():
            item = str(row["Item"])
            items[item] = row["items"]
            orders[item] = row["orders"]

        return items, orders

    def analyze(
        self,
        latest_items_df: pd.DataFrame,
        hist_items_df: pd.DataFrame,
        model_results: dict[str, ModelResult],
    ) -> ProductConfig:
        """
        Analyze items data and generate product configuration.

        Main entry point for the service. Extracts all configuration
        from the provided data.

        Args:
            latest_items_df: DataFrame from BigQueryService.fetch_latest_items().
            hist_items_df: DataFrame from BigQueryService.fetch_historical_items().
            model_results: Model results from RegressionModelService.

        Returns:
            ProductConfig with all extracted configuration.
        """
        self._logger.info("Analyzing items data to generate product configuration...")

        # Estimate NaN values for ProductCOGS and min_threshold
        latest_items_df = self._estimate_cogs(latest_items_df)

        # Blend portfolio percentages
        latest_items_df = self._portfolio_percentages_blender(latest_items_df)

        # Extract product order (determines everything else)
        product_order = self._extract_product_order(latest_items_df)

        # Extract equality rules from historical data
        equality_allowed = self._extract_equality_allowed(hist_items_df, product_order)

        # Extract quantities and portfolio percentages from latest data
        quantities = self._extract_quantities(latest_items_df)
        portfolio_percentages = self._extract_portfolio_percentages(latest_items_df)

        comp_prices = self._extract_comp_prices(latest_items_df)
        comp_names = self._extract_comp_names(latest_items_df)

        items, orders = self._extract_items_and_orders(latest_items_df)

        # Extract price bounds
        extracted_max_prices, is_max_price_multiplier_applied = (
            self._extract_max_prices(latest_items_df, product_order)
        )
        extracted_min_prices = self._extract_min_prices(
            latest_items_df, product_order, is_max_price_multiplier_applied
        )

        # Extract fixed prices (hook product, items not in model, zero slope/intercept)
        fixed_prices = self._extract_fixed_prices(
            latest_items_df, product_order, extracted_max_prices, model_results
        )

        # Extract price ratios for consecutive products
        price_ratios = self._extract_price_ratios(
            latest_items_df, fixed_prices, product_order
        )

        # Build and return configuration
        config = ProductConfig(
            product_order=product_order,
            equality_allowed=equality_allowed,
            min_prices=extracted_min_prices,
            max_prices=extracted_max_prices,
            comp_names=comp_names,
            comp_prices=comp_prices,
            items=items,
            orders=orders,
            valid_endings=VALID_ENDINGS,
            min_price_gap=MIN_PRICE_GAP,
            max_price_multiplier=MAX_PRICE_MULTIPLIER,
            quantities=quantities,
            portfolio_percentages=portfolio_percentages,
            fixed_prices=fixed_prices,
            price_ratios=price_ratios,
            price_ratio_tolerance=PRICE_RATIO_TOLERANCE,
            boundary_tolerance=BOUNDARY_TOLERANCE,
            is_equality_allowed=IS_EQUALITY_ALLOWED,
        )

        self._logger.info(
            f"Generated product configuration with {len(product_order)} products"
        )

        return config
