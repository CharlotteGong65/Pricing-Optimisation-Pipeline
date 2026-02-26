"""
Metrics calculation service.

Applies regression predictions to price simulations and calculates
aggregate metrics like AOV and weighted conversion rates for
evaluating pricing scenarios.
"""

from dataclasses import dataclass
from datetime import date
from logging import Logger

import pandas as pd

from src.config.product_config import ProductConfig
from src.services.regression_model_service import ModelResult


@dataclass
class MetricsConfig:
    """Configuration for metrics calculation."""

    default_conv_rate: float = 0.05
    max_conv_change_unreliable: float = 20.0
    min_events_reliable: int = 5
    conversion_rate_weight: float = 0.3
    aov_weight: float = 0.7


class MetricsService:
    """
    Service for calculating simulation metrics and predictions.

    Applies regression model predictions to price scenarios and
    calculates aggregate metrics like AOV and conversion rates.

    Attributes:
        _config: Metrics configuration parameters.
        _product_config: Product-specific configuration.
        _logger: Logger instance for logging operations.
    """

    def __init__(
        self,
        config: MetricsConfig,
        product_config: ProductConfig,
        logger: Logger,
    ) -> None:
        """
        Initialize the metrics service.

        Args:
            config: Metrics configuration parameters.
            product_config: Product-specific configuration.
            logger: Logger instance for logging operations.
        """
        self._config = config
        self._product_config = product_config
        self._logger = logger
        self._baselines = {}

    def _load_baselines_from_historical_data(
        self,
        items_df: pd.DataFrame,
    ) -> None:
        """
        Extract baseline prices and conversion rates from raw historical data.

        Gets the most recent price and average recent conversion rate
        for each item from the raw BigQuery DataFrame.

        Args:
            items_df: Raw DataFrame from BigQueryService with columns:
                Item, OrderDate, current_sale_price, clicks, orders, conv_pct_per_order

        """
        self._logger.info("Loading baseline data from historical observations")

        baselines = {}

        # Ensure OrderDate is datetime
        items_df = items_df.copy()
        items_df["OrderDate"] = pd.to_datetime(items_df["OrderDate"])

        for item in items_df["Item"].unique():
            item_data = items_df[items_df["Item"] == item].copy()
            item_data = item_data.sort_values("OrderDate", ascending=False)

            # Get most recent price
            recent_price = item_data["current_sale_price"].iloc[0]

            # Get average conversion over last 14 days with valid data
            recent_data = item_data[item_data["clicks"] > 0].head(14)

            if not recent_data.empty:
                # Use conv_pct_per_order if available, otherwise calculate
                if "conv_pct_per_order" in recent_data.columns:
                    avg_conv = recent_data["conv_pct_per_order"].mean()
                    # Convert percentage to rate (0-1 scale)
                    avg_conv_rate = avg_conv / 100 if avg_conv > 1 else avg_conv
                else:
                    total_orders = recent_data["orders"].sum()
                    total_clicks = recent_data["clicks"].sum()
                    avg_conv_rate = (
                        total_orders / total_clicks
                        if total_clicks > 0
                        else self._config.default_conv_rate
                    )
            else:
                avg_conv_rate = self._config.default_conv_rate

            # Handle NaN
            if pd.isna(avg_conv_rate):
                avg_conv_rate = self._config.default_conv_rate

            baselines[item.lower()] = {
                "price": float(recent_price),
                "conv_rate": float(avg_conv_rate),
            }

        self._logger.info(
            f"Loaded baselines from daily data for {len(baselines)} items"
        )

        self._baselines = baselines

    def _predict_conversion_for_scenario(
        self,
        scenario_prices: dict[str, float],
        model_results: dict[str, ModelResult],
    ) -> dict[str, dict]:
        """
        Predict conversion rates for a single price scenario.

        Args:
            scenario_prices: Dictionary of product -> price for this scenario.
            model_results: Model results from RegressionModelService.

        Returns:
            Dictionary with prediction details for each product.
        """
        results = {}
        product_order = self._product_config.product_order

        baselines = self._baselines.copy()
        if len(baselines) == 0:
            self._logger.warning("No baselines found")
            return {}

        for product in product_order:
            new_price = scenario_prices[product]

            # Get baseline (baselines use lowercase keys)
            baseline = baselines.get(
                product.lower(),
                {
                    "price": new_price,
                    "conv_rate": self._config.default_conv_rate,
                },
            )
            baseline_price = baseline["price"]
            baseline_conv = baseline["conv_rate"]

            # Calculate price change percentage
            if baseline_price and baseline_price > 0:
                price_change_pct = ((new_price - baseline_price) / baseline_price) * 100
            else:
                price_change_pct = 0

            # Get model result
            model = model_results.get(product)
            if model:
                slope = model.slope
                intercept = model.intercept
                mae = model.mae
                r2 = model.r2
                events = model.events
            else:
                slope = 0
                intercept = 0
                mae = 0
                r2 = 0
                events = 0

            # Calculate predicted conversion change
            if abs(price_change_pct) < 0.01:
                conv_change_pct = 0
                predicted_conv = baseline_conv
            else:
                conv_change_pct = slope * price_change_pct + intercept

                # Cap to ±max_change for unreliable models
                if events < self._config.min_events_reliable:
                    max_change = self._config.max_conv_change_unreliable
                    conv_change_pct = max(-max_change, min(max_change, conv_change_pct))

                # Calculate new conversion rate
                predicted_conv = baseline_conv * (1 + conv_change_pct / 100)
                predicted_conv = max(0, min(1, predicted_conv))  # Clamp 0-100%

            results[product] = {
                "price": new_price,
                "baseline_price": baseline_price,
                "baseline_conv": baseline_conv,
                "price_change_pct": price_change_pct,
                "conv_change_pct": conv_change_pct,
                "predicted_conv": predicted_conv,
                "mae": mae,
                "r2": r2,
            }

        return results

    def apply_regression_predictions(
        self,
        simulations_df: pd.DataFrame,
        model_results: dict[str, ModelResult],
    ) -> pd.DataFrame:
        """
        Apply regression predictions to all simulation scenarios.

        Args:
            simulations_df: DataFrame from SimulationService.
            model_results: Model results from RegressionModelService.

        Returns:
            DataFrame with prices, predicted conversions, and metrics.
        """
        self._logger.info(f"Applying predictions to {len(simulations_df)} scenarios")

        product_order = self._product_config.product_order
        portfolio_pcts = self._product_config.portfolio_percentages

        # Build column names
        columns = []
        for product in product_order:
            columns.append(f"{product}_Price")
            columns.append(f"{product}_Conv_Rate%")
            columns.append(f"{product}_Weighted_Conv")

        # Build data rows
        data_rows = []
        for _, row in simulations_df.iterrows():
            scenario_prices = {col: row[col] for col in product_order}
            predictions = self._predict_conversion_for_scenario(
                scenario_prices, model_results
            )

            data_row = []
            for product in product_order:
                price = predictions[product]["price"]
                conv_rate = predictions[product]["predicted_conv"] * 100
                pct = portfolio_pcts.get(product.lower(), 0)
                weighted_conv = conv_rate * pct
                data_row.extend([price, conv_rate, weighted_conv])
            data_rows.append(data_row)

        # Create DataFrame
        result_df = pd.DataFrame(data_rows, columns=columns)

        # Preserve notes column if it exists
        if "notes" in simulations_df.columns:
            result_df["notes"] = simulations_df["notes"].values

        self._logger.info(f"Applied predictions to {len(result_df)} scenarios")

        return result_df

    def calculate_portfolio_percentages_changes(
        self,
        df: pd.DataFrame,
        latest_items_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Calculate how portfolio % shifts for all sample prices.

        Uses conversion rate RATIO (predicted/baseline) to estimate demand shifts.
        This ensures current prices keep original portfolio (ratio ≈ 1.0) while
        new prices reflect elasticity-driven demand changes.

        Args:
            df: DataFrame with price and conversion columns from apply_regression_predictions.
            latest_items_df: DataFrame with original portfolio_pct for each item.

        Returns:
            DataFrame with added columns:
                - {product}_Original_Portfolio_Pct: Original portfolio % from latest_items_df
                - {product}_New_Portfolio_Pct: Expected portfolio % after price change
                - {product}_Portfolio_Pct_Change: % change from original portfolio %
        """
        df = df.copy()
        product_order = self._product_config.product_order
        baselines = self._baselines.copy()

        # Build original portfolio_pct lookup from latest_items_df (lowercase keys)
        original_portfolio_pcts = {}
        for _, row in latest_items_df.iterrows():
            item = str(row["Item"]).lower()
            pct = float(row["portfolio_pct"])
            original_portfolio_pcts[item] = pct

        self._logger.info(
            f"Loaded original portfolio percentages for {len(original_portfolio_pcts)} items"
        )

        # For each row, calculate new portfolio percentages
        new_portfolio_data = []

        for idx, row in df.iterrows():
            is_current_prices = row.get("notes") == "Current prices"

            row_data = {}

            if is_current_prices:
                # For current prices: keep original portfolio percentages unchanged
                for product in product_order:
                    original_pct = original_portfolio_pcts.get(product.lower(), 0)
                    row_data[f"{product}_Original_Portfolio_Pct"] = round(
                        original_pct, 6
                    )
                    row_data[f"{product}_New_Portfolio_Pct"] = round(original_pct, 6)
                    row_data[f"{product}_Portfolio_Pct_Change"] = 0.0
            else:
                # For new prices: use conversion rate RATIO to estimate demand shift
                # conv_ratio = predicted_conv / baseline_conv
                # This captures how demand changes relative to baseline
                attractiveness = {}

                for product in product_order:
                    conv_col = f"{product}_Conv_Rate%"

                    if conv_col not in df.columns:
                        continue

                    original_pct = original_portfolio_pcts.get(product.lower(), 0)
                    predicted_conv = row[conv_col] / 100  # Convert to 0-1 scale

                    # Get baseline conversion rate
                    baseline = baselines.get(product.lower(), {})
                    baseline_conv = baseline.get(
                        "conv_rate", self._config.default_conv_rate
                    )

                    # Calculate conversion ratio (how demand changes vs baseline)
                    if baseline_conv > 0:
                        conv_ratio = predicted_conv / baseline_conv
                    else:
                        conv_ratio = 1.0

                    # Attractiveness = original share * demand multiplier
                    # The conv_ratio already captures price elasticity from the model
                    # For small price changes, conv_ratio ≈ 1.0
                    # For price decreases, conv_ratio > 1.0 (more demand)
                    # For price increases, conv_ratio < 1.0 (less demand)
                    attractiveness[product] = original_pct * conv_ratio

                # Normalize to get new portfolio percentages (must sum to 1.0)
                total_attractiveness = sum(attractiveness.values())

                for product in product_order:
                    if product not in attractiveness:
                        continue

                    original_pct = original_portfolio_pcts.get(product.lower(), 0)

                    if total_attractiveness > 0:
                        new_pct = attractiveness[product] / total_attractiveness
                    else:
                        new_pct = original_pct

                    # Calculate percentage change from original
                    if original_pct > 0:
                        pct_change = ((new_pct - original_pct) / original_pct) * 100
                    else:
                        pct_change = 0.0 if new_pct == 0 else float("inf")

                    row_data[f"{product}_Original_Portfolio_Pct"] = original_pct
                    row_data[f"{product}_New_Portfolio_Pct"] = new_pct
                    row_data[f"{product}_Portfolio_Pct_Change"] = pct_change

            new_portfolio_data.append(row_data)

        # Add new columns to DataFrame
        new_cols_df = pd.DataFrame(new_portfolio_data)
        for col in new_cols_df.columns:
            df[col] = new_cols_df[col].values

        # Reorder columns so each product's columns are grouped together
        ordered_cols = []
        for product in product_order:
            product_cols = [
                f"{product}_Price",
                f"{product}_Conv_Rate%",
                f"{product}_Weighted_Conv",
                f"{product}_Original_Portfolio_Pct",
                f"{product}_New_Portfolio_Pct",
                f"{product}_Portfolio_Pct_Change",
            ]
            for col in product_cols:
                if col in df.columns:
                    ordered_cols.append(col)

        # Add any remaining columns (like 'notes') at the end
        remaining_cols = [col for col in df.columns if col not in ordered_cols]
        ordered_cols.extend(remaining_cols)

        df = df[ordered_cols]

        self._logger.info(
            f"Calculated portfolio percentage changes for {len(df)} scenarios"
        )

        return df

    def add_baseline_prices(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Add current baseline prices as a row in the DataFrame.

        Args:
            df: DataFrame with price samples.

        Returns:
            DataFrame with baseline prices appended.
        """
        df = df.copy()
        df["notes"] = ""
        product_order = self._product_config.product_order
        baselines = self._baselines.copy()
        if len(baselines) == 0:
            self._logger.warning("No baselines found")
            return df

        current_prices = {}
        for sku in product_order:
            # Try to get baseline price (baselines may use lowercase keys)
            baseline = baselines.get(sku) or baselines.get(sku.lower())
            if baseline and "price" in baseline:
                current_prices[sku] = baseline["price"]
            else:
                # Use middle of valid range as fallback
                min_p = self._product_config.min_prices[sku]
                max_p = self._product_config.max_prices.get(sku, min_p * 1.5)
                current_prices[sku] = (min_p + max_p) / 2

        df = pd.concat(
            [
                df,
                pd.DataFrame([{**current_prices, "notes": "Current prices"}]),
            ],
            ignore_index=True,
        )

        self._logger.info("Added current prices to simulation DataFrame")

        return df

    def calculate_aov(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate AOV (Average Order Value) for each simulation row.

        AOV is calculated by multiplying each product's price with
        the portfolio percentage and quantity. For "Current prices" rows,
        uses Original_Portfolio_Pct; for new price scenarios, uses New_Portfolio_Pct.

        Args:
            df: DataFrame with price columns.

        Returns:
            DataFrame with AOV column added.
        """
        df = df.copy()
        product_order = self._product_config.product_order
        quantities = self._product_config.quantities

        # Identify current prices row (use Original_Portfolio_Pct for this row)
        is_current_prices = df["notes"] == "Current prices"

        # Calculate AOV
        aov_values = pd.Series(0.0, index=df.index)

        for product in product_order:
            price_col = f"{product}_Price"
            original_portfolio_pct_col = f"{product}_Original_Portfolio_Pct"
            new_portfolio_pct_col = f"{product}_New_Portfolio_Pct"

            if (
                price_col in df.columns
                and original_portfolio_pct_col in df.columns
                and new_portfolio_pct_col in df.columns
                and product in quantities
            ):
                # Use Original_Portfolio_Pct for current prices, New_Portfolio_Pct for new prices
                portfolio_pct = df[new_portfolio_pct_col].copy()
                portfolio_pct.loc[is_current_prices] = df.loc[
                    is_current_prices, original_portfolio_pct_col
                ]

                aov_values += df[price_col] * portfolio_pct * quantities[product]
            else:
                self._logger.warning(
                    f"Skipping AOV calculation for {product} because required columns are missing"
                )

        df["aov"] = aov_values.round(2)

        self._logger.info("Calculated AOV for all scenarios")

        return df

    def calculate_weighted_conversion(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate weighted conversion rate for each simulation row.

        Sums the weighted conversion rates across all products
        and calculates conversion * AOV metric.

        Args:
            df: DataFrame with weighted conversion columns.

        Returns:
            DataFrame with conversion_rate column
        """
        df = df.copy()

        # Sum of all products' weighted conversion
        weighted_cols = [col for col in df.columns if col.endswith("_Weighted_Conv")]
        df["conversion_rate"] = df[weighted_cols].sum(axis=1).round(2)

        # Drop intermediate columns
        cols_to_drop = [
            col
            for col in df.columns
            if col.endswith("_Weighted_Conv") or col.endswith("_Conv_Rate%")
        ]
        df = df.drop(columns=cols_to_drop)

        self._logger.info("Calculated weighted conversion for all scenarios")

        return df

    def add_notes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add notes to the DataFrame for highest scoring scenarios.

        Args:
            df: DataFrame with score columns.

        Returns:
            DataFrame with notes column added for highest aov_score,
            conversion_rate_score, and total_score.
        """
        df = df.copy()

        if df.empty:
            return df

        # Define the score columns and their labels
        score_columns = {
            "aov_score": "Highest AOV Score",
            "conversion_rate_score": "Highest Conversion Rate Score",
            "total_score": "Highest Total Score",
        }

        # Add notes for highest value in each score column
        for col, label in score_columns.items():
            if col in df.columns:
                max_idx = df[col].idxmax()
                existing = df.loc[max_idx, "notes"]
                df.loc[max_idx, "notes"] = f"{existing}, {label}" if existing else label

        # Move notes column to the end
        cols = [c for c in df.columns if c != "notes"] + ["notes"]
        df = df[cols]

        return df

    def add_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add scores to the DataFrame.

        Normalizes conversion_rate and aov to 0-100 scale where 0 is the worst
        (minimum value) and 100 is the best (maximum value).

        Args:
            df: DataFrame with conversion_rate and aov columns.

        Returns:
            DataFrame with conversion_rate_score, aov_score and total_score columns added.
        """
        df = df.copy()

        min_val = df["conversion_rate"].min()
        max_val = df["conversion_rate"].max()

        if max_val == min_val:
            # All values are the same, assign 50 as neutral score
            df["conversion_rate_score"] = 50.0
        else:
            df["conversion_rate_score"] = (
                (df["conversion_rate"] - min_val) / (max_val - min_val) * 100
            ).round(2)

        min_val = df["aov"].min()
        max_val = df["aov"].max()

        if max_val == min_val:
            # All values are the same, assign 50 as neutral score
            df["aov_score"] = 50.0
        else:
            df["aov_score"] = ((df["aov"] - min_val) / (max_val - min_val) * 100).round(
                2
            )

        df["total_score"] = (
            (df["conversion_rate_score"] * self._config.conversion_rate_weight)
            + (df["aov_score"] * self._config.aov_weight)
        ).round(2)

        # Sort by total_score descending
        df = df.sort_values(by="total_score", ascending=False)
        df = df.reset_index(drop=True)

        self._logger.info(
            f"Added scores, Total score min: {df['total_score'].min()}, Total score max: {df['total_score'].max()}"
        )

        return df

    def filter_results(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Filter the results DataFrame by the notes column and split into prices and portfolio percentages DataFrames.

        Args:
            df: DataFrame.

        Returns:
            Tuple with the prices DataFrame and the portfolio percentages DataFrame.
        """
        df = df.dropna(subset=["notes"])
        df = df[df["notes"].astype(str).str.strip() != ""]

        # Split the df into 2 one for prices and one for portfolio percentages
        common_cols = [
            col
            for col in df.columns
            if "_Price" not in col and "_Portfolio_Pct" not in col
        ]
        prices_cols = [col for col in df.columns if "_Price" in col]
        portfolio_cols = [col for col in df.columns if "_Portfolio_Pct" in col]

        prices_df = pd.concat([df[prices_cols], df[common_cols]], axis=1)
        portfolio_df = pd.concat([df[portfolio_cols], df[common_cols]], axis=1)

        # Convert Original_Portfolio_Pct and New_Portfolio_Pct from decimal to percentage
        for col in portfolio_df.columns:
            if col.endswith("_Original_Portfolio_Pct") or col.endswith(
                "_New_Portfolio_Pct"
            ):
                portfolio_df[col] = portfolio_df[col] * 100

        # Round all numeric values to 2 decimal places
        numeric_cols = portfolio_df.select_dtypes(include=["float64", "int64"]).columns
        portfolio_df[numeric_cols] = portfolio_df[numeric_cols].round(2)

        return prices_df, portfolio_df

    def run(
        self,
        latest_items_df: pd.DataFrame,
        hist_items_df: pd.DataFrame,
        simulations_df: pd.DataFrame,
        model_results: dict[str, ModelResult],
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Run the metrics service.

        Args:
            latest_items_df: DataFrame from BigQueryService.fetch_latest_items().
            hist_items_df: DataFrame from BigQueryService.
            simulations_df: DataFrame from SimulationService.
            model_results: Model results from RegressionModelService.

        Returns:
            Tuple with the results DataFrame, the prices DataFrame and the portfolio percentages DataFrame.
        """
        # Load baselines from historical data
        self._load_baselines_from_historical_data(hist_items_df)

        # Add current prices to simulations
        simulations_df = self.add_baseline_prices(simulations_df)

        # Apply predictions and calculate metrics
        results_df = self.apply_regression_predictions(simulations_df, model_results)

        # Apply portfolio percentages
        results_df = self.calculate_portfolio_percentages_changes(
            results_df, latest_items_df
        )

        # Calculate AOV and weighted conversion
        results_df = self.calculate_aov(results_df)
        results_df = self.calculate_weighted_conversion(results_df)
        results_df = self.add_scores(results_df)
        results_df = self.add_notes(results_df)

        # Filter results
        prices_df, portfolio_df = self.filter_results(results_df)

        return results_df, prices_df, portfolio_df

    def _extract_best_scenario_data(
        self,
        scenario: dict,
        product_mpn: str,
    ) -> dict:
        """
        Extract the best scenario data for a single product.

        Args:
            scenario: Dictionary with the scenario data.
            product_mpn: Product MPN.

        Returns:
            Dictionary with the best scenario data for the product.
        """

        # Helper to safely convert to float, returns None if value is missing/invalid
        def to_float_or_none(value):
            if value is None or value == "":
                return None
            try:
                return float(value)
            except (ValueError, TypeError):
                return None

        return {
            "suggestedPrice": str(scenario.get(f"{product_mpn}_Price", "")),
            "expectedAOV": to_float_or_none(scenario.get("aov")),
            "expectedCR": to_float_or_none(scenario.get("conversion_rate")),
            "expectedGM": None,  # TODO: Not currently calculated
            "expectedCM": None,  # TODO: Not currently calculated
            "oldPortfolio": to_float_or_none(
                scenario.get(f"{product_mpn}_Original_Portfolio_Pct")
            ),
            "newPortfolio": to_float_or_none(
                scenario.get(f"{product_mpn}_New_Portfolio_Pct")
            ),
        }

    def get_final_results(
        self,
        product: str,
        region: str,
        results_df: pd.DataFrame,
    ) -> list[dict]:
        """
        Convert the results DataFrame to a list of dictionaries for saving to BigQuery.
        """
        best_aov_scenario = (
            results_df[results_df["aov_score"] == results_df["aov_score"].max()]
            .iloc[0]
            .to_dict()
        )

        best_cr_scenario = (
            results_df[
                results_df["conversion_rate_score"]
                == results_df["conversion_rate_score"].max()
            ]
            .iloc[0]
            .to_dict()
        )

        best_combo_scenario = (
            results_df[results_df["total_score"] == results_df["total_score"].max()]
            .iloc[0]
            .to_dict()
        )

        final_results = []
        product_order = self._product_config.product_order
        date_snapshot = date.today().isoformat()

        for product_mpn in product_order:
            baseline = self._baselines.get(product_mpn.lower(), {})
            current_price = str(baseline.get("price", ""))

            # Extract competitor names and prices from product config
            comp_names = [
                str(name)
                for name in self._product_config.comp_names.get(product_mpn, [])
            ]
            comp_prices = [
                str(price)
                for price in self._product_config.comp_prices.get(product_mpn, [])
            ]

            items = int(self._product_config.items.get(product_mpn, 0))
            orders = float(self._product_config.orders.get(product_mpn, 0))

            product_name = product_mpn.replace("_", " ").title()

            final_results.append(
                {
                    "product_mpn": product_mpn,
                    "product_name": product_name,
                    "product_type": product,
                    "region": region,
                    "date_snapshot": date_snapshot,
                    "current_price": current_price,
                    "comp_names": comp_names,
                    "comp_prices": comp_prices,
                    "items": items,
                    "orders": orders,
                    "best_aov": self._extract_best_scenario_data(
                        best_aov_scenario, product_mpn
                    ),
                    "best_cr": self._extract_best_scenario_data(
                        best_cr_scenario, product_mpn
                    ),
                    "best_cm": self._extract_best_scenario_data(
                        best_combo_scenario, product_mpn
                    ),
                    "best_combo": self._extract_best_scenario_data(
                        best_combo_scenario, product_mpn
                    ),
                }
            )

        return final_results
