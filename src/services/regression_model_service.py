"""
Price-Conversion regression model service.

Builds weighted regression models to predict conversion rate changes
based on price change percentages for each product item using robust
statistical methods including Elastic Net regularization, weighted least
squares, time-series cross-validation, and bootstrap confidence intervals.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from logging import Logger

# Suppress warnings before imports
import warnings

warnings.filterwarnings("ignore", message=".*RuntimeWarning.*")
warnings.simplefilter(action="ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*ConvergenceWarning.*")
warnings.filterwarnings("ignore", message=".*Objective did not converge.*")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

# Suppress sklearn convergence warnings
warnings.filterwarnings("ignore", category=ConvergenceWarning)


@dataclass
class FeatureConfig:
    """Configuration for feature engineering."""

    lag_days: list[int] = field(default_factory=lambda: [7, 14, 30])
    rolling_windows: list[int] = field(default_factory=lambda: [7, 14])
    include_cyclical: bool = True
    include_cross_product: bool = True
    include_log_transform: bool = True


@dataclass
class ModelResult:
    """
    Container for model results for a single item.

    Attributes:
        slope: Regression slope (conversion change per price change).
        intercept: Regression intercept.
        mae: Mean absolute error of predictions.
        r2: Coefficient of determination.
        events: Number of observations used (renamed from events for clarity).
        ci_low: Lower bound of 95% confidence interval for slope.
        ci_high: Upper bound of 95% confidence interval for slope.
        ci_width: Width of confidence interval.
        slope_std: Standard deviation of slope estimate.
        elasticity: Price elasticity of conversion.
        direction_accuracy: Percentage of correct direction predictions.
        reliability_score: Overall reliability score (0-100).
        holiday_effect: Effect of holiday season on conversion.
        cv_r2_mean: Mean R2 across cross-validation folds.
        cv_r2_std: Standard deviation of R2 across CV folds.
        cv_mae_mean: Mean MAE across CV folds.
        feature_importances: Feature importance scores.
        model_type: Type of model used ("wls", "elastic_net").
        n_features: Number of features used.
    """

    slope: float
    intercept: float
    mae: float
    r2: float
    events: int
    ci_low: float | None = None
    ci_high: float | None = None
    ci_width: float | None = None
    slope_std: float | None = None
    elasticity: float | None = None
    direction_accuracy: float | None = None
    reliability_score: int | None = None
    holiday_effect: float | None = None
    cv_r2_mean: float | None = None
    cv_r2_std: float | None = None
    cv_mae_mean: float | None = None
    feature_importances: dict[str, float] | None = None
    model_type: str = "wls"
    n_features: int | None = None

    def to_dict(self) -> dict:
        """
        Convert to dictionary for serialization.

        Returns:
            Dictionary with all model result fields.
        """
        result = {
            "slope": round(self.slope, 4),
            "intercept": round(self.intercept, 2),
            "mae": round(self.mae, 2),
            "r2": round(self.r2, 3),
            "observations": self.events,
            "model_type": self.model_type,
        }
        if self.cv_r2_mean is not None:
            result["cv_r2_mean"] = round(self.cv_r2_mean, 3)
        if self.reliability_score is not None:
            result["reliability_score"] = self.reliability_score
        return result


@dataclass
class ModelConfig:
    """Configuration for the regression model."""

    # Data requirements
    min_observations: int = 30
    min_price_change_pct: float = 0.5

    # Bootstrap settings
    bootstrap_iterations: int = 500
    trim_percentile: float = 0.1

    # Elastic Net settings
    use_elastic_net: bool = True
    elastic_net_l1_ratios: list[float] = field(
        default_factory=lambda: [0.1, 0.5, 0.7, 0.9]
    )
    elastic_net_alphas: list[float] = field(
        default_factory=lambda: [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]
    )
    elastic_net_max_iter: int = 10000

    # Cross-validation settings
    cv_splits: int = 5
    cv_gap: int = 7

    # Model options
    use_log_log: bool = True

    # Feature engineering config
    feature_config: FeatureConfig = field(default_factory=FeatureConfig)

    # Legacy compatibility
    min_events: int = 3  # Deprecated, use min_observations


class RegressionModelService:
    """
    Service for building price-conversion regression models.

    Uses weighted least squares regression with outlier-robust estimation
    to determine how price changes affect conversion rates for different
    product items.

    Attributes:
        _config: Model configuration parameters.
        _logger: Logger instance for logging operations.
        _results: Dictionary mapping item names to ModelResult objects.
    """

    def __init__(self, config: ModelConfig, logger: Logger) -> None:
        """
        Initialize the regression model service.

        Args:
            config: Model configuration parameters.
            logger: Logger instance for logging operations.
        """
        self._config = config
        self._logger = logger
        self._results: dict[str, ModelResult] = {}

    def _parse_analysis_data(self, df: pd.DataFrame) -> dict[str, list[dict]]:
        """
        Parse analysis DataFrame into structured item data.

        Args:
            df: DataFrame from PriceAnalyzerService.

        Returns:
            Dictionary mapping item names to list of event dictionaries.
        """
        items_data: dict[str, list[dict]] = defaultdict(list)

        for _, row in df.iterrows():
            item = row.get("Item")
            if not item:
                continue

            try:
                date = pd.to_datetime(row["price_change_date"])
                if isinstance(date, pd.Timestamp):
                    date = date.to_pydatetime()

                items_data[item].append(
                    {
                        "date": date,
                        "month": date.month,
                        "day_of_week": date.weekday(),
                        "is_weekend": 1 if date.weekday() >= 5 else 0,
                        "is_holiday_season": 1 if date.month in [11, 12] else 0,
                        "price_change_pct": float(row["price_change_pct"]),
                        "conv_change_pct": float(row["conv_order_pct_change"]),
                        "impressions": float(row["impressions"]),
                        "portfolio_pct": float(row["portfolio_pct"]),
                    }
                )
            except (ValueError, KeyError, TypeError):
                continue

        return items_data

    def _parse_daily_data(self, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """
        Parse raw BigQuery daily data into structured item DataFrames.

        Args:
            df: Raw DataFrame from BigQueryService with columns:
                Item, OrderDate, current_sale_price, impressions, clicks,
                orders, items, conv_pct_per_order, conv_pct_per_item

        Returns:
            Dictionary mapping item names to cleaned DataFrames.
        """
        items_data: dict[str, pd.DataFrame] = {}

        # Convert OrderDate to datetime
        df = df.copy()
        df["OrderDate"] = pd.to_datetime(df["OrderDate"])

        for item in df["Item"].unique():
            item_df = df[df["Item"] == item].copy()
            item_df = item_df.sort_values("OrderDate").reset_index(drop=True)

            # Filter rows with clicks > 0 to avoid division by zero
            item_df = item_df[item_df["clicks"] > 0].copy()

            if len(item_df) < self._config.min_observations:
                continue

            # Rename and select columns
            item_df = item_df.rename(
                columns={
                    "OrderDate": "date",
                    "current_sale_price": "price",
                    "conv_pct_per_order": "conv_order",
                    "conv_pct_per_item": "conv_item",
                }
            )

            # Calculate conversion if not present
            if (
                "conv_order" not in item_df.columns
                or item_df["conv_order"].isna().all()
            ):
                item_df["conv_order"] = item_df["orders"] / item_df["clicks"] * 100

            # Forward fill missing values within item
            item_df["price"] = item_df["price"].ffill()
            item_df["conv_order"] = item_df["conv_order"].ffill()

            # Drop rows with remaining NaN
            item_df = item_df.dropna(subset=["price", "conv_order"])

            if len(item_df) >= self._config.min_observations:
                items_data[item] = item_df

        return items_data

    def _build_feature_matrix(
        self,
        item_df: pd.DataFrame,
        item_name: str,
        all_items_df: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, list[str]]:
        """
        Build comprehensive feature matrix for a single item.

        Args:
            item_df: DataFrame for single item with daily observations.
            item_name: Name of the item.
            all_items_df: DataFrame with all items (for cross-product features).

        Returns:
            Tuple of (DataFrame with features, list of feature column names).
        """
        df = item_df.copy()
        feature_cols = []
        config = self._config.feature_config

        # Ensure date is datetime
        df["date"] = pd.to_datetime(df["date"])

        # Log transformations
        if config.include_log_transform:
            df["log_price"] = np.log(df["price"].clip(lower=0.01))
            df["log_conv"] = np.log(df["conv_order"].clip(lower=0.01) + 1e-6)
            feature_cols.extend(["log_price"])

        # Price as base feature
        df["price_normalized"] = df["price"] / df["price"].mean()
        feature_cols.append("price_normalized")

        # Lagged features
        for lag in config.lag_days:
            df[f"price_lag_{lag}"] = df["price"].shift(lag)
            df[f"conv_lag_{lag}"] = df["conv_order"].shift(lag)
            df[f"price_change_from_lag_{lag}"] = (
                (df["price"] - df[f"price_lag_{lag}"])
                / df[f"price_lag_{lag}"].clip(lower=0.01)
            ) * 100
            feature_cols.extend(
                [
                    f"price_lag_{lag}",
                    f"conv_lag_{lag}",
                    f"price_change_from_lag_{lag}",
                ]
            )

        # Rolling statistics
        for window in config.rolling_windows:
            df[f"price_rolling_mean_{window}"] = (
                df["price"].rolling(window, min_periods=1).mean()
            )
            df[f"conv_rolling_mean_{window}"] = (
                df["conv_order"].rolling(window, min_periods=1).mean()
            )
            df[f"conv_rolling_std_{window}"] = (
                df["conv_order"].rolling(window, min_periods=2).std()
            )
            feature_cols.extend(
                [
                    f"price_rolling_mean_{window}",
                    f"conv_rolling_mean_{window}",
                    f"conv_rolling_std_{window}",
                ]
            )

        # Cyclical encoding
        if config.include_cyclical:
            df["month_sin"] = np.sin(2 * np.pi * df["date"].dt.month / 12)
            df["month_cos"] = np.cos(2 * np.pi * df["date"].dt.month / 12)
            df["dow_sin"] = np.sin(2 * np.pi * df["date"].dt.dayofweek / 7)
            df["dow_cos"] = np.cos(2 * np.pi * df["date"].dt.dayofweek / 7)
            feature_cols.extend(["month_sin", "month_cos", "dow_sin", "dow_cos"])

        # Binary features
        df["is_weekend"] = (df["date"].dt.dayofweek >= 5).astype(int)
        df["is_holiday_season"] = df["date"].dt.month.isin([11, 12]).astype(int)
        feature_cols.extend(["is_weekend", "is_holiday_season"])

        # Impressions (log transformed for weight)
        if "impressions" in df.columns:
            df["impressions_log"] = np.log1p(df["impressions"])
            feature_cols.append("impressions_log")

        # Cross-product features
        if config.include_cross_product and all_items_df is not None:
            # Price ratio to hook item (first/cheapest item in product order)
            # Replace with your own hook item identifier
            hook_item = "item_variant_small"
            if hook_item in all_items_df["Item"].values:
                hook_df = all_items_df[all_items_df["Item"] == hook_item].copy()
                hook_df["OrderDate"] = pd.to_datetime(hook_df["OrderDate"])
                hook_prices = hook_df.set_index("OrderDate")["current_sale_price"]
                df["price_ratio_to_hook"] = df["price"] / df["date"].map(
                    hook_prices
                ).ffill().fillna(5.49)
                feature_cols.append("price_ratio_to_hook")

            # Product hierarchy position based on known item ordering
            # Replace with your own product item names sorted by price ascending
            product_order = [
                "item_variant_small",
                "item_variant_medium",
                "item_variant_large",
            ]
            if item_name in product_order:
                df["hierarchy_position"] = product_order.index(item_name) / len(
                    product_order
                )
            else:
                df["hierarchy_position"] = 0.5
            feature_cols.append("hierarchy_position")

        return df, feature_cols

    def _fit_elastic_net_cv(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str],
    ) -> tuple[object, dict]:
        """
        Fit Elastic Net with time-series cross-validation.

        Args:
            X: Feature matrix.
            y: Target variable (conversion rate).
            feature_names: Names of features for importance tracking.

        Returns:
            Tuple of (fitted model, results dict with metrics).
        """
        n_samples = len(y)
        n_splits = min(self._config.cv_splits, max(2, n_samples // 20))

        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=n_splits, gap=self._config.cv_gap)

        cv_r2_scores = []
        cv_mae_scores = []

        for train_idx, test_idx in tscv.split(X_scaled):
            X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            if len(y_train) < 10:
                continue

            # Fit Elastic Net
            model = ElasticNetCV(
                l1_ratio=self._config.elastic_net_l1_ratios,
                alphas=self._config.elastic_net_alphas,
                cv=3,
                max_iter=self._config.elastic_net_max_iter,
                random_state=42,
                selection="random",
            )
            try:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

                # Calculate metrics
                r2 = self._calc_r2(y_test, y_pred)
                mae = float(np.mean(np.abs(y_test - y_pred)))

                cv_r2_scores.append(r2)
                cv_mae_scores.append(mae)
            except Exception:
                continue

        # Final model on all data
        final_model = ElasticNetCV(
            l1_ratio=self._config.elastic_net_l1_ratios,
            alphas=self._config.elastic_net_alphas,
            cv=min(3, n_splits),
            max_iter=self._config.elastic_net_max_iter,
            random_state=42,
            selection="random",
        )
        final_model.fit(X_scaled, y)

        # Feature importances (coefficient magnitudes)
        importances = dict(zip(feature_names, np.abs(final_model.coef_)))

        results = {
            "cv_r2_mean": float(np.mean(cv_r2_scores)) if cv_r2_scores else None,
            "cv_r2_std": float(np.std(cv_r2_scores)) if cv_r2_scores else None,
            "cv_mae_mean": float(np.mean(cv_mae_scores)) if cv_mae_scores else None,
            "alpha": float(final_model.alpha_),
            "l1_ratio": float(final_model.l1_ratio_),
            "feature_importances": importances,
            "scaler": scaler,
        }

        return final_model, results

    def _bootstrap_ci_bca(
        self,
        X: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> tuple[float | None, float | None, float | None]:
        """
        Bias-corrected and accelerated (BCa) bootstrap confidence intervals.

        Args:
            X: Feature matrix (first column is price).
            y: Target variable.
            weights: Sample weights (optional).

        Returns:
            Tuple of (ci_low, ci_high, slope_std) or (None, None, None).
        """
        n = len(y)
        n_boot = self._config.bootstrap_iterations

        # Use simple 1D regression for slope CI
        if X.ndim > 1:
            x = X[:, 0]  # First feature (price)
        else:
            x = X

        if weights is None:
            weights = np.ones(n)
        weights = weights / weights.sum()

        # Get point estimate
        slope_point, _ = self._weighted_regression(x, y, weights)

        # Bootstrap samples
        slopes = []
        for _ in range(n_boot):
            idx = np.random.choice(n, size=n, replace=True)
            try:
                s, _ = self._weighted_regression(x[idx], y[idx], weights[idx])
                slopes.append(s)
            except Exception:
                continue

        if len(slopes) < 50:
            return None, None, None

        slopes = np.array(slopes)

        # BCa adjustment
        # Bias correction
        z0 = stats.norm.ppf(np.mean(slopes < slope_point))

        # Acceleration (jackknife)
        jackknife_slopes = []
        for i in range(n):
            idx = np.concatenate([np.arange(i), np.arange(i + 1, n)])
            try:
                s, _ = self._weighted_regression(x[idx], y[idx], weights[idx])
                jackknife_slopes.append(s)
            except Exception:
                jackknife_slopes.append(slope_point)

        jackknife_slopes = np.array(jackknife_slopes)
        jack_mean = np.mean(jackknife_slopes)
        numerator = np.sum((jack_mean - jackknife_slopes) ** 3)
        denominator = 6 * (np.sum((jack_mean - jackknife_slopes) ** 2) ** 1.5)
        a = numerator / denominator if denominator != 0 else 0

        # BCa percentiles
        alpha_low = 0.025
        alpha_high = 0.975

        z_alpha_low = stats.norm.ppf(alpha_low)
        z_alpha_high = stats.norm.ppf(alpha_high)

        # Adjusted percentiles
        if 1 - a * (z0 + z_alpha_low) != 0 and 1 - a * (z0 + z_alpha_high) != 0:
            p_low = stats.norm.cdf(
                z0 + (z0 + z_alpha_low) / (1 - a * (z0 + z_alpha_low))
            )
            p_high = stats.norm.cdf(
                z0 + (z0 + z_alpha_high) / (1 - a * (z0 + z_alpha_high))
            )
        else:
            p_low, p_high = alpha_low, alpha_high

        ci_low = float(np.percentile(slopes, p_low * 100))
        ci_high = float(np.percentile(slopes, p_high * 100))
        slope_std = float(np.std(slopes))

        return ci_low, ci_high, slope_std

    def _build_item_model_daily(
        self,
        item_df: pd.DataFrame,
        item_name: str,
        all_items_df: pd.DataFrame | None = None,
    ) -> ModelResult | None:
        """
        Build model for a single item using daily observation data.

        Args:
            item_df: Daily observations for this item.
            item_name: Item identifier.
            all_items_df: All items data for cross-product features.

        Returns:
            ModelResult with full metrics or None if insufficient data.
        """
        # Build feature matrix
        df, feature_cols = self._build_feature_matrix(item_df, item_name, all_items_df)

        # Drop rows with NaN (from lagging)
        max_lag = max(self._config.feature_config.lag_days)
        df = df.iloc[max_lag:].copy()
        df = df.dropna(subset=feature_cols + ["conv_order"])

        n = len(df)
        if n < self._config.min_observations:
            return None

        # Prepare features and target
        X = df[feature_cols].values
        y = df["conv_order"].values

        # Weights from impressions if available
        if "impressions_log" in df.columns:
            weights = df["impressions_log"].values
            weights = weights / weights.sum()
        else:
            weights = np.ones(n) / n

        # Get price feature for elasticity calculation
        if "log_price" in feature_cols:
            price_idx = feature_cols.index("log_price")
        elif "price_normalized" in feature_cols:
            price_idx = feature_cols.index("price_normalized")
        else:
            price_idx = 0

        # Fit model
        if self._config.use_elastic_net and n >= 50:
            try:
                model, cv_results = self._fit_elastic_net_cv(X, y, feature_cols)
                y_pred = model.predict(cv_results["scaler"].transform(X))
                r2 = self._calc_r2(y, y_pred)
                mae = float(np.mean(np.abs(y - y_pred)))

                # Get slope from price coefficient
                slope = float(model.coef_[price_idx])
                intercept = float(model.intercept_)

                model_type = "elastic_net"
                cv_r2_mean = cv_results["cv_r2_mean"]
                cv_r2_std = cv_results["cv_r2_std"]
                cv_mae_mean = cv_results["cv_mae_mean"]
                feature_importances = cv_results["feature_importances"]

            except Exception as e:
                self._logger.warning(
                    f"Elastic Net failed for {item_name}: {e}, falling back to WLS"
                )
                model_type = "wls"
                cv_r2_mean = None
                cv_r2_std = None
                cv_mae_mean = None
                feature_importances = None
        else:
            model_type = "wls"
            cv_r2_mean = None
            cv_r2_std = None
            cv_mae_mean = None
            feature_importances = None

        # Fallback to weighted regression
        if model_type == "wls":
            price_feature = X[:, price_idx]
            slope, intercept = self._weighted_regression(price_feature, y, weights)
            y_pred = slope * price_feature + intercept
            r2 = self._calc_r2(y, y_pred)
            mae = float(np.mean(np.abs(y - y_pred)))

        # Bootstrap confidence intervals
        ci_low, ci_high, slope_std = self._bootstrap_ci_bca(X, y, weights)
        ci_width = (ci_high - ci_low) if ci_low is not None else None

        # Directional accuracy (price up -> conv down)
        price_changes = np.diff(df["price"].values)
        conv_changes = np.diff(df["conv_order"].values)
        if len(price_changes) > 0:
            direction_correct = (
                np.sum((price_changes > 0) == (conv_changes < 0))
                / len(price_changes)
                * 100
            )
        else:
            direction_correct = 0.0

        # Elasticity (using log-log if available)
        if "log_price" in feature_cols and "log_conv" in df.columns:
            # In log-log model, coefficient is elasticity
            elasticity = slope
        else:
            # Approximate elasticity: (dQ/Q) / (dP/P)
            avg_price = df["price"].mean()
            avg_conv = df["conv_order"].mean()
            elasticity = slope * (avg_price / avg_conv) if avg_conv > 0 else 0

        # Reliability score
        reliability = self._get_reliability_score(n, r2, ci_width, mae)

        # Holiday effect
        holiday_mask = df["is_holiday_season"].astype(bool)
        if holiday_mask.sum() > 0 and (~holiday_mask).sum() > 0:
            holiday_effect = float(
                df.loc[holiday_mask, "conv_order"].mean()
                - df.loc[~holiday_mask, "conv_order"].mean()
            )
        else:
            holiday_effect = 0.0

        return ModelResult(
            slope=slope,
            intercept=intercept,
            mae=mae,
            r2=r2,
            events=n,
            ci_low=ci_low,
            ci_high=ci_high,
            ci_width=ci_width,
            slope_std=slope_std,
            elasticity=elasticity,
            direction_accuracy=direction_correct,
            reliability_score=reliability,
            holiday_effect=holiday_effect,
            cv_r2_mean=cv_r2_mean,
            cv_r2_std=cv_r2_std,
            cv_mae_mean=cv_mae_mean,
            feature_importances=feature_importances,
            model_type=model_type,
            n_features=len(feature_cols),
        )

    @staticmethod
    def _trimmed_mean(arr: np.ndarray, trim_pct: float = 0.1) -> float:
        """
        Calculate mean after removing extreme values.

        Args:
            arr: Array of values.
            trim_pct: Percentage of values to trim from each end.

        Returns:
            Trimmed mean of the array.
        """
        arr = np.array(arr)
        n = len(arr)
        trim_n = int(n * trim_pct)

        if trim_n > 0 and n > 4:
            sorted_arr = np.sort(arr)
            return float(np.mean(sorted_arr[trim_n:-trim_n]))

        return float(np.mean(arr))

    @staticmethod
    def _weighted_regression(
        x: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
    ) -> tuple[float, float]:
        """
        Perform weighted least squares regression.

        Args:
            x: Independent variable values (price changes).
            y: Dependent variable values (conversion changes).
            weights: Sample weights for each observation.

        Returns:
            Tuple of (slope, intercept) for the fitted line.
        """
        x = np.array(x)
        y = np.array(y)
        weights = np.array(weights)
        weights = weights / weights.sum()

        x_mean = np.sum(weights * x)
        y_mean = np.sum(weights * y)

        cov_xy = np.sum(weights * (x - x_mean) * (y - y_mean))
        var_x = np.sum(weights * (x - x_mean) ** 2)

        if var_x > 0:
            slope = cov_xy / var_x
            intercept = y_mean - slope * x_mean
        else:
            slope = 0.0
            intercept = y_mean

        return float(slope), float(intercept)

    @staticmethod
    def _calc_r2(y_actual: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate coefficient of determination (R-squared).

        Args:
            y_actual: Actual observed values.
            y_pred: Predicted values from the model.

        Returns:
            R-squared value between 0 and 1.
        """
        ss_res = np.sum((y_actual - y_pred) ** 2)
        ss_tot = np.sum((y_actual - y_actual.mean()) ** 2)

        return float(1 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0

    def _bootstrap_ci(
        self,
        x: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
    ) -> tuple[float | None, float | None, float | None]:
        """
        Calculate bootstrap confidence interval for the slope.

        Args:
            x: Independent variable values.
            y: Dependent variable values.
            weights: Sample weights.

        Returns:
            Tuple of (lower_ci, upper_ci, std_dev) or (None, None, None)
            if insufficient bootstrap samples.
        """
        n = len(x)
        n_boot = self._config.bootstrap_iterations
        slopes = []

        for _ in range(n_boot):
            idx = np.random.choice(n, size=n, replace=True)
            try:
                s, _ = self._weighted_regression(x[idx], y[idx], weights[idx])
                slopes.append(s)
            except Exception:
                continue

        if len(slopes) > 10:
            return (
                float(np.percentile(slopes, 2.5)),
                float(np.percentile(slopes, 97.5)),
                float(np.std(slopes)),
            )

        return None, None, None

    @staticmethod
    def _get_reliability_score(
        n_events: int,
        r2: float,
        ci_width: float | None,
        mae: float,
    ) -> int:
        """
        Calculate overall reliability score from 0 to 100.

        Args:
            n_events: Number of price change events.
            r2: R-squared value of the model.
            ci_width: Width of the confidence interval.
            mae: Mean absolute error.

        Returns:
            Reliability score between 0 and 100.
        """
        score = 0

        # Sample size component (max 30 points)
        if n_events >= 20:
            score += 30
        elif n_events >= 10:
            score += 20
        elif n_events >= 5:
            score += 10
        else:
            score += 5

        # R2 component (max 30 points)
        if r2 > 0.5:
            score += 30
        elif r2 > 0.3:
            score += 20
        elif r2 > 0.1:
            score += 10
        elif r2 > 0:
            score += 5

        # CI width component (max 20 points)
        if ci_width is not None:
            if ci_width < 0.5:
                score += 20
            elif ci_width < 1.0:
                score += 15
            elif ci_width < 2.0:
                score += 10
            else:
                score += 5

        # MAE component (max 20 points)
        if mae < 10:
            score += 20
        elif mae < 20:
            score += 15
        elif mae < 30:
            score += 10
        else:
            score += 5

        return score

    def _build_item_model(self, events: list[dict]) -> ModelResult | None:
        """
        Build a model for a single item.

        Args:
            events: List of price change events for the item.

        Returns:
            ModelResult object or None if insufficient valid data.
        """
        price_changes = np.array([e["price_change_pct"] for e in events])
        conv_changes = np.array([e["conv_change_pct"] for e in events])
        impressions = np.array([e["impressions"] for e in events])
        is_holiday = np.array([e["is_holiday_season"] for e in events])

        # Filter valid price changes (> threshold magnitude)
        valid_mask = np.abs(price_changes) > self._config.min_price_change_pct
        if np.sum(valid_mask) < self._config.min_events:
            return None

        price_changes = price_changes[valid_mask]
        conv_changes = conv_changes[valid_mask]
        impressions = impressions[valid_mask]
        is_holiday = is_holiday[valid_mask]

        n = len(price_changes)

        # Weights based on impressions (log scale)
        weights = np.log1p(impressions)
        weights = weights / weights.sum()

        # Simple weighted regression
        slope_w, intercept_w = self._weighted_regression(
            price_changes, conv_changes, weights
        )
        pred_w = slope_w * price_changes + intercept_w

        # Robust regression (trimmed)
        residuals = conv_changes - pred_w
        trim_mask = (residuals > np.percentile(residuals, 10)) & (
            residuals < np.percentile(residuals, 90)
        )

        if np.sum(trim_mask) >= 3:
            slope_robust, intercept_robust = self._weighted_regression(
                price_changes[trim_mask],
                conv_changes[trim_mask],
                weights[trim_mask],
            )
        else:
            slope_robust, intercept_robust = slope_w, intercept_w

        pred_robust = slope_robust * price_changes + intercept_robust
        r2_robust = self._calc_r2(conv_changes, pred_robust)

        # Bootstrap confidence intervals
        ci_low, ci_high, slope_std = self._bootstrap_ci(
            price_changes, conv_changes, weights
        )
        ci_width = (ci_high - ci_low) if ci_low is not None else None

        # Mean absolute error
        mae = float(np.mean(np.abs(conv_changes - pred_robust)))

        # Directional accuracy
        direction_correct = np.sum((price_changes > 0) == (conv_changes < 0)) / n * 100

        # Elasticity (trimmed mean)
        elasticities = conv_changes / price_changes
        elasticity_trimmed = self._trimmed_mean(elasticities, trim_pct=0.15)

        # Reliability score
        reliability = self._get_reliability_score(n, r2_robust, ci_width, mae)

        # Holiday season adjustment
        holiday_mask = is_holiday.astype(bool)
        if np.sum(holiday_mask) > 0 and np.sum(~holiday_mask) > 0:
            holiday_effect = float(
                np.mean(conv_changes[holiday_mask])
                - np.mean(conv_changes[~holiday_mask])
            )
        else:
            holiday_effect = 0.0

        return ModelResult(
            slope=slope_robust,
            intercept=intercept_robust,
            mae=mae,
            r2=r2_robust,
            events=n,
            ci_low=ci_low,
            ci_high=ci_high,
            ci_width=ci_width,
            slope_std=slope_std,
            elasticity=elasticity_trimmed,
            direction_accuracy=direction_correct,
            reliability_score=reliability,
            holiday_effect=holiday_effect,
        )

    def fit(self, df: pd.DataFrame) -> None:
        """
        Fit models for all items in the data.

        Automatically detects input type:
        - If DataFrame has 'price_change_date' column: uses legacy price change events
        - Otherwise: uses raw daily observation data (preferred)

        Args:
            df: DataFrame from BigQueryService (daily data) or
                PriceAnalyzerService (price change events, deprecated).
        """
        # Detect input type
        is_daily_data = "OrderDate" in df.columns or "date" in df.columns
        is_price_change_data = "price_change_date" in df.columns

        if is_price_change_data and not is_daily_data:
            self._logger.info("Detected price change events (legacy mode)")
            self._fit_legacy(df)
        else:
            self._logger.info("Detected daily observation data (enhanced mode)")
            self._fit_daily(df)

    def _fit_daily(self, df: pd.DataFrame) -> None:
        """
        Fit models using raw daily observation data.

        Args:
            df: Raw DataFrame from BigQueryService.
        """
        self._logger.info("Starting model fitting on daily observations")

        items_data = self._parse_daily_data(df)
        self._logger.info(f"Parsed daily data for {len(items_data)} items")

        self._results = {}

        for item_name, item_df in items_data.items():
            if len(item_df) < self._config.min_observations:
                self._results[item_name] = ModelResult(
                    slope=0.0,
                    intercept=0.0,
                    mae=0.0,
                    r2=0.0,
                    events=len(item_df),
                )
                continue

            result = self._build_item_model_daily(item_df, item_name, df)
            if result:
                self._results[item_name] = result
                self._logger.info(
                    f"  {item_name}: {result.events} obs, R²={result.r2:.3f}, "
                    f"slope={result.slope:.4f}, model={result.model_type}"
                )
            else:
                self._results[item_name] = ModelResult(
                    slope=0.0,
                    intercept=0.0,
                    mae=0.0,
                    r2=0.0,
                    events=len(item_df),
                )

        self._logger.info(f"Built models for {len(self._results)} items")

    def _fit_legacy(self, df: pd.DataFrame) -> None:
        """
        Fit models using price change events (legacy method).

        Args:
            df: DataFrame from PriceAnalyzerService with price change analysis.
        """
        self._logger.info("Starting model fitting (legacy mode)")

        items_data = self._parse_analysis_data(df)
        self._logger.info(f"Parsed data for {len(items_data)} items")

        self._results = {}

        for item_name, events in items_data.items():
            if len(events) < self._config.min_events:
                self._results[item_name] = ModelResult(
                    slope=0.0,
                    intercept=0.0,
                    mae=0.0,
                    r2=0.0,
                    events=len(events),
                )
                continue

            result = self._build_item_model(events)
            if result:
                self._results[item_name] = result
            else:
                self._results[item_name] = ModelResult(
                    slope=0.0,
                    intercept=0.0,
                    mae=0.0,
                    r2=0.0,
                    events=len(events),
                )

        self._logger.info(f"Built models for {len(self._results)} items")

    def predict(self, item: str, price_change_pct: float) -> float | None:
        """
        Predict conversion change for a given price change.

        Args:
            item: Item name to predict for.
            price_change_pct: Percentage price change.

        Returns:
            Predicted conversion change percentage, or None if item not found.
        """
        if item not in self._results:
            return None

        result = self._results[item]
        return result.slope * price_change_pct + result.intercept

    def get_results(self) -> dict[str, ModelResult]:
        """
        Get all model results.

        Returns:
            Dictionary mapping item names to ModelResult objects.
        """
        return self._results.copy()

    def get_results_summary(self) -> dict[str, dict]:
        """
        Get simplified results dictionary for JSON export.

        Returns:
            Dictionary mapping item names to summary statistics,
            sorted by reliability score descending.
        """
        return {
            item: result.to_dict()
            for item, result in sorted(
                self._results.items(),
                key=lambda x: x[1].reliability_score or 0,
                reverse=True,
            )
        }
