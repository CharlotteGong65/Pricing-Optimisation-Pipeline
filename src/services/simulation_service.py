"""
Monte Carlo price simulation service.

Generates unique price samples following product ordering rules,
minimum/maximum price constraints, and valid price endings using
Monte Carlo sampling methods.
"""

import hashlib
from dataclasses import dataclass
from logging import Logger

import numpy as np
import pandas as pd

from src.config.product_config import ProductConfig


@dataclass
class SimulationConfig:
    """Configuration for price simulation."""

    num_samples: int = 1000
    seed: int | None = None
    batch_size: int = 10000
    use_vectorized: bool = True
    max_attempts_multiplier: int = 50


class SimulationService:
    """
    Service for generating Monte Carlo price simulations.

    Generates unique price samples that follow all pricing rules
    including ordering constraints, price limits, and valid endings.

    Attributes:
        _config: Simulation configuration parameters.
        _product_config: Product-specific rules and constraints.
        _logger: Logger instance for logging operations.
        _rng: NumPy random number generator.
    """

    def __init__(
        self,
        config: SimulationConfig,
        product_config: ProductConfig,
        logger: Logger,
    ) -> None:
        """
        Initialize the simulation service.

        Args:
            config: Simulation configuration parameters.
            product_config: Product-specific rules and constraints.
            logger: Logger instance for logging operations.
        """
        self._config = config
        self._product_config = product_config
        self._logger = logger
        self._rng = np.random.default_rng(config.seed)

    def _round_to_valid_ending(self, price: float) -> float:
        """
        Round a price to the nearest valid ending.

        Args:
            price: Raw price value to round.

        Returns:
            Price rounded to nearest valid ending (.99, .49, .95, etc.).
        """
        base = int(price)
        valid_endings = self._product_config.valid_endings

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

    def _has_fixed_price(self, sku: str) -> bool:
        """
        Check if a SKU has a fixed price (not simulated).

        Fixed-price items include hook products, items with insufficient
        data, and items with zero slope/intercept in their models.

        Args:
            sku: Product SKU identifier.

        Returns:
            True if the SKU has a fixed price, False otherwise.
        """
        return sku in self._product_config.fixed_prices

    def _get_price_ratio_bounds(
        self,
        index: int,
        prev_price: float,
    ) -> tuple[float, float] | None:
        """
        Get allowed price bounds based on price ratio rule.

        For consecutive products, the price ratio should approximate the
        configured price ratio within the tolerance.

        Args:
            index: Position in product_order (1 to len-1).
            prev_price: Price of the previous product.

        Returns:
            Tuple of (min_allowed, max_allowed) based on price ratio,
            or None if no price ratio constraint applies at this index.
        """
        price_ratios = self._product_config.price_ratios
        tolerance = self._product_config.price_ratio_tolerance

        if index not in price_ratios:
            return None

        ratio = price_ratios[index]
        min_ratio = max(1.0, ratio - tolerance)  # Never allow ratio < 1.0
        max_ratio = ratio + tolerance

        return (prev_price * min_ratio, prev_price * max_ratio)

    def _generate_base_price(self, sku: str) -> float:
        """
        Generate a base price for a SKU using Monte Carlo sampling.

        Hook products return their fixed configured price instead of
        a randomly generated one.

        Args:
            sku: Product SKU identifier.

        Returns:
            Generated base price within configured bounds.
        """
        # Hook products have fixed prices - don't generate randomly
        if self._has_fixed_price(sku):
            return self._product_config.fixed_prices[sku]

        min_price = self._product_config.min_prices[sku]
        max_price_cap = self._product_config.max_prices.get(sku, 0)

        if max_price_cap > 0:
            # Has max price cap - generate uniformly between min and max
            price = self._rng.uniform(min_price, max_price_cap)
        else:
            # No max price cap - generate between min and min * multiplier
            max_price = min_price * self._product_config.max_price_multiplier
            price = self._rng.uniform(min_price, max_price)

        return price

    def _enforce_ordering(self, prices: dict[str, float]) -> dict[str, float]:
        """
        Enforce the strict ordering constraint on prices.

        Adjusts prices upward as needed to maintain ordering
        and ensures prices don't exceed max caps.
        Hook products are never adjusted - their prices remain fixed.

        Args:
            prices: Dictionary of SKU -> price.

        Returns:
            Adjusted prices dictionary.
        """
        adjusted = prices.copy()
        product_order = self._product_config.product_order
        equality_allowed = self._product_config.equality_allowed
        min_gap = self._product_config.min_price_gap
        max_prices = self._product_config.max_prices

        for i in range(1, len(product_order)):
            current_sku = product_order[i]
            prev_sku = product_order[i - 1]

            # Skip adjustment for hook products - their prices are fixed
            if self._has_fixed_price(current_sku):
                continue

            current_price = adjusted[current_sku]
            prev_price = adjusted[prev_sku]

            # Check price ratio bounds first
            price_bounds = self._get_price_ratio_bounds(i, prev_price)

            # Check if equality is allowed (both global flag and index-specific)
            is_equality_allowed = self._product_config.is_equality_allowed
            can_be_equal = is_equality_allowed and i in equality_allowed

            if price_bounds is not None:
                # Price ratio constraint applies
                price_min, price_max = price_bounds

                # Also enforce strict ordering if equality not allowed
                if not can_be_equal:
                    price_min = max(price_min, prev_price + min_gap)

                if current_price < price_min:
                    adjusted[current_sku] = price_min
                elif current_price > price_max:
                    adjusted[current_sku] = price_max
            else:
                # Fall back to existing ordering logic
                if can_be_equal:
                    # Can be equal or greater
                    if current_price < prev_price:
                        adjusted[current_sku] = prev_price
                else:
                    # Must be strictly greater
                    min_required = prev_price + min_gap
                    if current_price <= prev_price:
                        adjusted[current_sku] = min_required

        # Enforce max price caps (but not for hook products)
        for sku in product_order:
            if self._has_fixed_price(sku):
                continue
            max_cap = max_prices.get(sku, 0)
            if max_cap > 0 and adjusted[sku] > max_cap:
                adjusted[sku] = max_cap

        return adjusted

    def _round_prices_with_ordering(
        self,
        prices: dict[str, float],
    ) -> dict[str, float] | None:
        """
        Round all prices to valid endings while maintaining ordering.

        Hook products keep their exact fixed price without rounding.

        Args:
            prices: Dictionary of SKU -> price.

        Returns:
            Rounded prices dictionary maintaining all constraints,
            or None if constraints cannot be satisfied (e.g., max_cap
            conflicts with ordering requirement).
        """
        rounded = {}
        product_order = self._product_config.product_order
        equality_allowed = self._product_config.equality_allowed
        min_prices = self._product_config.min_prices
        max_prices = self._product_config.max_prices

        for i, sku in enumerate(product_order):
            raw_price = prices[sku]

            # Hook products keep their exact fixed price
            if self._has_fixed_price(sku):
                rounded[sku] = raw_price
                continue

            rounded_price = self._round_to_valid_ending(raw_price)

            # Ensure minimum price is respected
            min_price = min_prices[sku]
            while rounded_price < min_price:
                rounded_price = self._round_to_valid_ending(rounded_price + 0.50)

            # Ensure ordering is maintained (with price ratio if applicable)
            if i > 0:
                prev_sku = product_order[i - 1]
                prev_price = rounded[prev_sku]
                max_cap = max_prices.get(sku, 0)

                # Check price ratio bounds first
                price_bounds = self._get_price_ratio_bounds(i, prev_price)

                # Check if equality is allowed (both global flag and index-specific)
                is_equality_allowed = self._product_config.is_equality_allowed
                can_be_equal = is_equality_allowed and i in equality_allowed

                if price_bounds is not None:
                    price_ratio_min, price_ratio_max = price_bounds

                    # Apply price ratio min bound (but respect absolute min_price)
                    effective_min = max(price_ratio_min, min_price)
                    while rounded_price < effective_min:
                        rounded_price = self._round_to_valid_ending(
                            rounded_price + 0.50
                        )

                    # Also enforce strict ordering if equality not allowed
                    if not can_be_equal:
                        while rounded_price <= prev_price:
                            rounded_price = self._round_to_valid_ending(
                                rounded_price + 0.50
                            )

                    # Apply price ratio max bound with max_cap fallback
                    if rounded_price > price_ratio_max:
                        # Use price_ratio_max, or max_cap if it's lower
                        effective_max = price_ratio_max
                        if max_cap > 0 and max_cap < effective_max:
                            effective_max = max_cap

                        # Find nearest valid ending at or below effective_max
                        rounded_price = self._round_to_valid_ending(effective_max)
                        while rounded_price > effective_max:
                            rounded_price = self._round_to_valid_ending(
                                rounded_price - 0.50
                            )

                    # Final max_cap enforcement (if conflicts, max_cap wins)
                    if max_cap > 0 and rounded_price > max_cap:
                        rounded_price = self._round_to_valid_ending(max_cap)
                        while rounded_price > max_cap:
                            rounded_price = self._round_to_valid_ending(
                                rounded_price - 0.50
                            )

                    # After all adjustments, verify ordering constraint is satisfied
                    if not can_be_equal and rounded_price <= prev_price:
                        return None
                else:
                    # Fall back to existing ordering logic
                    if can_be_equal:
                        while rounded_price < prev_price:
                            rounded_price = self._round_to_valid_ending(
                                rounded_price + 0.50
                            )
                    else:
                        while rounded_price <= prev_price:
                            rounded_price = self._round_to_valid_ending(
                                rounded_price + 0.50
                            )

                    # Ensure max price cap is respected (round down if needed)
                    if max_cap > 0 and rounded_price > max_cap:
                        rounded_price = self._round_to_valid_ending(max_cap)
                        while rounded_price > max_cap:
                            rounded_price = self._round_to_valid_ending(
                                rounded_price - 0.50
                            )

                        # After capping, re-check if ordering is still valid
                        if can_be_equal:
                            if rounded_price < prev_price:
                                return None
                        else:
                            if rounded_price <= prev_price:
                                return None
            else:
                # First product (i == 0): only apply max_cap if not fixed price
                max_cap = max_prices.get(sku, 0)
                if max_cap > 0 and rounded_price > max_cap:
                    rounded_price = self._round_to_valid_ending(max_cap)
                    while rounded_price > max_cap:
                        rounded_price = self._round_to_valid_ending(
                            rounded_price - 0.50
                        )

            rounded[sku] = rounded_price

        return rounded

    def _prices_to_hash(self, prices: dict[str, float]) -> str:
        """
        Create a unique hash for a price configuration.

        Args:
            prices: Dictionary of SKU -> price.

        Returns:
            MD5 hash string for duplicate detection.
        """
        price_str = "|".join(
            f"{sku}:{prices[sku]:.2f}" for sku in sorted(prices.keys())
        )
        return hashlib.md5(price_str.encode()).hexdigest()

    def _validate_sample(self, prices: dict[str, float]) -> bool:
        """
        Validate that a price sample follows all rules.

        Hook products are validated against their fixed price only,
        not against min/max/ending rules.

        Args:
            prices: Dictionary of SKU -> price.

        Returns:
            True if sample is valid, False otherwise.
        """
        product_order = self._product_config.product_order
        equality_allowed = self._product_config.equality_allowed
        min_prices = self._product_config.min_prices
        max_prices = self._product_config.max_prices
        valid_endings = self._product_config.valid_endings
        price_ratios = self._product_config.price_ratios
        price_ratio_tolerance = self._product_config.price_ratio_tolerance
        boundary_tolerance = self._product_config.boundary_tolerance
        is_equality_allowed = self._product_config.is_equality_allowed

        # Check ordering and price ratio constraints
        for i in range(1, len(product_order)):
            current_sku = product_order[i]
            prev_sku = product_order[i - 1]

            current_price = prices[current_sku]
            prev_price = prices[prev_sku]

            # Check if equality is allowed (both global flag and index-specific)
            can_be_equal = is_equality_allowed and i in equality_allowed

            # Check price ratio constraint if applicable
            if i in price_ratios:
                ratio = price_ratios[i]
                min_ratio = max(1.0, ratio - price_ratio_tolerance)
                max_ratio = ratio + price_ratio_tolerance

                computed_ratio = current_price / prev_price if prev_price > 0 else 0

                # Check if within price ratio bounds OR at min/max boundary (fallback)
                min_price = min_prices[current_sku]
                max_cap = max_prices.get(current_sku, 0)

                # Allow small tolerance for boundary check due to valid endings
                at_min_boundary = abs(current_price - min_price) < boundary_tolerance
                at_max_boundary = (
                    max_cap > 0 and abs(current_price - max_cap) < boundary_tolerance
                )

                if computed_ratio < min_ratio and not at_min_boundary:
                    return False
                if computed_ratio > max_ratio and not at_max_boundary:
                    return False

                # Also check strict ordering if equality not allowed
                if not can_be_equal and current_price <= prev_price:
                    return False
            else:
                # Fall back to existing ordering check
                if can_be_equal:
                    if current_price < prev_price:
                        return False
                else:
                    if current_price <= prev_price:
                        return False

        # Check minimum prices (skip hook products)
        for sku, price in prices.items():
            if self._has_fixed_price(sku):
                continue
            if price < min_prices[sku]:
                return False

        # Check maximum prices (skip hook products)
        for sku, price in prices.items():
            if self._has_fixed_price(sku):
                continue
            max_cap = max_prices.get(sku, 0)
            if max_cap > 0 and price > max_cap:
                return False

        # Check valid endings (skip hook products)
        for sku, price in prices.items():
            if self._has_fixed_price(sku):
                continue
            decimal = round(price - int(price), 2)
            if decimal not in valid_endings:
                return False

        return True

    def _generate_samples_simple(self, n: int) -> pd.DataFrame:
        """
        Generate N unique price samples using simple iteration.

        Args:
            n: Number of unique samples to generate.

        Returns:
            DataFrame with N rows, one column per SKU.
        """
        product_order = self._product_config.product_order
        samples = []
        seen_hashes: set[str] = set()
        attempts = 0
        max_attempts = n * self._config.max_attempts_multiplier

        self._logger.info(f"Generating {n} unique price samples...")

        while len(samples) < n and attempts < max_attempts:
            attempts += 1

            # Generate base prices
            base_prices = {sku: self._generate_base_price(sku) for sku in product_order}

            # Enforce ordering constraints
            ordered_prices = self._enforce_ordering(base_prices)

            # Round to valid endings while maintaining order
            final_prices = self._round_prices_with_ordering(ordered_prices)

            # Skip if rounding failed due to constraint conflicts
            if final_prices is None:
                continue

            # Validate the sample
            if not self._validate_sample(final_prices):
                continue

            # Check for duplicates
            price_hash = self._prices_to_hash(final_prices)
            if price_hash in seen_hashes:
                continue

            # Accept the sample
            seen_hashes.add(price_hash)
            samples.append(final_prices)

            if len(samples) % max(n // 10, 1) == 0:
                self._logger.info(
                    f"Generated {len(samples)}/{n} samples ({attempts} attempts)"
                )

        if len(samples) < n:
            self._logger.warning(
                f"Could only generate {len(samples)} unique samples "
                f"after {max_attempts} attempts"
            )

        # Convert to DataFrame
        df = pd.DataFrame(samples)
        df = df[product_order]

        self._logger.info(
            f"Successfully generated {len(df)} unique samples in {attempts} attempts"
        )

        return df

    def _generate_samples_vectorized(self, n: int) -> pd.DataFrame:
        """
        Optimized version using batch processing for large N.

        Args:
            n: Number of unique samples to generate.

        Returns:
            DataFrame with N rows, one column per SKU.
        """
        product_order = self._product_config.product_order
        min_prices = self._product_config.min_prices
        max_prices = self._product_config.max_prices
        batch_size = self._config.batch_size

        all_samples = []
        seen_hashes: set[str] = set()
        total_attempts = 0
        max_total_attempts = n * self._config.max_attempts_multiplier

        self._logger.info(f"Generating {n} unique price samples (vectorized)...")

        while len(all_samples) < n and total_attempts < max_total_attempts:
            current_batch_size = min(batch_size, (n - len(all_samples)) * 3)
            total_attempts += current_batch_size

            # Generate batch of base prices
            batch_prices = {}
            for sku in product_order:
                # Hook products have fixed prices
                if self._has_fixed_price(sku):
                    fixed_price = self._product_config.fixed_prices[sku]
                    batch_prices[sku] = np.full(current_batch_size, fixed_price)
                    continue

                min_price = min_prices.get(sku, 0)
                max_price_cap = max_prices.get(sku, 0)
                if max_price_cap > 0:
                    upper = max_price_cap
                else:
                    upper = min_price * self._product_config.max_price_multiplier
                prices = self._rng.uniform(min_price, upper, size=current_batch_size)
                batch_prices[sku] = np.maximum(prices, min_price)

            # Process each sample in batch
            for i in range(current_batch_size):
                if len(all_samples) >= n:
                    break

                sample = {sku: batch_prices[sku][i] for sku in product_order}

                # Enforce ordering
                ordered = self._enforce_ordering(sample)

                # Round prices
                final = self._round_prices_with_ordering(ordered)

                # Skip if rounding failed due to constraint conflicts
                if final is None:
                    continue

                # Validate
                if not self._validate_sample(final):
                    continue

                # Check duplicate
                price_hash = self._prices_to_hash(final)
                if price_hash in seen_hashes:
                    continue

                seen_hashes.add(price_hash)
                all_samples.append(final)

            if len(all_samples) % max(n // 10, 1) == 0:
                self._logger.info(f"Generated {len(all_samples)}/{n} samples")

        df = pd.DataFrame(all_samples)

        if len(df) == 0:
            self._logger.warning("No samples generated")
            return pd.DataFrame()

        df = df[product_order]

        self._logger.info(f"Successfully generated {len(df)} unique samples")
        return df

    def generate_samples(self) -> pd.DataFrame:
        """
        Generate unique price samples using Monte Carlo simulation.

        Uses vectorized generation for large sample sizes (>= 1000)
        and simple iteration for smaller sizes.

        Returns:
            DataFrame with price samples, one column per SKU.
        """
        n = self._config.num_samples

        if n >= 1000 or self._config.use_vectorized:
            return self._generate_samples_vectorized(n)
        else:
            return self._generate_samples_simple(n)
