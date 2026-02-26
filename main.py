"""
Main entry point for the Pricing Optimization Pipeline.

Orchestrates the complete data flow from BigQuery collection through
price analysis, regression modeling, and simulation generation with
in-memory data passing between services.
"""

import argparse
import json
import textwrap
import time
from pathlib import Path
import pandas as pd
from logging import Logger
from src.services.bigquery_service import BigQueryService, BigQueryConfig
from src.services.items_analyzer_service import (
    ItemsAnalyzerService,
    ItemsAnalyzerConfig,
)
from src.services.metrics_service import MetricsService, MetricsConfig
from src.services.regression_model_service import RegressionModelService, ModelConfig
from src.services.simulation_service import SimulationService, SimulationConfig
from src.settings import get_settings, Settings
from src.utils import (
    setup_logger,
    get_regions_and_products,
    get_all_regions_and_products,
    save_results_to_excel,
)


def run_pipeline(
    region: str,
    product: str,
    num_samples: int,
    seed: int,
    save_to_bigquery: bool,
    save_to_disk: bool,
    settings: Settings,
    logger: Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run the complete price analysis and simulation pipeline.

    Args:
        region: Region to analyze
        product: Product to analyze
        num_samples: Number of samples to generate
        seed: Random seed for reproducibility
        save_to_bigquery: Whether to save the results to BigQuery
        save_to_disk: Whether to save the results to disk
        settings: Settings object
        logger: Logger object

    Steps:
    1. Collect data from BigQuery (historical + latest items)
    1b. Analyze items and generate product configuration dynamically
    2. Build regression models on daily data
    3. Generate price simulations
    4. Calculate metrics and apply predictions

    Returns:
        Tuple with the results DataFrame, the prices DataFrame and the portfolio percentages DataFrame.
    """
    start_time = time.time()

    logger.info("=" * 80)
    logger.info("Starting Single Run of Price Selector Pipeline")
    logger.info(f"Region: {region}, Product: {product}")
    logger.info(f"Simulation samples: {num_samples}")
    logger.info("=" * 80)

    # =========================================================================
    # Step 1: Collect data from BigQuery
    # =========================================================================
    logger.info("-" * 80)
    logger.info("Step 1: Fetching data from BigQuery...")
    logger.info("-" * 80)

    bigquery_service = BigQueryService(
        config=BigQueryConfig(
            credentials_path=settings.bigquery_credentials_path,
        ),
        logger=setup_logger(
            name="bigquery",
            log_level=settings.log_level,
            log_file_path=f"{settings.log_directory}/bigquery_service.log",
        ),
    )

    hist_items_df = bigquery_service.fetch_historical_items(
        region=region,
        product=product,
    )
    if save_to_disk:
        hist_items_df_path = (
            Path(settings.collected_data_dir)
            / f"{region}_{product}_historical_items.csv"
        )
        hist_items_df.to_csv(hist_items_df_path, index=False)
        logger.info(f"Saved historical items data to {hist_items_df_path}")

    latest_items_df = bigquery_service.fetch_latest_items(
        region=region,
        product=product,
    )
    if save_to_disk:
        latest_items_df_path = (
            Path(settings.collected_data_dir) / f"{region}_{product}_latest_items.csv"
        )
        latest_items_df.to_csv(latest_items_df_path, index=False)
        logger.info(f"Saved latest items data to {latest_items_df_path}")

    logger.info("Collected Data from BigQuery")

    # =========================================================================
    # Step 2: Build regression models (directly on daily data)
    # =========================================================================
    logger.info("-" * 80)
    logger.info("Step 2: Building regression models on daily data...")
    logger.info("-" * 80)

    model_service = RegressionModelService(
        config=ModelConfig(
            min_observations=30,
            use_elastic_net=True,
            cv_splits=5,
        ),
        logger=setup_logger(
            name="model   ",
            log_level=settings.log_level,
            log_file_path=f"{settings.log_directory}/regression_model_service.log",
        ),
    )

    # Pass raw BigQuery data directly (enhanced mode)
    model_service.fit(hist_items_df)
    model_results = model_service.get_results()
    logger.info(f"Built models for {len(model_results)} items")

    # Save model results JSON
    if save_to_disk:
        model_json_path = (
            Path(settings.others_dir)
            / f"{region}_{product}_price_conversion_results.json"
        )
        model_results_summary = model_service.get_results_summary()
        with open(model_json_path, "w") as f:
            json.dump(model_results_summary, f, indent=4)
        logger.info(
            f"Saved model results to: {model_json_path.relative_to(settings.others_dir).as_posix()}"
        )

    # =========================================================================
    # Step 3: Analyze items and generate product configuration
    # =========================================================================
    logger.info("-" * 80)
    logger.info("Step 3: Analyzing items and generating product configuration...")
    logger.info("-" * 80)

    items_analyzer_service = ItemsAnalyzerService(
        config=ItemsAnalyzerConfig(),
        logger=setup_logger(
            name="analyzer",
            log_level=settings.log_level,
            log_file_path=f"{settings.log_directory}/items_analyzer_service.log",
        ),
    )

    product_config = items_analyzer_service.analyze(
        latest_items_df=latest_items_df,
        hist_items_df=hist_items_df,
        model_results=model_results,
    )

    logger.info(
        f"Generated product config with {len(product_config.product_order)} items"
    )
    logger.info(f"Product order: {product_config.product_order}")
    logger.info(f"Fixed prices: {product_config.fixed_prices}")
    logger.info(f"Equality allowed at indices: {product_config.equality_allowed}")

    # Save the product config to the disk
    if save_to_disk:
        product_config_path = (
            Path(settings.others_dir) / f"{region}_{product}_config.json"
        )
        with open(product_config_path, "w") as f:
            json.dump(product_config.__dict__, f, indent=4)
        logger.info(
            f"Saved product config to: {product_config_path.relative_to(settings.others_dir).as_posix()}"
        )

    # =========================================================================
    # Step 4: Generate price simulations
    # =========================================================================
    logger.info("-" * 80)
    logger.info("Step 4: Generating price simulations...")
    logger.info("-" * 80)

    simulation_service = SimulationService(
        config=SimulationConfig(
            num_samples=num_samples,
            seed=seed,
        ),
        product_config=product_config,
        logger=setup_logger(
            name="simulation",
            log_level=settings.log_level,
            log_file_path=f"{settings.log_directory}/simulation_service.log",
        ),
    )

    simulations_df = simulation_service.generate_samples()
    logger.info(f"Generated {len(simulations_df)} unique price samples")

    # =========================================================================
    # Step 5: Calculate metrics and apply predictions
    # =========================================================================
    logger.info("-" * 80)
    logger.info("Step 5: Calculating metrics and predictions...")
    logger.info("-" * 80)

    metrics_service = MetricsService(
        config=MetricsConfig(),
        product_config=product_config,
        logger=setup_logger(
            name="metrics  ",
            log_level=settings.log_level,
            log_file_path=f"{settings.log_directory}/metrics_service.log",
        ),
    )

    results_df, prices_df, portfolio_df = metrics_service.run(
        latest_items_df=latest_items_df,
        hist_items_df=hist_items_df,
        simulations_df=simulations_df,
        model_results=model_results,
    )

    logger.info(f"Calculated metrics for {len(results_df)} scenarios")

    # Save simulation results CSV
    if save_to_disk:
        results_csv_path = (
            Path(settings.output_dir)
            / f"{region}_{product}_pricing_simulations_{results_df.shape[0]}.csv"
        )
        results_df.to_csv(results_csv_path, index=False)

        prices_csv_path = (
            Path(settings.output_dir)
            / f"{region}_{product}_pricing_simulations_prices.csv"
        )
        prices_df.to_csv(prices_csv_path, index=False)

        portfolio_csv_path = (
            Path(settings.output_dir)
            / f"{region}_{product}_pricing_simulations_portfolio.csv"
        )
        portfolio_df.to_csv(portfolio_csv_path, index=False)

        logger.info(
            f"Results saved to: {results_csv_path.relative_to(settings.output_dir).as_posix()}"
        )
        logger.info(
            f"Prices saved to: {prices_csv_path.relative_to(settings.output_dir).as_posix()}"
        )
        logger.info(
            f"Portfolio percentages saved to: {portfolio_csv_path.relative_to(settings.output_dir).as_posix()}"
        )

    # =========================================================================
    # Step 6: Save results to BigQuery
    # =========================================================================
    if save_to_bigquery:
        logger.info("-" * 80)
        logger.info("Step 6: Saving results to BigQuery...")
        logger.info("-" * 80)
        final_results = metrics_service.get_final_results(
            product=product,
            region=region,
            results_df=results_df,
        )

        bigquery_service.save_results(
            final_results=final_results,
        )

    # =========================================================================
    # Complete
    # =========================================================================
    total_time = time.time() - start_time
    logger.info("=" * 80)
    logger.info(f"Pipeline completed successfully in {total_time:.2f}s")
    logger.info("=" * 80)
    return results_df, prices_df, portfolio_df


def run_multiple_pipeline(
    num_samples: int,
    seed: int,
    save_to_bigquery: bool,
    save_to_disk: bool,
    settings: Settings,
    logger: Logger,
) -> None:
    """
    Run the complete price analysis and simulation pipeline for multiple regions and products.
    """
    logger.info("-" * 80)
    logger.info("Running multiple pipelines...")
    logger.info("-" * 80)
    start_time = time.time()

    regions, products = get_regions_and_products(
        settings=settings,
        logger=setup_logger(
            name="helper   ",
            log_level=settings.log_level,
            log_file_path=f"{settings.log_directory}/helper.log",
        ),
    )

    total_iterations = len(regions) * len(products)
    i = 0
    prices: dict[tuple[str, str], pd.DataFrame] = {}
    portfolios: dict[tuple[str, str], pd.DataFrame] = {}
    errors: list[tuple[str, str, Exception]] = []

    for region in regions:
        for product in products:
            i += 1
            logger.info(f"Running pipeline {i}/{total_iterations}...")
            try:
                _, prices_df, portfolio_df = run_pipeline(
                    region,
                    product,
                    num_samples,
                    seed,
                    save_to_bigquery,
                    save_to_disk,
                    settings,
                    logger,
                )
                prices[(region, product)] = prices_df
                portfolios[(region, product)] = portfolio_df
            except Exception as e:
                logger.error(f"Error running pipeline {i}/{total_iterations}: {e}")
                errors.append((region, product, e))
                continue

    save_results_to_excel(
        prices=prices,
        portfolios=portfolios,
        settings=settings,
        logger=setup_logger(
            name="saver",
            log_level=settings.log_level,
            log_file_path=f"{settings.log_directory}/saver.log",
        ),
    )

    total_time = time.time() - start_time
    logger.info("=" * 80)
    logger.info(f"Multiple pipelines completed in {total_time:.2f}s")
    logger.info(f"Successes: {total_iterations - len(errors)}")
    logger.info(f"Errors: {len(errors)}")
    if errors:
        logger.info(f"Error details: {errors}")
    logger.info("=" * 80)


def run_auto_pipeline(
    num_samples: int,
    seed: int,
    save_to_bigquery: bool,
    save_to_disk: bool,
    settings: Settings,
    logger: Logger,
) -> None:
    """
    Run the complete price analysis and simulation pipeline for auto mode.
    Auto mode will run the pipeline for all regions and products.
    """
    logger.info("-" * 80)
    logger.info("Running auto pipeline...")
    logger.info("-" * 80)
    start_time = time.time()

    regions, products = get_all_regions_and_products(
        settings=settings,
        logger=setup_logger(
            name="helper   ",
            log_level=settings.log_level,
            log_file_path=f"{settings.log_directory}/helper.log",
        ),
    )

    total_iterations = len(regions) * len(products)
    i = 0
    errors: list[tuple[str, str, Exception]] = []
    successes: list[tuple[str, str]] = []

    for region in regions:
        for product in products:
            i += 1
            logger.info(f"Running pipeline {i}/{total_iterations}...")
            try:
                run_pipeline(
                    region,
                    product,
                    num_samples,
                    seed,
                    save_to_bigquery,
                    save_to_disk,
                    settings,
                    logger,
                )
            except Exception as e:
                logger.info("=" * 80)
                logger.error(f"Error running pipeline {i}/{total_iterations}: {e}")
                logger.info("=" * 80)
                errors.append((region, product, e))
                continue
            successes.append((region, product))

    total_time = time.time() - start_time
    logger.info("=" * 80)
    logger.info(f"Auto pipeline completed successfully in {total_time:.2f}s")
    logger.info(f"Successes: {len(successes)}")
    logger.info(f"Errors: {len(errors)}")
    if errors:
        logger.info(f"Error details: {errors}")
    logger.info("=" * 80)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Price Selector Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """\
            Examples:
              Single mode:   python main.py --mode single --region REGION_1 --product ProductA
              Multiple mode: python main.py --mode multiple
              Auto mode:     python main.py --mode auto
        """
        ),
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        help="Mode to run the pipeline in",
        choices=["single", "multiple", "auto"],
    )
    parser.add_argument(
        "--region",
        type=str,
        help="Region to analyze (required in single mode)",
    )
    parser.add_argument(
        "--product",
        type=str,
        help="Product to analyze (required in single mode)",
    )
    args = parser.parse_args()

    # Validate required args based on mode
    if args.mode == "single":
        missing_args = []
        if not args.region:
            missing_args.append("--region")
        if not args.product:
            missing_args.append("--product")
        if missing_args:
            parser.error(
                f"Missing required arguments for single mode: {', '.join(missing_args)}"
            )

    return args


def main() -> None:
    args = parse_args()
    mode = args.mode
    num_samples = 10000
    seed = 67
    save_to_bigquery = False
    save_to_disk = True

    # Initialize settings
    settings = get_settings()

    # Setup pipeline run logger
    logger = setup_logger(
        name="pipeline",
        log_level=settings.log_level,
        log_file_path=f"{settings.log_directory}/pipeline.log",
    )

    if mode == "single":
        region = args.region
        product = args.product
        run_pipeline(
            region,
            product,
            num_samples,
            seed,
            save_to_bigquery,
            save_to_disk,
            settings,
            logger,
        )
    elif mode == "multiple":
        run_multiple_pipeline(
            num_samples, seed, save_to_bigquery, save_to_disk, settings, logger
        )
    else:
        save_to_bigquery = True
        save_to_disk = False
        run_auto_pipeline(
            num_samples, seed, save_to_bigquery, save_to_disk, settings, logger
        )


if __name__ == "__main__":
    main()
