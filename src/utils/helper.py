from src.settings import Settings
from logging import Logger


def get_regions_and_products(
    settings: Settings, logger: Logger
) -> tuple[list[str], list[str]]:
    """
    Get the regions and products from the user.
    """
    # Read the regions and products from the csv file

    # Initialize the logger
    logger.info("Getting regions and products from the csv file")

    regions = list(settings.regions_with_flags.keys())
    products = settings.products

    # Show the regions and products to the user
    logger.info("Please select the regions and products you want to analyze.")
    for i, region in enumerate(regions):
        logger.info(f"{(i+1)}: {region}")
    selected_regions_indices = input(
        "Please select the regions you want to analyze (e.g. 1,2,3): "
    ).split(",")
    for i, product in enumerate(products):
        logger.info(f"{(i+1)}: {product}")
    selected_products_indices = input(
        "Please select the products you want to analyze (e.g. 1,2,3): "
    ).split(",")

    # Convert the selected indices to the corresponding regions and products
    selected_regions = [
        regions[int(index) - 1]
        for index in selected_regions_indices
        if index.isdigit() and int(index) <= len(regions)
    ]
    selected_products = [
        products[int(index) - 1]
        for index in selected_products_indices
        if index.isdigit() and int(index) <= len(products)
    ]

    # Remove duplicates from selected_regions and selected_products while keeping order
    selected_regions = list(dict.fromkeys(selected_regions))
    selected_products = list(dict.fromkeys(selected_products))

    logger.info(f"Selected regions: {selected_regions}")
    logger.info(f"Selected products: {selected_products}")

    return selected_regions, selected_products


def get_all_regions_and_products(
    settings: Settings, logger: Logger
) -> tuple[list[str], list[str]]:
    """
    Get all the regions and products from the settings.
    """

    logger.info("Getting all regions and products from the settings")
    regions = list(settings.regions_with_flags.keys())
    products = settings.products
    logger.info(f"Found {len(regions)} regions and {len(products)} products")

    return regions, products
