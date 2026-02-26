"""
Excel export utility for saving pricing simulation results.

Creates professionally formatted Excel workbooks with:
- One sheet per region
- Multiple product tables per sheet with proper spacing
- Styled headers, colors, and formatting
"""

from logging import Logger
from pathlib import Path
from collections import defaultdict

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import (
    Font,
    PatternFill,
    Alignment,
    Border,
    Side,
)
from openpyxl.utils import get_column_letter

from src.settings import Settings


# Color palette - Modern professional theme
COLORS = {
    "header_bg": "1F4E79",  # Deep blue
    "header_font": "FFFFFF",  # White
    "subheader_bg": "2E75B6",  # Medium blue
    "subheader_font": "FFFFFF",  # White
    "product_title_bg": "305496",  # Slate blue
    "product_title_font": "FFFFFF",  # White
    "data_alt_1": "D6DCE4",  # Light gray-blue
    "data_alt_2": "FFFFFF",  # White
    "border": "B4C6E7",  # Light blue border
    "top_scenario_bg": "C6EFCE",  # Light green
    "bottom_scenario_bg": "FFC7CE",  # Light red
    "current_scenario_bg": "FFEB9C",  # Light yellow
}


def _get_region_title(settings: Settings, region: str) -> str:
    """Get region title with flag."""
    flag = settings.regions_with_flags[region]
    return f"{flag} {region}"


def _get_border():
    """Create consistent border style."""
    side = Side(style="thin", color=COLORS["border"])
    return Border(left=side, right=side, top=side, bottom=side)


def _get_header_style():
    """Get header cell style."""
    return {
        "font": Font(bold=True, color=COLORS["header_font"], size=11),
        "fill": PatternFill(
            start_color=COLORS["header_bg"],
            end_color=COLORS["header_bg"],
            fill_type="solid",
        ),
        "alignment": Alignment(horizontal="center", vertical="center", wrap_text=True),
        "border": _get_border(),
    }


def _get_product_title_style():
    """Get product title cell style."""
    return {
        "font": Font(bold=True, color=COLORS["product_title_font"], size=13),
        "fill": PatternFill(
            start_color=COLORS["product_title_bg"],
            end_color=COLORS["product_title_bg"],
            fill_type="solid",
        ),
        "alignment": Alignment(horizontal="left", vertical="center"),
        "border": _get_border(),
    }


def _get_data_style(row_idx: int, notes: str = ""):
    """Get data cell style based on row index and notes content."""
    # Determine background color based on notes
    if "Current" in notes:
        bg_color = COLORS["current_scenario_bg"]
    elif "Top" in notes:
        bg_color = COLORS["top_scenario_bg"]
    elif "Bottom" in notes:
        bg_color = COLORS["bottom_scenario_bg"]
    else:
        bg_color = COLORS["data_alt_1"] if row_idx % 2 == 0 else COLORS["data_alt_2"]

    return {
        "font": Font(size=10),
        "fill": PatternFill(
            start_color=bg_color,
            end_color=bg_color,
            fill_type="solid",
        ),
        "alignment": Alignment(horizontal="center", vertical="center"),
        "border": _get_border(),
    }


def _format_column_header(col_name: str) -> str:
    """Format column names to be more readable."""
    # Remove common suffixes and clean up
    formatted = col_name.replace("_Price", "").replace("_", " ")
    # Title case
    return formatted.title()


def _calculate_column_width(col_name: str, data: pd.Series) -> float:
    """Calculate optimal column width based on content."""
    # Get max length of data in column
    max_data_len = data.astype(str).str.len().max() if len(data) > 0 else 0

    # Get header length (after formatting)
    header_len = len(_format_column_header(col_name))

    # Use the larger of the two, with some padding
    optimal_width = max(max_data_len, header_len) + 2

    # Set reasonable bounds
    return min(max(optimal_width, 8), 25)


def _add_table(
    ws,
    title: str,
    df: pd.DataFrame,
    start_row: int,
    spacing: int = 3,
) -> int:
    """
    Add a formatted pricing table to the worksheet.

    Args:
        ws: Worksheet to add table to
        title: Table title
        df: DataFrame with table data
        start_row: Row to start the table at
        spacing: Number of empty rows after the table (default 3)

    Returns the next available row after the table.
    """
    # Add product title row (spanning all columns)
    title_cell = ws.cell(row=start_row, column=1, value=title)
    for key, value in _get_product_title_style().items():
        setattr(title_cell, key, value)

    # Merge title cells across all data columns
    num_cols = len(df.columns)
    if num_cols > 1:
        ws.merge_cells(
            start_row=start_row,
            start_column=1,
            end_row=start_row,
            end_column=num_cols,
        )

    # Set title row height
    ws.row_dimensions[start_row].height = 28

    # Add header row
    header_row = start_row + 1
    header_style = _get_header_style()

    for col_idx, col_name in enumerate(df.columns, start=1):
        cell = ws.cell(
            row=header_row,
            column=col_idx,
            value=_format_column_header(col_name),
        )
        for key, value in header_style.items():
            setattr(cell, key, value)

    # Set header row height
    ws.row_dimensions[header_row].height = 35

    # Add data rows
    data_start_row = header_row + 1
    for row_idx, (_, row_data) in enumerate(df.iterrows()):
        current_row = data_start_row + row_idx
        notes_value = str(row_data.get("notes", ""))

        for col_idx, value in enumerate(row_data, start=1):
            cell = ws.cell(row=current_row, column=col_idx, value=value)
            data_style = _get_data_style(row_idx, notes_value)
            for key, style_value in data_style.items():
                setattr(cell, key, style_value)

        # Set data row height
        ws.row_dimensions[current_row].height = 22

    # Set column widths
    for col_idx, col_name in enumerate(df.columns, start=1):
        col_letter = get_column_letter(col_idx)
        width = _calculate_column_width(col_name, df[col_name])
        ws.column_dimensions[col_letter].width = width

    # Return the next available row with specified spacing
    next_row = data_start_row + len(df) + spacing
    return next_row


def _add_region_summary(
    ws, settings: Settings, region: str, product_count: int, start_row: int
) -> int:
    """Add a region summary header to the worksheet."""
    # Region title
    region_title = _get_region_title(settings, region)
    title_cell = ws.cell(row=start_row, column=1, value=region_title)
    title_cell.font = Font(bold=True, size=16, color="1F4E79")
    title_cell.alignment = Alignment(vertical="center")

    ws.row_dimensions[start_row].height = 30

    # Products count
    count_cell = ws.cell(
        row=start_row + 1,
        column=1,
        value=f"Total Products: {product_count}",
    )
    count_cell.font = Font(size=11, italic=True, color="666666")
    ws.row_dimensions[start_row + 1].height = 20

    return start_row + 3  # Return next row with spacing


def save_results_to_excel(
    prices: dict[tuple[str, str], pd.DataFrame],
    portfolios: dict[tuple[str, str], pd.DataFrame],
    settings: Settings,
    logger: Logger,
) -> None:
    """
    Save the results to an excel file with professional formatting.

    Creates one sheet per region, with multiple product tables per sheet.
    Tables are separated by 2 empty rows and include styled headers,
    color-coded scenarios, and optimal column widths.

    Args:
        results: Dictionary mapping (region, product) tuples to DataFrames
        settings: Application settings
        logger: Logger instance

    Output:
        Excel file saved to {settings.data_directory}/pricing_results.xlsx
    """
    logger.info("Saving results to Excel file...")

    if not prices or not portfolios:
        logger.warning("No results to save - empty prices or portfolios dictionary")
        return

    # Group prices by region
    region_prices_data: dict[str, dict[str, pd.DataFrame]] = defaultdict(dict)
    for (region, product), df in prices.items():
        region_prices_data[region][product] = df

    # Group portfolios by region
    region_portfolios_data: dict[str, dict[str, pd.DataFrame]] = defaultdict(dict)
    for (region, product), df in portfolios.items():
        region_portfolios_data[region][product] = df

    logger.info(f"Processing {len(region_prices_data)} regions")

    # Create workbook
    wb = Workbook()
    # Remove default sheet
    wb.remove(wb.active)

    for region, products in sorted(region_prices_data.items()):
        logger.info(f"  Creating sheet for region: {region} ({len(products)} products)")

        # Create worksheet for this region
        ws = wb.create_sheet(title=region[:31])  # Excel limit: 31 chars

        # Freeze the first row for easier navigation
        ws.freeze_panes = "A2"

        # Add region summary header
        current_row = _add_region_summary(
            ws, settings, region, len(products), start_row=1
        )

        # Add each product table (prices + portfolio)
        for product in sorted(products.keys()):
            prices_df = products[product]
            if prices_df.empty:
                logger.warning(f"    Skipping empty prices DataFrame for {product}")
                continue

            logger.info(
                f"    Adding prices table for: {product} ({len(prices_df)} rows)"
            )
            current_row = _add_table(
                ws,
                title=f"💲 {product} - Pricing Scenarios",
                df=prices_df,
                start_row=current_row,
                spacing=1,  # Only 1 row before portfolio table
            )

            # Add portfolio table below prices table
            portfolio_df = region_portfolios_data.get(region, {}).get(product)
            if portfolio_df is not None and not portfolio_df.empty:
                logger.info(
                    f"    Adding portfolio table for: {product} ({len(portfolio_df)} rows)"
                )
                current_row = _add_table(
                    ws,
                    title=f"💯 {product} - Portfolio Analysis",
                    df=portfolio_df,
                    start_row=current_row,
                    spacing=3,  # Normal spacing before next product
                )
            else:
                # Add extra spacing if no portfolio table
                current_row += 2

    # Save the workbook
    output_path = Path(settings.data_directory) / "price_analysis_results.xlsx"
    wb.save(output_path)

    logger.info(f"Excel file saved to: {output_path}")
    logger.info(f"Total sheets: {len(wb.sheetnames)}")
