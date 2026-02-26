#!/bin/bash
# Cron job script for Pricing Optimization Pipeline
# Activates the virtual environment and runs main.py in auto mode

# Exit on error
set -e

# Resolve project directory from script location
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"

# Change to project directory
cd "$PROJECT_DIR"

# Activate the virtual environment
source "$PROJECT_DIR/.venv/bin/activate"

# Run the pipeline in auto mode
python main.py --mode auto

# Deactivate the virtual environment
deactivate
