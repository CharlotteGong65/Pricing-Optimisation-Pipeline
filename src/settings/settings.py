"""
Application settings using Pydantic BaseSettings.

Loads configuration from environment variables and .env file.
Provides centralized configuration management for the entire application.
"""

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).parent.parent.parent
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # BigQuery Configuration
    bigquery_credentials_path: str = Field(
        default=None,
        description="Path to BigQuery service account JSON file",
    )

    # Regions and Products Configuration
    # Replace with your own region codes and flags
    regions_with_flags: dict[str, str] = {
        "REGION_1": "🏳️",
        "REGION_2": "🏳️",
        "REGION_3": "🏳️",
    }

    # Replace with your own product types
    products: list[str] = [
        "ProductA",
        "ProductB",
        "ProductC",
    ]

    # Logging Configuration
    log_level: str = "INFO"

    # Directory Configuration
    log_directory: str = str(PROJECT_ROOT / "logs")
    data_directory: str = str(PROJECT_ROOT / "data")

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        """Validate and normalize log level."""
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        v_upper = v.upper()
        if v_upper not in valid_levels:
            raise ValueError(f"log_level must be one of {valid_levels}")
        return v_upper

    @property
    def collected_data_dir(self) -> str:
        """Directory for collected raw data from BigQuery."""
        return str(Path(self.data_directory) / "collected")

    @property
    def others_dir(self) -> str:
        """Directory for other files."""
        return str(Path(self.data_directory) / "others")

    @property
    def output_dir(self) -> str:
        """Directory for output files."""
        return str(Path(self.data_directory) / "output")

    def ensure_directories(self) -> None:
        """Create all required directories if they don't exist."""
        directories = [
            self.log_directory,
            self.data_directory,
            self.collected_data_dir,
            self.others_dir,
            self.output_dir,
        ]
        for dir_path in directories:
            Path(dir_path).mkdir(parents=True, exist_ok=True)


_settings_instance: Settings | None = None


def get_settings() -> Settings:
    """
    Get the application settings singleton instance.

    Creates the settings instance on first call and ensures
    all required directories exist.

    Returns:
        Settings instance with all configuration values.
    """
    global _settings_instance
    if _settings_instance is None:
        _settings_instance = Settings()
        _settings_instance.ensure_directories()
    return _settings_instance
