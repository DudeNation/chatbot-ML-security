"""
Configuration Validator for Chatbot ML Security
Validates environment variables and configuration settings for stability.
"""

import os
import logging
from typing import Dict, List, Tuple
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

class ConfigValidator:
    """Validates application configuration and environment variables."""

    REQUIRED_ENV_VARS = [
        "OPENAI_API_KEY",
    ]

    OPTIONAL_ENV_VARS = [
        "CHAINLIT_AUTH_SECRET",
        "OAUTH_GOOGLE_CLIENT_ID",
        "OAUTH_GOOGLE_CLIENT_SECRET",
        "LITERAL_API_KEY",
    ]

    def __init__(self):
        load_dotenv()
        self.errors: List[str] = []
        self.warnings: List[str] = []

    def validate_required_vars(self) -> bool:
        """Validate that all required environment variables are set."""
        all_present = True

        for var in self.REQUIRED_ENV_VARS:
            value = os.getenv(var)
            if not value:
                self.errors.append(f"Required environment variable '{var}' is not set")
                all_present = False
            elif var == "OPENAI_API_KEY":
                # Validate OpenAI API key format
                if not value.startswith("sk-"):
                    self.warnings.append(f"'{var}' doesn't match expected format (should start with 'sk-')")

        return all_present

    def validate_optional_vars(self) -> None:
        """Check optional environment variables and provide warnings."""
        for var in self.OPTIONAL_ENV_VARS:
            value = os.getenv(var)
            if not value:
                self.warnings.append(f"Optional environment variable '{var}' is not set - some features may be limited")

    def validate_file_paths(self) -> bool:
        """Validate that necessary directories exist."""
        paths_to_check = [
            "./data",
            "./public",
        ]

        all_exist = True
        for path in paths_to_check:
            if not os.path.exists(path):
                self.warnings.append(f"Directory '{path}' does not exist - it will be created if needed")

        return all_exist

    def validate_all(self) -> Tuple[bool, List[str], List[str]]:
        """
        Run all validation checks.

        Returns:
            Tuple of (is_valid, errors, warnings)
        """
        is_valid = self.validate_required_vars()
        self.validate_optional_vars()
        self.validate_file_paths()

        return is_valid, self.errors, self.warnings

    def print_validation_results(self) -> bool:
        """Print validation results to console."""
        is_valid, errors, warnings = self.validate_all()

        if errors:
            logger.error("Configuration validation failed!")
            for error in errors:
                logger.error(f"  ❌ {error}")

        if warnings:
            logger.warning("Configuration warnings:")
            for warning in warnings:
                logger.warning(f"  ⚠️  {warning}")

        if is_valid and not warnings:
            logger.info("✅ Configuration validation passed!")

        return is_valid


def validate_config() -> bool:
    """
    Validate configuration and return success status.

    Returns:
        True if configuration is valid, False otherwise
    """
    validator = ConfigValidator()
    return validator.print_validation_results()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    if validate_config():
        print("\n✅ Configuration is valid and ready to use!")
    else:
        print("\n❌ Configuration validation failed. Please fix the errors above.")
