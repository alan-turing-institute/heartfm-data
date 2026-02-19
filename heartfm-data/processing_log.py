"""Logging utilities for dataset preprocessing."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import pandas as pd

logger = logging.getLogger(__name__)

# Configure logger if it hasn't been configured yet
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s - %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@dataclass
class ProcessingLog:
    """Track successful and failed case processing with reasons.

    Provides methods to log case processing results and generate reports.
    """

    split: str
    successful_cases: List[Dict[str, str]] = field(default_factory=list)
    failed_cases: List[Dict[str, str]] = field(default_factory=list)

    def add_success(self, pid: str, status: str = "processed") -> None:
        """Record a successfully processed case.

        Args:
            pid: Patient ID or case identifier
            status: Status description (e.g., "processed", "skipped")
        """
        self.successful_cases.append({"pid": pid, "status": status})
        logger.info("[%s] ✓ %s (%s)", self.split, pid, status)

    def add_failure(self, pid: str, reason: str) -> None:
        """Record a failed case with the reason.

        Args:
            pid: Patient ID or case identifier
            reason: Reason for failure
        """
        self.failed_cases.append({"pid": pid, "reason": reason})
        logger.warning("[%s] ✗ %s - Reason: %s", self.split, pid, reason)

    def save_report(self, output_dir: Path) -> Path:
        """Save processing report to CSV file.

        Args:
            output_dir: Directory to save report

        Returns:
            Path to saved report

        Raises:
            OSError: If writing report fails
        """
        report_path = output_dir / f"{self.split}_processing_report.csv"

        # Create success dataframe
        if self.successful_cases:
            success_df = pd.DataFrame(self.successful_cases)
            success_df.insert(0, "result", "SUCCESS")
        else:
            success_df = pd.DataFrame(columns=["result", "pid", "status"])

        # Create failure dataframe
        if self.failed_cases:
            failure_df = pd.DataFrame(self.failed_cases)
            failure_df.insert(0, "result", "FAILURE")
        else:
            failure_df = pd.DataFrame(columns=["result", "pid", "reason"])

        # Combine and save
        combined_df = pd.concat([success_df, failure_df], ignore_index=True)
        combined_df.to_csv(report_path, index=False)

        logger.info("Processing report saved to %s", report_path)
        return report_path

    def print_summary(self) -> None:
        """Print processing summary to logs."""
        total = len(self.successful_cases) + len(self.failed_cases)
        success_count = len(self.successful_cases)
        failure_count = len(self.failed_cases)

        logger.info("=" * 70)
        logger.info("Processing Summary for split '%s'", self.split)
        logger.info("=" * 70)
        logger.info("Total cases processed: %d", total)
        logger.info(
            "  ✓ Successful: %d (%.1f%%)",
            success_count,
            100 * success_count / total if total > 0 else 0,
        )
        logger.info(
            "  ✗ Failed: %d (%.1f%%)",
            failure_count,
            100 * failure_count / total if total > 0 else 0,
        )

        if self.failed_cases:
            logger.info("-" * 70)
            logger.info("Failed cases details:")
            for failed in self.failed_cases:
                logger.info("  - %s: %s", failed["pid"], failed["reason"])

        logger.info("=" * 70)

    def get_summary(self) -> Dict[str, int | float]:
        """Get processing summary as dictionary.

        Returns:
            Dictionary with counts and percentages
        """
        total = len(self.successful_cases) + len(self.failed_cases)
        success_count = len(self.successful_cases)
        failure_count = len(self.failed_cases)

        return {
            "total": total,
            "successful": success_count,
            "failed": failure_count,
            "success_rate": 100 * success_count / total if total > 0 else 0,
            "failure_rate": 100 * failure_count / total if total > 0 else 0,
        }
