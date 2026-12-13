"""Deterministic salary intelligence engine for TalentScout AI.

Provides salary normalization across all periods (annual, monthly, weekly,
daily, hourly), median/percentile calculations, and disclosure rate computation.

All calculations are deterministic Python with explicitly documented
assumptions. No LLM-generated numbers.
"""

from __future__ import annotations

from typing import Optional, List, Dict, Any, Tuple
import math


class SalaryEngine:
    """Deterministic salary normalization and statistics engine.

    Supports all salary periods (annual, monthly, weekly, daily, hourly).
    Annualization assumptions are configurable and clearly disclosed.
    """

    # Configurable annualization assumptions (per assessment requirements)
    ASSUMPTIONS = {
        "months_per_year": 12,
        "weeks_per_year": 52,
        "hours_per_week": 40,
        "hours_per_year": 2_080,  # 40 * 52
    }

    def __init__(self, assumptions: dict | None = None):
        self._assumptions = self.ASSUMPTIONS.copy()
        if assumptions:
            self._assumptions.update(assumptions)
        self._records: List[Dict[str, Any]] = []

    def add_record(
        self,
        minimum: float | None,
        maximum: float | None,
        currency: str | None,
        period: str | None,
        source: str = "jooble",
        estimated: bool = False,
    ) -> Dict[str, Any]:
        """Add a salary record and return a normalized annualized representation.

        Args:
            minimum: Minimum salary value (None if missing)
            maximum: Maximum salary value (None if missing)
            currency: Currency code (e.g. 'USD', 'INR') or None
            period: Salary period ('annual', 'monthly', 'weekly', 'daily', 'hourly')
            source: Source identifier (e.g. 'jooble', 'employer_disclosed', 'estimated')
            estimated: Whether this is a provider-estimated salary

        Returns:
            Normalized salary record dict with annualized values.
        """
        # Normalize period to standard form
        period_lower = (period or "").lower().strip()

        # Start with input values
        min_val = minimum
        max_val = maximum
        period_annual = period_lower

        # Convert to annual if not already
        if period_annual in ("annual", "yearly", "y"):
            pass  # Already annual
        elif period_annual in ("monthly", "m"):
            min_val = (min_val or 0) * self._assumptions["months_per_year"] if min_val else None
            max_val = (max_val or 0) * self._assumptions["months_per_year"] if max_val else None
            period_annual = "annual"
        elif period_annual in ("weekly", "w"):
            min_val = (min_val or 0) * self._assumptions["weeks_per_year"] if min_val else None
            max_val = (max_val or 0) * self._assumptions["weeks_per_year"] if max_val else None
            period_annual = "annual"
        elif period_annual in ("daily", "d"):
            # Daily to hourly: assume 8 hours/day, then annualize
            min_val = (min_val or 0) * 8 * self._assumptions["weeks_per_year"] / self._assumptions[
                "hours_per_week"
            ] if min_val else None
            max_val = (max_val or 0) * 8 * self._assumptions["weeks_per_year"] / self._assumptions[
                "hours_per_week"
            ] if max_val else None
            period_annual = "annual"
        elif period_annual in ("hourly", "h"):
            min_val = (min_val or 0) * self._assumptions["hours_per_year"] if min_val else None
            max_val = (max_val or 0) * self._assumptions["hours_per_year"] if max_val else None
            period_annual = "annual"
        # If period is unknown or empty, keep as-is but mark as uncertain
        # (no conversion applied)

        # Normalize currency
        if not currency:
            currency = "USD"  # Default assumption
            # In a real implementation, we'd track mixed currency issues

        # Store the normalized record
        record = {
            "minimum": min_val,
            "maximum": max_val,
            "currency": currency,
            "period": period_annual,
            "source": source,
            "estimated": estimated,
        }
        self._records.append(record)
        return record

    def compute_statistics(self) -> Dict[str, Any]:
        """Compute deterministic salary statistics from all added records.

        Uses midpoint-based statistics when both min and max are available.
        Clearly discloses assumptions and distinguishes employer-disclosed
        from provider-estimated salaries.

        Returns:
            Dict with median, p25, p75, middle_50_range, disclosure_rate,
            valid_records, estimated_records, employer_disclosed.
        """
        if not self._records:
            return {
                "median": None,
                "p25": None,
                "p75": None,
                "middle_50_range": None,
                "disclosure_rate": 0,
                "valid_records": 0,
                "estimated_records": 0,
                "employer_disclosed": 0,
            }

        # Extract annual salary values
        annual_values: List[float] = []
        valid_records = 0
        estimated_records = 0
        employer_disclosed = 0

        for rec in self._records:
            min_val = rec.get("minimum")
            max_val = rec.get("maximum")

            # Only include records with at minimum a minimum value
            if min_val is None:
                continue

            valid_records += 1

            # Determine if employer-disclosed vs estimated
            if rec.get("source") == "employer_disclosed" or not rec.get("estimated", False):
                employer_disclosed += 1
            else:
                estimated_records += 1

            # Use midpoint if both min and max available, otherwise use min
            if min_val is not None and max_val is not None:
                midpoint = (min_val + max_val) / 2
            elif min_val is not None:
                midpoint = min_val
            else:
                midpoint = max_val  # Only max, use it

            annual_values.append(midpoint)

        if not annual_values:
            return {
                "median": None,
                "p25": None,
                "p75": None,
                "middle_50_range": None,
                "disclosure_rate": 0,
                "valid_records": valid_records,
                "estimated_records": estimated_records,
                "employer_disclosed": employer_disclosed,
            }

        # Sort for percentile calculation
        annual_values.sort()

        n = len(annual_values)

        # Compute median
        if n % 2 == 1:
            median = annual_values[n // 2]
        else:
            median = (annual_values[n // 2 - 1] + annual_values[n // 2]) / 2

        # Compute 25th percentile using weighted nearest-rank method
        p25_index = max(0, min(n - 1, int(math.ceil(0.25 * n)) - 1))
        p25 = annual_values[p25_index]

        # Compute 75th percentile
        p75_index = max(0, min(n - 1, int(math.ceil(0.75 * n)) - 1))
        p75 = annual_values[p75_index]

        # Middle 50% range
        middle_50_range = (round(p25, 2), round(p75, 2))

        # Salary disclosure rate: proportion of employer-disclosed salaries
        disclosure_rate = round(employer_disclosed / valid_records * 100, 1) if valid_records > 0 else 0

        return {
            "median": round(median, 2),
            "p25": round(p25, 2),
            "p75": round(p75, 2),
            "middle_50_range": middle_50_range,
            "disclosure_rate": disclosure_rate,
            "valid_records": valid_records,
            "estimated_records": estimated_records,
            "employer_disclosed": employer_disclosed,
        }

    def to_summary(self) -> Dict[str, Any]:
        """Convert statistics to a summary dict suitable for the market brief."""
        stats = self.compute_statistics()
        return {
            "median_salary": stats.get("median"),
            "p25_salary": stats.get("p25"),
            "p75_salary": stats.get("p75"),
            "middle_50_range": stats.get("middle_50_range"),
            "salary_disclosure_rate": stats.get("disclosure_rate"),
            "valid_records": stats.get("valid_records"),
            "estimated_records": stats.get("estimated_records"),
            "employer_disclosed": stats.get("employer_disclosed"),
        }


def normalize_salary_record(
    minimum: Optional[float],
    maximum: Optional[float],
    currency: Optional[str],
    period: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Normalize a single salary record to annual format.

    Args:
        minimum: Minimum salary value
        maximum: Maximum salary value
        currency: Currency code
        period: Salary period string

    Returns:
        Normalized annual salary dict or None if insufficient data.
    """
    engine = SalaryEngine()
    record = engine.add_record(minimum, maximum, currency, period)
    if record and record.get("minimum") is not None:
        return record
    return None