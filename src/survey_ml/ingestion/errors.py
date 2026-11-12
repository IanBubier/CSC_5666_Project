"""Actionable ingestion failures without respondent-level values."""


class IngestionError(ValueError):
    """Input data, source configuration, or a validation contract failed."""
