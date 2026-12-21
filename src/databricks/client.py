"""Backward-compatible shim; use ``lakehouse_databricks.client``."""

from lakehouse_databricks.client import *  # noqa: F401,F403
from lakehouse_databricks.client import (  # noqa: F401
    DatabricksClient,
    DatabricksConfigurationError,
    QueryResult,
    TABLE_NAMES,
)
