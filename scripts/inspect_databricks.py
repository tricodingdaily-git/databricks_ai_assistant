from __future__ import annotations

import json

from databricks.client import DatabricksClient


def main() -> None:
    client = DatabricksClient()
    result = client.inspect_target()
    # DESCRIBE results can be large; show names and observed columns, never credentials.
    summary = {key: value for key, value in result.items() if key != "descriptions"}
    summary["described_tables"] = {
        name: [list(row) for row in description.rows]
        for name, description in result["descriptions"].items()
    }
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
