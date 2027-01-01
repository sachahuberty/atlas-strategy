"""Build the public dashboard page from the recorded live decisions.

    python scripts/build_dashboard.py [--out dashboard/index.html]
"""
from __future__ import annotations

import argparse

from atlas import dashboard, data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="dashboard/index.html")
    args = parser.parse_args()
    page = dashboard.render(dashboard.collect(data.load_config()), args.out)
    print(f"Wrote {page} ({page.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
