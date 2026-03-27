"""
Compatibility entry point for the ACO dashboard.

This wrapper keeps the historical filename (`aco_dashboard.py`) usable while
delegating to the maintained dashboard implementation.
"""

from src.visualization.dashboard import main


if __name__ == "__main__":
    main()
