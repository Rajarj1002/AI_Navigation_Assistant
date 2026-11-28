"""
conftest.py

Root pytest configuration.
Ensures the project root directory is automatically added to sys.path
when running `pytest tests -v` from any terminal or environment.
"""

import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
