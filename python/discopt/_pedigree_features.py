"""Pedigree lifecycles selected at the first package import."""

import os

LEGACY = os.environ.get("DISCOPT_PEDIGREE_LIFTING", "0") == "1"
DEEP = os.environ.get("DISCOPT_PEDIGREE_DEEP", "0") == "1"
