"""Exact, checked calculations behind machine learning: linear algebra and the topics built on it.

Every operation here takes the user's explicit numbers (integers, decimals or fractions, read exactly),
computes with exact rational arithmetic where it can, and shows a result only after checks that do not
reuse the route that produced it (reconstruction, defining properties, and an independent mpmath
computation at high precision). A check that fails withholds the result.
"""
