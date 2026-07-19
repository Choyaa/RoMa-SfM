"""Minimal vendored DetectorFreeSfM runtime used by RoMa-SfM.

The upstream package eagerly imports its legacy neural training stack here.
RoMa-SfM only needs the geo-anchor and BA runners, so this initializer is
intentionally empty to keep the portable single-environment install small.
"""
