"""Backward-compatible alias; matcher backend is now GIM-RoMa. """

from .match_gim_roma import (  # noqa: F401
    GimRoMaPairMatcher as RoMaV2PairMatcher,
    build_matcher_from_cfg,
    match_pair_list,
)
