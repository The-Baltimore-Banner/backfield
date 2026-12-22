"""Unit coverage for the same-source containment thresholds. No database."""

from __future__ import annotations

import pytest
from backfield_entities.geo.boundary_overlap import (
    INSIDE_SHARE,
    NO_OVERLAP_SHARE,
    decide_same_source_pair,
    is_suspect_share,
    pair_suspect_share,
)


def test_exact_containment_is_inside_one_way() -> None:
    decision = decide_same_source_pair(1.0, 0.2)
    assert decision.record
    assert decision.a_inside_b
    assert not decision.b_inside_a


def test_equal_shapes_are_inside_each_other() -> None:
    decision = decide_same_source_pair(1.0, 1.0)
    assert decision.record and decision.a_inside_b and decision.b_inside_a


def test_share_at_the_inside_threshold_counts_as_inside() -> None:
    assert decide_same_source_pair(INSIDE_SHARE, 0.1).a_inside_b
    assert not decide_same_source_pair(INSIDE_SHARE - 1e-9, 0.1).a_inside_b


def test_a_real_split_is_recorded_and_inside_neither() -> None:
    decision = decide_same_source_pair(0.666, 0.05)
    assert decision.record
    assert not decision.a_inside_b
    assert not decision.b_inside_a


def test_shares_at_the_noise_floor_are_no_overlap() -> None:
    assert not decide_same_source_pair(NO_OVERLAP_SHARE, NO_OVERLAP_SHARE).record
    assert not decide_same_source_pair(0.0, 0.0).record


def test_a_small_shape_inside_a_large_one_is_recorded_even_with_a_tiny_reverse_share() -> None:
    decision = decide_same_source_pair(1.0, 0.00001)
    assert decision.record and decision.a_inside_b and not decision.b_inside_a


@pytest.mark.parametrize(
    ("share", "suspect"),
    [
        (1.0, False),
        (0.99995, False),
        (0.995, True),
        (0.9, False),
        (0.5, False),
        (0.005, True),
        (0.00005, False),
        (0.0, False),
    ],
)
def test_suspect_bands(share: float, suspect: bool) -> None:
    assert is_suspect_share(share) is suspect


@pytest.mark.parametrize(
    ("share_a_in_b", "share_b_in_a", "expected"),
    [
        # A town inside a state: the state's share is tiny, which is no data problem.
        (1.0, 0.0006, None),
        # A real split: each share is the share of a different area.
        (0.666, 0.006, None),
        # A town almost inside a county, from either side of the pair.
        (0.995, 0.01, ("a", 0.995)),
        (0.01, 0.995, ("b", 0.995)),
        # A sliver of a town over a county line.
        (0.005, 0.00002, ("a", 0.005)),
        # A city almost equal to its county is reported once.
        (0.995, 0.995, ("a", 0.995)),
    ],
)
def test_only_the_smaller_shapes_share_is_checked_against_the_bands(
    share_a_in_b: float, share_b_in_a: float, expected: tuple[str, float] | None
) -> None:
    assert pair_suspect_share(share_a_in_b, share_b_in_a) == expected
