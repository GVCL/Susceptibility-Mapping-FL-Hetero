from src.partitioning.select_grid_clusters import find_contiguous_groups, score_candidate


def test_score_candidate_rewards_balance_and_volume():
    balanced_high_volume = score_candidate(50, 50, max_total_points=100, balance_weight=0.5, volume_weight=0.5)
    imbalanced_low_volume = score_candidate(10, 0, max_total_points=100, balance_weight=0.5, volume_weight=0.5)

    assert balanced_high_volume > imbalanced_low_volume
    assert balanced_high_volume == 1.0


def test_score_candidate_handles_zero_points():
    assert score_candidate(0, 0, max_total_points=100, balance_weight=0.5, volume_weight=0.5) == 0.0


def test_find_contiguous_groups_returns_all_paths_of_requested_size():
    # 0 - 1 - 2 (a simple chain)
    neighbors = {0: {1}, 1: {0, 2}, 2: {1}}

    groups = find_contiguous_groups(neighbors, group_size=2)

    group_sets = {frozenset(g) for g in groups}
    assert group_sets == {frozenset({0, 1}), frozenset({1, 2})}


def test_find_contiguous_groups_respects_group_size():
    neighbors = {0: {1}, 1: {0, 2}, 2: {1}}

    groups = find_contiguous_groups(neighbors, group_size=3)

    assert len(groups) == 2  # [0,1,2] and [2,1,0]
    for group in groups:
        assert len(group) == 3
