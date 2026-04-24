import numpy as np

from galvatron.core.search_engine.expert_layout import (
    expert_layout,
    expert_relocation,
    lite_routing,
    replica_allocation,
)


def test_replica_allocation_respects_capacity_and_device_cap():
    R = np.array([[100, 1], [1, 1]])
    N, E, C = 2, 2, 2

    expert_rep = replica_allocation(R, N, E, C)

    assert expert_rep.sum() == N * C
    assert np.all(expert_rep <= N)
    assert np.array_equal(expert_rep, np.array([2, 2]))


def test_expert_layout_basic_constraints_and_expected_layout():
    R = np.array([[100, 1], [1, 1]])
    N, E, C = 2, 2, 2

    best_A = expert_layout(R, N, E, C)

    assert best_A.shape == (E, N)
    assert np.all((best_A == 0) | (best_A == 1))
    assert np.all(best_A.sum(axis=0) <= C)
    assert np.array_equal(best_A, np.array([[1, 1], [1, 1]]))


def test_routing_prefers_local_when_possible():
    R = np.array([[8, 2], [1, 5]])
    N, E, C = 2, 2, 2
    A = np.array([[1, 0], [0, 1]])

    s0 = lite_routing(R, A, N, E, C, rank=0)
    s1 = lite_routing(R, A, N, E, C, rank=1)

    assert s0[0, 0] == 8
    assert s0[1, 1] == 2
    assert s1[0, 0] == 1
    assert s1[1, 1] == 5


def test_expert_relocation_balances_under_constraints():
    N, E, C = 3, 3, 2
    expert_rep = np.array([2, 2, 2])
    expert_loads = np.array([12.0, 6.0, 3.0])

    A, device_loads = expert_relocation(expert_rep, expert_loads, N, E, C)

    assert A.shape == (E, N)
    assert np.all((A == 0) | (A == 1))
    assert np.all(A.sum(axis=1) == expert_rep)
    assert np.all(A.sum(axis=0) <= C)
    assert device_loads.shape == (N,)
