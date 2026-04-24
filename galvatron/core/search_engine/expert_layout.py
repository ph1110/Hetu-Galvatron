import heapq

import numpy as np


def replica_allocation(R, N, E, C):
    """Algorithm4: Replica Allocation."""
    expert_rep = np.ones(E, dtype=int)
    expert_load = R.sum(axis=0)
    total_capacity = N * C
    pq = []
    for i in range(E):
        priority = expert_load[i] / expert_rep[i]
        heapq.heappush(pq, (-priority, i))

    while expert_rep.sum() < total_capacity:
        neg_prio, e_idx = heapq.heappop(pq)
        if expert_rep[e_idx] < N:
            expert_rep[e_idx] += 1
        new_prio = expert_load[e_idx] / expert_rep[e_idx]
        heapq.heappush(pq, (-new_prio, e_idx))
    return expert_rep


def expert_relocation(expert_rep, expert_loads, N, E, C):
    """Algorithm1: Expert Relocation."""
    expert_count = np.zeros(N, dtype=int)
    device_loads = np.zeros(N, dtype=float)
    A = np.zeros((E, N), dtype=int)

    alloc_list = []
    for i in range(E):
        rep_cnt = expert_rep[i]
        per_rep_load = expert_loads[i] / expert_rep[i]
        alloc_list.extend([(i, per_rep_load)] * rep_cnt)
    alloc_list.sort(key=lambda x: -x[1])

    for expert, load in alloc_list:
        available = [d for d in range(N) if expert_count[d] < C and A[expert, d] == 0]
        selected_dev = min(available, key=lambda d: device_loads[d])
        A[expert, selected_dev] = 1
        device_loads[selected_dev] += load
        expert_count[selected_dev] += 1

    return A, device_loads


def lite_routing(R, A, N, E, C, rank):
    """Algorithm3: Lite Routing."""
    R_rank = R[rank, :]
    S = np.zeros((E, N), dtype=float)

    for j in range(E):
        intra_node_dev = [d for d in range(N) if A[j, d] and d == rank]
        inter_node_dev = [d for d in range(N) if A[j, d] and d != rank]

        total_token = R_rank[j]
        if intra_node_dev:
            per_copy = total_token / len(intra_node_dev)
            for k in intra_node_dev:
                S[j, k] += per_copy
        elif inter_node_dev:
            per_copy = total_token / len(inter_node_dev)
            for k in inter_node_dev:
                S[j, k] += per_copy
    return S


def expert_layout(R, N, E, C, e=5):
    """Algorithm2: Expert Layout.

    NOTE: only a single deterministic replica allocation scheme is considered,
    which avoids any random search loops.
    """
    rep_base = replica_allocation(R, N, E, C)
    replicas_set = [rep_base]

    expert_global_load = R.sum(axis=0)
    best_A = None
    best_time = float("inf")

    for rep_scheme in replicas_set:
        A, _ = expert_relocation(rep_scheme, expert_global_load, N, E, C)
        dev_total_load = 0.0
        for r in range(N):
            s_r = lite_routing(R, A, N, E, C, r)
            dev_total_load = max(dev_total_load, np.sum(s_r))

        if dev_total_load < best_time:
            best_time = dev_total_load
            best_A = A
    return best_A
