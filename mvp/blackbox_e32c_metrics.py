"""Offline E32-C metrics. No evaluator functions run inside the Unity solver."""

import math
import struct
import hashlib

import numpy as np

RADII = (5, 10, 20, 30, 60)
POSITION_PASS_CM = 5
INTENSITY_PASS = .05


def xyz(lamp):
    return [lamp["p"][axis] for axis in "xyz"]


def distance(truth, points):
    return 100 * np.linalg.norm(np.asarray([xyz(lamp) for lamp in truth])[:, None, :] - np.asarray(points)[None, :, :], axis=2)


def cardinality(edges):
    """Return the maximum bipartite matching as an array indexed by GT lamp."""
    owners = [-1] * edges.shape[1]

    def augment(i, seen):
        for j in np.flatnonzero(edges[i]):
            if j in seen:
                continue
            seen.add(j)
            if owners[j] == -1 or augment(owners[j], seen):
                owners[j] = i
                return True
        return False

    for row in range(edges.shape[0]):
        augment(row, set())
    assignment = [-1] * edges.shape[0]
    for column, row in enumerate(owners):
        if row != -1:
            assignment[row] = column
    return assignment


def bottleneck(cost):
    thresholds = np.unique(cost)
    lo, hi = 0, len(thresholds) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if min(cardinality(cost <= thresholds[mid])) >= 0:
            hi = mid
        else:
            lo = mid + 1
    return float(thresholds[lo]), cardinality(cost <= thresholds[lo])


def hungarian(cost):
    """Minimum sum assignment using the Hungarian shortest augmenting path."""
    rows, columns = cost.shape
    if rows > columns:
        raise ValueError("Assignment requires at least one candidate per lamp")
    u, v = np.zeros(rows + 1), np.zeros(columns + 1)
    owner, parent = [0] * (columns + 1), [0] * (columns + 1)
    for row in range(1, rows + 1):
        owner[0] = row
        left = np.full(columns + 1, np.inf)
        seen = np.zeros(columns + 1, dtype=bool)
        previous = 0
        while True:
            seen[previous] = True
            i = owner[previous]
            best, column = np.inf, 0
            for j in range(1, columns + 1):
                if seen[j]:
                    continue
                reduced = cost[i-1, j-1] - u[i] - v[j]
                if reduced < left[j]:
                    left[j], parent[j] = reduced, previous
                if left[j] < best:
                    best, column = left[j], j
            for j in range(columns + 1):
                if seen[j]:
                    u[owner[j]] += best
                    v[j] -= best
                else:
                    left[j] -= best
            previous = column
            if owner[column] == 0:
                break
        while column:
            previous = parent[column]
            owner[column] = owner[previous]
            column = previous
    assignment = np.empty(rows, dtype=int)
    for column, row in enumerate(owner[1:]):
        if row:
            assignment[row-1] = column
    return assignment


def errors(truth, rig):
    cost = distance(truth, [xyz(lamp) for lamp in rig])
    t = np.asarray([lamp["intensity"] for lamp in truth])
    p = np.asarray([lamp["intensity"] for lamp in rig])
    relative = np.abs(p[None, :] / t[:, None] - 1)
    log_i = np.abs(np.log(p[None, :] / t[:, None]))
    assignment = hungarian(cost)
    paired = (np.arange(len(truth)), assignment)
    gate = (cost <= POSITION_PASS_CM) & (relative <= INTENSITY_PASS)
    count = sum(i >= 0 for i in cardinality(gate))
    return dict(assignment=assignment, position_cm=cost[paired], relative_i=relative[paired],
                log_i=log_i[paired], joint_count=count, passed=count == len(truth), distance=cost)


def rig_hash(rig):
    values = [v for lamp in rig for v in (*xyz(lamp), lamp["intensity"])]
    return hashlib.sha256(struct.pack(f"<{len(values)}f", *values)).hexdigest()


def wilson(passes, n):
    if not n:
        return "", ""
    z = 1.959963984540054
    p = passes / n
    d = 1 + z*z/n
    mid = (p + z*z/(2*n))/d
    radius = z * math.sqrt((p*(1-p) + z*z/(4*n))/n)/d
    return max(0., mid-radius), min(1., mid+radius)
