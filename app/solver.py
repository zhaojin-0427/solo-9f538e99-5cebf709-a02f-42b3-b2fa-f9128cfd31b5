"""排色阶核心算法。

领域约定
--------
每个比对结论是一条有向边 u -> v，表示布样 u 比 v 浅。
同一对布样可比多次，因此可能存在平行边，甚至方向相反的矛盾边。

关键规则
--------
* **按实际记录笔数计费**：同一方向的平行边合并成一条带权弧，
  权重 = 该方向上“可重比”的记录笔数。
* **同向只要有一笔锁定，该深浅关系就必须保留**：整个方向的弧不可删除
  （即使同方向还有未锁定的平行笔），锁定笔本身也绝不进入重比清单。
* 在办（claimed）记录在调用方就被排除，不参与这里的任何计算。
* 重比清单 = 为了让“剩余有效结论 + 锁定结论”能够排出线性色阶，
  按记录笔数最少需要重新比对的那些记录。
* 若锁定结论自身成环，问题无解：返回真实锁定环，由调用方停发新单。

算法
----
对一个有向图，删除最少（带权）的弧使其无环，等价于：
选择一条布样的线性顺序，删除所有“逆序”的弧（最小反馈弧集 =
最小逆序弧权和，这是精确等价，不是近似）。
因此可用子集 DP 精确求解：

    dp[S] = 把集合 S 排成一条顺序所需的最小删除代价
    dp[S] = min_{v ∈ S} ( dp[S\\{v}] + v 排在最后时的逆序代价 )

其中“v 排在最后时的逆序代价” = 所有 v -> u (u ∈ S\\{v}) 的弧权之和。
锁定弧不允许逆序（否则该候选顺序非法）。状态数 2^n，n ≤ 14 时
（本场景上限）仅 16384 个状态，网页请求内可稳定求出精确最优解。
n 超过 DP_LIMIT 时退回贪心解（exact=False），仅供异常数据兜底。
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass

# 精确子集 DP 的节点数上限。本场景至多 14 块布样（2^14=16384 状态）；
# 留一点余量，超过则用贪心兜底，避免异常数据把网页请求拖垮。
DP_LIMIT = 16

_INF = 10**15


@dataclass(frozen=True)
class MergedArc:
    u: int
    v: int
    weight: int                 # 该方向上可重比的记录笔数（=删除代价）
    removable: bool             # 该方向是否可整体删掉（有任何锁定笔则为 False）
    record_ids: tuple           # 被列入重比时对应的 comparison.id 集合


def find_cycle(nodes, arcs):
    """在给定边集上找一个环，返回环上节点 id 的有序列表，无环返回 None。

    arcs: 可迭代的 (u, v) 或带 u/v 属性的对象。
    返回形如 [n0, n1, ..., nk]，其中 n0..nk 依次相连，nk -> n0 闭合。
    """
    adj: dict[int, list[int]] = {n: [] for n in nodes}
    for a in arcs:
        u = a.u if hasattr(a, "u") else a[0]
        v = a.v if hasattr(a, "v") else a[1]
        if u in adj and v in adj:
            adj[u].append(v)
    for lst in adj.values():
        lst.sort()

    WHITE, GRAY, BLACK = 0, 1, 2
    color = {n: WHITE for n in nodes}
    stack: list[int] = []

    def dfs(u: int):
        color[u] = GRAY
        stack.append(u)
        for v in adj[u]:
            if color[v] == GRAY:
                idx = stack.index(v)
                return stack[idx:]
            if color[v] == WHITE:
                found = dfs(v)
                if found is not None:
                    return found
        stack.pop()
        color[u] = BLACK
        return None

    for n in sorted(nodes):
        if color[n] == WHITE:
            found = dfs(n)
            if found is not None:
                return found
    return None


def _cycle_arc_set(cycle_nodes, arc_index):
    """取出环上涉及的有向边 key 集合 {(u,v), ...}。"""
    keys = set()
    k = len(cycle_nodes)
    for i in range(k):
        key = (cycle_nodes[i], cycle_nodes[(i + 1) % k])
        if key in arc_index:
            keys.add(key)
    return keys


def _merge_arcs(raw_arcs):
    """合并平行边，并按“同向有锁定则整向不可删”的规则归并。

    同一方向上可能同时存在锁定笔与可重比笔：
    * **只要该方向有一笔锁定，整条弧不可删**（必须保留该深浅关系）；
    * 删除代价 = 该方向可重比（active/listed）的记录笔数；
    * record_ids 只收集可重比笔；锁定笔永不进重比清单，
      不可删方向的其余平行笔也无需重比。
    """
    merged: dict[tuple[int, int], MergedArc] = {}
    for u, v, weight, removable, rec_ids in raw_arcs:
        key = (u, v)
        old = merged.get(key)
        if old is None:
            merged[key] = MergedArc(
                u, v,
                weight if removable else 0,
                removable,
                tuple(sorted(rec_ids)) if removable else (),
            )
        else:
            new_removable = old.removable and removable
            merged[key] = MergedArc(
                u, v,
                old.weight + (weight if removable else 0),
                new_removable,
                (tuple(sorted(set(old.record_ids) | set(rec_ids)))
                 if new_removable else ()),
            )
    return merged


def _locked_cycle(nodes, merged):
    """在“锁定弧”上找真实冲突环；无环返回 None。"""
    locked = [arc for arc in merged.values() if not arc.removable]
    return find_cycle(nodes, locked)


def _exact_min_fas(nodes, merged):
    """子集 DP 精确求最小反馈弧集。

    返回 (cost, removed_keys, order) ；无法在 DP_LIMIT 内求解或锁定弧
    无法排出顺序时返回 None。
    """
    n = len(nodes)
    if n > DP_LIMIT:
        return None
    if n == 0:
        return 0, set(), []

    idx = {nid: i for i, nid in enumerate(nodes)}
    removable_out: list[dict[int, int]] = [dict() for _ in range(n)]
    locked_out: list[int] = [0] * n
    for (u, v), arc in merged.items():
        i, j = idx.get(u), idx.get(v)
        if i is None or j is None:
            continue
        if arc.removable:
            # 同一方向已合并，理论上不会重复；保守起见取最大值之外的累加
            removable_out[i][j] = removable_out[i].get(j, 0) + arc.weight
        else:
            locked_out[i] |= 1 << j

    size = 1 << n
    dp = [_INF] * size
    choice = [-1] * size
    dp[0] = 0

    for mask in range(1, size):
        best = _INF
        best_v = -1
        m = mask
        while m:
            low = m & -m
            v = low.bit_length() - 1
            m ^= low
            prev = mask ^ low
            # v 排在最后：任何 v -> u (u 在 prev 中) 的锁定弧都会被逆序，
            # 该候选顺序非法，直接剪掉。
            if locked_out[v] & prev:
                continue
            cost = 0
            for u, w in removable_out[v].items():
                if prev & (1 << u):
                    cost += w
            cand = dp[prev] + cost
            if cand < best:
                best = cand
                best_v = v
        dp[mask] = best
        choice[mask] = best_v

    if dp[size - 1] >= _INF:
        return None

    # 还原线性顺序：choice[mask] 是该集合中排在最后的节点。
    order_idx: list[int] = []
    mask = size - 1
    while mask:
        v = choice[mask]
        if v < 0:  # 理论上不会发生
            return None
        order_idx.append(v)
        mask ^= 1 << v
    order_idx.reverse()
    order = [nodes[i] for i in order_idx]
    pos = {nid: i for i, nid in enumerate(order)}

    removed = {
        key for key, arc in merged.items()
        if arc.removable
        and key[0] in pos and key[1] in pos
        and pos[key[0]] > pos[key[1]]
    }
    return dp[size - 1], removed, order


def greedy_feedback_arcs(nodes, merged: dict[tuple[int, int], MergedArc]):
    """贪心兜底：每轮找一个环，删环上代价最小且可删的边，直到无环。

    返回 (删除边 key 集合, 总代价, 是否可行)。遇到不可拆的锁定环返回不可行。
    """
    remaining = set(merged.keys())
    removed: set[tuple[int, int]] = set()
    total = 0
    while True:
        cycle = find_cycle(nodes, [merged[k] for k in remaining])
        if cycle is None:
            return removed, total, True
        candidates = [k for k in _cycle_arc_set(cycle, merged)
                      if k in remaining and merged[k].removable]
        if not candidates:
            return removed, total, False
        best = min(candidates, key=lambda k: (merged[k].weight, k))
        remaining.discard(best)
        removed.add(best)
        total += merged[best].weight


def min_feedback_arcs(nodes, raw_arcs):
    """求最小反馈弧集（按记录笔数计）。

    raw_arcs: 列表，元素为 (u, v, weight, removable, record_ids)。
    返回 dict：
      feasible: 是否存在可拆方案（False 表示锁定结论自身成环）
      exact:    是否为已证明的最优解
      removed:  被删边 key 集合 {(u, v)}
      cost:     被删边的权重之和（=重比记录笔数）
      record_ids: 需要重比的 comparison.id 有序列表
      locked_cycle: 锁定结论成环时的真实冲突环（节点 id 序列）
    """
    merged = _merge_arcs(raw_arcs)
    node_set = sorted(nodes)

    # 仅当锁定结论自身成环才无解；环上必须全是真实锁定笔。
    locked_cycle = _locked_cycle(node_set, merged)
    if locked_cycle is not None:
        return {
            "feasible": False, "exact": True, "removed": set(),
            "cost": None, "record_ids": [], "locked_cycle": locked_cycle,
        }

    exact_result = _exact_min_fas(node_set, merged)
    if exact_result is not None:
        exact_cost, exact_removed, _order = exact_result
        # 兜底校验：精确解必须真的让图无环，否则回退贪心
        if find_cycle(node_set, [merged[k] for k in merged
                                 if k not in exact_removed]) is None:
            record_ids: set[int] = set()
            for key in exact_removed:
                record_ids.update(merged[key].record_ids)
            return {
                "feasible": True,
                "exact": True,
                "removed": set(exact_removed),
                "cost": exact_cost,
                "record_ids": sorted(record_ids),
                "locked_cycle": None,
            }

    # 异常兜底：节点过多或 DP 结果校验失败时用贪心（不再保证最优）。
    greedy_removed, greedy_cost, feasible = greedy_feedback_arcs(node_set, merged)
    if not feasible:  # 锁定环检查已覆盖，防御性处理
        return {
            "feasible": False, "exact": True, "removed": set(),
            "cost": None, "record_ids": [], "locked_cycle": locked_cycle,
        }
    record_ids = set()
    for key in greedy_removed:
        record_ids.update(merged[key].record_ids)
    return {
        "feasible": True,
        "exact": False,
        "removed": greedy_removed,
        "cost": greedy_cost,
        "record_ids": sorted(record_ids),
        "locked_cycle": None,
    }


def topo_order(nodes, edges):
    """确定性拓扑排序（Kahn；nodes 已按 code 排序，平局按 id 出队）。

    edges: (u, v) 可迭代。
    返回 (ordered_ids, layers)；layers[node] = 最长路径层数（0 起），
    同层节点之间没有已知道路，页面上标注“同层/顺序未定”。
    若图中有环返回 (None, None)。
    """
    adj: dict[int, set[int]] = {n: set() for n in nodes}
    indeg: dict[int, int] = {n: 0 for n in nodes}
    for u, v in edges:
        if v not in adj or u not in adj:
            continue
        if v not in adj[u]:
            adj[u].add(v)
            indeg[v] += 1

    available = sorted(n for n in nodes if indeg[n] == 0)
    order: list[int] = []
    layer = {n: 0 for n in nodes}
    while available:
        u = available.pop(0)
        order.append(u)
        for v in sorted(adj[u]):
            layer[v] = max(layer[v], layer[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                bisect.insort(available, v)
    if len(order) != len(nodes):
        return None, None
    layers = {n: layer[n] for n in nodes}
    return order, layers
