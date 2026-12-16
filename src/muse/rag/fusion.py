"""RRF（Reciprocal Rank Fusion）融合多路检索结果"""


def rrf_fuse(result_list: list[list[tuple[float, str]]], k: int = 60) -> list[tuple[float, str]]:
    """输入多路 [(分数, 文本)]，按排名倒数累加，返回 [(融合分, 文本)] 降序。

    只看排名不看原始分数，避免 BM25 与余弦距离量纲不同需要归一化。
    """
    fused: dict[str, float] = {}
    for results in result_list:
        for rank, (_, text) in enumerate(results):
            fused[text] = fused.get(text, 0.0) + 1.0 / (k + rank + 1)
    return [(score, text) for text, score in sorted(fused.items(), key=lambda x: x[1], reverse=True)]
