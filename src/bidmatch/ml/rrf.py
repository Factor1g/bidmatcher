from collections import defaultdict


def reciprocal_rank_fusion(
        rankings: list[list[int]],
        weights: list[float] = None,
        k: int = 60
) -> list[tuple[int, float]]:
    """
    Fusion of multiple ranking lists using Reciprocal Rank Fusion (RRF).
 
    RRF score = Σ weight_i / (k + rank_i)
 
    k=60 best according to academic research (Cormack et al. 2009).
    Higher k → more even weighting; lower k → top rankings count more.
 
    Args:
        rankings : list of ranking lists, where each ranking list contains corpus indices
                   in order of relevance (best first)
        weights  : optional weights (default: equal weights)
        k        : RRF constant
 
    Returns:
        List of (corpus_index, rrf_score) pairs, sorted in descending order
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    
    scores: dict[int, float] = defaultdict(float)
    for ranking, weight in zip(rankings, weights):
        for rank, doc_idx in enumerate(ranking):
            scores[doc_idx] += weight / (k + rank + 1)
 
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)