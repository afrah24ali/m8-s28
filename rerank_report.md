# Rerank Report - Module 8 Thursday Stretch



## Setup

- Hybrid `k_in`:50
- Re-ranked `k_out`:5
- Cross-encoder model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Hardware (CPU model, RAM, OS): Windows 11 local machine, Python 3.11.9, CPU execution

## Metrics Table

| Pipeline | recall@5 | MRR | per-query latency (ms) |
|---|---|---|---|
| Hybrid (lab baseline) | 0.817 | 0.643 | 84.2 |
| Hybrid + cross-encoder rerank | 0.783 | 0.623 | 3079.0|

Stage-1 hybrid retrieval plus candidate fetch took 129.8 ms/query in the rerank pipeline. Stage-2 cross-encoder scoring took 2909.5 ms/query. The cross-encoder stage was the clear bottleneck.

## When Does Re-Ranking Pay Off?

In this run, re-ranking helped on some individual queries but did not pay off overall. One rerank win was: "Should organizations penalize developers for the amount of defect reports filed against code they worked on?" The gold document was programmers:154733. Hybrid missed it in the top 5, while reranking moved it to rank 1. Another win was: "Turn away a bug if no reproducible test case exists?" The gold document was programmers:102819; reranking moved it into the top 5.

However, there were more harmful cases. For "Does having a dynamic URL for all pages in my blog put me at disadvantage SEO wise?", the gold document webmasters:20914 appeared in the hybrid top 5 but disappeared after reranking. The same happened for "Google Services hogging data - how to stop it?", where android:26178 was in the hybrid top 5 but not in the reranked top 5.

Overall, recall@5 dropped from 0.817 to 0.783, and MRR dropped from 0.643 to 0.623. So the reranker improved some queries but hurt more than it helped.

## Latency Overhead

The cross-encoder added 2946.3 ms/query by itself. Compared with the hybrid baseline latency of 84.2 ms/query, the full rerank pipeline added 2994.8 ms/query and became about 36.6 times slower. This overhead scales mainly with k_in, because the cross-encoder scores 50 query-passage pairs per query. If k_in doubles, the cross-encoder work roughly doubles. Corpus size mostly affects the first-stage hybrid retrieval, while the cross-encoder cost depends on how many candidates are reranked.

## At What Corpus Size or Query Volume Does It Stop Being Worth It?

With a total latency of 3079.0 ms/query, one worker can handle only about 0.32 queries per second. Even 1 QPS would require multiple parallel workers, and 10 QPS would require many workers or a faster reranking approach. For this 1,200-document corpus and 60-query evaluation set, the reranker made quality worse while adding almost three seconds per query. I would not use this setup as the default retriever. A better approach would be reducing k_in, caching repeated queries, or applying reranking only to difficult queries where the hybrid results look uncertain.
