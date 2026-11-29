# Neighbours by cluster blocks: what pruning can and cannot do in 50 PCs (task 12.11)

**Does not work:** exact kNN with cluster pruning (ball bound `|q - c| - r`, Voronoi bound)
on 50-component PCA. A cell's `k`-th neighbour lies about as far away as its own cluster's
centre, so a block of queries still compares 50 to 85% of the rows, on synthetic and on real
(bone-marrow) data alike. Even one query alone needs 16 to 31%. Don't try it again without a
different bound.

**Works:** approximate search where each row lists its P nearest centres and a cluster
searches the **union** of its rows' lists. Searching only the P clusters nearest the
cluster's own centre fails badly: at 1M, P = 40, mean recall 0.77 and minimum 0. Inside the
union, use 12.4's `f32` filter with the exact re-rank (memory/exact_neighbors_filter.md), so
the result is "the exact `k` nearest among the rows searched". That definition is easy to test
against a restricted brute force.

- R11 for k-means: decide each assignment and probe list as 12.4 decides neighbours (`f32`
  product filter, then the fixed-order `f64` distance, ties to the lower centre). Sum each centre
  in `f64` in row order, and run a fixed number of rounds. Then the BLAS's summation order never
  matters.
- Cost scales with the share of rows searched. With P fixed, that share falls as n grows
  (sqrt(n) clusters): 55% at 50k (no gain over exact), 12.5% at 1M (6x faster). On the 8-cluster
  synthetic data, 12.5% is one generated cluster, a property of the generator.
- Real data needed P = 40 to keep every cell at recall 0.5 or more (P = 10 or 20 left one cell
  at 0.43 among 17k). Measure recall on real data, not only on the synthetic suite.
- Pair-count estimates from the prototype were close for the search itself. The first
  implementation's selection of the P smallest keys (an insertion list of 40) cost more than the
  products: compute the keys once and use `select_nth_unstable_by`.
