# UMAP SGD speed: a power kernel for an `f32` input, and why exact parallel SGD failed (12.6)

**Works:**
- The SGD is one dependent chain (each negative sample reads the head the last one wrote), so
  its time is latency: `pow`'s 15.8 ns sat on every sample. `x^b` for an `f32` `x` and a fixed
  `b` is `2^(b e) · c^b · (1 + r)^b`: two table loads (277 exponents, 256 mantissa buckets) and
  a degree-6 series by Estrin, `r` by FMA (no division). Tables built in double-double from IEEE
  operations and `mul_add` only (no libm), so the bits are the same on every platform
  (`umap_power.rs`, digest test). Within 2.2 ulp of libm.
- The `f32` rounding of positions absorbed the ulp differences: the 50k and pbmc3k layouts came
  out bit-identical to the libm ones. Check with a forced rebuild and a 1e-12 perturbation
  (which does change the layout) before believing an identical digest.
- Per-edge records (one struct, not 6 arrays) and Lemire's fastmod for Python's `%` on the
  `i32` draws: same bits, small gain. With the kernel: 16.0 s to about 10 s at 50k.
- Spectral start: `dot` and the Gram-Schmidt update parallel over fixed 4096-row chunks, the
  chunk sums added in row order: the same bits on any thread count.

**Breaks:**
- Exact (dependence-preserving) parallel SGD, levels of conflicting units (a head's due edges
  in an epoch): correct, bit-identical, but 50k has about 1,650 levels an epoch, so the level
  hand-overs alone cost about 3 s; 1.5x at 4 threads, nothing more at 10. Not shipped (12.12).
- Workers that spin and then `yield` collapse on a loaded machine (144 s against 10 s on one
  thread at load 20): a descheduled thread holding a unit stalls everyone. Any wait in a
  level-barrier scheme must park after a short spin.
- Per-vertex dataflow counters (atomic RMW per touched vertex) and `rayon::join` with nested
  parallel iterators in the planner were both slower than one sequential planner job.
