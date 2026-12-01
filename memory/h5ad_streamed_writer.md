# `.h5ad` written straight from the stream (task 12.8)

**Works:** `H5adWriter` grows uncompressed chunked HDF5 datasets (`.chunk(n).shape(0..)`,
`resize` then `write_slice`) and writes only whole chunks from a buffer of less than one
chunk. nnz is unknown until the end, so contiguous datasets are not an option; anndata
itself writes chunked datasets and reads these as fast (0.061 vs 0.052 s at 50k).
Compare content with h5py object by object (attributes, dtype, shape, bytes), not file
bytes: storage layout may differ from the old export.

**Broke (R11):** pushing each block layer by layer gave identical content but other file
bytes at 4 threads: HDF5 places a chunk when it is written, so the order in which the 9
arrays fill their chunks must not depend on block boundaries. Push row by row, every
layer's row in turn. Check with a SHA-256 at 1/4/10 threads and with several block
splits in a unit test.

**Also:** HDF5's chunk cache only copies whole-chunk writes once more:
`.chunk_cache(1, 0, 1.0)` cut 0.035 s and 55 MB at 50k. int32 positions are decided up
front by a bound (scanned cells x output genes); past it the sink falls back to the
temporary store + 2.7 export. What remains of the time is macOS writing ~240 MB back on
`close`, which anndata pays too. `uv run cargo ...` rebuilds the Python extension when
sources changed; for quick checks use plain `cargo` with `PATH=.venv/bin:$PATH`
(cmake), `PYO3_PYTHON` and `SDKROOT` set.
