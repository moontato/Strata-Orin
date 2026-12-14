# Elastic KV ownership

Each elastic pool has one `VmmRange` owner: it holds the virtual reservation
and the physical handles currently mapped in it. A QSA state stores only an
index and device addresses, not an owner. During state initialization the pool
remains local until initialization succeeds. A failure destroys that local
owner, unmapping its chunks and releasing its reservation. Successful pools
retain their existing process lifetime; this does not enable session teardown.

A cache-loaned handle transfers from the cache's spare list to a range when
mapped. On shrink, `unmap` transfers the handle back to the caller, which can
return it to the cache. The existing runtime-growth failure policy is unchanged:
chunks successfully mapped before a later failure can remain in the pool for a
retry. In particular this change does not return such chunks to the cache or
change the existing `take`/`give` protocol.

If the driver refuses unmapping, physical-handle release or virtual-address
release, cleanup prints the operation, resource and error and terminates the
process. The engine must not continue when it cannot establish ownership.
No new ownership mechanism proves that CUDA graphs or kernels are quiescent:
existing addresses and backing must stay alive while they can be referenced.
