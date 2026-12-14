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

An explicit `VmmRange::release` reports failure and retains the reservation and
any chunks the driver refused to unmap, so the same live owner can retry. It
also retains the reservation if address release fails. If access setup and its
rollback unmap both fail, the range is marked unusable for further mapping until
released. The backend's existing physical-handle release API does not report
`cuMemRelease`/`hipMemRelease` failures, and destruction cannot retry after
its owner is gone; driver-refused cleanup is therefore not fully recoverable.
No new ownership mechanism proves that CUDA graphs or kernels are quiescent:
existing addresses and backing must stay alive while they can be referenced.
