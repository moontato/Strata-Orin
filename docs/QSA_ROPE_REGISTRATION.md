# QSA RoPE registration lifetime

A primary QSA state builds the cosine and sine tables in its caller-supplied
state arena. Other layers and MTP borrow those addresses. The arena owner, not
the registry, owns the memory. QSA registration owners are kept separately
from the copyable `QsaState` execution views. Successful owners remain held for
the process lifetime unless the existing explicit session release is called.

There is one selected table per device. A successful new registration replaces
the selected entry and receives a unique generation. Releasing an older owner
cannot remove a newer entry, even when addresses match. A failed QSA or later
session initialization does not publish its table. The old registration is not
restored when the new owner is released. The caller must supply backing that
does not overwrite a still-live table during initialization.

Registration is only host-side selection for future kernel launches. Kernel
arguments and captured CUDA graphs can retain prior table addresses after a
replacement or registry release. Neither action frees memory, waits for work,
nor updates an existing graph. Do not reuse or free a table arena until all
borrowing states, in-flight kernels and graphs that captured it are quiescent.
This change does not enable session teardown or graph lifetime management.

The legacy pointer-only `rope_table_set`/`rope_table_release` API remains for
other callers. Its release only affects legacy entries, never a token-owned QSA
entry. It cannot distinguish two legacy registrations that reuse the same
address; callers needing replacement-safe release must use the token API.
