// The NPU works in memory that someone else has allocated.
//
// Qualcomm's driver can do that (remote_register_buf_attr2 with FASTRPC_ATTR_IMPORT_BUFFER), but GenieX's library always allocates by itself,
// with the driver's rpcmem_alloc2. It looks that function up by name with GetProcAddress. So inside this process its GetProcAddress is ours,
// and for one buffer at a time it gets memory that is already there.
#pragma once
#include "ggml-backend.h"

namespace tridrake {

// Before the first use of ggml.dll, which looks the functions up. false: this library cannot be made to borrow
bool npu_borrows();

// See Device::around. The last `behind` bytes of the memory must be free for the library.
ggml_backend_buffer_t npu_around(ggml_backend_buffer_type_t type, void* memory, size_t size, size_t behind);

} // namespace tridrake
