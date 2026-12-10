#include "../../runtime/ker_accel_abi.h"
#include <string.h>

/* Fault-injection plugin returning an incompatible ABI major version & magic. */
__attribute__((visibility("default")))
int32_t ker_accel_v1_entry(uint32_t requested_major, uint32_t out_size, KerAccelV1 *out) {
    (void)requested_major;
    if (!out || out_size < sizeof(KerAccelV1)) return KA_E_ABI;
    memset(out, 0, sizeof *out);
    out->magic       = UINT64_C(0xBAD0000000000099);
    out->abi_major   = 99u;
    out->abi_minor   = 0u;
    out->struct_size = (uint32_t)sizeof(KerAccelV1);
    return KA_E_ABI;
}
