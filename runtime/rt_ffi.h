#ifndef KER_RT_FFI_H
#define KER_RT_FFI_H
/* v1.2 Wave 3: the runtime side of language-level `extern "C"`.
 *
 * Generated code calls a foreign function through one `static` thunk per
 * extern (c_emit_v2), which marshals Ker values to C arguments with the
 * helpers below:
 *
 * - `String` and `Bytes` arguments are borrowed as `(const uint8_t *ptr,
 *   size_t len)`, valid only during the call and never NUL-terminated.
 * - an `out buf: Bytes` parameter is a fresh zero-filled buffer of the
 *   capacity the Ker caller passed (kt_ffi_out_alloc); C receives
 *   `(uint8_t *buf, size_t cap, size_t *out_len)` with `*out_len == 0`, and
 *   kt_ffi_out_commit traps if C reports more than `cap` bytes.
 * - a foreign handle (`type T drop f`) never exposes its C pointer to Ker:
 *   the context's handle table maps an unguessable 63-bit id to
 *   `(type tag, pointer, drop function, armed trap resource)`. The C drop
 *   function runs exactly once: on the explicit `ffi::close(h)`, when the
 *   box's reference count reaches zero, when a trap drains the context's
 *   resources, or in kt_ctx_free, whichever comes first. A stale, closed,
 *   null, wrong-type or other-context handle traps before any C runs. */
#include "runtime_v2.h"

typedef void (*KtFfiDropFn)(void *);

/* A null-handle box for `type_tag`. A thunk allocates it, and reserves
 * the handle's trap resource (kt_resource_reserve), before the C call, so
 * binding the pointer C returns needs no slab allocation that could trap
 * and leak it. */
KtForeign *kt_ffi_box(KtCtx *c, uint32_t type_tag);
/* Bind `ptr` (returned by C) to `box`, arming `res` to release it. NULL
 * frees `res` and leaves the null handle when `optional` (the extern
 * returns `Option[T]`), and traps KT_ERR_INVALID otherwise. If the table
 * cannot grow, `drop_fn(ptr)` runs before the trap. */
KtForeign *kt_ffi_bind(KtCtx *c, KtForeign *box, KtResource *res, void *ptr, KtFfiDropFn drop_fn, int optional);
/* The pointer behind a live handle of type `type_tag` (traps otherwise). */
void *kt_ffi_get(KtCtx *c, const KtHeader *h, uint32_t type_tag);
/* 1 for the null handle (`None` of an `Option[T]` result). */
uint8_t kt_ffi_is_null(const KtHeader *h);
/* `ffi::close(h)`: run the drop function now; a second close and the
 * box's later drop are no-ops. */
void kt_ffi_close(KtCtx *c, const KtHeader *h);
/* Live handles of the context (tests and `ker` diagnostics). */
size_t kt_ffi_live(const KtCtx *c);
/* An `out` buffer of `cap` zero bytes (traps KT_ERR_INVALID when cap < 0). */
KtStorage *kt_ffi_out_alloc(KtCtx *c, int64_t cap);
/* Record the length C wrote (traps KT_ERR_INVALID when out_len > cap). */
void kt_ffi_out_commit(KtCtx *c, KtHeader *buf, size_t out_len);
/* A `Bool` returned by C: 0 or 1, anything else traps KT_ERR_INVALID. */
uint8_t kt_ffi_bool(KtCtx *c, uint8_t v);

#endif
