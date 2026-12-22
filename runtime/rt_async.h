#ifndef KER_RT_ASYNC_H
#define KER_RT_ASYNC_H
/* v0.6 concurrency runtime: cross-context value transfer, structured
 * cooperative concurrency (Async / TaskGroup / Cancel), a multi-core
 * work-stealing pool with a deterministic parallel map, and supervised
 * isolates that turn a fatal trap into a value.
 *
 * Contexts stay single-threaded (runtime_v2.h). Threads never share a
 * context's heap: they read graphs that were marked shared before
 * publication (kt_header_mark_shared) and everything that crosses back is
 * copied into the receiving context with kt_xfer_*. */
#include "runtime_v2.h"
#include "rt_net.h"

/* ---- Cross-context value transfer ---------------------------------------
 * kt_xfer_pack walks v's graph (read-only) and copies it into a
 * self-contained message; kt_xfer_unpack rebuilds it in another context.
 * Sharing inside the graph is preserved (a DAG stays a DAG). Immortal objects
 * (rc 0, static data) are referenced, not copied. Transferable: immediates,
 * fixed-layout objects (constructors, records, tuples, closures, Cons), and
 * storages (String, Bytes, F64, I64 and Val arrays; leased data is copied
 * inline). Dicts, tensors and continuations are not (KT_ERR_THREAD). */
typedef struct KtXfer KtXfer;
/* 0 on success (*out owns the message), else KT_ERR_THREAD or KT_ERR_OOM.
 * Never traps; src supplies the descriptors. */
uint32_t kt_xfer_pack(KtCtx *src, KtValue v, KtXfer **out);
/* The owned copy in dst; traps dst only on allocation failure. Not
 * reentrant on one message (it uses the message's scratch space). */
KtValue kt_xfer_unpack(KtCtx *dst, KtXfer *x);
/* Borrow the owner list while the message is live. The message retains
 * each Shared cell independently of source and destination contexts. */
size_t kt_xfer_owners(const KtXfer *, KtSharedOwner *const **);
void kt_xfer_free(KtXfer *);
size_t kt_xfer_node_count(const KtXfer *);

/* ---- Structured cooperative concurrency (single worker) -----------------
 * A KtAsync scheduler belongs to one context and runs on its thread. A task
 * is a step function polled until it returns K_OK (finished) or K_YIELD
 * (suspended: polled again on the next round, or once the wait it registered
 * with kt_async_await_fd / kt_async_sleep_until is over). This mirrors the
 * v0.3 K_YIELD protocol: a step saves its live state in `state` and resumes
 * from it, like a KtContFrame's resume_fn.
 *
 * Structure: every task belongs to a TaskGroup. A group is either a root
 * group, a child of another group, or owned by a task (kt_task_subgroup_new).
 * A task does not finish, and its finally does not run, before every group it
 * owns is quiescent (no live task, recursively), and a group's join returns
 * only when it and all its child groups are quiescent: nothing outlives its
 * scope. Cancelling a group (or a task) cancels everything below it: a
 * cancelled task is never polled again, its fd/timer wait is withdrawn and,
 * once its own subgroups have drained, its finally runs with
 * KT_TASK_CANCELLED. Cancellation is thread-safe (an atomic flag plus a
 * reactor wake) so another thread can cancel a task blocked on I/O.
 *
 * A trap in a step is fatal to the context (no finally runs, as for every
 * trap): the scheduler is armed as a resource of the context and is freed
 * with it, so after a trap the KtAsync and everything in it is gone. */
typedef struct KtAsync KtAsync;
typedef struct KtTaskGroup KtTaskGroup;
typedef int32_t (*KtAsyncStep)(KtCtx *, KtAsyncTask *, void *state);
enum { KT_TASK_COMPLETED = 0, KT_TASK_CANCELLED = 1 };
typedef void (*KtAsyncFinally)(KtCtx *, KtAsyncTask *, void *state, int32_t outcome);
enum { KT_WAIT_NONE = 0, KT_WAIT_READY = 1, KT_WAIT_TIMEOUT = 2 };

/* Traps KT_ERR_OOM / KT_ERR_IO (no reactor) in c. */
KtAsync *kt_async_new(KtCtx *);
/* Cancels and drains every remaining group (their finally blocks run), then
 * frees the scheduler. Not from inside a step. */
void kt_async_free(KtAsync *);
KtCtx *kt_async_ctx(const KtAsync *);
KtReactor *kt_async_reactor(KtAsync *);
/* parent NULL: a root group. */
KtTaskGroup *kt_task_group_new(KtAsync *, KtTaskGroup *parent);
/* A group owned by task t (t's structured scope). */
KtTaskGroup *kt_task_subgroup_new(KtAsyncTask *t);
/* fin may be NULL. The task is first polled on the next scheduler round. */
KtAsyncTask *kt_task_group_spawn(KtTaskGroup *, KtAsyncStep, KtAsyncFinally, void *state);
/* Runs the scheduler until g is quiescent. K_OK, or K_ABORT when g was
 * cancelled. Not from inside a step (poll kt_task_group_quiescent there). */
int32_t kt_task_group_join(KtTaskGroup *);
int kt_task_group_quiescent(const KtTaskGroup *);
/* Thread-safe. */
void kt_task_group_cancel(KtTaskGroup *);
int kt_task_group_cancelled(const KtTaskGroup *);
/* Tasks of g (not of its child groups) that finished each way so far. */
void kt_task_group_counts(const KtTaskGroup *, size_t *completed, size_t *cancelled);
/* Cancels and drains g first when it is not quiescent (outside a step);
 * frees g, its child groups and their tasks. Inside a step g must be
 * quiescent. */
void kt_task_group_free(KtTaskGroup *);

/* Thread-safe. */
void kt_async_task_cancel(KtAsyncTask *);
/* Is t cancelled, directly or through any enclosing group or owner task? */
int kt_async_cancelled(const KtAsyncTask *);
KtAsync *kt_async_of(const KtAsyncTask *);
KtTaskGroup *kt_async_task_group(const KtAsyncTask *);
/* Registers a wait for the step that is about to return K_YIELD: fd
 * readiness (events KT_EV_READ / KT_EV_WRITE) and/or an absolute
 * kt_monotonic_ms deadline (-1 = none; fd -1 = a pure timer). */
void kt_async_await_fd(KtAsyncTask *, int fd, uint32_t events, int64_t deadline_ms);
void kt_async_sleep_until(KtAsyncTask *, int64_t deadline_ms);
/* How the last wait ended (KT_WAIT_*), and resets it to KT_WAIT_NONE. */
int kt_async_take_wait(KtAsyncTask *);

/* ---- Multi-core work-stealing pool ---------------------------------------
 * Fixed worker threads, each with a Chase-Lev deque of chunk indices. A job
 * is cut into chunks dealt out in contiguous runs; a worker pops its own
 * deque from the bottom and, when it is empty, steals from the top of the
 * others. Each worker evaluates in its own child context (kt_ctx_new_child)
 * under a trap boundary. Jobs on one pool run one at a time. */
typedef struct KtPool KtPool;
typedef struct { uint64_t items, chunks, steals; unsigned workers_used; } KtPoolStats;
/* nworkers 0 = online CPUs (at most 64). NULL on failure. */
KtPool *kt_pool_new(unsigned nworkers);
KtPool *kt_pool_new_stack(unsigned nworkers, size_t stack_bytes);
/* Joins the workers. No job may be running. */
void kt_pool_free(KtPool *);
unsigned kt_pool_workers(const KtPool *);
/* Counters of the pool's most recent completed job. */
KtPoolStats kt_pool_last_stats(KtPool *);

/* out[i] = fn(elem_i) for every element of input, in parallel, collected in
 * input order whatever the schedule (deterministic).
 *   input: borrowed I64, F64 or Val array. It and env are marked shared
 *     before any worker sees them and input stays borrowed (never donatable,
 *     so never updated in place) until every worker has finished; fn gets
 *     elem and env borrowed (it must not drop them without retaining).
 *   fn runs on a worker context w and returns an owned value of w; the result
 *     is copied into c (kt_xfer) and released in w.
 *   out_dtype: KT_DTYPE_I64 (results must be Int), KT_DTYPE_F64 (Float) or
 *     KT_DTYPE_VAL (any transferable value).
 *   check_send: nonzero when a result may hold a closure or continuation.
 *     A sequential run then checks each result as the copy would, so a
 *     result that cannot cross threads traps whatever the schedule; zero
 *     promises that every result can cross.
 * For callback traps, the lowest failing input index wins. Workers finish
 * lower indices and may skip higher indices between callbacks.
 * After every worker has stopped, the trap is re-raised in c with the same
 * code (fatal-trap rule: no in-computation catch; contain it with
 * kt_isolate_run). With pool NULL, or from inside a worker (nested), the map
 * runs sequentially in c. */
typedef KtValue (*KtParMapFn)(KtCtx *w, KtValue elem, KtHeader *env, void *aux);
KtStorage *kt_par_map(KtCtx *c, KtPool *pool, KtStorage *input, KtParMapFn fn,
                      KtHeader *env, void *aux, uint16_t out_dtype, int check_send);

/* ---- Supervised isolates --------------------------------------------------
 * kt_isolate_run copies input into a fresh context (kt_ctx_new_child: no
 * shared mutable state with the caller) on its own thread and runs fn there
 * under a trap boundary. A fatal trap in the child (any KT_ERR_*: division by
 * zero, bounds, stack overflow, an explicit trap, OOM against the child's
 * memory limit) is contained: the child context is freed on its thread and
 * the caller gets KT_ISO_TRAPPED with the error, while the caller's context
 * stays healthy. On success the result is copied back into parent. */
enum { KT_ISO_OK = 0, KT_ISO_TRAPPED = 1 };
typedef struct {
    int32_t status;      /* KT_ISO_OK or KT_ISO_TRAPPED */
    uint32_t err, span;  /* the trap (KT_ERR_*), when trapped */
    char msg[160];       /* its message, copied */
    KtValue value;       /* owned by parent, when ok */
} KtIsolateResult;
typedef KtValue (*KtIsolateFn)(KtCtx *child, KtValue input, void *aux);
typedef struct {
    size_t stack_bytes;   /* 0 = 8 MiB */
    size_t memory_limit;  /* 0 = the parent's */
} KtIsolateOpts;
/* input is borrowed; fn gets its own copy owned and returns an owned value
 * of child. Returns out->status. Spawn or transfer failures are reported as
 * KT_ISO_TRAPPED (KT_ERR_THREAD / KT_ERR_OOM) without running fn. */
int32_t kt_isolate_run(KtCtx *parent, KtIsolateFn fn, KtValue input, void *aux,
                       const KtIsolateOpts *opts, KtIsolateResult *out);
#endif
