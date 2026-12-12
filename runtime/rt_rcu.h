#ifndef KER_RT_RCU_H
#define KER_RT_RCU_H
/* v0.6 `Shared@s[T]`: an RCU snapshot cell.
 *
 * The cell holds an immutable snapshot of a value. Writers publish a new
 * snapshot with kt_rcu_swap; readers on any thread read the current one.
 *
 * Snapshots: a published value is copied (kt_xfer) into a heap of its own (a
 * child context per snapshot) and marked shared there, so readers may
 * retain and release its nodes atomically during a read, and the snapshot's
 * lifetime is independent of the writer's context. Retiring a snapshot frees
 * that heap in one step.
 *
 * A registered reader pins the current snapshot in three seq_cst atomic
 * operations, without locking, looping or reference counting. The borrowed
 * value remains valid until the next read or kt_rcu_read_end.
 *
 * Writers exchange cur under the cell lock. A swap or reader removal frees
 * unpinned retired snapshots unless a reader is mid-acquisition. A writer
 * never waits for a read to finish. */
#include "runtime_v2.h"

typedef struct KtRcuCell KtRcuCell;
typedef struct KtRcuReader KtRcuReader;
enum { KT_RCU_OK = 0, KT_RCU_E_TRANSFER = 1, KT_RCU_E_NOMEM = 2, KT_RCU_E_TRAPPED = 3, KT_RCU_E_CYCLE = 4 };

/* A cell holding a copy of initial (borrowed from c). NULL with *err set. */
KtRcuCell *kt_rcu_cell_new(KtCtx *c, KtValue initial, int *err);
/* Returns a local managed box, or traps. */
KtStorage *kt_rcu_handle_new(KtCtx *, KtValue);
KtValue kt_rcu_handle_read(KtCtx *, const KtStorage *);
KtRcuCell *kt_rcu_handle_cell(KtCtx *, const KtStorage *);
/* Publishes a copy of v (borrowed from writer, a context of the calling
 * thread). Thread-safe among writers and readers. KT_RCU_OK, or an error
 * with the cell unchanged. */
int kt_rcu_swap(KtRcuCell *, KtCtx *writer, KtValue v);
/* kt_rcu_swap that also hands back the snapshot it displaced: *old (owned
 * by writer) is a copy of exactly the value this swap replaced. The copy is
 * packed under the writers' lock, between reading the current snapshot and
 * exchanging it, so of any number of concurrent swaps each gets a distinct
 * displaced value and none is lost or seen twice. KT_RCU_OK, or an error
 * with the cell unchanged and *old Unit. Reserving a cleanup guard can trap
 * before publication. Unpacking can trap after publication. */
int kt_rcu_swap_copy(KtRcuCell *, KtCtx *writer, KtValue v, KtValue *old);
/* Hold a live cell reference throughout registration and each swap.
 * A registered reader has its own reference until kt_rcu_reader_free. */
KtRcuReader *kt_rcu_reader_new(KtRcuCell *);
void kt_rcu_reader_free(KtRcuReader *);
/* Wait-free. The current snapshot's value, borrowed until this reader's next
 * read or kt_rcu_read_end. */
KtValue kt_rcu_read(KtRcuReader *);
/* The pinned snapshot's version (1 for the initial value, +1 per swap). */
uint64_t kt_rcu_read_version(const KtRcuReader *);
void kt_rcu_read_end(KtRcuReader *);
/* A copy of the current snapshot owned by dst (traps dst on OOM); ends the
 * read. */
KtValue kt_rcu_read_copy(KtRcuReader *, KtCtx *dst);
/* Snapshots retired but not yet freed (diagnostics and tests). */
size_t kt_rcu_retired_count(KtRcuCell *);
/* Release the creator's reference. Existing readers remain valid.
 * Last release reclaims all snapshots and inactive reader slots. */
void kt_rcu_free(KtRcuCell *);
#endif
