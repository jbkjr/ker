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
 * Readers are wait-free: a read announces the current epoch in the reader's
 * own slot and loads the snapshot pointer (three seq_cst atomic operations,
 * no lock, no loop, no reference count on the hot path). The value it
 * returns is borrowed until the reader's next read or kt_rcu_read_end; to
 * keep it longer, copy it out with kt_rcu_read_copy (or retain and release
 * nodes only within the read).
 *
 * Writers never wait for readers: a swap exchanges the pointer, advances the
 * epoch and retires the old snapshot with the epoch it was replaced in.
 * Writers serialize among themselves on a mutex, and each swap frees the
 * retired snapshots that no reader can still hold: those replaced before
 * every active reader announced its epoch (epoch-based reclamation). */
#include "runtime_v2.h"

typedef struct KtRcuCell KtRcuCell;
typedef struct KtRcuReader KtRcuReader;
enum { KT_RCU_OK = 0, KT_RCU_E_TRANSFER = 1, KT_RCU_E_NOMEM = 2, KT_RCU_E_TRAPPED = 3 };

/* A cell holding a copy of initial (borrowed from c). NULL with *err set. */
KtRcuCell *kt_rcu_cell_new(KtCtx *c, KtValue initial, int *err);
/* Publishes a copy of v (borrowed from writer, a context of the calling
 * thread). Thread-safe among writers and readers. KT_RCU_OK, or an error
 * with the cell unchanged. */
int kt_rcu_swap(KtRcuCell *, KtCtx *writer, KtValue v);
/* kt_rcu_swap that also hands back the snapshot it displaced: *old (owned
 * by writer) is a copy of exactly the value this swap replaced. The copy is
 * packed under the writers' lock, between reading the current snapshot and
 * exchanging it, so of any number of concurrent swaps each gets a distinct
 * displaced value and none is lost or seen twice. KT_RCU_OK, or an error
 * with the cell unchanged and *old Unit; traps writer only when copying the
 * packed value into it runs out of memory (the swap has happened then). */
int kt_rcu_swap_copy(KtRcuCell *, KtCtx *writer, KtValue v, KtValue *old);
/* One reader per thread (or per concurrent read site); thread-safe. */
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
/* Frees the cell, every snapshot and every reader. No read, swap or reader
 * may still be in use. */
void kt_rcu_free(KtRcuCell *);
#endif
