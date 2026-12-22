/* No fused multiply-add: `array::dot` rounds each step, like the evaluator.
 * Clang fuses within an expression unless told not to. GCC does not under
 * `-std=c11`, which every build of the runtime passes. */
#if defined(__clang__)
# pragma STDC FP_CONTRACT OFF
#endif
#if defined(__APPLE__)
# ifndef _DARWIN_C_SOURCE
#  define _DARWIN_C_SOURCE 1
# endif
#elif defined(__linux__)
/* pthread_getattr_np (stack bounds) and newlocale/uselocale. */
# ifndef _GNU_SOURCE
#  define _GNU_SOURCE 1
# endif
#else
# ifndef _POSIX_C_SOURCE
#  define _POSIX_C_SOURCE 200809L
# endif
#endif
#define KT_RUNTIME_IMPL 1
#include "runtime_v2.h"
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <stdio.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <sys/stat.h>
#include <dirent.h>
#include <arpa/inet.h>
#include <locale.h>
#include <stdarg.h>
#if defined(__SANITIZE_ADDRESS__)
# define KT_RT_ASAN 1
#elif defined(__has_feature)
# if __has_feature(address_sanitizer)
#  define KT_RT_ASAN 1
# endif
#endif
#ifdef KT_RT_ASAN
# include <sanitizer/asan_interface.h>
#endif
#ifndef ASAN_POISON_MEMORY_REGION
# define ASAN_POISON_MEMORY_REGION(p,n) ((void)(p),(void)(n))
# define ASAN_UNPOISON_MEMORY_REGION(p,n) ((void)(p),(void)(n))
#endif

typedef struct Block Block;
struct Block {
    Block *prev, *next, *link;
    size_t size;
    unsigned live, token;
};
_Static_assert(sizeof(Block)<=64, "allocation prefix");
#define NCLASS 10 /* 64..32768 */
/* Freed continuation frames up to 1024-byte blocks are kept per size class
 * (at most FRAME_CACHE_DEPTH each) for the next frame: a one-shot loop that
 * yields again and again reuses two frames. Cached blocks count as freed. */
#define FRAME_CACHE_CLASSES 5
#define FRAME_CACHE_DEPTH 8
typedef struct SlabPage SlabPage;
struct SlabPage { SlabPage *next; size_t bytes; };
typedef struct KtOutlineBuf KtOutlineBuf;
struct KtOutlineBuf {
    KtOutlineBuf *prev, *next;
    size_t alloc_bytes;
    _Atomic uint32_t rc;
    uint32_t attached;
};
_Static_assert(sizeof(KtOutlineBuf)<=64, "outline buffer prefix");
struct KtSlab {
    pthread_t owner;
    Block *all, *bins[NCLASS];
    SlabPage *pages;
    KtOutlineBuf *outlines;
    KtStats stats;
    uint64_t fail_after;
    size_t live_bytes, max_bytes;
    Block *frame_cache[FRAME_CACHE_CLASSES];
    unsigned frame_cached[FRAME_CACHE_CLASSES];
};
struct KtResource {
    KtResource *next;
    KtNativeRelease release;
    void *arg;
    int fd;
    unsigned kind, armed;
};
enum { RES_FD=1, RES_LOCK, RES_NATIVE };

static Block *block(void *p) { return (Block *)((unsigned char *)p-64); }
static size_t sum(KtCtx *c,size_t a,size_t b) {
    if (a>SIZE_MAX-b) kt_trap(c,KT_ERR_OVERFLOW,0,"size overflow");
    return a+b;
}
static size_t mul(KtCtx *c,size_t a,size_t b) {
    if (b && a>SIZE_MAX/b) kt_trap(c,KT_ERR_OVERFLOW,0,"size overflow");
    return a*b;
}
static unsigned size_class(size_t n,size_t *cap) {
    unsigned k=0; size_t z=64;
    while (z<n && k<NCLASS) { z*=2; ++k; }
    if (k==NCLASS) z=n;
    *cap=z; return k;
}
static void refill(KtCtx *c,unsigned k,size_t cap) {
    KtSlab *s=c->slab;
    size_t stride=64+cap;
    size_t slots=65536/stride;
    if (slots<2) slots=2;
    size_t bytes=64+slots*stride;
    SlabPage *page=aligned_alloc(64,bytes);
    if (!page) kt_trap(c,KT_ERR_OOM,0,"slab allocation failure");
    page->next=s->pages; page->bytes=bytes; s->pages=page;
    ++s->stats.system_allocations;
    for (size_t i=0;i<slots;i++) {
        Block *b=(Block *)((unsigned char *)page+64+i*stride);
        b->size=cap; b->live=0; b->token=0;
        b->link=s->bins[k]; s->bins[k]=b;
        ASAN_POISON_MEMORY_REGION((unsigned char *)b+64,cap);
    }
}
/* Fault injection and the context memory limit, before taking a block. */
static void mem_admit(KtCtx *c,size_t cap) {
    KtSlab *s=c->slab;
    if (s->fail_after==0) kt_trap(c,KT_ERR_OOM,0,"allocation failure");
    if (s->fail_after!=UINT64_MAX) --s->fail_after;
    if (s->live_bytes>=s->max_bytes || cap>s->max_bytes-s->live_bytes) kt_trap(c,KT_ERR_OOM,0,"context memory limit");
}
static void *mem_commit(KtCtx *c,Block *b,size_t n) {
    KtSlab *s=c->slab;
    b->link=NULL; b->live=1; b->token=0;
    ++s->stats.allocations; ++s->stats.live_blocks;
    s->live_bytes+=b->size; s->stats.live_bytes=(uint64_t)s->live_bytes;
    void *p=(unsigned char *)b+64;
    ASAN_UNPOISON_MEMORY_REGION(p,b->size);
    if (n<b->size) ASAN_POISON_MEMORY_REGION((unsigned char *)p+n,b->size-n);
    return p;
}
static void *mem_new(KtCtx *c,size_t n) {
    KtSlab *s=c->slab;
    size_t cap; unsigned k=size_class(n,&cap);
    mem_admit(c,cap);
    Block *b;
    if (k<NCLASS) {
        if (!s->bins[k]) refill(c,k,cap);
        b=s->bins[k]; s->bins[k]=b->link;
    } else {
        size_t total=sum(c,64,sum(c,cap,63)) & ~(size_t)63;
        b=aligned_alloc(64,total);
        if (!b) kt_trap(c,KT_ERR_OOM,0,"allocation failure");
        b->size=cap; b->prev=NULL; b->next=s->all;
        if (s->all) s->all->prev=b;
        s->all=b; ++s->stats.system_allocations;
    }
    return mem_commit(c,b,n);
}
static void mem_retire(KtCtx *c,Block *b) {
    KtSlab *s=c->slab;
    b->live=0; b->token=0; ++s->stats.frees; --s->stats.live_blocks;
    s->live_bytes-=b->size; s->stats.live_bytes=(uint64_t)s->live_bytes;
}
static void mem_free(KtCtx *c,void *p) {
    if (!p) return;
    KtSlab *s=c->slab; Block *b=block(p);
    mem_retire(c,b);
    size_t cap; unsigned k=size_class(b->size,&cap);
    if (k<NCLASS) { ASAN_POISON_MEMORY_REGION(p,b->size); b->link=s->bins[k]; s->bins[k]=b; }
    else {
        if (b->prev) b->prev->next=b->next; else s->all=b->next;
        if (b->next) b->next->prev=b->prev;
        free(b);
    }
}
static void *frame_mem_new(KtCtx *c,size_t n) {
    KtSlab *s=c->slab;
    size_t cap; unsigned k=size_class(n,&cap);
    if (k>=FRAME_CACHE_CLASSES || !s->frame_cache[k]) return mem_new(c,n);
    mem_admit(c,cap);
    Block *b=s->frame_cache[k]; s->frame_cache[k]=b->link; --s->frame_cached[k];
    ++s->stats.cont_frame_reuses;
    return mem_commit(c,b,n);
}
static void frame_mem_free(KtCtx *c,void *p) {
    KtSlab *s=c->slab; Block *b=block(p);
    size_t cap; unsigned k=size_class(b->size,&cap);
    if (k>=FRAME_CACHE_CLASSES || s->frame_cached[k]>=FRAME_CACHE_DEPTH) { mem_free(c,p); return; }
    mem_retire(c,b);
    ASAN_POISON_MEMORY_REGION(p,b->size);
    b->link=s->frame_cache[k]; s->frame_cache[k]=b; ++s->frame_cached[k];
}
static KtOutlineBuf *outline_from_data(const void *data) {
    return (KtOutlineBuf *)((unsigned char *)(uintptr_t)data - 64);
}
static void outline_detach_release(KtCtx *c, KtStorage *st) {
    if (!(st->flags & KT_STORAGE_OUTLINE) || !st->data) return;
    KtOutlineBuf *ob = outline_from_data(st->data);
    st->data = NULL;
    st->flags &= (uint16_t)~KT_STORAGE_OUTLINE;
    if (ob->attached) {
        KtSlab *sl = c->slab;
        if (ob->prev) ob->prev->next = ob->next; else sl->outlines = ob->next;
        if (ob->next) ob->next->prev = ob->prev;
        ob->prev = ob->next = NULL;
        ob->attached = 0u;
        sl->live_bytes -= ob->alloc_bytes;
        sl->stats.live_bytes = (uint64_t)sl->live_bytes;
    }
    if (atomic_fetch_sub_explicit(&ob->rc, 1u, memory_order_acq_rel) == 1u) {
        free(ob);
    }
}
static void bulk_free(KtCtx *c) {
    KtSlab *s=c->slab;
    KtOutlineBuf *ob=s->outlines;
    while (ob) {
        KtOutlineBuf *next=ob->next;
        ob->prev=ob->next=NULL;
        ob->attached=0u;
        if (atomic_fetch_sub_explicit(&ob->rc, 1u, memory_order_acq_rel) == 1u) free(ob);
        ob=next;
    }
    s->outlines=NULL;
    Block *b=s->all;
    while (b) { Block *next=b->next; ASAN_UNPOISON_MEMORY_REGION((unsigned char *)b+64,b->size); free(b); b=next; }
    s->all=NULL;
    SlabPage *page=s->pages;
    while (page) { SlabPage *next=page->next; ASAN_UNPOISON_MEMORY_REGION(page,page->bytes); free(page); page=next; }
    s->pages=NULL; memset(s->bins,0,sizeof s->bins);
    memset(s->frame_cache,0,sizeof s->frame_cache); memset(s->frame_cached,0,sizeof s->frame_cached);
    s->stats.frees+=s->stats.live_blocks; s->stats.live_blocks=0;
    s->live_bytes=0; s->stats.live_bytes=0;
}
static int entropy(void *p,size_t n) {
    int fd=open("/dev/urandom",O_RDONLY);
    if (fd<0) return 0;
    unsigned char *q=p;
    while (n) {
        ssize_t r=read(fd,q,n);
        if (r<0 && errno==EINTR) continue;
        if (r<=0) { close(fd); return 0; }
        q+=r; n-=(size_t)r;
    }
    close(fd); return 1;
}
static size_t env_memory_limit_bytes(void) {
    const char *s=getenv("KER_MEM_LIMIT_MB");
    if (!s || !*s) return SIZE_MAX;
    char *end=NULL;
    unsigned long long mb=strtoull(s,&end,10);
    if (end==s || *end!='\0' || mb==0) return SIZE_MAX;
    if (mb>(unsigned long long)(SIZE_MAX/(1024ULL*1024ULL))) return SIZE_MAX;
    return (size_t)mb*(size_t)(1024ULL*1024ULL);
}
static KtCtx *ctx_alloc(int seed) {
    KtCtx *c=calloc(1,sizeof *c);
    if (!c) return NULL;
    c->slab=calloc(1,sizeof *c->slab);
    if (!c->slab || (seed && !entropy(c->sip_key,sizeof c->sip_key))) {
        free(c->slab); free(c); return NULL;
    }
    c->slab->owner=pthread_self(); c->slab->fail_after=UINT64_MAX; c->slab->max_bytes=env_memory_limit_bytes();
    c->rng[0]=UINT64_C(0x9e3779b97f4a7c15);
    c->next_generation=1; c->embedded=1;
    return c;
}
/* v1.2: a malloc'd, NULL-terminated copy of n strings (outside the slab). */
static void host_strv_free(char **v, size_t n) {
    if (!v) return;
    for (size_t i=0;i<n;i++) free(v[i]);
    free(v);
}
static char **host_strv_dup(const char *const *src, size_t n) {
    char **v=calloc(n+1,sizeof *v);
    if (!v) return NULL;
    for (size_t i=0;i<n;i++) {
        const char *s=src && src[i] ? src[i] : "";
        size_t l=strlen(s);
        if (!(v[i]=malloc(l+1))) { host_strv_free(v,i); return NULL; }
        memcpy(v[i],s,l+1);
    }
    return v;
}
KtCtx *kt_ctx_new(void) { return ctx_alloc(1); }
KtCtx *kt_ctx_new_child(const KtCtx *parent) {
    if (!parent) return NULL;
    KtCtx *c=ctx_alloc(0);
    if (!c) return NULL;
    c->image=parent->image;
    c->sip_key[0]=parent->sip_key[0]; c->sip_key[1]=parent->sip_key[1];
    memcpy(c->rng,parent->rng,sizeof c->rng);
    c->slab->max_bytes=parent->slab->max_bytes;
    c->storage_reuse_off=parent->storage_reuse_off;
    c->stack_want_margin=parent->stack_want_margin;
    c->stack_min_margin=parent->stack_min_margin;
    /* v1.2: an isolate sees the same arguments and environment. */
    if (kt_ctx_set_args(c,parent->host_argc,(const char *const *)parent->host_argv)!=0 ||
        (parent->host_env && kt_ctx_set_env(c,(const char *const *)parent->host_env,parent->host_env_len)!=0)) {
        kt_ctx_free(c); return NULL;
    }
    c->host_env_isolated=parent->host_env_isolated;
    /* v1.2 Wave 6A: and runs under the caller's dynamic ker.caps scope. */
    if (parent->caps_scope.len) {
        if (!(c->caps_scope.at=malloc(parent->caps_scope.len))) { kt_ctx_free(c); return NULL; }
        memcpy(c->caps_scope.at,parent->caps_scope.at,parent->caps_scope.len);
        c->caps_scope.len=c->caps_scope.cap=parent->caps_scope.len;
    }
    c->caps_last=parent->caps_last;
    return c;
}
void kt_ctx_adopt(KtCtx *c) {
    if (c && !c->active) c->slab->owner=pthread_self();
}
static int owner(const KtCtx *c) { return pthread_equal(c->slab->owner,pthread_self()); }
/* A context is pinned to the thread that created (or last adopted) it. A call
 * from any other thread must not write to the context, whose owner may be
 * running in it, so the refusal is recorded per calling thread and
 * kt_ctx_error reports it to that thread in place of the context's error. */
static _Thread_local const KtCtx *tl_foreign_ctx;
static const char KT_FOREIGN_THREAD_MSG[]=
    "KtCtx is pinned to the thread that created it; call into it only from that thread";
#define KT_GLOBAL_UNINIT UINT64_MAX
void kt_ctx_free(KtCtx *c) {
    if (!c) return;
    if (!owner(c) || c->active || c->draining) return;
    if (c->has_resume_state) {
        KtValue st=c->resume_state; c->resume_state=kt_unit(); c->has_resume_state=0;
        kt_value_drop(c,st);
    }
    if (c->globals) {
        for (size_t i=0;i<c->nglobals;i++) {
            if (c->globals[i].tag!=KT_GLOBAL_UNINIT) kt_value_drop(c,c->globals[i]);
        }
        free(c->globals); c->globals=NULL; c->nglobals=0;
    }
    free(c->host_handles);
    kt_resource_drain(c); bulk_free(c); free(c->slab); c->slab=NULL;
    if (c->ffi_free_fn) c->ffi_free_fn(c);
    if (c->device_drain_fn) c->device_drain_fn(c);
    host_strv_free(c->host_argv,(size_t)(c->host_argc>0?c->host_argc:0));
    host_strv_free(c->host_env,c->host_env_len);
    free(c->caps_scope.at);
    free(c);
}
int32_t kt_ctx_poisoned(const KtCtx *c) { return c ? c->poisoned : 1; }
int32_t kt_ctx_error(const KtCtx *c,uint32_t *code,uint32_t *span,const char **message) {
    if (!c) {
        if (code) *code=0;
        if (span) *span=0;
        if (message) *message=NULL;
        return 0;
    }
    if (tl_foreign_ctx==c && !owner(c)) {
        if (code) *code=KT_ERR_THREAD;
        if (span) *span=0;
        if (message) *message=KT_FOREIGN_THREAD_MSG;
        return 1;
    }
    if (code) *code=c->error.code;
    if (span) *span=c->error.span;
    if (message) *message=c->error.static_message;
    return c->error.code!=0;
}
void kt_ctx_set_memory_limit(KtCtx *c,size_t max_bytes) {
    if (!c || !owner(c) || c->poisoned) return;
    c->slab->max_bytes=max_bytes;
}
size_t kt_ctx_memory_limit(const KtCtx *c) {
    return (c && c->slab) ? c->slab->max_bytes : SIZE_MAX;
}
void kt_ctx_set_error(KtCtx *c,uint32_t code,uint32_t span,const char *static_message) {
    if (!c) return;
    c->error=(KtError){code,span,static_message};
}
void kt_ctx_set_stats_enabled(KtCtx *c,int enabled) {
    if (!c || !owner(c) || c->poisoned) return;
    c->stats_enabled=enabled?1:0;
}
#if defined(__clang__) || defined(__GNUC__)
# define KT_RT_FRAME() ((uintptr_t)__builtin_frame_address(0))
#else
# define KT_RT_FRAME() ((uintptr_t)&c)
#endif
int kt_thread_stack_bounds(uintptr_t *lo,uintptr_t *hi) {
    uintptr_t l=0,h=0;
#if defined(__APPLE__)
    pthread_t t=pthread_self();
    h=(uintptr_t)pthread_get_stackaddr_np(t);
    size_t n=pthread_get_stacksize_np(t);
    if (h && n && n<h) l=h-n;
#elif defined(__linux__)
    pthread_attr_t a;
    if (pthread_getattr_np(pthread_self(),&a)==0) {
        void *addr=NULL; size_t n=0;
        if (pthread_attr_getstack(&a,&addr,&n)==0 && addr && n) { l=(uintptr_t)addr; h=l+n; }
        pthread_attr_destroy(&a);
    }
#endif
    if (lo) *lo=l;
    if (hi) *hi=h;
    return l!=0 && h>l;
}
/* The stack limit for a run on this thread when the embedder did not set
 * one: want bytes are kept below it (cut to at most half of what is
 * left), never fewer than min_margin. A thread too small for that gets
 * a limit at the current frame, so the first checked frame traps. */
static uintptr_t auto_stack_low(uintptr_t fp,size_t want,size_t min_margin) {
    uintptr_t lo=0,hi=0;
    if (!kt_thread_stack_bounds(&lo,&hi) || fp<=lo || fp>hi)
        lo=fp>((uintptr_t)512<<10)?fp-((uintptr_t)512<<10):0; /* unknown: assume 512 KiB */
    uintptr_t avail=fp-lo;
    size_t margin=want;
    if (margin>avail/2) margin=(size_t)(avail/2);
    if (margin<min_margin) margin=min_margin;
    return margin>=avail?fp:lo+margin;
}
/* A trap longjmps over the frames below fp. ASan skips its own cleanup of
 * their shadow (__asan_handle_no_return) on stacks over 64 MiB, so stale
 * redzones would fire on the next stack use: clear the abandoned range. */
static void unpoison_abandoned_stack(uintptr_t fp) {
#ifdef KT_RT_ASAN
    uintptr_t lo=0,hi=0;
    if (kt_thread_stack_bounds(&lo,&hi) && fp>lo && fp<=hi)
        ASAN_UNPOISON_MEMORY_REGION((void *)lo,(size_t)(fp-lo));
#else
    (void)fp;
#endif
}
void kt_ctx_set_stack_margins(KtCtx *c,size_t want_margin,size_t min_margin) {
    if (!c || !owner(c) || c->poisoned) return;
    c->stack_want_margin=want_margin;
    c->stack_min_margin=min_margin;
}
int32_t kt_ctx_run_margin(KtCtx *c,KtEntry entry,void *arg,size_t want_margin,size_t min_margin) {
    if (c && !owner(c)) { tl_foreign_ctx=c; return K_TRAP; }
    if (!c || c->active || c->poisoned || c->draining || c->status!=K_OK)
        return K_TRAP;
    tl_foreign_ctx=NULL;
    size_t prev_want=c->stack_want_margin, prev_min=c->stack_min_margin;
    if (!want_margin) want_margin=prev_want ? prev_want : ((size_t)1<<20);
    if (!min_margin) min_margin=prev_min ? prev_min : ((size_t)256<<10);
    if (c->stack_want_margin==0 && c->stack_min_margin==0) {
        c->stack_want_margin=want_margin;
        c->stack_min_margin=min_margin;
    }
    KtBoundary b; b.outer=c->boundary; b.saved_prompts=c->prompts;
    if (c->stack_low==0) {
        /* Shared-library entry: guard the host thread's own stack. */
        c->stack_low=auto_stack_low(KT_RT_FRAME(),want_margin,min_margin);
        c->stack_auto=1;
    }
    c->boundary=&b; c->active=1; c->status=K_OK;
    /* Only context-owned mutable state is read after the jump. */
    if (setjmp(b.jump)==0) {
        entry(c,arg);
        if (c->finalizer_trapped && !c->finalizer_boundary) kt_finalizer_finish(c);
        if (c->status==K_YIELD) kt_trap(c,KT_ERR_INVALID,0,"unhandled yield reached the run boundary");
    } else {
        unpoison_abandoned_stack(KT_RT_FRAME());
        if (c->device_drain_fn) c->device_drain_fn(c);
    }
    c->boundary=b.outer; c->active=0;
    if (c->stack_auto) { c->stack_low=0; c->stack_auto=0; }
    c->stack_want_margin=prev_want;
    c->stack_min_margin=prev_min;
    return (int32_t)c->status;
}
int32_t kt_ctx_run(KtCtx *c,KtEntry entry,void *arg) {
    return kt_ctx_run_margin(c,entry,arg,0,0);
}
void kt_ctx_abort_discard(KtCtx *c) {
    if (!c || !owner(c) || c->active || c->poisoned || c->draining || c->status!=K_ABORT) return;
    KtHeader *packet=c->abort.packet;
    c->abort=(KtAbort){0}; c->status=K_OK;
    kt_drop(c,packet);
}
int32_t kt_finalizer_run(KtCtx *c,KtEntry entry,void *arg) {
    if (!c || !owner(c) || c->poisoned || c->draining) return K_TRAP;
    KtBoundary fb; fb.outer=c->finalizer_boundary; fb.saved_prompts=c->prompts;
    c->finalizer_boundary=&fb;
    int trapped=0;
    if (setjmp(fb.jump)==0) entry(c,arg); else trapped=1;
    c->finalizer_boundary=fb.outer;
    if (trapped) c->prompts=fb.saved_prompts;
    /* A finalizer is not a suspension point: a yield escaping it would be
     * dropped with its captured frames. The compiler rejects such programs
     * (E_NATIVE_UNSUPPORTED); this is the backstop. */
    if (!trapped && c->status==K_YIELD)
        kt_trap(c,KT_ERR_INVALID,0,"internal: a continuation captured inside a finally clause escaped it");
    return trapped?K_TRAP:(int32_t)c->status;
}
void kt_finalizer_finish(KtCtx *c) {
    if (c && c->finalizer_trapped && !c->finalizer_boundary) {
        KtError err=c->deferred_trap;
        c->finalizer_trapped=0; c->deferred_trap=(KtError){0};
        kt_trap(c,err.code,err.span,err.static_message);
    }
}
/* A trap is fatal to its context: no further Ker code runs in it, not even
 * the `finally` clauses of handlers it unwinds (also when it is raised
 * inside one). Host resources armed on the context are released, the
 * heap is freed and control returns to the kt_ctx_run boundary. */
_Noreturn void kt_trap(KtCtx *c,uint32_t code,uint32_t span,const char *msg) {
    if (!c->poisoned) {
        c->poisoned=1; c->status=K_TRAP; c->error=(KtError){code,span,msg};
        c->finalizer_boundary=NULL; c->finalizer_trapped=0; c->deferred_trap=(KtError){0};
        free(c->globals); c->globals=NULL; c->nglobals=0;
        kt_resource_drain(c); bulk_free(c);
        /* Issued handles went with the heap: none is valid after a trap. */
        free(c->host_handles); c->host_handles=NULL; c->host_handles_len=c->host_handles_cap=0;
        c->prompts=NULL; c->abort=(KtAbort){0};
        /* Suspended frames and continuations went with the heap: none of
         * their unwind hooks (user finally code) runs after a trap. */
        c->yield=(KtYield){0};
        /* Every other KtCtx field that can own a heap value went with the
         * heap too: a later kt_ctx_free must not drop any of them. */
        c->resume_state=kt_unit(); c->has_resume_state=0;
    }
    if (c->boundary) longjmp(c->boundary->jump,1);
    fprintf(stderr,"Ker trap %u at %u: %s\n",code,span,msg);
    exit(3);
}
_Noreturn void kt_trap_uncaught_throw(KtCtx *c,uint32_t span,const KtHeader *msg) {
    /* The trap message must outlive the heap (a trap frees it). */
    static _Thread_local char buf[1024];
    static const char prefix[]="Uncaught error: ";
    const KtStorage *s=(const KtStorage *)(const void *)msg;
    size_t n=(s && s->data)?(size_t)s->bytes:0, room=sizeof buf-sizeof prefix;
    if (n>room) n=room;
    memcpy(buf,prefix,sizeof prefix-1);
    if (n) memcpy(buf+sizeof prefix-1,s->data,n);
    buf[sizeof prefix-1+n]='\0';
    if (!s) memcpy(buf,"Uncaught error",sizeof "Uncaught error");
    kt_trap(c,KT_ERR_UNCAUGHT_THROW,span,buf);
}
/* Task values can cross workers, isolates and separately emitted modules.
 * Never recycle a scope, even at exhaustion. */
int64_t kt_task_scope(KtCtx *c) {
    static _Atomic int64_t last;
    int64_t n = atomic_load_explicit(&last, memory_order_relaxed);
    do {
        if (n == INT64_MAX) kt_trap(c, KT_ERR_OVERFLOW, 0, "task scope exhausted");
    } while (!atomic_compare_exchange_weak_explicit(&last, &n, n + 1, memory_order_relaxed, memory_order_relaxed));
    return n + 1;
}

KtResource *kt_resource_reserve(KtCtx *c) {
    KtResource *r=mem_new(c,sizeof *r); *r=(KtResource){0}; return r;
}
static void arm_check(KtCtx *c,KtResource *r) {
    if (!c || !r || r->armed || c->draining) kt_trap(c,KT_ERR_INVALID,0,"resource arm");
}
static void arm_commit(KtCtx *c,KtResource *r,unsigned kind) {
    r->kind=kind; r->armed=1; r->next=c->resources; c->resources=r;
}
void kt_resource_arm(KtCtx *c,KtResource *r,KtNativeRelease f,void *p) {
    arm_check(c,r); if (!f) kt_trap(c,KT_ERR_INVALID,0,"resource release");
    r->release=f; r->arg=p; arm_commit(c,r,RES_NATIVE);
}
void kt_resource_arm_fd(KtCtx *c,KtResource *r,int fd) {
    arm_check(c,r); r->fd=fd; arm_commit(c,r,RES_FD);
}
void kt_resource_arm_lock(KtCtx *c,KtResource *r,pthread_mutex_t *m) {
    arm_check(c,r); if (!m) kt_trap(c,KT_ERR_INVALID,0,"resource lock");
    r->arg=m; arm_commit(c,r,RES_LOCK);
}
void kt_resource_disarm(KtCtx *c,KtResource *r) {
    if (r->armed) {
        KtResource **p=&c->resources;
        while (*p && *p!=r) p=&(*p)->next;
        if (!*p) kt_trap(c,KT_ERR_INVALID,0,"resource disarm");
        *p=r->next; r->armed=0;
    }
    mem_free(c,r);
}
void kt_resource_drain(KtCtx *c) {
    if (c->draining) return;
    c->draining=1;
    while (c->resources) {
        KtResource *r=c->resources; c->resources=r->next; r->armed=0;
        switch (r->kind) {
        case RES_FD: (void)close(r->fd); break;
        case RES_LOCK: (void)pthread_mutex_unlock(r->arg); break;
        case RES_NATIVE: r->release(r->arg); break;
        }
        mem_free(c,r);
    }
    c->draining=0;
}
static _Atomic uint64_t shared_cells, snapshot_bytes;
void kt_shared_account(int64_t cells, int64_t bytes) {
    if (cells) atomic_fetch_add_explicit(&shared_cells, (uint64_t)cells, memory_order_relaxed);
    if (bytes) atomic_fetch_add_explicit(&snapshot_bytes, (uint64_t)bytes, memory_order_relaxed);
}
KtStats kt_stats(const KtCtx *c) {
    KtStats st = c->slab->stats;
    st.shared_cells = atomic_load_explicit(&shared_cells, memory_order_relaxed);
    st.snapshot_bytes = atomic_load_explicit(&snapshot_bytes, memory_order_relaxed);
    return st;
}
void kt_ctx_set_sip_key(KtCtx *c,uint64_t k0,uint64_t k1) {
    if (c->slab->stats.live_blocks) kt_trap(c,KT_ERR_INVALID,0,"sip key already in use");
    c->sip_key[0]=k0; c->sip_key[1]=k1;
}
void kt_fail_after(KtCtx *c,uint64_t n) { c->slab->fail_after=n; }
void kt_ctx_set_image(KtCtx *c,const KtImage *im) {
    /* While c->image is NULL, only built-in descriptors (< KT_D_BUILTIN_COUNT,
     * e.g. DLPack-imported KtTensor/KtStorage/KtShape) can exist on the slab;
     * their descriptors are invariant across images. Never switch an active image. */
    if (c->image != NULL && c->image != im && c->slab->stats.live_blocks)
        kt_trap(c,KT_ERR_INVALID,0,"image already in use");
    c->image=im;
}

typedef KtDictEntry Entry;
#define ENTRY_LIVE (UINT64_C(1)<<63) /* bucket selection uses only low hash bits */
#define ENTRY_HASH_MASK (ENTRY_LIVE-1)
typedef struct Page {
    KtHeader h;
    uint32_t live,used,entry_cap,index_cap,occupied;
    /* Tags repeated per page for independent COW page ownership/scanning. */
    uint8_t key_kind,val_kind;
    /* entry region then index region, both naturally aligned */
} Page;
struct KtDict { KtHeader h; Page *page; const KtOrd *ord; uint8_t index_kind,key_kind,val_kind; };
typedef struct Node {
    KtHeader h;
    uint16_t height,count,cap,kind;
    uint64_t prefix;
    /* child/value column, original key column, numeric order/head column */
} Node;
struct KtSortedDict { KtHeader h; Node *node; const KtOrd *ord; size_t size; };
struct KtTape { KtTape *next; KtPost post; size_t n; KtValue caps[]; };

static const KtTypeDesc builtin[]={
    {sizeof(KtCons),_Alignof(KtCons),1,KT_SCAN_FIXED},
    {sizeof(KtStorage),64,0,KT_SCAN_STORAGE},
    {sizeof(KtDict),_Alignof(KtDict),0,KT_SCAN_DICT},
    {sizeof(Page),_Alignof(Page),0,KT_SCAN_PAGE},
    {sizeof(KtSortedDict),_Alignof(KtSortedDict),0,KT_SCAN_SORTED},
    {sizeof(Node),_Alignof(Node),0,KT_SCAN_NODE},
    {sizeof(KtShape),_Alignof(KtShape),0,KT_SCAN_SHAPE},
    {sizeof(KtLease),_Alignof(KtLease),0,KT_SCAN_LEASE},
    {sizeof(KtTensor),_Alignof(KtTensor),0,KT_SCAN_TENSOR},
    {sizeof(KtOrd),_Alignof(KtOrd),0,KT_SCAN_ORD}
};
static const KtTypeDesc cont_descs[]={
    {sizeof(KtCont),_Alignof(KtCont),0,KT_SCAN_CONT},
    {sizeof(KtContFrame),_Alignof(KtContFrame),0,KT_SCAN_CONT_FRAME}
};
static const KtTypeDesc dev_handle_desc={sizeof(KtDevBox),_Alignof(KtDevBox),0,KT_SCAN_DEV_HANDLE};
static const KtTypeDesc foreign_desc={sizeof(KtForeign),_Alignof(KtForeign),0,KT_SCAN_FOREIGN};
static const KtTypeDesc *desc(KtCtx *c,uint32_t id) {
    if (id<KT_D_BUILTIN_COUNT) return &builtin[id];
    if (id==KT_D_CONT) return &cont_descs[0];
    if (id==KT_D_CONT_FRAME) return &cont_descs[1];
    if (id==KT_D_DEV_HANDLE) return &dev_handle_desc;
    if (id==KT_D_FOREIGN) return &foreign_desc;
    if (!c->image || id>=c->image->ndescs) kt_trap(c,KT_ERR_INVALID,0,"descriptor id");
    return &c->image->descs[id];
}
static void hdr(KtHeader *h,uint32_t d,uint16_t tag) {
    atomic_init(&h->rc,1); h->desc_id=d; h->tag=tag; h->flags=0;
}
static KtHeader *cell(KtCtx *c,size_t bytes,uint32_t d,uint16_t tag) {
    KtHeader *h=mem_new(c,bytes); hdr(h,d,tag); return h;
}
/* Reserve all trapping allocations before taking ownership. Bulk cleanup
 * runs the same release as normal destruction, even after a trap. */
KtSharedBox *kt_shared_reserve(KtCtx *c) {
    KtSharedBox *b = (KtSharedBox *)cell(c, sizeof *b, KT_D_STORAGE, 0);
    KtStorage *s = &b->storage;
    s->lease = NULL; s->data = NULL; s->bytes = s->capacity = s->epoch = 0;
    atomic_init(&s->borrows, 0);
    s->dtype = KT_DTYPE_BYTES; s->flags = KT_STORAGE_SHARED;
    b->owner = NULL;
    b->guard = kt_resource_reserve(c);
    return b;
}
void kt_shared_bind(KtCtx *c, KtSharedBox *b, KtSharedOwner *owner) {
    b->owner = owner;
    kt_resource_arm(c, b->guard, kt_shared_release, owner);
}
void kt_shared_retain(KtSharedOwner *owner) {
    atomic_fetch_add_explicit(&owner->refs, 1, memory_order_relaxed);
}
void kt_shared_release(void *p) {
    KtSharedOwner *owner = p;
    if (atomic_fetch_sub_explicit(&owner->refs, 1, memory_order_acq_rel) == 1)
        owner->destroy(owner);
}

KtHeader *kt_alloc(KtCtx *c,uint32_t d,uint16_t tag) {
    const KtTypeDesc *t=desc(c,d);
    if (t->scan_kind!=KT_SCAN_FIXED || t->bytes<sizeof(KtHeader) ||
        !t->align || t->align>64 || (t->align&(t->align-1)) ||
        t->nstrong>(t->bytes-sizeof(KtHeader))/sizeof(KtHeader *))
        kt_trap(c,KT_ERR_INVALID,0,"fixed descriptor");
    KtHeader *h=cell(c,t->bytes,d,tag);
    if (d==KT_D_CONS || d>=KT_D_BUILTIN_COUNT) ++c->slab->stats.adt_allocs;
    return h;
}
int kt_unique(const KtHeader *h) { return h && atomic_load_explicit(&h->rc,memory_order_relaxed)==1; }
int kt_ctx_owns_header(const KtCtx *c,const KtHeader *h) {
    if (!c || !h || !c->slab) return 0;
    uintptr_t a=(uintptr_t)h;
    if (a%64) return 0; /* every heap object starts 64 bytes past a 64-aligned block */
    const KtSlab *s=c->slab;
    const Block *b=NULL;
    for (const SlabPage *pg=s->pages;pg && !b;pg=pg->next) {
        uintptr_t base=(uintptr_t)pg+64, end=(uintptr_t)pg+pg->bytes;
        if (a<base+64 || a>=end) continue;
        const Block *first=(const Block *)base;
        size_t stride=64+first->size;
        if ((a-64-base)%stride) return 0;
        b=(const Block *)(a-64);
    }
    for (const Block *x=s->all;x && !b;x=x->next) if ((uintptr_t)x+64==a) b=x;
    if (!b || !b->live || b->token) return 0;
    return atomic_load_explicit(&h->rc,memory_order_relaxed)>0;
}
/* The host's open handles. A handle is the address of its object, so an
 * object returned twice gives one address twice, and at two types when it has
 * them: the `None` of Option[Int] and of Option[Fin[3]] is one static object.
 * So a slot stands for an (object, type tag) pair and counts the handles
 * issued for it. kt_handle_drop is not told a type, so an object keeps all
 * its slots until its last handle is dropped. */
struct KtHostHandle { const KtHeader *h; uint64_t type_tag; size_t n; };
static size_t host_handle_hash(const KtHeader *h) {
    uint64_t x=(uint64_t)(uintptr_t)h;
    x^=x>>30; x*=UINT64_C(0xbf58476d1ce4e5b9);
    x^=x>>27; x*=UINT64_C(0x94d049bb133111eb);
    x^=x>>31;
    return (size_t)x;
}
/* The first slot of h after prev (from the start if NULL), or NULL. */
static struct KtHostHandle *host_handle_next(const KtCtx *c,const KtHeader *h,const struct KtHostHandle *prev) {
    if (!h || !c->host_handles_cap) return NULL;
    size_t mask=c->host_handles_cap-1;
    size_t i=prev?(size_t)(prev-c->host_handles)+1:host_handle_hash(h);
    for (;;i++) {
        struct KtHostHandle *e=&c->host_handles[i&mask];
        if (!e->h) return NULL;
        if (e->h==h) return e;
    }
}
static void host_handle_grow(KtCtx *c) {
    size_t cap=c->host_handles_cap?(c->host_handles_cap<<1):16;
    if (cap<=c->host_handles_cap || cap>SIZE_MAX/sizeof(struct KtHostHandle))
        kt_trap(c,KT_ERR_OOM,0,"handle table");
    struct KtHostHandle *t=calloc(cap,sizeof *t);
    if (!t) kt_trap(c,KT_ERR_OOM,0,"handle table");
    size_t mask=cap-1;
    for (size_t i=0;i<c->host_handles_cap;i++) {
        struct KtHostHandle e=c->host_handles[i];
        if (!e.h) continue;
        size_t j=host_handle_hash(e.h)&mask;
        while (t[j].h) j=(j+1)&mask;
        t[j]=e;
    }
    free(c->host_handles);
    c->host_handles=t; c->host_handles_cap=cap;
}
static void host_handle_remove(KtCtx *c,size_t hole) {
    size_t mask=c->host_handles_cap-1;
    size_t cur=hole;
    for (;;) {
        cur=(cur+1)&mask;
        struct KtHostHandle *e=&c->host_handles[cur];
        if (!e->h) {
            c->host_handles[hole]=(struct KtHostHandle){0};
            --c->host_handles_len;
            return;
        }
        size_t home=host_handle_hash(e->h)&mask;
        if (((hole-home)&mask)<((cur-home)&mask)) {
            c->host_handles[hole]=*e;
            hole=cur;
        }
    }
}
void kt_handle_issue_typed(KtCtx *c,const KtHeader *h,uint64_t type_tag) {
    if (!c || !h) return;
    struct KtHostHandle *e=NULL;
    while ((e=host_handle_next(c,h,e))) {
        if (e->type_tag!=type_tag) continue;
        if (e->n==SIZE_MAX) kt_trap(c,KT_ERR_OVERFLOW,0,"handle count");
        ++e->n; return;
    }
    if ((c->host_handles_len+1)*2>c->host_handles_cap) host_handle_grow(c);
    size_t mask=c->host_handles_cap-1;
    size_t i=host_handle_hash(h)&mask;
    while (c->host_handles[i].h) i=(i+1)&mask;
    c->host_handles[i]=(struct KtHostHandle){h,type_tag,1};
    ++c->host_handles_len;
}
void kt_handle_issue(KtCtx *c,const KtHeader *h) { kt_handle_issue_typed(c,h,0); }
int kt_handle_valid(const KtCtx *c,const KtHeader *h) { return kt_handle_valid_typed(c,h,0); }
int kt_handle_valid_typed(const KtCtx *c,const KtHeader *h,uint64_t type_tag) {
    if (!c || c->poisoned) return 0;
    const struct KtHostHandle *e=NULL;
    while ((e=host_handle_next(c,h,e))) if (!type_tag || e->type_tag==type_tag) return 1;
    return 0;
}
void kt_handle_release(KtCtx *c,KtHeader *h) {
    struct KtHostHandle *e=NULL,*open=NULL;
    int last=1; /* this is the only open handle to h */
    while ((e=host_handle_next(c,h,e))) {
        if (!e->n) continue;
        if (open || e->n>1) last=0;
        open=e;
    }
    if (!open) kt_trap(c,KT_ERR_INVALID,0,"invalid handle: not a live object of this context");
    int needs_drop=atomic_load_explicit(&h->rc,memory_order_relaxed)!=0;
    --open->n;
    if (last)
        while ((e=host_handle_next(c,h,NULL))) host_handle_remove(c,(size_t)(e-c->host_handles));
    if (needs_drop) kt_drop(c,h);
}
static void handle_drop_entry(KtCtx *c,void *arg) {
    kt_handle_release(c,(KtHeader *)arg);
}
int32_t kt_handle_drop(KtCtx *c,KtOpaqueHandle *h) {
    if (!c) return K_TRAP;
    if (!owner(c)) { tl_foreign_ctx=c; return K_TRAP; }
    if (!h) return (c->poisoned || c->status!=K_OK) ? K_TRAP : K_OK;
    return kt_ctx_run(c,handle_drop_entry,(void *)h);
}
void kt_retain(KtCtx *c,KtHeader *h) {
    if (!h) return;
    int64_t r=atomic_load_explicit(&h->rc,memory_order_relaxed);
    if (r>0) {
        if (r==INT64_MAX) kt_trap(c,KT_ERR_OVERFLOW,0,"reference count");
        atomic_store_explicit(&h->rc,r+1,memory_order_relaxed);
    } else if (r<0) {
        /* CAS, rather than unconditional fetch_sub, checks overflow even
           with concurrent shared retains. */
        do { if (r==INT64_MIN) kt_trap(c,KT_ERR_OVERFLOW,0,"reference count"); }
        while (!atomic_compare_exchange_weak_explicit(&h->rc,&r,r-1,
                    memory_order_relaxed,memory_order_relaxed));
    }
}
static int release(KtHeader *h) {
    if (!h) return 0;
    int64_t r=atomic_load_explicit(&h->rc,memory_order_relaxed);
    if (r>0) {
        if (r==1) return 1;
        atomic_store_explicit(&h->rc,r-1,memory_order_relaxed);
        return 0;
    }
    if (r<0) return atomic_fetch_add_explicit(&h->rc,1,memory_order_acq_rel)==-1;
    return 0;
}
void kt_value_retain(KtCtx *c,KtValue v) { if (v.tag==KT_REF) kt_retain(c,v.u.p); }
void kt_value_drop(KtCtx *c,KtValue v) { if (v.tag==KT_REF) kt_drop(c,v.u.p); }
static uint64_t raw_value(KtValue v) {
    uint64_t raw;
    memcpy(&raw,&v.u,sizeof raw);
    return raw;
}
static KtValue unpack_value(uint8_t kind,uint64_t raw) {
    KtValue v={.tag=kind};
    switch (kind) {
    case KT_UNIT: case KT_INT: memcpy(&v.u.i,&raw,sizeof raw); break;
    case KT_FLOAT: memcpy(&v.u.f,&raw,sizeof raw); break;
    case KT_REF: memcpy(&v.u.p,&raw,sizeof raw); break;
    }
    return v;
}
static int entry_live(const Entry *e) { return (e->hash_and_live&ENTRY_LIVE)!=0; }
static uint64_t entry_hash(const Entry *e) { return e->hash_and_live&ENTRY_HASH_MASK; }
static KtValue entry_key(const Page *p,const Entry *e) { return unpack_value(p->key_kind,e->key_raw); }
static KtValue entry_value(const Page *p,const Entry *e) { return unpack_value(p->val_kind,e->val_raw); }
static Entry *entries(Page *p) { return (Entry *)(p+1); }
static const Entry *centries(const Page *p) { return (const Entry *)(p+1); }
static uint32_t *indices(Page *p) { return (uint32_t *)(entries(p)+p->entry_cap); }
static const uint32_t *cindices(const Page *p) { return (const uint32_t *)(centries(p)+p->entry_cap); }
static int numeric(const Node *n) { return n->kind==KT_KEY_INT || n->kind==KT_KEY_FLOAT; }
static int prefix_kind(const Node *n) { return n->kind==KT_KEY_STRING || n->kind==KT_KEY_BYTES; }
static unsigned nkeys(const Node *n) { return n->height && n->count?n->count-1:n->count; }
static Node **children(Node *n) { return (Node **)(n+1); }
static KtValue *values(Node *n) { return (KtValue *)(n+1); }
static void *keycol(Node *n) {
    return (unsigned char *)(n+1)+n->cap*(n->height?sizeof(Node *):sizeof(KtValue));
}
static uint64_t *heads(Node *n) {
    return (uint64_t *)((unsigned char *)keycol(n)+n->cap*(numeric(n)?sizeof(uint64_t):sizeof(KtValue)));
}
static KtValue key_at(const Node *n,unsigned i) {
    void *p=keycol((Node *)n);
    if (!numeric(n)) return ((KtValue *)p)[i];
    uint64_t u=((uint64_t *)p)[i];
    KtValue v={0}; v.tag=n->kind==KT_KEY_INT?KT_INT:KT_FLOAT;
    if (v.tag==KT_INT) { u^=UINT64_C(1)<<63; memcpy(&v.u.i,&u,8); } else memcpy(&v.u.f,&u,8);
    return v;
}
static void key_set(Node *n,unsigned i,KtValue v) {
    if (numeric(n)) {
        uint64_t u; if (v.tag==KT_INT) u=(uint64_t)v.u.i^(UINT64_C(1)<<63); else memcpy(&u,&v.u.f,8);
        ((uint64_t *)keycol(n))[i]=u;
    } else ((KtValue *)keycol(n))[i]=v;
}
typedef void (*Visit)(KtCtx *,KtHeader *,void *);
static void visit_val(KtCtx *c,KtValue v,Visit f,void *arg) { if (v.tag==KT_REF) f(c,v.u.p,arg); }
static void scan(KtCtx *c,KtHeader *h,Visit f,void *a) {
    const KtTypeDesc *d=desc(c,h->desc_id);
    switch (d->scan_kind) {
    case KT_SCAN_FIXED:
        for (uint32_t i=0;i<d->nstrong;i++) {
            KtHeader *p;
            memcpy(&p,(unsigned char *)h+sizeof *h+i*sizeof p,sizeof p);
            f(c,p,a);
        } break;
    case KT_SCAN_STORAGE: {
        KtStorage *s=(KtStorage *)h;
        f(c,(KtHeader *)s->lease,a);
        if (s->dtype==KT_DTYPE_VAL && s->data) {
            size_t n=(size_t)(s->bytes/sizeof(KtValue));
            KtValue *elems=(KtValue *)s->data;
            for (size_t i=0;i<n;i++) visit_val(c,elems[i],f,a);
        }
        break;
    }
    case KT_SCAN_DICT: {
        KtDict *dict=(KtDict *)h;
        f(c,&dict->page->h,a); f(c,(KtHeader *)&dict->ord->h,a); break;
    }
    case KT_SCAN_PAGE: {
        Page *p=(Page *)h;
        for (uint32_t i=0;i<p->used;i++) if (entry_live(&entries(p)[i])) {
            visit_val(c,entry_key(p,&entries(p)[i]),f,a);
            visit_val(c,entry_value(p,&entries(p)[i]),f,a);
        }
        break;
    }
    case KT_SCAN_SORTED: {
        KtSortedDict *sdict=(KtSortedDict *)h;
        f(c,&sdict->node->h,a); f(c,(KtHeader *)&sdict->ord->h,a); break;
    }
    case KT_SCAN_ORD: f(c,((KtOrd *)h)->data_owner,a); break;
    case KT_SCAN_NODE: {
        Node *n=(Node *)h;
        for (unsigned i=0;i<nkeys(n);i++) visit_val(c,key_at(n,i),f,a);
        for (unsigned i=0;i<n->count;i++)
            if (n->height) f(c,(KtHeader *)children(n)[i],a); else visit_val(c,values(n)[i],f,a);
        break;
    }
    case KT_SCAN_LEASE: f(c,((KtLease *)h)->producer,a); break;
    case KT_SCAN_TENSOR: {
        KtTensor *t=(KtTensor *)h; f(c,(KtHeader *)t->storage,a); f(c,(KtHeader *)t->shape,a); break;
    }
    case KT_SCAN_SHAPE: break;
    /* Payload values are opaque here: a frame's drop_fn releases them. */
    case KT_SCAN_CONT: { KtContFrame *fr=((KtCont *)h)->frames; f(c,fr?&fr->hdr:NULL,a); break; }
    case KT_SCAN_CONT_FRAME: { KtContFrame *fr=((KtContFrame *)h)->next; f(c,fr?&fr->hdr:NULL,a); break; }
    case KT_SCAN_DEV_HANDLE: break;
    case KT_SCAN_FOREIGN: break;
    default: kt_trap(c,KT_ERR_INVALID,0,"scanner");
    }
}
static void enqueue(Block **work,KtHeader *h) {
    Block *b=block(h); b->link=*work; *work=b;
}
static void drop_visit(KtCtx *c,KtHeader *h,void *a) {
    (void)c; if (release(h)) enqueue(a,h);
}
static int cont_park_or_unlink(KtCtx *,KtCont *);
static void destroy(KtCtx *c,Block *work) {
    while (work) {
        Block *b=work; work=b->link;
        KtHeader *h=(KtHeader *)((unsigned char *)b+64);
        if (h->desc_id==KT_D_CONT) {
            if (cont_park_or_unlink(c,(KtCont *)h)) continue;
            free(((KtCont *)h)->caps);
            ((KtCont *)h)->caps=NULL; ((KtCont *)h)->caps_len=0;
        }
        if (h->desc_id==KT_D_CONT_FRAME) {
            KtContFrame *fr=(KtContFrame *)h; KtDropFrameFn drop_fn=fr->drop_fn;
            fr->drop_fn=NULL;
            if (drop_fn) drop_fn(c,fr); /* may drop further objects (own worklist) */
        }
        if (h->desc_id==KT_D_DEV_HANDLE) {
            KtDevBox *db=(KtDevBox *)h; KtDevDropFn drop_fn=db->drop_fn; void *pl=db->payload;
            db->drop_fn=NULL; db->payload=NULL;
            if (drop_fn && pl) drop_fn(c,pl);
        }
        /* A live foreign handle's C drop function runs exactly once: the
         * table entry is removed (and its trap resource disarmed) first. */
        if (h->desc_id==KT_D_FOREIGN && c->ffi_release_fn) c->ffi_release_fn(c,h);
        scan(c,h,drop_visit,&work);
        /* Inline data is freed with its header; outline data detaches & drops its atomic ref;
         * other external data belongs to its owner. */
        if (h->desc_id==KT_D_STORAGE && (((KtStorage *)h)->flags & KT_STORAGE_SHARED)) {
            KtSharedBox *box = (KtSharedBox *)h;
            kt_resource_disarm(c, box->guard);
            if (box->owner) kt_shared_release(box->owner);
        }
        if (h->desc_id==KT_D_STORAGE) outline_detach_release(c,(KtStorage *)h);
        if (h->desc_id==KT_D_CONT_FRAME) frame_mem_free(c,h); else mem_free(c,h);
    }
}
void kt_drop_slow(KtCtx *c,KtHeader *h) { Block *w=NULL; enqueue(&w,h); destroy(c,w); }
void kt_drop(KtCtx *c,KtHeader *h) { if (release(h)) kt_drop_slow(c,h); }
/* Marking flips rc > 0 to -rc and queues the node; a node already shared
 * (rc < 0) or immortal (rc == 0) is neither flipped nor walked again. The
 * worklist threads through the nodes' own block links (no allocation). */
static void shared_visit(KtCtx *c,KtHeader *h,void *a) {
    (void)c; if (!h) return;
    int64_t r=atomic_load_explicit(&h->rc,memory_order_relaxed);
    if (r>0) { atomic_store_explicit(&h->rc,-r,memory_order_relaxed); enqueue(a,h); }
}
int kt_header_mark_shared(KtCtx *c,KtHeader *h) {
    Block *w=NULL; int ok=1; shared_visit(c,h,&w);
    while (w) {
        Block *b=w; w=b->link;
        KtHeader *x=(KtHeader *)((unsigned char *)b+64);
        if (x->desc_id==KT_D_CONT || x->desc_id==KT_D_CONT_FRAME || x->desc_id==KT_D_DEV_HANDLE || x->desc_id==KT_D_FOREIGN) ok=0;
        scan(c,x,shared_visit,&w);
    }
    /* Publication itself must be a release; this orders the rc flips before
     * it even for a publisher that forgets (no cost on the common path). */
    atomic_thread_fence(memory_order_release);
    return ok;
}
void kt_mark_shared(KtCtx *c,KtHeader *h) { (void)kt_header_mark_shared(c,h); }
int kt_value_mark_shared(KtCtx *c,KtValue v) {
    return v.tag==KT_REF ? kt_header_mark_shared(c,v.u.p) : 1;
}
KtHeader *kt_drop_reuse(KtCtx *c,KtHeader *h) {
    if (!kt_unique(h) || desc(c,h->desc_id)->scan_kind!=KT_SCAN_FIXED) {
        kt_drop(c,h); return NULL;
    }
    Block *w=NULL; scan(c,h,drop_visit,&w); destroy(c,w);
    block(h)->token=1; atomic_store_explicit(&h->rc,0,memory_order_relaxed); return h;
}
KtHeader *kt_alloc_reuse(KtCtx *c,KtHeader *h,uint32_t d,uint16_t tag) {
    if (!h) return kt_alloc(c,d,tag);
    const KtTypeDesc *t=desc(c,d),*old=desc(c,h->desc_id);
    if (!block(h)->token || t->scan_kind!=KT_SCAN_FIXED ||
        t->bytes!=old->bytes || t->align!=old->align ||
        t->nstrong>(t->bytes-sizeof(KtHeader))/sizeof(KtHeader *))
        kt_trap(c,KT_ERR_INVALID,0,"reuse class");
    block(h)->token=0; ++c->slab->stats.reuses;
    if (d==KT_D_CONS || d>=KT_D_BUILTIN_COUNT) ++c->slab->stats.adt_reuses;
    hdr(h,d,tag); return h;
}
void kt_free_token(KtCtx *c,KtHeader *h) {
    if (h) { if (!block(h)->token) kt_trap(c,KT_ERR_INVALID,0,"not a token"); mem_free(c,h); }
}
KtCons *kt_cons(KtCtx *c,KtHeader *tail,int64_t head) {
    KtCons *p=(KtCons *)kt_alloc(c,KT_D_CONS,0); p->tail=tail; p->head=head; return p;
}
KtForeign *kt_foreign_box_new(KtCtx *c,uint32_t type_tag) {
    if (!type_tag) kt_trap(c,KT_ERR_INVALID,0,"foreign type tag");
    KtForeign *f=(KtForeign *)cell(c,sizeof(KtForeign),KT_D_FOREIGN,0);
    f->id=0; f->type_tag=type_tag; f->reserved=0;
    return f;
}
KtDevBox *kt_dev_box_new(KtCtx *c,void *payload,KtDevDropFn drop_fn,int64_t sess_id) {
    KtDevBox *db=(KtDevBox *)cell(c,sizeof(KtDevBox),KT_D_DEV_HANDLE,0);
    db->payload=payload; db->drop_fn=drop_fn; db->sess_id=sess_id;
    return db;
}
static int utf8(const unsigned char *p,size_t n) {
    for (size_t i=0;i<n;) {
        unsigned u=p[i++], m=0,lo=0x80,hi=0xbf;
        if (u<128) continue;
        if (u>=0xc2 && u<=0xdf) m=1;
        else if (u>=0xe0 && u<=0xef) { m=2; if (u==0xe0) lo=0xa0; if (u==0xed) hi=0x9f; }
        else if (u>=0xf0 && u<=0xf4) { m=3; if (u==0xf0) lo=0x90; if (u==0xf4) hi=0x8f; }
        else return 0;
        if (n-i<m || p[i]<lo || p[i]>hi) return 0;
        ++i; while (--m) { if ((p[i++]&0xc0)!=0x80) return 0; }
    } return 1;
}
size_t kt_dtype_size(uint16_t dtype) {
    switch (dtype) {
    case KT_DTYPE_F64: return sizeof(double);
    case KT_DTYPE_STRING: return 1u;
    case KT_DTYPE_BYTES: return 1u;
    case KT_DTYPE_I64: return sizeof(int64_t);
    case KT_DTYPE_VAL: return sizeof(KtValue);
    case KT_DTYPE_F32: return sizeof(float);
    case KT_DTYPE_BF16: return sizeof(uint16_t);
    case KT_DTYPE_F16: return sizeof(uint16_t);
    case KT_DTYPE_I32: return sizeof(int32_t);
    case KT_DTYPE_BOOL: return sizeof(uint8_t);
    default: return 0u;
    }
}
static void storage_copy_payload(uint16_t dtype, void *dst, const void *src, size_t bytes) {
    if (!bytes) return;
    if (!src) { memset(dst, 0, bytes); return; }
    if (dtype == KT_DTYPE_BOOL) {
        unsigned char *p = dst; const unsigned char *q = src;
        for (size_t i = 0; i < bytes; i++) p[i] = q[i] ? 1u : 0u;
    } else {
        memcpy(dst, src, bytes);
    }
}
KtStorage *kt_storage_new(KtCtx *c,uint16_t dtype,const void *src,size_t bytes) {
    size_t elem = kt_dtype_size(dtype);
    if (!elem || dtype==KT_DTYPE_VAL || (bytes && !src) || (bytes%elem)!=0 ||
        (dtype==KT_DTYPE_STRING && !utf8(src,bytes)))
        kt_trap(c,KT_ERR_INVALID,0,"storage");
    size_t extra=dtype==KT_DTYPE_STRING?1:0;
    KtStorage *s=(KtStorage *)cell(c,sum(c,sizeof *s,sum(c,bytes,extra)),KT_D_STORAGE,0);
    s->lease=NULL; s->bytes=s->capacity=bytes; s->epoch=0;
    atomic_store_explicit(&s->borrows,0,memory_order_relaxed);
    s->dtype=dtype; s->flags=KT_STORAGE_INLINE; s->data=(unsigned char *)s+sizeof *s;
    storage_copy_payload(dtype,s->data,src,bytes);
    if (dtype==KT_DTYPE_STRING) ((char *)s->data)[bytes]='\0';
    return s;
}
KtStorage *kt_storage_new_outline(KtCtx *c,uint16_t dtype,const void *src,size_t bytes) {
    size_t elem = kt_dtype_size(dtype);
    if (!elem || dtype==KT_DTYPE_VAL || dtype==KT_DTYPE_STRING || (bytes%elem)!=0)
        kt_trap(c,KT_ERR_INVALID,0,"outline storage");
    if (bytes > SIZE_MAX - 128u) kt_trap(c,KT_ERR_OVERFLOW,0,"size overflow");
    size_t padded = (bytes == 0u) ? 64u : ((bytes + 63u) & ~(size_t)63u);
    size_t total = 64u + padded;
    KtStorage *s=(KtStorage *)cell(c,sizeof *s,KT_D_STORAGE,0);
    s->lease=NULL; s->data=NULL; s->bytes=0; s->capacity=0; s->epoch=0;
    atomic_store_explicit(&s->borrows,0,memory_order_relaxed);
    s->dtype=dtype; s->flags=0;
    mem_admit(c,padded);
    KtOutlineBuf *ob=aligned_alloc(64,total);
    if (!ob) kt_trap(c,KT_ERR_OOM,0,"outline allocation failure");
    ob->prev=NULL; ob->next=c->slab->outlines;
    if (c->slab->outlines) c->slab->outlines->prev=ob;
    c->slab->outlines=ob;
    ob->alloc_bytes=padded;
    atomic_init(&ob->rc,1u);
    ob->attached=1u;
    c->slab->live_bytes+=padded;
    c->slab->stats.live_bytes=(uint64_t)c->slab->live_bytes;
    ++c->slab->stats.system_allocations;
    void *payload=(unsigned char *)ob+64;
    s->data=payload; s->bytes=bytes; s->capacity=bytes; s->flags=KT_STORAGE_OUTLINE;
    storage_copy_payload(dtype,payload,src,bytes);
    return s;
}
#define KT_STORAGE_INLINE_THRESHOLD 4096u
KtStorage *kt_storage_new_tensor(KtCtx *c,uint16_t dtype,const void *src,size_t bytes) {
    size_t elem = kt_dtype_size(dtype);
    if (!elem || dtype==KT_DTYPE_VAL || dtype==KT_DTYPE_STRING || (bytes%elem)!=0)
        kt_trap(c,KT_ERR_INVALID,0,"tensor storage");
    if (bytes > KT_STORAGE_INLINE_THRESHOLD)
        return kt_storage_new_outline(c,dtype,src,bytes);
    KtStorage *s=(KtStorage *)cell(c,sum(c,sizeof *s,bytes),KT_D_STORAGE,0);
    s->lease=NULL; s->bytes=s->capacity=bytes; s->epoch=0;
    atomic_store_explicit(&s->borrows,0,memory_order_relaxed);
    s->dtype=dtype; s->flags=KT_STORAGE_INLINE; s->data=(unsigned char *)s+sizeof *s;
    storage_copy_payload(dtype,s->data,src,bytes);
    return s;
}
void *kt_storage_outline_retain(const KtStorage *s) {
    if (!s || !(s->flags & KT_STORAGE_OUTLINE) || !s->data) return NULL;
    KtOutlineBuf *ob = outline_from_data(s->data);
    uint32_t r = atomic_load_explicit(&ob->rc, memory_order_relaxed);
    do {
        if (r == 0u || r == UINT32_MAX) return NULL;
    } while (!atomic_compare_exchange_weak_explicit(&ob->rc, &r, r + 1u,
                memory_order_acq_rel, memory_order_relaxed));
    return ob;
}
void kt_storage_outline_release(void *handle) {
    if (!handle) return;
    KtOutlineBuf *ob = (KtOutlineBuf *)handle;
    if (atomic_fetch_sub_explicit(&ob->rc, 1u, memory_order_acq_rel) == 1u) {
        free(ob);
    }
}
void kt_stats_record_reuse(KtCtx *c) {
    if (c && c->slab) ++c->slab->stats.reuses;
}
const double *kt_array_f64(const KtStorage *s,size_t *n) {
    if (s->dtype!=KT_DTYPE_F64 || s->bytes%8) return NULL;
    if (n) *n=s->bytes/8;
    return s->data;
}
void kt_ctx_set_storage_reuse(KtCtx *c,int enabled) {
    if (!c || !owner(c) || c->poisoned) return;
    c->storage_reuse_off=enabled?0:1;
}
/* Structural check only: may this storage be updated in place? Never while
 * it is shared (rc < 0, so not unique), borrowed, or externally shared via
 * an outline export handle or non-exclusive/released lease. */
int kt_storage_donatable(const KtStorage *s) {
    if (!s || !kt_unique(&s->h) || atomic_load_explicit(&s->borrows,memory_order_acquire)) return 0;
    if (s->flags&KT_STORAGE_INLINE) return 1;
    if (s->flags&KT_STORAGE_OUTLINE) {
        if (!s->data) return 0;
        const KtOutlineBuf *ob = outline_from_data(s->data);
        return atomic_load_explicit(&ob->rc, memory_order_acquire) == 1u;
    }
    return s->lease && kt_unique(&s->lease->h) &&
           !atomic_load_explicit(&s->lease->released,memory_order_acquire) &&
           !s->lease->fence && s->lease->epoch==s->epoch &&
           (s->lease->flags&KT_LEASE_EXCLUSIVE) &&
           !(s->lease->flags&KT_LEASE_IMMUTABLE);
}
void kt_storage_borrow(KtStorage *s) {
    if (s) atomic_fetch_add_explicit(&s->borrows,1u,memory_order_acq_rel);
}
void kt_storage_unborrow(KtStorage *s) {
    if (!s) return;
    uint32_t b=atomic_load_explicit(&s->borrows,memory_order_relaxed);
    do { if (!b) return; }
    while (!atomic_compare_exchange_weak_explicit(&s->borrows,&b,b-1u,
                memory_order_acq_rel,memory_order_relaxed));
}
uint32_t kt_storage_borrow_count(const KtStorage *s) {
    return s ? atomic_load_explicit(&s->borrows,memory_order_acquire) : 0u;
}
/* Update policy: donate in place unless this context runs `--no-reuse`. */
static int donate(const KtCtx *c,const KtStorage *s) {
    return !c->storage_reuse_off && kt_storage_donatable(s);
}
KtShape *kt_shape_new(KtCtx *c,uint32_t n,const int64_t *dims,const int64_t *strides) {
    KtShape *s=(KtShape *)cell(c,sum(c,sizeof *s,mul(c,n,16)),KT_D_SHAPE,0);
    s->ndim=n; s->reserved=0;
    for (uint32_t i=0;i<n;i++) {
        if (dims[i]<0) kt_trap(c,KT_ERR_INVALID,0,"negative dimension");
        s->dims_strides[i]=dims[i]; s->dims_strides[(size_t)n+(size_t)i]=strides[i];
    } return s;
}
typedef struct { uint64_t abs_stride, dim; } KtStrideDim;
static int tensor_layout_injective(uint32_t ndim, const int64_t *dims, const int64_t *strides, int empty) {
    if (empty) return 1;
    KtStrideDim stack_buf[64];
    KtStrideDim *items = stack_buf;
    uint32_t count = 0;
    for (uint32_t i = 0; i < ndim; i++) {
        if (dims[i] > 1) {
            if (strides[i] == 0) return 0;
            ++count;
        }
    }
    if (count == 0) return 1;
    if (count > 64u) {
        items = malloc((size_t)count * sizeof *items);
        if (!items) return 0; /* conservative if OOM */
    }
    uint32_t idx = 0;
    for (uint32_t i = 0; i < ndim; i++) {
        if (dims[i] > 1) {
            int64_t st = strides[i];
            uint64_t mag = st < 0 ? (uint64_t)0 - (uint64_t)st : (uint64_t)st;
            items[idx].abs_stride = mag;
            items[idx].dim = (uint64_t)dims[i];
            ++idx;
        }
    }
    /* Insertion sort ascending by abs_stride */
    for (uint32_t i = 1; i < count; i++) {
        KtStrideDim key = items[i];
        uint32_t j = i;
        while (j > 0 && items[j - 1].abs_stride > key.abs_stride) {
            items[j] = items[j - 1];
            --j;
        }
        items[j] = key;
    }
    int ok = 1;
    uint64_t max_span = 0;
    for (uint32_t k = 0; k < count; k++) {
        /* Exact non-overlap: abs(stride_k) >= 1 + sum_{j<k} (dim_j - 1) * abs(stride_j) */
        if (items[k].abs_stride <= max_span) { ok = 0; break; }
        uint64_t dm1 = items[k].dim - 1u;
        if (dm1 && items[k].abs_stride > UINT64_MAX / dm1) { ok = 0; break; }
        uint64_t term = dm1 * items[k].abs_stride;
        if (max_span > UINT64_MAX - term) { ok = 0; break; }
        max_span += term;
    }
    if (items != stack_buf) free(items);
    return ok;
}
static int tensor_layout_canonical(uint32_t ndim, const int64_t *dims, const int64_t *strides,
                                   uint64_t offset, uint64_t elem, uint64_t storage_bytes) {
    if (offset != 0u) return 0;
    uint64_t expected_stride = 1u;
    uint64_t numel = 1u;
    for (uint32_t k = ndim; k > 0; k--) {
        uint32_t i = k - 1u;
        int64_t di = dims[i];
        int64_t si = strides[i];
        if (si < 0 || (uint64_t)si != expected_stride) return 0;
        if (di == 0) {
            numel = 0u;
            expected_stride = 0u;
        } else {
            uint64_t ud = (uint64_t)di;
            if (numel > UINT64_MAX / ud || expected_stride > UINT64_MAX / ud) return 0;
            numel *= ud;
            expected_stride *= ud;
        }
    }
    if (numel > UINT64_MAX / elem) return 0;
    return numel * elem == storage_bytes;
}
KtTensor *kt_tensor_new(KtCtx *c,KtStorage *s,KtShape *shape,uint64_t offset) {
    if (!s || !shape) kt_trap(c,KT_ERR_INVALID,0,"tensor null");
    size_t elem_sz = kt_dtype_size(s->dtype);
    if (!elem_sz) kt_trap(c,KT_ERR_INVALID,0,"tensor dtype");
    uint64_t elem = (uint64_t)elem_sz, lo=0, hi=0;
    uint32_t ndim = shape->ndim;
    const int64_t *dims = shape->dims_strides;
    const int64_t *strides = shape->dims_strides + (size_t)ndim;
    int empty=0;
    for (uint32_t i=0;i<ndim;i++) {
        if (dims[i]<0) kt_trap(c,KT_ERR_INVALID,0,"negative dimension");
        if (!dims[i]) empty=1;
    }
    for (uint32_t i=0;i<ndim && !empty;i++) {
        int64_t stride=strides[i];
        uint64_t mag=stride<0?0-(uint64_t)stride:(uint64_t)stride;
        uint64_t d=(uint64_t)dims[i]-1;
        uint64_t extent=mul(c,mul(c,mag,d),elem);
        if (stride<0) lo=sum(c,lo,extent); else hi=sum(c,hi,extent);
    }
    if (offset%elem || offset>s->bytes || (!empty && (!s->data || lo>offset || hi>s->bytes-offset ||
        elem>s->bytes-offset-hi))) kt_trap(c,KT_ERR_INVALID,0,"tensor extent");
    uint32_t flags = 0;
    if (tensor_layout_injective(ndim, dims, strides, empty)) flags |= KT_TENSOR_INJECTIVE;
    if (tensor_layout_canonical(ndim, dims, strides, offset, elem, s->bytes)) flags |= KT_TENSOR_CANONICAL;
    KtTensor *t=(KtTensor *)cell(c,sizeof *t,KT_D_TENSOR,0);
    t->storage=s; t->shape=shape; t->byte_offset=offset; t->ndim=ndim; t->flags=flags; return t;
}

void kt_rng_seed(KtCtx *c,uint64_t seed) {
    memset(c->rng,0,sizeof c->rng); c->rng[0]=seed;
}
uint64_t kt_rng_next(KtCtx *c) {
    uint64_t z=(c->rng[0]+=UINT64_C(0x9e3779b97f4a7c15));
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    return z^(z>>31);
}
uint64_t kt_float_canonical(double f) {
    uint64_t u; memcpy(&u,&f,8);
    if ((u<<1)==0) return 0;
    if ((u&UINT64_C(0x7fffffffffffffff))>UINT64_C(0x7ff0000000000000)) return UINT64_C(0x7ff8000000000000);
    return u;
}
uint64_t kt_float_order(double f) {
    uint64_t u=kt_float_canonical(f); return u^((0ULL-(u>>63))|(1ULL<<63));
}
static uint64_t rot(uint64_t a,unsigned n) { return (a<<n)|(a>>(64-n)); }
static void sipround(uint64_t v[4]) {
    v[0]+=v[1]; v[1]=rot(v[1],13)^v[0]; v[0]=rot(v[0],32);
    v[2]+=v[3]; v[3]=rot(v[3],16)^v[2];
    v[0]+=v[3]; v[3]=rot(v[3],21)^v[0];
    v[2]+=v[1]; v[1]=rot(v[1],17)^v[2]; v[2]=rot(v[2],32);
}
uint64_t kt_siphash13(const uint64_t key[2],const void *data,size_t n) {
    const unsigned char *p=data;
    uint64_t v[4]={key[0]^UINT64_C(0x736f6d6570736575),key[1]^UINT64_C(0x646f72616e646f6d),
                   key[0]^UINT64_C(0x6c7967656e657261),key[1]^UINT64_C(0x7465646279746573)};
    size_t i=0; uint64_t m;
    while (n-i>=8) {
        m=0; for (unsigned j=0;j<8;j++) m|=(uint64_t)p[i+j]<<(8*j);
        i+=8; v[3]^=m; sipround(v); v[0]^=m;
    }
    m=(uint64_t)n<<56; for (unsigned j=0;i<n;i++,j++) m|=(uint64_t)p[i]<<(8*j);
    v[3]^=m; sipround(v); v[0]^=m; v[2]^=0xff;
    sipround(v); sipround(v); sipround(v); return v[0]^v[1]^v[2]^v[3];
}
static int ucmp(uint64_t a,uint64_t b) { return (a>b)-(a<b); }
static const KtStorage *str(KtValue v) { return (const KtStorage *)v.u.p; }
static int bytecmp(KtValue a,KtValue b) {
    const KtStorage *x=str(a),*y=str(b); size_t n=x->bytes<y->bytes?x->bytes:y->bytes;
    int r=memcmp(x->data,y->data,n); return r?r:ucmp(x->bytes,y->bytes);
}
static int cmp(const KtOrd *o,KtValue a,KtValue b) {
    switch (o->kind) {
    case KT_KEY_INT: return (a.u.i>b.u.i)-(a.u.i<b.u.i);
    case KT_KEY_FLOAT: return ucmp(kt_float_order(a.u.f),kt_float_order(b.u.f));
    case KT_KEY_STRING: case KT_KEY_BYTES: return bytecmp(a,b);
    case KT_KEY_GENERIC: return o->cmp(a,b,o->data);
    } return 0;
}
static uint64_t hash(const KtCtx *c,const KtOrd *o,KtValue v) {
    uint64_t u;
    switch (o->kind) {
    case KT_KEY_INT: u=(uint64_t)v.u.i; break;
    case KT_KEY_FLOAT: u=kt_float_canonical(v.u.f); break;
    case KT_KEY_STRING: case KT_KEY_BYTES: return kt_siphash13(c->sip_key,str(v)->data,str(v)->bytes);
    case KT_KEY_GENERIC: return o->hash(c->sip_key,v,o->data);
    default: u=0; break;
    }
    unsigned char buf[8]; for (unsigned j=0;j<8;j++) buf[j]=(unsigned char)(u>>(8*j));
    return kt_siphash13(c->sip_key,buf,8);
}

#define EMPTY UINT32_MAX
#define DELETED (UINT32_MAX-1)
KtOrd *kt_ord_new(KtCtx *c,KtKeyKind kind,KtCompare compare,KtHash h,
                  const void *data,KtHeader *data_owner) {
    if ((unsigned)kind>KT_KEY_GENERIC || (kind==KT_KEY_GENERIC && !compare))
        kt_trap(c,KT_ERR_INVALID,0,"Ord kind");
    KtOrd *o=(KtOrd *)cell(c,sizeof *o,KT_D_ORD,0);
    o->kind=kind; o->cmp=compare; o->hash=h; o->data=data; o->data_owner=data_owner;
    kt_retain(c,data_owner);
    return o;
}
static int ordered(const KtOrd *o) { return o->kind==KT_KEY_GENERIC && !o->hash; }
static Page *page_new(KtCtx *c,uint32_t ec,uint32_t ic,uint8_t key_kind,uint8_t val_kind) {
    Page *p=(Page *)cell(c,sum(c,sizeof(Page),sum(c,mul(c,ec,sizeof(Entry)),mul(c,ic,4))),KT_D_PAGE,0);
    p->live=p->used=p->occupied=0; p->entry_cap=ec; p->index_cap=ic;
    p->key_kind=key_kind; p->val_kind=val_kind;
    for (uint32_t i=0;i<ic;i++) indices(p)[i]=EMPTY;
    return p;
}
typedef struct { uint32_t id,slot; } Probe;
static const Entry *page_entry(const Page *p,uint32_t id) { return &centries(p)[id]; }
static Probe probe(const Page *p,const KtOrd *o,KtValue key,uint64_t h) {
    const uint32_t *idx=cindices(p);
    if (ordered(o)) {
        uint32_t lo=0,hi=p->live;
        while (lo<hi) {
            uint32_t m=lo+(hi-lo)/2;
            if (cmp(o,entry_key(p,page_entry(p,idx[m])),key)<0) lo=m+1; else hi=m;
        }
        if (lo<p->live && !cmp(o,entry_key(p,page_entry(p,idx[lo])),key)) return (Probe){idx[lo],lo};
        return (Probe){EMPTY,lo};
    }
    uint32_t mask=p->index_cap-1,slot=(uint32_t)h&mask,tomb=EMPTY;
    for (;;) {
        uint32_t id=idx[slot];
        if (id==EMPTY) return (Probe){EMPTY,tomb==EMPTY?slot:tomb};
        if (id==DELETED) { if (tomb==EMPTY) tomb=slot; }
        else {
            const Entry *e=page_entry(p,id);
            if (entry_hash(e)==h && !cmp(o,entry_key(p,e),key)) return (Probe){id,slot};
        }
        slot=(slot+1)&mask;
    }
}
static void page_append(Page *p,const KtOrd *o,Probe q,Entry e) {
    uint32_t *idx=indices(p),id=p->used++;
    entries(p)[id]=e;
    if (ordered(o)) {
        memmove(idx+q.slot+1,idx+q.slot,(p->live-q.slot)*sizeof *idx);
        ++p->occupied;
    } else if (idx[q.slot]==EMPTY) ++p->occupied;
    idx[q.slot]=id; ++p->live;
}
static void page_replace(KtCtx *c,Page *p,uint32_t id,KtValue k,KtValue v) {
    Entry *e=&entries(p)[id]; kt_value_drop(c,k); kt_value_drop(c,entry_value(p,e));
    e->val_raw=raw_value(v);
}
static void page_erase(KtCtx *c,Page *p,const KtOrd *o,Probe q) {
    Entry *e=&entries(p)[q.id]; kt_value_drop(c,entry_key(p,e)); kt_value_drop(c,entry_value(p,e));
    e->hash_and_live=0; --p->live;
    uint32_t *idx=indices(p);
    if (ordered(o)) {
        memmove(idx+q.slot,idx+q.slot+1,(p->live-q.slot)*sizeof *idx);
        --p->occupied;
    } else idx[q.slot]=DELETED;
}
static Page *page_clone(KtCtx *c,Page *p) {
    Page *q=page_new(c,p->entry_cap,p->index_cap,p->key_kind,p->val_kind);
    q->live=p->live; q->used=p->used; q->occupied=p->occupied;
    memcpy(entries(q),entries(p),p->used*sizeof(Entry));
    memcpy(indices(q),indices(p),p->index_cap*sizeof(uint32_t));
    for (uint32_t i=0;i<q->used;i++) if (entry_live(&entries(q)[i])) {
        kt_value_retain(c,entry_key(q,&entries(q)[i]));
        kt_value_retain(c,entry_value(q,&entries(q)[i]));
    }
    return q;
}
static Page *page_rebuild(KtCtx *c,Page *p,const KtOrd *o,uint32_t ec,uint32_t ic) {
    Page *q=page_new(c,ec,ic,p->key_kind,p->val_kind);
    for (uint32_t i=0;i<p->used;i++) {
        Entry e=entries(p)[i];
        if (!entry_live(&e)) continue;
        KtValue k=entry_key(p,&e);
        kt_value_retain(c,k); kt_value_retain(c,entry_value(p,&e));
        page_append(q,o,probe(q,o,k,entry_hash(&e)),e);
    }
    kt_drop(c,&p->h); return q;
}
KtDict *kt_dict_new(KtCtx *c,const KtOrd *o,uint32_t key_kind,uint32_t val_kind) {
    if (!o || key_kind>KT_REF || val_kind>KT_REF ||
        (unsigned)o->kind>KT_KEY_GENERIC ||
        (o->kind==KT_KEY_INT && key_kind!=KT_INT) ||
        (o->kind==KT_KEY_FLOAT && key_kind!=KT_FLOAT) ||
        ((o->kind==KT_KEY_STRING || o->kind==KT_KEY_BYTES) && key_kind!=KT_REF) ||
        (o->kind==KT_KEY_GENERIC && !o->cmp))
        kt_trap(c,KT_ERR_INVALID,0,"dict kind");
    KtDict *d=(KtDict *)cell(c,sizeof *d,KT_D_DICT,0);
    d->ord=o; d->index_kind=ordered(o); d->key_kind=key_kind; d->val_kind=val_kind;
    kt_retain(c,(KtHeader *)&o->h);
    d->page=page_new(c,4,8,d->key_kind,d->val_kind); return d;
}
static KtDict *dict_mut(KtCtx *c,KtDict *d) {
    if (!kt_unique(&d->h)) {
        KtDict *n=(KtDict *)cell(c,sizeof *n,KT_D_DICT,0);
        n->ord=d->ord; n->index_kind=d->index_kind; n->page=d->page;
        n->key_kind=d->key_kind; n->val_kind=d->val_kind;
        kt_retain(c,(KtHeader *)&n->ord->h);
        kt_retain(c,&n->page->h); kt_drop(c,&d->h); d=n;
    }
    if (!kt_unique(&d->page->h)) {
        Page *p=d->page; d->page=page_clone(c,p); kt_drop(c,&p->h);
    }
    return d;
}
static uint32_t twice(KtCtx *c,uint32_t x) {
    if (x>UINT32_MAX/2) kt_trap(c,KT_ERR_OVERFLOW,0,"dict capacity");
    return x*2;
}
KtDict *kt_dict_put(KtCtx *c,KtDict *d,KtValue k,KtValue v) {
    if (k.tag!=d->key_kind || v.tag!=d->val_kind)
        kt_trap(c,KT_ERR_INVALID,0,"dict entry kind");
    uint64_t h=d->index_kind?0:hash(c,d->ord,k)&ENTRY_HASH_MASK;
    Probe q=probe(d->page,d->ord,k,h);
    d=dict_mut(c,d);
    Page *p=d->page;
    if (q.id!=EMPTY) { page_replace(c,p,q.id,k,v); return d; }
    uint32_t ec=p->entry_cap,ic=p->index_cap;
    if (p->live==ec) ec=twice(c,ec);
    if ((uint64_t)p->live+1>(uint64_t)ic*3/4) ic=twice(c,ic);
    if (ec!=p->entry_cap || ic!=p->index_cap || p->used==p->entry_cap ||
        (uint64_t)p->occupied+1>(uint64_t)p->index_cap*3/4 ||
        p->used-p->live>p->live) {
        d->page=p=page_rebuild(c,p,d->ord,ec,ic);
        q=probe(p,d->ord,k,h);
    }
    page_append(p,d->ord,q,(Entry){raw_value(k),raw_value(v),h|ENTRY_LIVE}); return d;
}
KtDict *kt_dict_remove(KtCtx *c,KtDict *d,KtValue k) {
    if (k.tag!=d->key_kind) return d;
    Probe q=probe(d->page,d->ord,k,d->index_kind?0:hash(c,d->ord,k)&ENTRY_HASH_MASK);
    if (q.id==EMPTY) return d;
    d=dict_mut(c,d); page_erase(c,d->page,d->ord,q); return d;
}
int kt_dict_get(const KtCtx *c,const KtDict *d,KtValue k,KtValue *v) {
    if (k.tag!=d->key_kind) return 0;
    Probe q=probe(d->page,d->ord,k,d->index_kind?0:hash(c,d->ord,k)&ENTRY_HASH_MASK);
    if (q.id==EMPTY) return 0;
    if (v) *v=entry_value(d->page,page_entry(d->page,q.id));
    return 1;
}
size_t kt_dict_size(const KtDict *d) { return d->page->live; }
int kt_dict_next(const KtDict *d,size_t *pos,KtValue *k,KtValue *v) {
    while (*pos<d->page->used) {
        const Entry *e=page_entry(d->page,(uint32_t)(*pos)++);
        if (entry_live(e)) {
            if (k) *k=entry_key(d->page,e);
            if (v) *v=entry_value(d->page,e);
            return 1;
        }
    } return 0;
}
static int ord_compatible(const KtOrd *a,const KtOrd *b) {
    if (a==b) return 1;
    if (!a || !b || a->kind!=b->kind) return 0;
    if (a->kind!=KT_KEY_GENERIC) return 1;
    return a->cmp==b->cmp && a->data==b->data;
}
static int default_value_cmp(KtCtx *c,KtValue a,KtValue b) {
    if (a.tag!=b.tag) return ucmp(a.tag,b.tag);
    switch (a.tag) {
    case KT_UNIT: return 0;
    case KT_INT: return (a.u.i>b.u.i)-(a.u.i<b.u.i);
    case KT_FLOAT: return ucmp(kt_float_order(a.u.f),kt_float_order(b.u.f));
    case KT_REF: kt_trap(c,KT_ERR_INVALID,0,"missing ref value comparator");
    } kt_trap(c,KT_ERR_INVALID,0,"value tag");
}
static int default_value_eq_cmp(KtCtx *c,KtValue a,KtValue b) {
    return default_value_cmp(c,a,b);
}
int kt_dict_cmp(KtCtx *c,const KtDict *a,const KtDict *b,KtCompare vcmp,const void *data) {
    if (!ord_compatible(a->ord,b->ord)) kt_trap(c,KT_ERR_INVALID,0,"incompatible dict Ord");
    if (a->key_kind!=b->key_kind || a->val_kind!=b->val_kind)
        kt_trap(c,KT_ERR_INVALID,0,"incompatible dict kinds");
    size_t pa=0,pb=0; KtValue ka,va,kb,vb;
    for (;;) {
        int ha=kt_dict_next(a,&pa,&ka,&va), hb=kt_dict_next(b,&pb,&kb,&vb);
        if (!ha && !hb) return 0;
        if (!ha) return -1;
        if (!hb) return 1;
        int kc=cmp(a->ord,ka,kb);
        if (kc) return kc<0?-1:1;
        int vc=vcmp?vcmp(va,vb,data):default_value_eq_cmp(c,va,vb);
        if (vc) return vc<0?-1:1;
    }
}
int kt_dict_eq(KtCtx *c,const KtDict *a,const KtDict *b,KtCompare eq,const void *data) {
    if (!ord_compatible(a->ord,b->ord)) kt_trap(c,KT_ERR_INVALID,0,"incompatible dict Ord");
    if (a->key_kind!=b->key_kind || a->val_kind!=b->val_kind ||
        a->page->live!=b->page->live) return 0;
    size_t pa=0,pb=0; KtValue ka,va,kb,vb;
    while (kt_dict_next(a,&pa,&ka,&va)) {
        if (!kt_dict_next(b,&pb,&kb,&vb)) return 0;
        if (cmp(a->ord,ka,kb)!=0) return 0;
        if ((eq?eq(va,vb,data):default_value_eq_cmp(c,va,vb))!=0) return 0;
    }
    return 1;
}
int kt_dict_same_bindings(KtCtx *c,const KtDict *a,const KtDict *b,KtCompare eq,const void *data) {
    if (!ord_compatible(a->ord,b->ord)) kt_trap(c,KT_ERR_INVALID,0,"incompatible dict Ord");
    if (a->key_kind!=b->key_kind || a->val_kind!=b->val_kind ||
        a->page->live!=b->page->live) return 0;
    size_t pos=0; KtValue k,v,w;
    while (kt_dict_next(a,&pos,&k,&v))
        if (!kt_dict_get(c,b,k,&w) || (eq?eq(v,w,data):default_value_eq_cmp(c,v,w))) return 0;
    return 1;
}

/* Wide B+ tree. A node's logical ownership is transferred when splitting;
   its separator column owns independent references to right-child minima.
   Every structural edit rebuilds the affected separator/head column. */
static unsigned width(const KtOrd *o) { return o->kind==KT_KEY_INT || o->kind==KT_KEY_FLOAT?64:32; }
static Node *node_new(KtCtx *c,const KtOrd *o,unsigned height,unsigned cap) {
    size_t bytes=sizeof(Node)+cap*(height?sizeof(Node *):sizeof(KtValue))+
        cap*(width(o)==64?sizeof(uint64_t):sizeof(KtValue))+
        (o->kind==KT_KEY_GENERIC || o->kind==KT_KEY_INT?0:cap*sizeof(uint64_t));
    Node *n=(Node *)cell(c,bytes,KT_D_NODE,0);
    n->height=height; n->count=0; n->cap=cap; n->kind=o->kind; n->prefix=0;
    return n;
}
static uint64_t orderkey(const Node *n,KtValue k) {
    return n->kind==KT_KEY_INT?(uint64_t)k.u.i^(1ULL<<63):kt_float_order(k.u.f);
}
static uint64_t suffix_head(KtValue k,size_t prefix) {
    const KtStorage *s=str(k); const unsigned char *p=s->data;
    uint64_t h=0;
    for (unsigned i=0;i<8;i++) {
        h<<=8; if (prefix<s->bytes && i<s->bytes-prefix) h|=p[prefix+i];
    } return h;
}
static void refresh(Node *n) {
    unsigned count=nkeys(n);
    if (n->kind==KT_KEY_FLOAT) {
        for (unsigned i=0;i<count;i++) heads(n)[i]=orderkey(n,key_at(n,i));
    } else if (prefix_kind(n)) {
        size_t prefix=0;
        if (count) {
            const KtStorage *a=str(key_at(n,0)),*b=str(key_at(n,count-1));
            size_t min=a->bytes<b->bytes?a->bytes:b->bytes;
            const unsigned char *x=a->data,*y=b->data;
            while (prefix<min && x[prefix]==y[prefix]) ++prefix;
        }
        n->prefix=prefix;
        for (unsigned i=0;i<count;i++) heads(n)[i]=suffix_head(key_at(n,i),prefix);
    }
}
typedef struct { KtValue key; uint64_t head; int prefix_cmp; } Search;
static Search search_key(const Node *n,KtValue k) {
    Search s={k,0,0};
    if (numeric(n)) s.head=orderkey(n,k);
    else if (prefix_kind(n) && nkeys(n)) {
        const KtStorage *a=str(k),*b=str(key_at(n,0));
        size_t len=a->bytes<n->prefix?a->bytes:n->prefix;
        s.prefix_cmp=memcmp(a->data,b->data,len);
        if (!s.prefix_cmp && a->bytes<n->prefix) s.prefix_cmp=-1;
        s.head=suffix_head(k,n->prefix);
    } return s;
}
static int node_compare(const Node *n,const KtOrd *o,unsigned i,Search s) {
    if (n->kind==KT_KEY_INT) return ucmp(((uint64_t *)keycol((Node *)n))[i],s.head);
    if (n->kind==KT_KEY_FLOAT) return ucmp(heads((Node *)n)[i],s.head);
    if (prefix_kind(n)) {
        if (s.prefix_cmp) return s.prefix_cmp>0?-1:1;
        int r=ucmp(heads((Node *)n)[i],s.head); if (r) return r;
    }
    return cmp(o,key_at(n,i),s.key);
}
static unsigned bound(const Node *n,const KtOrd *o,KtValue k,int upper) {
    unsigned lo=0,hi=nkeys(n);
    Search q=search_key(n,k);
    while (lo<hi) {
        unsigned m=lo+(hi-lo)/2;
        int r=node_compare(n,o,m,q);
        if (r<0 || (upper && r==0)) lo=m+1; else hi=m;
    } return lo;
}
static KtValue minimum(Node *n) {
    while (n->height) n=children(n)[0];
    return key_at(n,0);
}
static void clear_separators(KtCtx *c,Node *n) {
    for (unsigned i=0;i<nkeys(n);i++) kt_value_drop(c,key_at(n,i));
}
static void separators(KtCtx *c,Node *n) {
    for (unsigned i=1;i<n->count;i++) {
        KtValue k=minimum(children(n)[i]); kt_value_retain(c,k); key_set(n,i-1,k);
    }
    refresh(n);
}
static Node *node_clone(KtCtx *c,const KtOrd *o,Node *n,unsigned cap) {
    Node *q=node_new(c,o,n->height,cap); q->count=n->count;
    for (unsigned i=0;i<n->count;i++) {
        if (n->height) { children(q)[i]=children(n)[i]; kt_retain(c,&children(q)[i]->h); }
        else { values(q)[i]=values(n)[i]; kt_value_retain(c,values(q)[i]); }
    }
    for (unsigned i=0;i<nkeys(n);i++) {
        KtValue k=key_at(n,i); key_set(q,i,k); kt_value_retain(c,k);
    }
    refresh(q); return q;
}
static Node *node_mut(KtCtx *c,const KtOrd *o,Node *n) {
    if (kt_unique(&n->h)) return n;
    Node *q=node_clone(c,o,n,n->cap);
    ++c->slab->stats.node_copies; kt_drop(c,&n->h); return q;
}
static Node *grow(KtCtx *c,const KtOrd *o,Node *n,unsigned cap) {
    if (cap<=n->cap) return n;
    unsigned newcap=n->cap;
    while (newcap<cap) newcap*=2;
    Node *q=node_clone(c,o,n,newcap); kt_drop(c,&n->h); return q;
}
static void jump_slot(Node *dst,unsigned di,Node *src,unsigned si) {
    if (dst->height) children(dst)[di]=children(src)[si];
    else { key_set(dst,di,key_at(src,si)); values(dst)[di]=values(src)[si]; }
}
static void insert_slot(Node *n,unsigned i,Node *child,KtValue k,KtValue v) {
    for (unsigned j=n->count;j>i;j--) jump_slot(n,j,n,j-1);
    if (n->height) children(n)[i]=child;
    else { key_set(n,i,k); values(n)[i]=v; }
    ++n->count;
}
static void erase_slot(Node *n,unsigned i) {
    for (unsigned j=i+1;j<n->count;j++) jump_slot(n,j-1,n,j);
    --n->count;
}
static Node *split(KtCtx *c,const KtOrd *o,Node *n,unsigned insert_at) {
    unsigned mid=n->count/2;
    Node *r=node_new(c,o,n->height,insert_at>=mid?n->cap:n->cap/2);
    /* caller has cleared internal separators before splitting */
    for (unsigned j=mid;j<n->count;j++) jump_slot(r,r->count++,n,j);
    n->count=mid;
    return r;
}
typedef struct { Node *left,*right; int added; } Insert;
static Insert insert(KtCtx *c,const KtOrd *o,Node *n,KtValue k,KtValue v) {
    unsigned i=bound(n,o,k,n->height!=0);
    n=node_mut(c,o,n);
    if (!n->height && i<n->count && !cmp(o,key_at(n,i),k)) {
        kt_value_drop(c,k); kt_value_drop(c,values(n)[i]); values(n)[i]=v;
        return (Insert){n,NULL,0};
    }
    Node *child=NULL;
    if (n->height) {
        Insert a=insert(c,o,children(n)[i],k,v);
        children(n)[i]=a.left;
        if (!a.added) return (Insert){n,NULL,0};
        clear_separators(c,n);
        if (!a.right) { separators(c,n); return (Insert){n,NULL,1}; }
        ++i; child=a.right;
    }
    Node *r=NULL;
    if (n->count==n->cap) {
        if (n->cap<width(o)) {
            /* grow expects initialized separators; restore them before cloning */
            if (n->height) separators(c,n);
            n=grow(c,o,n,n->cap+1);
            if (n->height) clear_separators(c,n);
        } else {
            r=split(c,o,n,i);
        }
    }
    Node *dest=n;
    if (r && i>=n->count) { i-=n->count; dest=r; }
    insert_slot(dest,i,child,k,v);
    if (n->height) { separators(c,n); if (r) separators(c,r); }
    else { refresh(n); if (r) refresh(r); }
    return (Insert){n,r,1};
}
KtSortedDict *kt_sorted_new(KtCtx *c,const KtOrd *o) {
    KtSortedDict *d=(KtSortedDict *)cell(c,sizeof *d,KT_D_SORTED,0);
    d->ord=o; d->size=0; kt_retain(c,(KtHeader *)&o->h);
    d->node=node_new(c,o,0,4); return d;
}
static KtSortedDict *sorted_mut(KtCtx *c,KtSortedDict *d) {
    if (!kt_unique(&d->h)) {
        KtSortedDict *q=(KtSortedDict *)cell(c,sizeof *q,KT_D_SORTED,0);
        q->ord=d->ord; q->size=d->size; q->node=d->node;
        kt_retain(c,(KtHeader *)&q->ord->h); kt_retain(c,&q->node->h);
        kt_drop(c,&d->h); return q;
    } return d;
}
KtSortedDict *kt_sorted_put(KtCtx *c,KtSortedDict *d,KtValue k,KtValue v) {
    d=sorted_mut(c,d);
    Insert a=insert(c,d->ord,d->node,k,v); d->node=a.left;
    if (a.right) {
        Node *n=node_new(c,d->ord,a.left->height+1,4);
        n->count=2; children(n)[0]=a.left; children(n)[1]=a.right;
        separators(c,n); d->node=n;
    }
    d->size+=(size_t)a.added; return d;
}
int kt_sorted_get(const KtSortedDict *d,KtValue k,KtValue *v) {
    Node *n=d->node;
    while (n->height) n=children(n)[bound(n,d->ord,k,1)];
    unsigned i=bound(n,d->ord,k,0);
    if (i==n->count || cmp(d->ord,key_at(n,i),k)) return 0;
    if (v) *v=values(n)[i];
    return 1;
}
static void refresh_node(KtCtx *c,Node *n) { if (n->height) separators(c,n); else refresh(n); }
static void clear_node(KtCtx *c,Node *n) { if (n->height) clear_separators(c,n); }
static void rebalance(KtCtx *c,const KtOrd *o,Node *p,unsigned i) {
    if (p->count<2 || children(p)[i]->count>=width(o)/2) return;
    unsigned l=i?i-1:i,r=l+1;
    Node *a=node_mut(c,o,children(p)[l]),*b=node_mut(c,o,children(p)[r]);
    children(p)[l]=a; children(p)[r]=b;
    unsigned total=a->count+b->count;
    if (total<=width(o)) {
        a=grow(c,o,a,total); children(p)[l]=a;
        clear_node(c,a); clear_node(c,b);
        for (unsigned j=0;j<b->count;j++) jump_slot(a,a->count++,b,j);
        b->count=0; b->height=0; /* all slots transferred */
        kt_drop(c,&b->h);
        erase_slot(p,r); refresh_node(c,a);
    } else {
        unsigned target=total/2;
        if (a->count<target) a=grow(c,o,a,target);
        if (b->count<total-target) b=grow(c,o,b,total-target);
        children(p)[l]=a; children(p)[r]=b;
        clear_node(c,a); clear_node(c,b);
        while (a->count<target) { jump_slot(a,a->count++,b,0); erase_slot(b,0); }
        while (a->count>target) {
            for (unsigned j=b->count;j;j--) jump_slot(b,j,b,j-1);
            jump_slot(b,0,a,--a->count); ++b->count;
        }
        refresh_node(c,a); refresh_node(c,b);
    }
}
static Node *remove_key(KtCtx *c,const KtOrd *o,Node *n,KtValue k) {
    unsigned i=bound(n,o,k,n->height!=0); n=node_mut(c,o,n);
    if (!n->height) {
        kt_value_drop(c,key_at(n,i)); kt_value_drop(c,values(n)[i]);
        erase_slot(n,i); refresh(n); return n;
    }
    clear_separators(c,n);
    children(n)[i]=remove_key(c,o,children(n)[i],k);
    rebalance(c,o,n,i); separators(c,n); return n;
}
KtSortedDict *kt_sorted_remove(KtCtx *c,KtSortedDict *d,KtValue k) {
    if (!kt_sorted_get(d,k,NULL)) return d;
    d=sorted_mut(c,d); d->node=remove_key(c,d->ord,d->node,k); --d->size;
    while (d->node->height && d->node->count==1) {
        Node *n=d->node,*child=children(n)[0]; kt_retain(c,&child->h);
        d->node=child; kt_drop(c,&n->h);
    }
    return d;
}
size_t kt_sorted_size(const KtSortedDict *d) { return d->size; }
static void iter_start(const KtSortedDict *d,KtSortedIter *it,int bounded,KtValue lo,KtValue hi) {
    *it=(KtSortedIter){0}; it->root=d; it->bounded=bounded; it->hi=hi;
    Node *n=d->node;
    for (;;) {
        unsigned i=bounded?bound(n,d->ord,lo,n->height!=0):0;
        it->nodes[it->depth]=n; it->pos[it->depth++]=i;
        if (!n->height) break;
        n=children(n)[i];
    }
}
void kt_sorted_iter(const KtSortedDict *d,KtSortedIter *it) { iter_start(d,it,0,kt_unit(),kt_unit()); }
void kt_sorted_range(const KtSortedDict *d,KtValue lo,KtValue hi,KtSortedIter *it) { iter_start(d,it,1,lo,hi); }
int kt_sorted_next(KtSortedIter *it,KtValue *k,KtValue *v) {
    while (it->depth) {
        unsigned j=it->depth-1; Node *n=(Node *)it->nodes[j];
        if (it->pos[j]<n->count) {
            if (n->height) {
                n=children(n)[it->pos[j]];
                it->nodes[it->depth]=n; it->pos[it->depth++]=0; continue;
            }
            unsigned i=it->pos[j]++;
            KtValue key=key_at(n,i);
            if (it->bounded && cmp(it->root->ord,key,it->hi)>=0) { it->depth=0; return 0; }
            if (k) *k=key;
            if (v) *v=values(n)[i];
            return 1;
        }
        --it->depth; if (it->depth) ++it->pos[it->depth-1];
    } return 0;
}
int kt_sorted_min(const KtSortedDict *d,KtValue *k,KtValue *v) {
    KtSortedIter it; kt_sorted_iter(d,&it); return kt_sorted_next(&it,k,v);
}
int kt_sorted_max(const KtSortedDict *d,KtValue *k,KtValue *v) {
    if (!d->size) return 0;
    Node *n=d->node; while (n->height) n=children(n)[n->count-1];
    if (k) *k=key_at(n,n->count-1);
    if (v) *v=values(n)[n->count-1];
    return 1;
}
int kt_sorted_cmp(KtCtx *c,const KtSortedDict *a,const KtSortedDict *b,KtCompare vcmp,const void *data) {
    if (!ord_compatible(a->ord,b->ord)) kt_trap(c,KT_ERR_INVALID,0,"incompatible sorted Ord");
    KtSortedIter ia,ib; kt_sorted_iter(a,&ia); kt_sorted_iter(b,&ib);
    KtValue k,v,k2,v2;
    for (;;) {
        int x=kt_sorted_next(&ia,&k,&v),y=kt_sorted_next(&ib,&k2,&v2);
        if (!x || !y) return x-y;
        int r=cmp(a->ord,k,k2); if (r) return r;
        r=vcmp?vcmp(v,v2,data):default_value_cmp(c,v,v2); if (r) return r;
    }
}

int kt_sorted_eq(KtCtx *c,const KtSortedDict *a,const KtSortedDict *b,KtCompare eq,const void *data) {
    if (!ord_compatible(a->ord,b->ord)) kt_trap(c,KT_ERR_INVALID,0,"incompatible sorted Ord");
    if (a->size!=b->size) return 0;
    KtSortedIter ia,ib; kt_sorted_iter(a,&ia); kt_sorted_iter(b,&ib);
    KtValue k,v,k2,v2;
    while (kt_sorted_next(&ia,&k,&v)) {
        if (!kt_sorted_next(&ib,&k2,&v2) || cmp(a->ord,k,k2) ||
            (eq?eq(v,v2,data):default_value_eq_cmp(c,v,v2))) return 0;
    }
    return 1;
}
void kt_sorted_show(KtCtx *c,const KtSortedDict *d,KtShowEntry f,void *data) {
    KtSortedIter it; kt_sorted_iter(d,&it); KtValue k,v;
    while (kt_sorted_next(&it,&k,&v)) f(c,k,v,data);
}

/* Handler routing rule (identical to `find_handler` in `src/eval/machine.rs`):
 * A perform of `label_key` starts at skip-depth 0 and walks outward through
 * evidence frames and active prompts:
 * - KT_EV_REINDEX maps `skip` to `map[skip]` if `skip < map_len`, else
 *   `tail_base + (skip - map_len)`.
 * - Positive `delta` (`Mask` / `MaskBehind`) lifts `skip >= behind` by +delta.
 * - Each visible prompt matching `label_key` handles the op if `skip == 0`,
 *   otherwise decrements `skip` by 1 and continues outward. */
static inline uint64_t kt_ev_apply_frame(const KtEvFrame *f, uint64_t skip) {
    if (f->delta == KT_EV_REINDEX) {
        if (skip < (uint64_t)f->map_len) {
            return (uint64_t)f->map[skip];
        }
        uint64_t extra = skip - (uint64_t)f->map_len;
        uint64_t base = (uint64_t)f->tail_base;
        return extra > UINT64_MAX - base ? UINT64_MAX : base + extra;
    }
    if (skip < (uint64_t)f->behind) return skip;
    uint64_t d = (uint64_t)f->delta;
    return skip > UINT64_MAX - d ? UINT64_MAX : skip + d;
}
size_t kt_evidence_skip(KtEvidence ev,uint64_t label_key) {
    uint64_t skip=0;
    for (const KtEvFrame *f=(const KtEvFrame *)ev; f; f=f->parent) {
        if (f->label_key!=label_key) continue;
        skip=kt_ev_apply_frame(f,skip);
    }
    return skip>(uint64_t)SIZE_MAX?SIZE_MAX:(size_t)skip;
}
KtPrompt *kt_prompt_find_ev(const KtCtx *c,KtEvidence ev,uint64_t label_key) {
    const KtEvFrame *f=(const KtEvFrame *)ev;
    uint64_t skip=0, hidden_above=UINT64_MAX;
    for (KtPrompt *p=c->prompts; p; p=p->parent) {
        while (f) {
            /* below_gen==0 is a legacy sentinel for 3-field C initializers (before all prompts). */
            uint64_t eff_below=f->below_gen?f->below_gen:UINT64_MAX;
            if (eff_below<=p->generation) break;
            if (f->label_key==KT_EV_BARRIER) {
                /* Prompts are walked newest first, so every barrier applied
                 * so far still covers this prompt from above. */
                uint64_t g=(uint64_t)f->delta;
                if (g<hidden_above) hidden_above=g;
            } else if (f->label_key==label_key) {
                skip=kt_ev_apply_frame(f,skip);
            }
            f=f->parent;
        }
        if (hidden_above!=UINT64_MAX && p->generation>hidden_above) continue;
        if (p->label_key!=label_key) continue;
        if (skip>0) {
            --skip;
            continue;
        }
        return p;
    }
    return NULL;
}
void kt_prompt_key_block(KtCtx *c) {
    enum { BLOCK=1<<16 };
    static _Atomic uint64_t next;
    uint64_t k=atomic_fetch_add_explicit(&next,BLOCK,memory_order_relaxed);
    if (k>=UINT64_C(0x7fffffff00000000)) kt_trap(c,KT_ERR_OVERFLOW,0,"prompt keys");
    c->prompt_key_next=k; c->prompt_key_end=k+BLOCK;
}
static uint64_t caps_scope_mark(const KtCtx *c);
void kt_prompt_push(KtCtx *c,KtPrompt *p,uint64_t label,KtEvidence ev,KtValue state,const KtClause *clauses) {
    if (c->next_generation==UINT64_MAX) kt_trap(c,KT_ERR_OVERFLOW,0,"prompt generation");
    *p=(KtPrompt){c->prompts,ev,label,c->next_generation++,state,1,clauses,NULL,NULL,caps_scope_mark(c)};
    c->prompts=p;
}
KtPrompt *kt_prompt_find(const KtCtx *c,uint64_t label_key,size_t skip_depth) {
    for (KtPrompt *p=c->prompts;p;p=p->parent) {
        if (p->label_key!=label_key) continue;
        if (!skip_depth) return p;
        --skip_depth;
    }
    return NULL;
}
void kt_abort_set(KtCtx *c,KtPrompt *p,uint32_t op,KtHeader *packet) {
    if (c->status!=K_OK || !p) kt_trap(c,KT_ERR_INVALID,0,"pending status");
    int live=0;
    for (KtPrompt *q=c->prompts;q;q=q->parent) if (q==p) { live=1; break; }
    if (!live) kt_trap(c,KT_ERR_INVALID,0,"inactive abort target");
    c->abort=(KtAbort){p,p->generation,op,packet}; c->status=K_ABORT;
}
KtHeader *kt_abort_claim(KtCtx *c,KtPrompt *p,uint32_t *op) {
    if (c->status!=K_ABORT || c->abort.target!=p || c->abort.generation!=p->generation) return NULL;
    KtHeader *packet=c->abort.packet; if (op) *op=c->abort.op;
    c->abort=(KtAbort){0}; c->status=K_OK; return packet;
}
void kt_tape_push(KtCtx *c,KtPrompt *p,KtPost post,KtValue *caps,size_t n) {
    KtTape *t=mem_new(c,sum(c,sizeof *t,mul(c,n,sizeof(KtValue))));
    t->next=p->tape; t->post=post; t->n=n;
    for (size_t i=0;i<n;i++) t->caps[i]=caps[i];
    p->tape=t;
}
KtValue kt_tape_fold(KtCtx *c,KtPrompt *p,KtValue v) {
    while (p->tape) {
        KtTape *t=p->tape; p->tape=t->next;
        v=t->post(c,v,t->caps,t->n); /* post consumes captures and answer */
        mem_free(c,t);
    } return v;
}
static void tape_free(KtCtx *c,KtTape *t) {
    while (t) {
        KtTape *next=t->next;
        for (size_t i=0;i<t->n;i++) kt_value_drop(c,t->caps[i]);
        mem_free(c,t); t=next;
    }
}
void kt_prompt_pop(KtCtx *c,KtPrompt *p) {
    if (c->prompts!=p) kt_trap(c,KT_ERR_INVALID,0,"prompt nesting");
    if (c->status==K_YIELD) kt_trap(c,KT_ERR_INVALID,0,"prompt popped with a pending yield");
    if (c->status==K_ABORT && c->abort.target==p)
        kt_trap(c,KT_ERR_INVALID,0,"popped pending abort target");
    /* Fable B1: suspended finally blocks run while p and its outer prompts
     * are still live. */
    kt_prompt_unwind_conts(c,p);
    if (c->prompts!=p) kt_trap(c,KT_ERR_INVALID,0,"prompt nesting");
    if (c->status==K_ABORT && c->abort.target==p)
        kt_trap(c,KT_ERR_INVALID,0,"popped pending abort target");
    KtTape *t=p->tape; p->tape=NULL; tape_free(c,t);
    if (p->occupied) kt_value_drop(c,p->state_slot);
    c->prompts=p->parent;
}

/* =========================================================================
 * v0.3 Wave 3-1: continuations (K_YIELD, KtContFrame, KtCont) and the
 * tail-call trampoline. The protocol is described in runtime_v2.h.
 * ========================================================================= */

int kt_prompt_is_live(const KtCtx *c,const KtPrompt *p,uint64_t generation) {
    if (!c || !p) return 0;
    for (const KtPrompt *q=c->prompts;q;q=q->parent) if (q==p) return q->generation==generation;
    return 0;
}
static int prompt_on_stack(const KtCtx *c,const KtPrompt *p) {
    for (const KtPrompt *q=c->prompts;q;q=q->parent) if (q==p) return 1;
    return 0;
}
KtContFrame *kt_cont_frame_new(KtCtx *c,KtResumeFn resume,KtUnwindFn unwind,KtDropFrameFn drop,
                               uint32_t pc,uint32_t flags,uint32_t payload_bytes) {
    if (!resume) kt_trap(c,KT_ERR_INVALID,0,"continuation frame without resume function");
    size_t n=sum(c,sizeof(KtContFrame),payload_bytes);
    KtContFrame *f=frame_mem_new(c,n);
    memset(f,0,n);
    hdr(&f->hdr,KT_D_CONT_FRAME,0);
    f->resume_fn=resume; f->unwind_fn=unwind; f->drop_fn=drop;
    f->pc=pc; f->flags=flags; f->payload_bytes=payload_bytes;
    ++c->slab->stats.cont_allocs;
    return f;
}
/* The target of a cancel abort: never on any prompt stack, so no frame
 * claims it (see KT_FRAME_FLAG_CANCEL). */
static KtPrompt cancel_target;
int kt_abort_is_cancel(const KtCtx *c) {
    return c->status==K_ABORT && c->abort.target==&cancel_target;
}
KtValue kt_cont_frame_resume(KtCtx *c,KtContFrame *f,KtEvidence ev,KtPrompt *p,KtValue v,int is_multi) {
    if (is_multi==2) {
        if (f) return f->resume_fn(c,f,ev,p,v,2);
        kt_value_drop(c,v);
        if (c->status==K_OK) { c->abort=(KtAbort){&cancel_target,0,0,NULL}; c->status=K_ABORT; }
        return kt_unit();
    }
    return f?f->resume_fn(c,f,ev,p,v,is_multi?1:0):v;
}
void kt_yield_start(KtCtx *c,KtPrompt *target,uint32_t op,const KtValue *args,uint32_t nargs) {
    if (c->status!=K_OK || !target) kt_trap(c,KT_ERR_INVALID,0,"pending status");
    if (nargs>KT_YIELD_MAX_ARGS || (nargs && !args)) kt_trap(c,KT_ERR_INVALID,0,"yield arity");
    if (!prompt_on_stack(c,target)) kt_trap(c,KT_ERR_INVALID,0,"inactive yield target");
    KtYield y={0};
    y.target=target; y.generation=target->generation; y.op=op; y.nargs=nargs;
    for (uint32_t i=0;i<nargs;i++) y.args[i]=args[i];
    c->yield=y; c->status=K_YIELD;
}
void kt_yield_push_frame(KtCtx *c,KtContFrame *f) {
    if (c->status!=K_YIELD || !f || f->next || !kt_unique(&f->hdr))
        kt_trap(c,KT_ERR_INVALID,0,"yield frame");
    f->next=c->yield.frames; c->yield.frames=f;
}
static int yield_targets(const KtCtx *c,const KtPrompt *p) {
    return c->status==K_YIELD && p && c->yield.target==p && c->yield.generation==p->generation;
}
int kt_yield_pending(const KtCtx *c,const KtPrompt *p,uint32_t *op,uint32_t *nargs) {
    if (!yield_targets(c,p)) return 0;
    if (op) *op=c->yield.op;
    if (nargs) *nargs=c->yield.nargs;
    return 1;
}
static void cont_link(KtCont *k,KtPrompt *p) {
    k->prompt=p; k->prompt_generation=p->generation;
    k->prev_active=NULL; k->next_active=p->active_conts;
    if (p->active_conts) p->active_conts->prev_active=k;
    p->active_conts=k; k->linked=1;
}
/* Linked implies k->prompt is live, so it may be dereferenced. */
static void cont_unlink(KtCont *k) {
    if (!k->linked) return;
    if (k->prev_active) k->prev_active->next_active=k->next_active;
    else k->prompt->active_conts=k->next_active;
    if (k->next_active) k->next_active->prev_active=k->prev_active;
    k->prev_active=k->next_active=NULL; k->linked=0;
}
static uint64_t caps_scope_enter(KtCtx *c,const char *pkgs,size_t n);
static void caps_scope_leave(KtCtx *c,uint64_t token);
static void caps_scope_capture(KtCtx *c,KtCont *k,uint64_t mark);
static void caps_scope_resume(KtCtx *c,const KtCont *k);
KtCont *kt_yield_claim(KtCtx *c,KtPrompt *p,uint8_t mode,uint32_t *op,KtValue *args,uint32_t max_args) {
    if (!yield_targets(c,p)) return NULL;
    if (mode!=KT_CONT_ONESHOT && mode!=KT_CONT_MULTI) kt_trap(c,KT_ERR_INVALID,0,"continuation mode");
    if (c->yield.nargs>max_args || (c->yield.nargs && !args)) kt_trap(c,KT_ERR_INVALID,0,"yield arity");
    KtCont *k=(KtCont *)cell(c,sizeof(KtCont),KT_D_CONT,0);
    ++c->slab->stats.cont_allocs;
    k->mode=mode; k->state=KT_CONT_ACTIVE; k->linked=0; k->parked=0; k->flags=0;
    k->frames=c->yield.frames;
    caps_scope_capture(c,k,p->caps_mark);
    cont_link(k,p);
    if (op) *op=c->yield.op;
    for (uint32_t i=0;i<c->yield.nargs;i++) args[i]=c->yield.args[i];
    c->yield=(KtYield){0}; c->status=K_OK;
    return k;
}
KtCont *kt_yield_claim_detached(KtCtx *c,KtPrompt *p,uint8_t mode,uint32_t *op,KtValue *args,uint32_t max_args) {
    if (!yield_targets(c,p)) return NULL;
    if (mode!=KT_CONT_ONESHOT && mode!=KT_CONT_MULTI) kt_trap(c,KT_ERR_INVALID,0,"continuation mode");
    if (c->yield.nargs>max_args || (c->yield.nargs && !args)) kt_trap(c,KT_ERR_INVALID,0,"yield arity");
    KtCont *k=(KtCont *)cell(c,sizeof(KtCont),KT_D_CONT,0);
    ++c->slab->stats.cont_allocs;
    k->prompt=NULL; k->prompt_generation=0; k->prev_active=k->next_active=NULL;
    k->mode=mode; k->state=KT_CONT_ACTIVE; k->linked=0; k->parked=0; k->flags=KT_CONT_F_DETACHED;
    k->frames=c->yield.frames;
    caps_scope_capture(c,k,p->caps_mark);
    if (op) *op=c->yield.op;
    for (uint32_t i=0;i<c->yield.nargs;i++) args[i]=c->yield.args[i];
    c->yield=(KtYield){0}; c->status=K_OK;
    return k;
}
void kt_cont_set_resume_state(KtCtx *c,KtValue st) {
    if (c->has_resume_state) kt_value_drop(c,c->resume_state);
    c->resume_state=st; c->has_resume_state=1;
}
int kt_cont_take_resume_state(KtCtx *c,KtValue *out) {
    if (!c->has_resume_state) return 0;
    *out=c->resume_state; c->resume_state=kt_unit(); c->has_resume_state=0;
    return 1;
}
static void drop_resume_state(KtCtx *c) {
    KtValue st;
    if (kt_cont_take_resume_state(c,&st)) kt_value_drop(c,st);
}
static KtValue cont_resume_detached(KtCtx *c,KtCont *k,KtEvidence ev,KtValue v) {
    KtContFrame *chain;
    if (k->state==KT_CONT_UNWOUND) {
        drop_resume_state(c); kt_value_drop(c,v);
        kt_trap(c,KT_ERR_CONT_EXPIRED,0,"continuation resumed after the handler clause that captured it returned");
    }
    if (k->mode==KT_CONT_ONESHOT) {
        if (k->state!=KT_CONT_ACTIVE) {
            drop_resume_state(c); kt_value_drop(c,v);
            kt_trap(c,KT_ERR_CONT_CONSUMED,0,"one-shot continuation resumed twice");
        }
        k->state=KT_CONT_CONSUMED; k->flags|=KT_CONT_F_RESUMED;
        chain=k->frames; k->frames=NULL;
        caps_scope_resume(c,k);
        KtValue r=kt_cont_frame_resume(c,chain,ev,NULL,v,0);
        drop_resume_state(c);
        if (chain) kt_drop(c,&chain->hdr);
        return r;
    }
    k->flags|=KT_CONT_F_RESUMED;
    chain=k->frames;
    if (chain) kt_retain(c,&chain->hdr);
    caps_scope_resume(c,k);
    KtValue r=kt_cont_frame_resume(c,chain,ev,NULL,v,1);
    drop_resume_state(c);
    if (chain) kt_drop(c,&chain->hdr);
    return r;
}
KtValue kt_cont_resume(KtCtx *c,KtCont *k,KtEvidence ev,KtValue v) {
    if (c->status!=K_OK) kt_trap(c,KT_ERR_INVALID,0,"resume with pending status");
    if (k && (k->flags&KT_CONT_F_DETACHED)) return cont_resume_detached(c,k,ev,v);
    if (!k || !k->prompt || !kt_prompt_is_live(c,k->prompt,k->prompt_generation))
        kt_trap(c,KT_ERR_CONT_EXPIRED,0,"continuation resumed after its handler exited");
    KtContFrame *chain;
    if (k->mode==KT_CONT_ONESHOT) {
        /* The state machine, not k->hdr.rc, decides: an aliased one-shot
         * continuation is still resumed at most once. */
        if (k->state!=KT_CONT_ACTIVE) kt_trap(c,KT_ERR_CONT_CONSUMED,0,"one-shot continuation resumed twice");
        k->state=KT_CONT_CLAIMED;
        cont_unlink(k);
        chain=k->frames; k->frames=NULL;
        k->state=KT_CONT_CONSUMED;
        caps_scope_resume(c,k);
        KtValue r=kt_cont_frame_resume(c,chain,ev,NULL,v,0);
        if (chain) kt_drop(c,&chain->hdr);
        return r;
    }
    if (k->state!=KT_CONT_ACTIVE) kt_trap(c,KT_ERR_CONT_EXPIRED,0,"multi-shot continuation already unwound");
    chain=k->frames;
    /* Our own reference: the replay may drop k itself. */
    if (chain) kt_retain(c,&chain->hdr);
    caps_scope_resume(c,k);
    KtValue r=kt_cont_frame_resume(c,chain,ev,NULL,v,1);
    if (chain) kt_drop(c,&chain->hdr);
    return r;
}
KtValue kt_cont_call(KtCtx *c,KtHeader *clo,KtEvidence ev,KtValue v) {
    if (!clo || clo->desc_id!=KT_D_CONT) kt_trap(c,KT_ERR_INVALID,0,"internal: continuation call on a non-continuation");
    return kt_cont_resume(c,(KtCont *)clo,ev,v);
}

/* Runs one unwind hook with the abort-in-flight rule: the hook starts with
 * status K_OK; a new abort it raises replaces the saved one, otherwise the
 * saved one is restored. */
static void run_unwind_hook(KtCtx *c,KtContFrame *f,KtEvidence ev) {
    KtUnwindFn fn=f->unwind_fn;
    f->unwind_fn=NULL; /* at most once */
    if (!fn) return;
    if (c->status==K_YIELD) kt_trap(c,KT_ERR_INVALID,0,"unwinding with a pending yield");
    int had=c->status==K_ABORT;
    KtAbort saved=c->abort;
    if (had) { c->abort=(KtAbort){0}; c->status=K_OK; }
    fn(c,f,ev);
    if (c->status==K_YIELD) kt_trap(c,KT_ERR_INVALID,0,"yield escaped a suspended finally");
    if (!had) return;
    if (c->status==K_ABORT) kt_drop(c,saved.packet);
    else { c->abort=saved; c->status=K_ABORT; }
}
static int prompt_frame(const KtContFrame *f) {
    return (f->flags&KT_FRAME_FLAG_PROMPT) && f->unwind_fn;
}
void kt_cont_unwind_lifo(KtCtx *c,KtContFrame *chain,KtEvidence ev) {
    /* Frames down to the first suspended handler form one segment; the
     * handler's own hook unwinds everything inside it. Hooks run innermost
     * first, without recursion over the chain's length. */
    KtContFrame *stop=NULL; size_t n=0;
    for (KtContFrame *f=chain;f;f=f->next) {
        if (prompt_frame(f)) { stop=f; break; }
        if (f->unwind_fn) ++n;
    }
    if (stop) run_unwind_hook(c,stop,ev);
    if (!n) return;
    KtContFrame *local[32], **seg=local;
    if (n>32) seg=mem_new(c,mul(c,n,sizeof *seg));
    size_t i=0;
    for (KtContFrame *f=chain;f!=stop;f=f->next) if (f->unwind_fn) seg[i++]=f;
    while (i) run_unwind_hook(c,seg[--i],ev);
    if (seg!=local) mem_free(c,seg);
}
/* Whether unwinding the chain would run user code: a finally clause of a
 * suspended handler, a hook of a frame that is not a prompt frame, or a
 * suspended clause that still holds its own continuation (whose finally
 * clauses run when that clause is cancelled through its end). */
static int chain_has_hooks(const KtContFrame *f) {
    for (;f;f=f->next) {
        if (f->flags&KT_FRAME_FLAG_OWNS_CONT) return 1;
        if (f->unwind_fn && (!(f->flags&KT_FRAME_FLAG_PROMPT) || (f->flags&KT_FRAME_FLAG_FINALLY))) return 1;
    }
    return 0;
}
/* Unwinds a borrowed chain under evidence ev with the abort-in-flight rule
 * of run_unwind_hook. A chain of emitted frames (KT_FRAME_FLAG_CANCEL) is
 * resumed in cancel mode; returns 1 when it ran to completion instead, with
 * *out (if not NULL) owning its answer. When out != NULL, a yield raised by
 * an inner recovery handler to an outer live prompt propagates intact (K_YIELD)
 * after dropping any saved abort in flight. */
static int cont_unwind_chain(KtCtx *c,KtContFrame *chain,KtEvidence ev,KtValue *out) {
    if (!chain) return 0;
    if (!(chain->flags&KT_FRAME_FLAG_CANCEL)) { kt_cont_unwind_lifo(c,chain,ev); return 0; }
    /* No finally clause anywhere in it: dropping the frames is the unwind. */
    if (!chain_has_hooks(chain)) return 0;
    if (c->status==K_YIELD) kt_trap(c,KT_ERR_INVALID,0,"unwinding with a pending yield");
    int had=c->status==K_ABORT;
    KtAbort saved=c->abort;
    if (had) { c->abort=(KtAbort){0}; c->status=K_OK; }
    KtValue r=kt_cont_frame_resume(c,chain,ev,NULL,kt_unit(),2);
    if (c->status==K_YIELD) {
        if (!out)
            kt_trap(c,KT_ERR_INVALID,0,"a continuation being unwound performed an operation its handler had already answered");
        kt_value_drop(c,r);
        if (had) kt_drop(c,saved.packet);
        return 0;
    }
    int done=0;
    if (kt_abort_is_cancel(c)) { c->abort=(KtAbort){0}; c->status=K_OK; }
    else if (c->status==K_OK) done=1;
    if (!done) kt_value_drop(c,r);
    if (had) {
        if (c->status==K_ABORT || done) kt_drop(c,saved.packet);
        else { c->abort=saved; c->status=K_ABORT; }
    }
    if (done && !out) { kt_value_drop(c,r); done=0; }
    if (done) *out=r;
    return done;
}
/* k is resumable and linked: detach it, unwind and drop its frames. A
 * parked k (no references left) is freed as well. Nothing touches k after
 * the hooks run, since a hook may drop the last reference to it. */
static void cont_unwind_now(KtCtx *c,KtCont *k) {
    int parked=k->parked;
    cont_unlink(k);
    k->prompt=NULL; k->state=KT_CONT_UNWOUND;
    KtContFrame *chain=k->frames; k->frames=NULL;
    /* This may run in the middle of any frame, so it pops what it adds. */
    uint64_t here=k->caps_len?caps_scope_enter(c,NULL,0):0;
    caps_scope_resume(c,k);
    free(k->caps); k->caps=NULL; k->caps_len=0;
    if (parked) mem_free(c,k);
    (void)cont_unwind_chain(c,chain,NULL,NULL);
    if (here && c->status==K_OK) caps_scope_leave(c,here);
    if (chain) kt_drop(c,&chain->hdr);
}
void kt_cont_unwind(KtCtx *c,KtCont *k) {
    if (k && k->linked && k->state==KT_CONT_ACTIVE) cont_unwind_now(c,k);
}
int kt_cont_needs_clause_unwind(const KtHeader *h) {
    if (!h || h->desc_id!=KT_D_CONT) return 0;
    const KtCont *k=(const KtCont *)h;
    if (!(k->flags&KT_CONT_F_DETACHED) || k->state!=KT_CONT_ACTIVE || (k->flags&KT_CONT_F_RESUMED))
        return 0;
    /* A multi-shot continuation without finally/unwind hooks stays resumable. */
    if (k->mode==KT_CONT_MULTI && !chain_has_hooks(k->frames)) return 0;
    return 1;
}
int kt_cont_clause_end_v(KtCtx *c,KtCont *k,KtEvidence ev,KtValue *recovered) {
    if (!k || !kt_cont_needs_clause_unwind(&k->hdr))
        return 0;
    k->state=KT_CONT_UNWOUND;
    KtContFrame *chain=k->frames; k->frames=NULL;
    caps_scope_resume(c,k);
    int done=cont_unwind_chain(c,chain,ev,recovered);
    if (chain) kt_drop(c,&chain->hdr);
    return done;
}
void kt_cont_clause_end(KtCtx *c,KtCont *k,KtEvidence ev) {
    (void)kt_cont_clause_end_v(c,k,ev,NULL);
}
void kt_prompt_unwind_conts(KtCtx *c,KtPrompt *p) {
    while (p->active_conts) cont_unwind_now(c,p->active_conts);
}
/* Last reference to k dropped. Returns 1 when k is parked: it still owes
 * unwind hooks, which run when its prompt pops (k is then freed there). */
static int cont_park_or_unlink(KtCtx *c,KtCont *k) {
    (void)c;
    if (k->linked && k->state==KT_CONT_ACTIVE && chain_has_hooks(k->frames)) {
        atomic_store_explicit(&k->hdr.rc,0,memory_order_relaxed);
        k->parked=1; return 1;
    }
    cont_unlink(k);
    return 0;
}

void kt_prompt_suspend(KtCtx *c,KtPrompt *p,KtPromptSaved *out) {
    if (c->prompts!=p || !out) kt_trap(c,KT_ERR_INVALID,0,"prompt nesting");
    if (c->status!=K_YIELD || yield_targets(c,p))
        kt_trap(c,KT_ERR_INVALID,0,"prompt suspended without a yield passing through it");
    if (p->active_conts)
        kt_trap(c,KT_ERR_INVALID,0,"suspended handler owns resumable continuations");
    *out=(KtPromptSaved){p->outer_evidence,p->label_key,p->state_slot,p->clauses,p->tape,p->occupied,p->caps_mark};
    p->tape=NULL; p->occupied=0; p->state_slot=kt_unit();
    c->prompts=p->parent;
}
void kt_prompt_suspend_target(KtCtx *c,KtPrompt *p,KtPromptSaved *out) {
    if (c->prompts!=p || !out) kt_trap(c,KT_ERR_INVALID,0,"prompt nesting");
    if (!yield_targets(c,p)) kt_trap(c,KT_ERR_INVALID,0,"claimed prompt is not the yield's target");
    if (p->active_conts)
        kt_trap(c,KT_ERR_INVALID,0,"suspended handler owns resumable continuations");
    *out=(KtPromptSaved){p->outer_evidence,p->label_key,p->state_slot,p->clauses,p->tape,p->occupied,p->caps_mark};
    p->tape=NULL; p->occupied=0; p->state_slot=kt_unit();
    c->prompts=p->parent;
}
static KtTape *tape_clone(KtCtx *c,const KtTape *t) {
    KtTape *head=NULL,**tail=&head;
    for (;t;t=t->next) {
        KtTape *u=mem_new(c,sum(c,sizeof *u,mul(c,t->n,sizeof(KtValue))));
        u->next=NULL; u->post=t->post; u->n=t->n;
        for (size_t i=0;i<t->n;i++) { u->caps[i]=t->caps[i]; kt_value_retain(c,u->caps[i]); }
        *tail=u; tail=&u->next;
    }
    return head;
}
void kt_prompt_restore(KtCtx *c,KtPrompt *p,KtPromptSaved *saved,KtEvidence ev,int is_multi) {
    if (!saved) kt_trap(c,KT_ERR_INVALID,0,"prompt restore");
    KtTape *t;
    if (is_multi) {
        t=tape_clone(c,saved->tape);
        if (saved->occupied) kt_value_retain(c,saved->state_slot);
    } else {
        t=saved->tape; saved->tape=NULL;
    }
    kt_prompt_push(c,p,saved->label_key,ev,saved->occupied?saved->state_slot:kt_unit(),saved->clauses);
    p->occupied=saved->occupied; p->tape=t; p->caps_mark=saved->caps_mark;
    if (!is_multi) { saved->occupied=0; saved->state_slot=kt_unit(); }
}
void kt_prompt_saved_drop(KtCtx *c,KtPromptSaved *saved) {
    if (!saved) return;
    KtTape *t=saved->tape; saved->tape=NULL; tape_free(c,t);
    if (saved->occupied) { saved->occupied=0; kt_value_drop(c,saved->state_slot); }
    saved->state_slot=kt_unit();
}

KtValue kt_run_tco(KtCtx *c,KtTailFn entry,void *env,const KtValue *args,uint32_t nargs) {
    if (!entry || nargs>KT_TAIL_MAX_ARGS || (nargs && !args)) kt_trap(c,KT_ERR_INVALID,0,"tail call arity");
    KtValue slots[KT_TAIL_MAX_ARGS];
    for (uint32_t i=0;i<nargs;i++) slots[i]=args[i];
    KtTailBounce b=kt_tail_call(entry,env,nargs);
    while (b.next) {
        b=b.next(c,slots,b.nargs,b.env);
        if (b.nargs>KT_TAIL_MAX_ARGS) kt_trap(c,KT_ERR_INVALID,0,"tail call arity");
        if (c->status!=K_OK) {
            if (!b.next) break;
            for (uint32_t i=0;i<b.nargs;i++) kt_value_drop(c,slots[i]);
            return kt_unit();
        }
    }
    return b.nargs?slots[0]:kt_unit();
}

/* =========================================================================
 * Wave 2b-2A: Globals, Dynamic/COW KtArray, UTF-8 String/Bytes,
 * Checked/Fixed-Width Numerics, Host Effects, Confined Dirfd, Set
 * ========================================================================= */

static void free_heap_buf(void *p) {
    free(p);
}

/* ---- 1. Per-KtCtx Globals ---------------------------------------------- */

void kt_ctx_init_globals(KtCtx *c, size_t n) {
    if (!c || !owner(c) || c->poisoned) kt_trap(c, KT_ERR_INVALID, 0, "globals context");
    if (c->globals) {
        for (size_t i = 0; i < c->nglobals; i++) {
            if (c->globals[i].tag != KT_GLOBAL_UNINIT) kt_value_drop(c, c->globals[i]);
        }
        free(c->globals);
        c->globals = NULL;
        c->nglobals = 0;
    }
    if (!n) return;
    if (n > SIZE_MAX / sizeof(KtValue)) kt_trap(c, KT_ERR_OVERFLOW, 0, "globals size overflow");
    KtValue *g = malloc(n * sizeof(KtValue));
    if (!g) kt_trap(c, KT_ERR_OOM, 0, "globals allocation failure");
    for (size_t i = 0; i < n; i++) {
        g[i].tag = KT_GLOBAL_UNINIT;
        g[i].u.i = 0;
    }
    c->globals = g;
    c->nglobals = n;
}

KtValue kt_ctx_get_global(KtCtx *c, size_t idx) {
    if (!c || !c->globals || idx >= c->nglobals || c->globals[idx].tag == KT_GLOBAL_UNINIT)
        kt_trap(c, KT_ERR_INVALID, 0, "uninitialized global");
    KtValue v = c->globals[idx];
    kt_value_retain(c, v);
    return v;
}

void kt_ctx_set_global(KtCtx *c, size_t idx, KtValue val) {
    if (!c || !c->globals || idx >= c->nglobals) {
        kt_value_drop(c, val);
        kt_trap(c, KT_ERR_INVALID, 0, "global index");
    }
    KtValue prev = c->globals[idx];
    c->globals[idx] = val;
    if (prev.tag != KT_GLOBAL_UNINIT) kt_value_drop(c, prev);
}

/* ---- 2. Dynamic / COW / Unique-In-Place KtArray ------------------------ */

static KtStorage *storage_alloc(KtCtx *c, uint16_t dtype, size_t bytes, size_t cap_bytes, size_t extra) {
    size_t payload = sum(c, cap_bytes, extra);
    KtStorage *s = (KtStorage *)cell(c, sum(c, sizeof *s, payload), KT_D_STORAGE, 0);
    s->lease = NULL;
    s->bytes = bytes;
    s->capacity = cap_bytes;
    s->epoch = 0;
    atomic_store_explicit(&s->borrows, 0u, memory_order_relaxed);
    s->dtype = dtype;
    s->flags = KT_STORAGE_INLINE;
    s->data = (unsigned char *)s + sizeof *s;
    return s;
}

static size_t array_grow_elems(KtCtx *c, size_t cur_cap_elems, size_t need_elems, size_t elem_size) {
    size_t max_elems = SIZE_MAX / elem_size;
    if (need_elems > max_elems) kt_trap(c, KT_ERR_OVERFLOW, 0, "array capacity overflow");
    size_t cap = cur_cap_elems < 4 ? 4 : cur_cap_elems;
    while (cap < need_elems) {
        if (cap > max_elems / 2) {
            cap = need_elems;
            break;
        }
        cap *= 2;
    }
    if (cap > max_elems) cap = need_elems;
    return cap;
}

KtStorage *kt_array_new_f64(KtCtx *c, const double *elems, size_t len) {
    if (len && !elems) kt_trap(c, KT_ERR_INVALID, 0, "null f64 array");
    size_t bytes = mul(c, len, sizeof(double));
    KtStorage *s = storage_alloc(c, KT_DTYPE_F64, bytes, bytes, 0);
    if (bytes) memcpy(s->data, elems, bytes);
    return s;
}

KtStorage *kt_array_new_i64(KtCtx *c, const int64_t *elems, size_t len) {
    if (len && !elems) kt_trap(c, KT_ERR_INVALID, 0, "null i64 array");
    size_t bytes = mul(c, len, sizeof(int64_t));
    KtStorage *s = storage_alloc(c, KT_DTYPE_I64, bytes, bytes, 0);
    if (bytes) memcpy(s->data, elems, bytes);
    return s;
}

KtStorage *kt_array_new_val(KtCtx *c, const KtValue *elems, size_t len) {
    if (len && !elems) kt_trap(c, KT_ERR_INVALID, 0, "null val array");
    size_t bytes = mul(c, len, sizeof(KtValue));
    KtStorage *s = storage_alloc(c, KT_DTYPE_VAL, 0, bytes, 0);
    KtValue *dst = (KtValue *)s->data;
    for (size_t i = 0; i < len; i++) {
        dst[i] = elems[i];
        kt_value_retain(c, dst[i]);
        s->bytes = (uint64_t)(i + 1) * sizeof(KtValue);
    }
    return s;
}

size_t kt_array_len(const KtStorage *arr) {
    if (!arr) return 0;
    size_t elem = kt_dtype_size(arr->dtype);
    return elem ? (size_t)(arr->bytes / elem) : 0u;
}

KtStorage *kt_array_set_f64(KtCtx *c, KtStorage *arr, int64_t idx, double v) {
    size_t i = kt_array_check_idx(c, arr, KT_DTYPE_F64, sizeof(double), idx);
    if (donate(c, arr)) {
        ((double *)arr->data)[i] = v;
        ++c->slab->stats.reuses;
        return arr;
    }
    size_t bytes = (size_t)arr->bytes;
    KtStorage *q = storage_alloc(c, KT_DTYPE_F64, bytes, bytes, 0);
    memcpy(q->data, arr->data, bytes);
    ((double *)q->data)[i] = v;
    kt_drop(c, &arr->h);
    return q;
}

KtStorage *kt_array_set_i64(KtCtx *c, KtStorage *arr, int64_t idx, int64_t v) {
    size_t i = kt_array_check_idx(c, arr, KT_DTYPE_I64, sizeof(int64_t), idx);
    if (donate(c, arr)) {
        ((int64_t *)arr->data)[i] = v;
        ++c->slab->stats.reuses;
        return arr;
    }
    size_t bytes = (size_t)arr->bytes;
    KtStorage *q = storage_alloc(c, KT_DTYPE_I64, bytes, bytes, 0);
    memcpy(q->data, arr->data, bytes);
    ((int64_t *)q->data)[i] = v;
    kt_drop(c, &arr->h);
    return q;
}

KtStorage *kt_array_set_val(KtCtx *c, KtStorage *arr, int64_t idx, KtValue v) {
    if (!arr || arr->dtype != KT_DTYPE_VAL || (arr->bytes % sizeof(KtValue)) != 0) {
        kt_value_drop(c, v);
        kt_drop(c, arr ? &arr->h : NULL);
        kt_trap(c, KT_ERR_INVALID, 0, "array dtype");
    }
    size_t len = (size_t)(arr->bytes / sizeof(KtValue));
    if (idx < 0 || (uint64_t)idx >= (uint64_t)len) {
        kt_value_drop(c, v);
        kt_drop(c, &arr->h);
        kt_trap(c, KT_ERR_BOUNDS, 0, "bounds: array index");
    }
    size_t pos = (size_t)idx;
    if (donate(c, arr)) {
        KtValue *elems = (KtValue *)arr->data;
        KtValue old = elems[pos];
        elems[pos] = v;
        kt_value_drop(c, old);
        ++c->slab->stats.reuses;
        return arr;
    }
    size_t bytes = (size_t)arr->bytes;
    KtStorage *q = storage_alloc(c, KT_DTYPE_VAL, 0, bytes, 0);
    const KtValue *src = (const KtValue *)arr->data;
    KtValue *dst = (KtValue *)q->data;
    for (size_t i = 0; i < len; i++) {
        if (i == pos) {
            dst[i] = v;
        } else {
            dst[i] = src[i];
            kt_value_retain(c, dst[i]);
        }
        q->bytes = (uint64_t)(i + 1) * sizeof(KtValue);
    }
    kt_drop(c, &arr->h);
    return q;
}

KtStorage *kt_array_push_f64(KtCtx *c, KtStorage *arr, double v) {
    if (!arr || arr->dtype != KT_DTYPE_F64 || (arr->bytes % sizeof(double)) != 0)
        kt_trap(c, KT_ERR_INVALID, 0, "array dtype");
    size_t len = (size_t)(arr->bytes / sizeof(double));
    size_t new_bytes = sum(c, (size_t)arr->bytes, sizeof(double));
    if (donate(c, arr) && (arr->flags & KT_STORAGE_INLINE) && new_bytes <= arr->capacity) {
        ((double *)arr->data)[len] = v;
        arr->bytes = new_bytes;
        ++c->slab->stats.reuses;
        return arr;
    }
    size_t cap_elems = array_grow_elems(c, (size_t)(arr->capacity / sizeof(double)), len + 1, sizeof(double));
    size_t cap_bytes = mul(c, cap_elems, sizeof(double));
    KtStorage *q = storage_alloc(c, KT_DTYPE_F64, new_bytes, cap_bytes, 0);
    if (arr->bytes) memcpy(q->data, arr->data, (size_t)arr->bytes);
    ((double *)q->data)[len] = v;
    kt_drop(c, &arr->h);
    return q;
}

KtStorage *kt_array_push_i64(KtCtx *c, KtStorage *arr, int64_t v) {
    if (!arr || arr->dtype != KT_DTYPE_I64 || (arr->bytes % sizeof(int64_t)) != 0)
        kt_trap(c, KT_ERR_INVALID, 0, "array dtype");
    size_t len = (size_t)(arr->bytes / sizeof(int64_t));
    size_t new_bytes = sum(c, (size_t)arr->bytes, sizeof(int64_t));
    if (donate(c, arr) && (arr->flags & KT_STORAGE_INLINE) && new_bytes <= arr->capacity) {
        ((int64_t *)arr->data)[len] = v;
        arr->bytes = new_bytes;
        ++c->slab->stats.reuses;
        return arr;
    }
    size_t cap_elems = array_grow_elems(c, (size_t)(arr->capacity / sizeof(int64_t)), len + 1, sizeof(int64_t));
    size_t cap_bytes = mul(c, cap_elems, sizeof(int64_t));
    KtStorage *q = storage_alloc(c, KT_DTYPE_I64, new_bytes, cap_bytes, 0);
    if (arr->bytes) memcpy(q->data, arr->data, (size_t)arr->bytes);
    ((int64_t *)q->data)[len] = v;
    kt_drop(c, &arr->h);
    return q;
}

KtStorage *kt_array_push_val(KtCtx *c, KtStorage *arr, KtValue v) {
    if (!arr || arr->dtype != KT_DTYPE_VAL || (arr->bytes % sizeof(KtValue)) != 0) {
        kt_value_drop(c, v);
        kt_drop(c, arr ? &arr->h : NULL);
        kt_trap(c, KT_ERR_INVALID, 0, "array dtype");
    }
    size_t len = (size_t)(arr->bytes / sizeof(KtValue));
    size_t new_bytes = sum(c, (size_t)arr->bytes, sizeof(KtValue));
    if (donate(c, arr) && (arr->flags & KT_STORAGE_INLINE) && new_bytes <= arr->capacity) {
        ((KtValue *)arr->data)[len] = v;
        arr->bytes = new_bytes;
        ++c->slab->stats.reuses;
        return arr;
    }
    size_t cap_elems = array_grow_elems(c, (size_t)(arr->capacity / sizeof(KtValue)), len + 1, sizeof(KtValue));
    size_t cap_bytes = mul(c, cap_elems, sizeof(KtValue));
    KtStorage *q = storage_alloc(c, KT_DTYPE_VAL, 0, cap_bytes, 0);
    const KtValue *src = (const KtValue *)arr->data;
    KtValue *dst = (KtValue *)q->data;
    for (size_t i = 0; i < len; i++) {
        dst[i] = src[i];
        kt_value_retain(c, dst[i]);
        q->bytes = (uint64_t)(i + 1) * sizeof(KtValue);
    }
    dst[len] = v;
    q->bytes = new_bytes;
    kt_drop(c, &arr->h);
    return q;
}

KtStorage *kt_array_concat_f64(KtCtx *c, KtStorage *a, const KtStorage *b) {
    if (!a || !b || a->dtype != KT_DTYPE_F64 || b->dtype != KT_DTYPE_F64 ||
        (a->bytes % sizeof(double)) != 0 || (b->bytes % sizeof(double)) != 0)
        kt_trap(c, KT_ERR_INVALID, 0, "array concat dtype");
    if (b->bytes == 0) return a;
    size_t new_bytes = sum(c, (size_t)a->bytes, (size_t)b->bytes);
    if (donate(c, a) && (a->flags & KT_STORAGE_INLINE) && new_bytes <= a->capacity) {
        memmove((unsigned char *)a->data + a->bytes, b->data, (size_t)b->bytes);
        a->bytes = new_bytes;
        ++c->slab->stats.reuses;
        return a;
    }
    KtStorage *q = storage_alloc(c, KT_DTYPE_F64, new_bytes, new_bytes, 0);
    if (a->bytes) memcpy(q->data, a->data, (size_t)a->bytes);
    memcpy((unsigned char *)q->data + a->bytes, b->data, (size_t)b->bytes);
    kt_drop(c, &a->h);
    return q;
}

KtStorage *kt_array_concat_i64(KtCtx *c, KtStorage *a, const KtStorage *b) {
    if (!a || !b || a->dtype != KT_DTYPE_I64 || b->dtype != KT_DTYPE_I64 ||
        (a->bytes % sizeof(int64_t)) != 0 || (b->bytes % sizeof(int64_t)) != 0)
        kt_trap(c, KT_ERR_INVALID, 0, "array concat dtype");
    if (b->bytes == 0) return a;
    size_t new_bytes = sum(c, (size_t)a->bytes, (size_t)b->bytes);
    if (donate(c, a) && (a->flags & KT_STORAGE_INLINE) && new_bytes <= a->capacity) {
        memmove((unsigned char *)a->data + a->bytes, b->data, (size_t)b->bytes);
        a->bytes = new_bytes;
        ++c->slab->stats.reuses;
        return a;
    }
    KtStorage *q = storage_alloc(c, KT_DTYPE_I64, new_bytes, new_bytes, 0);
    if (a->bytes) memcpy(q->data, a->data, (size_t)a->bytes);
    memcpy((unsigned char *)q->data + a->bytes, b->data, (size_t)b->bytes);
    kt_drop(c, &a->h);
    return q;
}

KtStorage *kt_array_concat_val(KtCtx *c, KtStorage *a, const KtStorage *b) {
    if (!a || !b || a->dtype != KT_DTYPE_VAL || b->dtype != KT_DTYPE_VAL ||
        (a->bytes % sizeof(KtValue)) != 0 || (b->bytes % sizeof(KtValue)) != 0)
        kt_trap(c, KT_ERR_INVALID, 0, "array concat dtype");
    if (b->bytes == 0) return a;
    size_t la = (size_t)(a->bytes / sizeof(KtValue));
    size_t lb = (size_t)(b->bytes / sizeof(KtValue));
    size_t new_bytes = sum(c, (size_t)a->bytes, (size_t)b->bytes);
    if (donate(c, a) && (a->flags & KT_STORAGE_INLINE) && new_bytes <= a->capacity) {
        KtValue *dst = (KtValue *)a->data;
        const KtValue *sb = (const KtValue *)b->data;
        for (size_t i = 0; i < lb; i++) {
            dst[la + i] = sb[i];
            kt_value_retain(c, dst[la + i]);
            a->bytes = (uint64_t)(la + i + 1) * sizeof(KtValue);
        }
        ++c->slab->stats.reuses;
        return a;
    }
    KtStorage *q = storage_alloc(c, KT_DTYPE_VAL, 0, new_bytes, 0);
    KtValue *dst = (KtValue *)q->data;
    const KtValue *sa = (const KtValue *)a->data;
    const KtValue *sb = (const KtValue *)b->data;
    for (size_t i = 0; i < la; i++) {
        dst[i] = sa[i];
        kt_value_retain(c, dst[i]);
        q->bytes = (uint64_t)(i + 1) * sizeof(KtValue);
    }
    for (size_t i = 0; i < lb; i++) {
        dst[la + i] = sb[i];
        kt_value_retain(c, dst[la + i]);
        q->bytes = (uint64_t)(la + i + 1) * sizeof(KtValue);
    }
    kt_drop(c, &a->h);
    return q;
}

KtStorage *kt_array_range(KtCtx *c, int64_t lo, int64_t hi) {
    if (lo >= hi) return kt_array_new_i64(c, NULL, 0);
    uint64_t ulen = (uint64_t)hi - (uint64_t)lo;
    if (ulen > (UINT64_C(1) << 28))
        kt_trap(c, KT_ERR_BOUNDS, 0, "bounds: range exceeds 2^28");
    size_t len = (size_t)ulen;
    size_t bytes = mul(c, len, sizeof(int64_t));
    KtStorage *s = storage_alloc(c, KT_DTYPE_I64, bytes, bytes, 0);
    int64_t *p = (int64_t *)s->data;
    for (size_t i = 0; i < len; i++) {
        p[i] = kt_u64_to_i64((uint64_t)lo + (uint64_t)i);
    }
    return s;
}

int64_t kt_array_sum_i64(KtCtx *c, const KtStorage *arr) {
    if (!arr || arr->dtype != KT_DTYPE_I64 || (arr->bytes % sizeof(int64_t)) != 0)
        kt_trap(c, KT_ERR_INVALID, 0, "array sum_i64 dtype");
    const int64_t *p = (const int64_t *)arr->data;
    size_t n = (size_t)(arr->bytes / sizeof(int64_t));
    int64_t acc = 0;
    for (size_t i = 0; i < n; i++) acc = kt_i64_add(c, acc, p[i]);
    return acc;
}

double kt_array_sum_f64(const KtStorage *arr) {
    if (!arr || arr->dtype != KT_DTYPE_F64 || (arr->bytes % sizeof(double)) != 0) return 0.0;
    const double *p = (const double *)arr->data;
    size_t n = (size_t)(arr->bytes / sizeof(double));
    double acc = 0.0;
    for (size_t i = 0; i < n; i++) acc += p[i];
    return acc;
}

double kt_array_dot_f64(KtCtx *c, const KtStorage *a, const KtStorage *b) {
    if (!a || !b || a->dtype != KT_DTYPE_F64 || b->dtype != KT_DTYPE_F64 ||
        (a->bytes % sizeof(double)) != 0 || (b->bytes % sizeof(double)) != 0)
        kt_trap(c, KT_ERR_INVALID, 0, "array dot dtype");
    if (a->bytes != b->bytes)
        kt_trap(c, KT_ERR_BOUNDS, 0, "bounds: dot length");
    const double *pa = (const double *)a->data;
    const double *pb = (const double *)b->data;
    size_t n = (size_t)(a->bytes / sizeof(double));
    double acc = 0.0;
    for (size_t i = 0; i < n; i++) acc += pa[i] * pb[i];
    return acc;
}

KtStorage *kt_array_scale_f64(KtCtx *c, KtStorage *arr, double s) {
    if (!arr || arr->dtype != KT_DTYPE_F64 || (arr->bytes % sizeof(double)) != 0)
        kt_trap(c, KT_ERR_INVALID, 0, "array scale dtype");
    size_t n = (size_t)(arr->bytes / sizeof(double));
    if (donate(c, arr)) {
        double *p = (double *)arr->data;
        for (size_t i = 0; i < n; i++) p[i] = s * p[i];
        ++c->slab->stats.reuses;
        return arr;
    }
    size_t bytes = (size_t)arr->bytes;
    KtStorage *q = storage_alloc(c, KT_DTYPE_F64, bytes, bytes, 0);
    const double *src = (const double *)arr->data;
    double *dst = (double *)q->data;
    for (size_t i = 0; i < n; i++) dst[i] = s * src[i];
    kt_drop(c, &arr->h);
    return q;
}

KtStorage *kt_array_ensure_unique_val(KtCtx *c, KtStorage *arr) {
    if (!arr || arr->dtype != KT_DTYPE_VAL || (arr->bytes % sizeof(KtValue)) != 0)
        kt_trap(c, KT_ERR_INVALID, 0, "array ensure_unique dtype");
    if (donate(c, arr)) return arr;
    size_t len = (size_t)(arr->bytes / sizeof(KtValue));
    size_t bytes = (size_t)arr->bytes;
    KtStorage *q = storage_alloc(c, KT_DTYPE_VAL, 0, bytes, 0);
    const KtValue *src = (const KtValue *)arr->data;
    KtValue *dst = (KtValue *)q->data;
    for (size_t i = 0; i < len; i++) {
        dst[i] = src[i];
        kt_value_retain(c, dst[i]);
        q->bytes = (uint64_t)(i + 1) * sizeof(KtValue);
    }
    kt_drop(c, &arr->h);
    return q;
}

KtValue kt_array_take_slot_val(KtCtx *c, KtStorage *unique_arr, int64_t idx) {
    if (!unique_arr || unique_arr->dtype != KT_DTYPE_VAL ||
        !kt_storage_donatable(unique_arr))
        kt_trap(c, KT_ERR_INVALID, 0, "take_slot requires unique unborrowed val array");
    size_t i = kt_array_check_idx(c, unique_arr, KT_DTYPE_VAL, sizeof(KtValue), idx);
    KtValue *elems = (KtValue *)unique_arr->data;
    KtValue v = elems[i];
    elems[i] = kt_unit();
    return v;
}

/* ---- 3. UTF-8 String & Bytes Runtime ----------------------------------- */

static size_t utf8_decode_one(const unsigned char *p, size_t n, uint32_t *cp) {
    if (!n) return 0;
    unsigned b0 = p[0];
    if (b0 < 0x80) {
        if (cp) *cp = b0;
        return 1;
    }
    if (b0 >= 0xc2 && b0 <= 0xdf) {
        if (n < 2 || (p[1] & 0xc0) != 0x80) return 0;
        if (cp) *cp = ((uint32_t)(b0 & 0x1f) << 6) | (uint32_t)(p[1] & 0x3f);
        return 2;
    }
    if (b0 >= 0xe0 && b0 <= 0xef) {
        if (n < 3 || (p[1] & 0xc0) != 0x80 || (p[2] & 0xc0) != 0x80) return 0;
        if ((b0 == 0xe0 && p[1] < 0xa0) || (b0 == 0xed && p[1] >= 0xa0)) return 0;
        if (cp) *cp = ((uint32_t)(b0 & 0x0f) << 12) | ((uint32_t)(p[1] & 0x3f) << 6) | (uint32_t)(p[2] & 0x3f);
        return 3;
    }
    if (b0 >= 0xf0 && b0 <= 0xf4) {
        if (n < 4 || (p[1] & 0xc0) != 0x80 || (p[2] & 0xc0) != 0x80 || (p[3] & 0xc0) != 0x80) return 0;
        if ((b0 == 0xf0 && p[1] < 0x90) || (b0 == 0xf4 && p[1] >= 0x90)) return 0;
        if (cp) *cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(p[1] & 0x3f) << 12) |
                      ((uint32_t)(p[2] & 0x3f) << 6) | (uint32_t)(p[3] & 0x3f);
        return 4;
    }
    return 0;
}

/* Exact Unicode White_Space property matching Rust char::is_whitespace(). */
static int is_unicode_whitespace(uint32_t cp) {
    if (cp <= 0x20) return cp == 0x20 || (cp >= 0x09 && cp <= 0x0d);
    if (cp < 0x85) return 0;
    if (cp == 0x85 || cp == 0xa0 || cp == 0x1680) return 1;
    if (cp >= 0x2000 && cp <= 0x200a) return 1;
    return cp == 0x2028 || cp == 0x2029 || cp == 0x202f || cp == 0x205f || cp == 0x3000;
}

static KtStorage *str_alloc_unchecked(KtCtx *c, const char *p, size_t n) {
    KtStorage *s = storage_alloc(c, KT_DTYPE_STRING, n, n, 1);
    if (n) memcpy(s->data, p, n);
    ((char *)s->data)[n] = '\0';
    return s;
}

KtStorage *kt_str_new(KtCtx *c, const char *s_utf8, size_t byte_len) {
    if (byte_len && !s_utf8) kt_trap(c, KT_ERR_INVALID, 0, "null string");
    if (byte_len && !utf8((const unsigned char *)s_utf8, byte_len))
        kt_trap(c, KT_ERR_INVALID, 0, "invalid UTF-8");
    return str_alloc_unchecked(c, s_utf8, byte_len);
}

KtStorage *kt_bytes_new(KtCtx *c, const uint8_t *data, size_t len) {
    return kt_storage_new(c, KT_DTYPE_BYTES, data, len);
}
KtStorage *kt_bytes_new_zeroed(KtCtx *c, size_t len) {
    KtStorage *s=(KtStorage *)cell(c,sum(c,sizeof *s,len),KT_D_STORAGE,0);
    s->lease=NULL; s->bytes=s->capacity=len; s->epoch=0;
    atomic_store_explicit(&s->borrows,0,memory_order_relaxed);
    s->dtype=KT_DTYPE_BYTES; s->flags=KT_STORAGE_INLINE; s->data=(unsigned char *)s+sizeof *s;
    if (len) memset(s->data,0,len);
    return s;
}

KtStorage *kt_bytes_from_i64_array(KtCtx *c, const KtStorage *a) {
    if (!a || a->dtype != KT_DTYPE_I64) kt_trap(c, KT_ERR_INVALID, 0, "bytes_from_array dtype");
    size_t n = kt_array_len(a);
    KtStorage *b = storage_alloc(c, KT_DTYPE_BYTES, n, n, 0);
    const int64_t *src = (const int64_t *)a->data;
    unsigned char *dst = (unsigned char *)b->data;
    for (size_t i = 0; i < n; i++) dst[i] = (unsigned char)((uint64_t)src[i] & 0xffu);
    return b;
}

KtStorage *kt_bytes_slice(KtCtx *c, const KtStorage *b, int64_t start, int64_t len) {
    if (!b || b->dtype != KT_DTYPE_BYTES || start < 0 || len <= 0 ||
        (uint64_t)start > b->bytes || (uint64_t)len > b->bytes - (uint64_t)start)
        return kt_bytes_new(c, NULL, 0);
    return kt_bytes_new(c, (const uint8_t *)b->data + (size_t)start, (size_t)len);
}

KtStorage *kt_bytes_to_i64_array(KtCtx *c, const KtStorage *b) {
    if (!b || b->dtype != KT_DTYPE_BYTES) kt_trap(c, KT_ERR_INVALID, 0, "bytes_to_array dtype");
    size_t n = (size_t)b->bytes;
    size_t bytes = mul(c, n, sizeof(int64_t));
    KtStorage *a = storage_alloc(c, KT_DTYPE_I64, bytes, bytes, 0);
    const uint8_t *src = b->data;
    int64_t *dst = a->data;
    for (size_t i = 0; i < n; i++) dst[i] = src[i];
    return a;
}

KtStorage *kt_bytes_from_str(KtCtx *c, const KtStorage *s) {
    if (!s || s->dtype != KT_DTYPE_STRING) kt_trap(c, KT_ERR_INVALID, 0, "bytes_from_str dtype");
    return kt_bytes_new(c, (const uint8_t *)s->data, (size_t)s->bytes);
}

uint8_t kt_bytes_is_utf8(const KtStorage *b) {
    if (!b || !b->bytes) return 1;
    return (uint8_t)(utf8((const unsigned char *)b->data, (size_t)b->bytes) != 0);
}

KtStorage *kt_show_bytes(KtCtx *c, const KtStorage *b) {
    if (!b || b->dtype != KT_DTYPE_BYTES) kt_trap(c, KT_ERR_INVALID, 0, "show bytes dtype");
    size_t n = (size_t)b->bytes;
    if (n > (SIZE_MAX - 3U) / 4U) kt_trap(c, KT_ERR_OOM, 0, "show bytes too large");
    char *tmp = (char *)malloc(n * 4U + 3U);
    if (!tmp) kt_trap(c, KT_ERR_OOM, 0, "show bytes");
    static const char hx[] = "0123456789abcdef";
    size_t o = 0;
    tmp[o++] = 'b'; tmp[o++] = '"';
    for (size_t i = 0; i < n; i++) {
        unsigned char u = ((const unsigned char *)b->data)[i];
        if (u == '"' || u == '\\') { tmp[o++] = '\\'; tmp[o++] = (char)u; }
        else if (u >= 0x20 && u <= 0x7e) tmp[o++] = (char)u;
        else { tmp[o++] = '\\'; tmp[o++] = 'x'; tmp[o++] = hx[u >> 4]; tmp[o++] = hx[u & 15u]; }
    }
    tmp[o++] = '"';
    KtStorage *s = kt_str_new(c, tmp, o);
    free(tmp);
    return s;
}

KtStorage *kt_bytes_to_str(KtCtx *c, const KtStorage *b) {
    if (!b || b->dtype != KT_DTYPE_BYTES) kt_trap(c, KT_ERR_INVALID, 0, "bytes_to_str dtype");
    return kt_str_new(c, (const char *)b->data, (size_t)b->bytes);
}

KtStorage *kt_str_concat(KtCtx *c, const KtStorage *a, const KtStorage *b) {
    if (!a || !b || a->dtype != KT_DTYPE_STRING || b->dtype != KT_DTYPE_STRING)
        kt_trap(c, KT_ERR_INVALID, 0, "str_concat dtype");
    size_t total = sum(c, (size_t)a->bytes, (size_t)b->bytes);
    KtStorage *s = storage_alloc(c, KT_DTYPE_STRING, total, total, 1);
    if (a->bytes) memcpy(s->data, a->data, (size_t)a->bytes);
    if (b->bytes) memcpy((unsigned char *)s->data + a->bytes, b->data, (size_t)b->bytes);
    ((char *)s->data)[total] = '\0';
    return s;
}

size_t kt_str_byte_len(const KtStorage *s) {
    return s ? (size_t)s->bytes : 0;
}

size_t kt_str_char_len(const KtStorage *s) {
    if (!s || !s->bytes) return 0;
    const unsigned char *p = (const unsigned char *)s->data;
    size_t n = (size_t)s->bytes, count = 0;
    for (size_t i = 0; i < n; i++) {
        if ((p[i] & 0xc0) != 0x80) ++count;
    }
    return count;
}

KtStorage *kt_str_slice(KtCtx *c, const KtStorage *s, int64_t start, int64_t end) {
    if (!s || s->dtype != KT_DTYPE_STRING) kt_trap(c, KT_ERR_INVALID, 0, "str_slice dtype");
    if (start < 0 || end < start) kt_trap(c, KT_ERR_BOUNDS, 0, "bounds: string slice");
    const unsigned char *p = (const unsigned char *)s->data;
    size_t n = (size_t)s->bytes, k = 0, bs = 0;
    uint64_t pt = 0;
    while (pt < (uint64_t)end && k < n) {
        if (pt == (uint64_t)start) bs = k;
        size_t w = utf8_decode_one(p + k, n - k, NULL);
        if (!w) kt_trap(c, KT_ERR_INVALID, 0, "invalid UTF-8");
        k += w;
        ++pt;
    }
    if (pt != (uint64_t)end) kt_trap(c, KT_ERR_BOUNDS, 0, "bounds: string slice");
    if (start == end) bs = k;
    return str_alloc_unchecked(c, (const char *)p + bs, k - bs);
}

KtStorage *kt_str_chars(KtCtx *c, const KtStorage *s) {
    if (!s || s->dtype != KT_DTYPE_STRING) kt_trap(c, KT_ERR_INVALID, 0, "str_chars dtype");
    size_t count = kt_str_char_len(s);
    size_t arr_bytes = mul(c, count, sizeof(KtValue));
    KtStorage *arr = storage_alloc(c, KT_DTYPE_VAL, 0, arr_bytes, 0);
    KtValue *dst = (KtValue *)arr->data;
    const unsigned char *p = (const unsigned char *)s->data;
    size_t n = (size_t)s->bytes, k = 0, idx = 0;
    while (k < n) {
        size_t w = utf8_decode_one(p + k, n - k, NULL);
        if (!w) {
            kt_drop(c, &arr->h);
            kt_trap(c, KT_ERR_INVALID, 0, "invalid UTF-8");
        }
        KtStorage *ch = str_alloc_unchecked(c, (const char *)p + k, w);
        dst[idx++] = kt_ref(&ch->h);
        arr->bytes = (uint64_t)idx * sizeof(KtValue);
        k += w;
    }
    return arr;
}

int kt_str_starts_with(const KtStorage *s, const KtStorage *sub) {
    if (!s || !sub) return 0;
    size_t n = (size_t)s->bytes, m = (size_t)sub->bytes;
    return m <= n && (!m || memcmp(s->data, sub->data, m) == 0);
}

int kt_str_ends_with(const KtStorage *s, const KtStorage *sub) {
    if (!s || !sub) return 0;
    size_t n = (size_t)s->bytes, m = (size_t)sub->bytes;
    return m <= n && (!m || memcmp((const unsigned char *)s->data + (n - m), sub->data, m) == 0);
}

int kt_str_contains(const KtStorage *s, const KtStorage *sub) {
    if (!s || !sub) return 0;
    size_t n = (size_t)s->bytes, m = (size_t)sub->bytes;
    if (!m) return 1;
    if (m > n) return 0;
    const unsigned char *p = (const unsigned char *)s->data;
    const unsigned char *q = (const unsigned char *)sub->data;
    for (size_t i = 0; i + m <= n; i++) {
        if (memcmp(p + i, q, m) == 0) return 1;
    }
    return 0;
}

static void trim_span(const unsigned char *p, size_t n, size_t *out_start, size_t *out_end) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t cp = 0;
        size_t w = utf8_decode_one(p + lo, hi - lo, &cp);
        if (!w || !is_unicode_whitespace(cp)) break;
        lo += w;
    }
    while (hi > lo) {
        size_t prev = hi - 1;
        while (prev > lo && (p[prev] & 0xc0) == 0x80) --prev;
        uint32_t cp = 0;
        size_t w = utf8_decode_one(p + prev, hi - prev, &cp);
        if (!w || prev + w != hi || !is_unicode_whitespace(cp)) break;
        hi = prev;
    }
    *out_start = lo;
    *out_end = hi;
}

KtStorage *kt_str_trim(KtCtx *c, const KtStorage *s) {
    if (!s || s->dtype != KT_DTYPE_STRING) kt_trap(c, KT_ERR_INVALID, 0, "str_trim dtype");
    size_t lo = 0, hi = 0;
    trim_span((const unsigned char *)s->data, (size_t)s->bytes, &lo, &hi);
    return str_alloc_unchecked(c, (const char *)s->data + lo, hi - lo);
}

KtStorage *kt_str_from_codepoint(KtCtx *c, int64_t cp) {
    unsigned char b[4];
    size_t n = 0;
    if (cp < 0 || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) n = 0;
    else if (cp < 0x80) { b[0] = (unsigned char)cp; n = 1; }
    else if (cp < 0x800) { b[0] = (unsigned char)(0xC0 | (cp >> 6)); b[1] = (unsigned char)(0x80 | (cp & 0x3F)); n = 2; }
    else if (cp < 0x10000) {
        b[0] = (unsigned char)(0xE0 | (cp >> 12)); b[1] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
        b[2] = (unsigned char)(0x80 | (cp & 0x3F)); n = 3;
    } else {
        b[0] = (unsigned char)(0xF0 | (cp >> 18)); b[1] = (unsigned char)(0x80 | ((cp >> 12) & 0x3F));
        b[2] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F)); b[3] = (unsigned char)(0x80 | (cp & 0x3F)); n = 4;
    }
    return str_alloc_unchecked(c, (const char *)b, n);
}

KtStorage *kt_str_split(KtCtx *c, const KtStorage *s, const KtStorage *sep) {
    if (!s || !sep || s->dtype != KT_DTYPE_STRING || sep->dtype != KT_DTYPE_STRING)
        kt_trap(c, KT_ERR_INVALID, 0, "str_split dtype");
    if (sep->bytes == 0)
        kt_trap(c, KT_ERR_INVALID, 0, "empty split separator");
    const unsigned char *p = (const unsigned char *)s->data;
    const unsigned char *q = (const unsigned char *)sep->data;
    size_t n = (size_t)s->bytes, m = (size_t)sep->bytes;
    size_t parts = 1;
    for (size_t i = 0; i + m <= n; ) {
        if (memcmp(p + i, q, m) == 0) {
            ++parts;
            i += m;
        } else {
            ++i;
        }
    }
    size_t arr_bytes = mul(c, parts, sizeof(KtValue));
    KtStorage *arr = storage_alloc(c, KT_DTYPE_VAL, 0, arr_bytes, 0);
    KtValue *dst = (KtValue *)arr->data;
    size_t idx = 0, start = 0;
    for (size_t i = 0; i + m <= n; ) {
        if (memcmp(p + i, q, m) == 0) {
            KtStorage *part = str_alloc_unchecked(c, (const char *)p + start, i - start);
            dst[idx++] = kt_ref(&part->h);
            arr->bytes = (uint64_t)idx * sizeof(KtValue);
            i += m;
            start = i;
        } else {
            ++i;
        }
    }
    KtStorage *tail = str_alloc_unchecked(c, (const char *)p + start, n - start);
    dst[idx++] = kt_ref(&tail->h);
    arr->bytes = (uint64_t)idx * sizeof(KtValue);
    return arr;
}

KtStorage *kt_str_join(KtCtx *c, const KtStorage *arr_val, const KtStorage *sep) {
    if (!arr_val || !sep || arr_val->dtype != KT_DTYPE_VAL || sep->dtype != KT_DTYPE_STRING ||
        (arr_val->bytes % sizeof(KtValue)) != 0)
        kt_trap(c, KT_ERR_INVALID, 0, "str_join dtype");
    size_t n = (size_t)(arr_val->bytes / sizeof(KtValue));
    const KtValue *elems = (const KtValue *)arr_val->data;
    size_t total = 0;
    for (size_t i = 0; i < n; i++) {
        if (elems[i].tag != KT_REF || !elems[i].u.p ||
            elems[i].u.p->desc_id != KT_D_STORAGE ||
            ((const KtStorage *)elems[i].u.p)->dtype != KT_DTYPE_STRING)
            kt_trap(c, KT_ERR_INVALID, 0, "str_join element dtype");
        total = sum(c, total, (size_t)((const KtStorage *)elems[i].u.p)->bytes);
    }
    if (n > 1) total = sum(c, total, mul(c, n - 1, (size_t)sep->bytes));
    KtStorage *out = storage_alloc(c, KT_DTYPE_STRING, total, total, 1);
    unsigned char *dst = (unsigned char *)out->data;
    size_t pos = 0;
    for (size_t i = 0; i < n; i++) {
        if (i && sep->bytes) {
            memcpy(dst + pos, sep->data, (size_t)sep->bytes);
            pos += (size_t)sep->bytes;
        }
        const KtStorage *part = (const KtStorage *)elems[i].u.p;
        if (part->bytes) {
            memcpy(dst + pos, part->data, (size_t)part->bytes);
            pos += (size_t)part->bytes;
        }
    }
    dst[pos] = '\0';
    return out;
}

int kt_str_cmp(const KtStorage *a, const KtStorage *b) {
    size_t na = a ? (size_t)a->bytes : 0;
    size_t nb = b ? (size_t)b->bytes : 0;
    size_t mn = na < nb ? na : nb;
    int r = mn ? memcmp(a->data, b->data, mn) : 0;
    if (r) return r < 0 ? -1 : 1;
    return (na > nb) - (na < nb);
}

int kt_str_eq(const KtStorage *a, const KtStorage *b) {
    if (!a || !b) return a == b;
    return a->bytes == b->bytes && (!a->bytes || memcmp(a->data, b->data, (size_t)a->bytes) == 0);
}

/* ---- Locale-independent float text ----------------------------------
 * Ker floats always use '.', whatever locale the host program set with
 * setlocale(). Formatting and parsing run under a per-thread "C" locale
 * (uselocale changes only the calling thread); if it cannot be created
 * the host's decimal point is translated instead. */
static pthread_once_t c_locale_once = PTHREAD_ONCE_INIT;
static locale_t c_locale_v = (locale_t)0;
static void c_locale_init(void) { c_locale_v = newlocale(LC_ALL_MASK, "C", (locale_t)0); }
static locale_t c_locale(void) {
    (void)pthread_once(&c_locale_once, c_locale_init);
    return c_locale_v;
}
/* Replace the locale decimal point (possibly multi-byte) by '.'. */
static int dp_to_dot(char *buf, int n) {
    const char *dp = localeconv()->decimal_point;
    size_t dl = dp ? strlen(dp) : 0;
    if (n <= 0 || dl == 0 || (dl == 1 && dp[0] == '.')) return n;
    char *hit = strstr(buf, dp);
    if (!hit) return n;
    *hit = '.';
    memmove(hit + 1, hit + dl, strlen(hit + dl) + 1);
    return n - (int)(dl - 1);
}
#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 3, 4)))
#endif
static int snprintf_c(char *buf, size_t n, const char *fmt, ...) {
    if (!fmt) return -1;
    va_list ap;
    va_start(ap, fmt);
    locale_t cl = c_locale();
    locale_t old = cl ? uselocale(cl) : (locale_t)0;
    int r = vsnprintf(buf, n, fmt, ap);
    if (cl) (void)uselocale(old);
    va_end(ap);
    if (!cl && r >= 0 && (size_t)r < n) r = dp_to_dot(buf, r);
    return r;
}
/* strtod/strtof of C-locale text (s uses '.'). */
static double strtod_c(const char *s, char **end, int f32) {
    locale_t cl = c_locale();
    if (cl) {
        locale_t old = uselocale(cl);
        double v = f32 ? (double)strtof(s, end) : strtod(s, end);
        (void)uselocale(old);
        return v;
    }
    const char *dp = localeconv()->decimal_point;
    size_t dl = dp ? strlen(dp) : 0, sl = strlen(s);
    if (dl == 1 && dp[0] == '.') return f32 ? (double)strtof(s, end) : strtod(s, end);
    char tmp[512];
    const char *dot = strchr(s, '.');
    if (!dot || dl == 0 || sl + dl >= sizeof tmp) return f32 ? (double)strtof(s, end) : strtod(s, end);
    size_t pre = (size_t)(dot - s);
    memcpy(tmp, s, pre); memcpy(tmp + pre, dp, dl); memcpy(tmp + pre + dl, dot + 1, sl - pre);
    char *te = NULL;
    double v = f32 ? (double)strtof(tmp, &te) : strtod(tmp, &te);
    if (end) {
        size_t used = (size_t)(te - tmp);
        *end = (char *)s + (used > pre ? used - (dl - 1) : used);
    }
    return v;
}

int kt_parse_int(const KtStorage *s, int64_t *out) {
    if (!s || s->dtype != KT_DTYPE_STRING) return 0;
    const unsigned char *p = (const unsigned char *)s->data;
    size_t lo = 0, hi = 0;
    trim_span(p, (size_t)s->bytes, &lo, &hi);
    if (lo == hi) return 0;
    int neg = 0;
    if (p[lo] == '+') {
        ++lo;
    } else if (p[lo] == '-') {
        neg = 1;
        ++lo;
    }
    if (lo == hi) return 0;
    uint64_t limit = neg ? ((uint64_t)INT64_MAX + 1ULL) : (uint64_t)INT64_MAX;
    uint64_t acc = 0;
    for (size_t i = lo; i < hi; i++) {
        if (p[i] < '0' || p[i] > '9') return 0;
        uint64_t d = (uint64_t)(p[i] - '0');
        if (acc > (limit - d) / 10ULL) return 0;
        acc = acc * 10ULL + d;
    }
    if (out) *out = neg ? kt_u64_to_i64(0ULL - acc) : (int64_t)acc;
    return 1;
}

static int ascii_ci_eq(const unsigned char *p, size_t n, const char *lit) {
    size_t m = strlen(lit);
    if (n != m) return 0;
    for (size_t i = 0; i < n; i++) {
        unsigned ch = p[i];
        if (ch >= 'A' && ch <= 'Z') ch += 32;
        if (ch != (unsigned char)lit[i]) return 0;
    }
    return 1;
}

int kt_parse_float(const KtStorage *s, double *out) {
    if (!s || s->dtype != KT_DTYPE_STRING) return 0;
    const unsigned char *p = (const unsigned char *)s->data;
    size_t lo = 0, hi = 0;
    trim_span(p, (size_t)s->bytes, &lo, &hi);
    if (lo == hi) return 0;
    size_t i = lo;
    int neg = 0;
    if (p[i] == '+') {
        ++i;
    } else if (p[i] == '-') {
        neg = 1;
        ++i;
    }
    if (i == hi) return 0;
    size_t rem = hi - i;
    if (ascii_ci_eq(p + i, rem, "inf") || ascii_ci_eq(p + i, rem, "infinity")) {
        if (out) *out = neg ? -(double)INFINITY : (double)INFINITY;
        return 1;
    }
    if (ascii_ci_eq(p + i, rem, "nan")) {
        if (out) {
            double v = (double)NAN;
            *out = neg ? -v : v;
        }
        return 1;
    }
    /* Rust f64::from_str accepts decimal syntax only (no hex floats). */
    size_t j = i;
    int has_int = 0, has_frac = 0;
    while (j < hi && p[j] >= '0' && p[j] <= '9') { has_int = 1; ++j; }
    if (j < hi && p[j] == '.') {
        ++j;
        while (j < hi && p[j] >= '0' && p[j] <= '9') { has_frac = 1; ++j; }
    }
    if (!has_int && !has_frac) return 0;
    if (j < hi && (p[j] == 'e' || p[j] == 'E')) {
        ++j;
        if (j < hi && (p[j] == '+' || p[j] == '-')) ++j;
        size_t ed = j;
        while (j < hi && p[j] >= '0' && p[j] <= '9') ++j;
        if (j == ed) return 0;
    }
    if (j != hi) return 0;
    size_t len = hi - lo;
    char small[128];
    char *buf = small;
    if (len + 1 > sizeof small) {
        buf = malloc(len + 1);
        if (!buf) return 0;
    }
    memcpy(buf, p + lo, len);
    buf[len] = '\0';
    char *endp = NULL;
    double val = strtod_c(buf, &endp, 0);
    int ok = (endp == buf + len);
    if (buf != small) free(buf);
    if (!ok) return 0;
    if (out) *out = val;
    return 1;
}

KtStorage *kt_show_int(KtCtx *c, int64_t v) {
    char buf[32];
    int n = snprintf(buf, sizeof buf, "%" PRId64, v);
    if (n < 0 || (size_t)n >= sizeof buf) kt_trap(c, KT_ERR_INVALID, 0, "show_int");
    return str_alloc_unchecked(c, buf, (size_t)n);
}

KtStorage *kt_show_u64(KtCtx *c, uint64_t v) {
    char buf[32];
    int n = snprintf(buf, sizeof buf, "%" PRIu64, v);
    if (n < 0 || (size_t)n >= sizeof buf) kt_trap(c, KT_ERR_INVALID, 0, "show_u64");
    return str_alloc_unchecked(c, buf, (size_t)n);
}

/* Exact port of src/native/runtime.c lines 286-389 (Rust `{:?}` shortest
 * round-trip float formatting, half-up tie break). */
static size_t kt_sci_digits(const char *s, char *digits, int *exp) {
    size_t n = 0;
    const char *e = strchr(s, 'e');
    for (const char *c = s; c < e; c++) {
        if (*c != '.') digits[n++] = *c;
    }
    *exp = atoi(e + 1);
    return n;
}

/* Parse a decimal back at the precision being shown (F32 rounds once, to
 * float, never through double). */
static double kt_sci_parse(const char *s, int f32) {
    return strtod_c(s, NULL, f32);
}

static double kt_sci_value(const char *digits, size_t n, int exp, int f32) {
    char tmp[64];
    size_t k = 0;
    tmp[k++] = digits[0];
    if (n > 1) {
        tmp[k++] = '.';
        memcpy(tmp + k, digits + 1, n - 1);
        k += n - 1;
    }
    snprintf(tmp + k, sizeof tmp - k, "e%d", exp);
    return kt_sci_parse(tmp, f32);
}

static void kt_sci_step(char *digits, size_t n, int *exp, int up) {
    size_t i = n;
    while (i > 0) {
        i--;
        if (up) {
            if (digits[i] == '9') {
                digits[i] = '0';
                continue;
            }
            digits[i]++;
            return;
        }
        if (digits[i] == '0') {
            digits[i] = '9';
            continue;
        }
        digits[i]--;
        if (i == 0 && digits[0] == '0') {
            if (n > 1) memmove(digits, digits + 1, n - 1);
            digits[n - 1] = '9';
            --*exp;
        }
        return;
    }
    if (up) {
        digits[0] = '1';
        for (size_t j = 1; j < n; j++) digits[j] = '0';
        ++*exp;
    }
}

static int kt_sci_tie_down(double a, const char *digits, size_t n, int exp) {
    char big[840], bd[820];
    int bexp = 0;
    snprintf_c(big, sizeof big, "%.*e", 780, a);
    size_t bn = kt_sci_digits(big, bd, &bexp);
    if (bexp != exp || n + 1 >= bn || bd[n] != '5' || memcmp(bd, digits, n) != 0) return 0;
    for (size_t i = n + 1; i < bn; i++) {
        if (bd[i] != '0') return 0;
    }
    return 1;
}

/* Rust `{:?}`: the shortest decimal that parses back to the same value at
 * the shown precision (f32 when `f32` is set; `f` is then an exact f32). */
static size_t float_show_buf_prec(char *out, size_t cap, double f, int f32) {
    size_t pos = 0;
    if (isnan(f)) {
        memcpy(out, "NaN", 3);
        return 3;
    }
    if (isinf(f)) {
        if (signbit(f)) {
            memcpy(out, "-inf", 4);
            return 4;
        }
        memcpy(out, "inf", 3);
        return 3;
    }
    if (f == 0.0) {
        if (signbit(f)) {
            memcpy(out, "-0.0", 4);
            return 4;
        }
        memcpy(out, "0.0", 3);
        return 3;
    }
    char tmp[64], digits[32], ex[40];
    double a = fabs(f);
    int exp = 0;
    size_t n = 0;
    for (int p = 0; p <= 16; p++) {
        snprintf_c(tmp, sizeof tmp, "%.*e", p, a);
        n = kt_sci_digits(tmp, digits, &exp);
        double back = kt_sci_parse(tmp, f32);
        char alt[32];
        int alt_exp = exp;
        memcpy(alt, digits, n);
        if (back == a) {
            char next[64];
            snprintf_c(next, sizeof next, "%.*e", p + 1, a);
            if (strchr(next, 'e')[-1] == '5' && kt_sci_tie_down(a, digits, n, exp)) {
                kt_sci_step(alt, n, &alt_exp, 1);
                if (kt_sci_value(alt, n, alt_exp, f32) == a) {
                    memcpy(digits, alt, n);
                    exp = alt_exp;
                }
            }
            break;
        }
        kt_sci_step(alt, n, &alt_exp, back < a);
        if (kt_sci_value(alt, n, alt_exp, f32) == a) {
            memcpy(digits, alt, n);
            exp = alt_exp;
            break;
        }
    }
    while (n > 1 && digits[n - 1] == '0') n--;
    if (signbit(f) && pos < cap) out[pos++] = '-';
    /* Use the shortest decimal's exponent: widening 1e-4f to double
     * would put it just below the positional formatting threshold. */
    if (exp >= -4 && exp < 16) {
        int point = exp + 1;
        if (point <= 0) {
            out[pos++] = '0';
            out[pos++] = '.';
            for (int i = 0; i < -point; i++) out[pos++] = '0';
            memcpy(out + pos, digits, n);
            pos += n;
        } else {
            for (int i = 0; i < point; i++) out[pos++] = (size_t)i < n ? digits[i] : '0';
            out[pos++] = '.';
            if ((size_t)point < n) {
                memcpy(out + pos, digits + point, n - (size_t)point);
                pos += n - (size_t)point;
            } else {
                out[pos++] = '0';
            }
        }
    } else {
        out[pos++] = digits[0];
        if (n > 1) {
            out[pos++] = '.';
            memcpy(out + pos, digits + 1, n - 1);
            pos += n - 1;
        }
        int en = snprintf(ex, sizeof ex, "e%d", exp);
        if (en > 0) {
            memcpy(out + pos, ex, (size_t)en);
            pos += (size_t)en;
        }
    }
    return pos;
}

static size_t float_show_buf(char *out, size_t cap, double f) {
    return float_show_buf_prec(out, cap, f, 0);
}

KtStorage *kt_show_float(KtCtx *c, double v) {
    char buf[128];
    size_t n = float_show_buf(buf, sizeof buf, v);
    return str_alloc_unchecked(c, buf, n);
}

KtStorage *kt_show_f32(KtCtx *c, float v) {
    char buf[128];
    size_t n = float_show_buf_prec(buf, sizeof buf, (double)v, 1);
    return str_alloc_unchecked(c, buf, n);
}

/* Rust `{:?}` of a char: quoted, with \0 \t \r \n \' \\ escapes and other
 * control characters as \u{..}. */
KtStorage *kt_show_char(KtCtx *c, uint32_t ch) {
    if (ch > 0x10FFFFu || (ch >= 0xD800u && ch <= 0xDFFFu))
        kt_trap(c, KT_ERR_INVALID, 0, "show_char: invalid Unicode scalar value");
    char buf[16];
    size_t n = 0;
    buf[n++] = '\'';
    switch (ch) {
    case 0: buf[n++] = '\\'; buf[n++] = '0'; break;
    case '\t': buf[n++] = '\\'; buf[n++] = 't'; break;
    case '\r': buf[n++] = '\\'; buf[n++] = 'r'; break;
    case '\n': buf[n++] = '\\'; buf[n++] = 'n'; break;
    case '\'': buf[n++] = '\\'; buf[n++] = '\''; break;
    case '\\': buf[n++] = '\\'; buf[n++] = '\\'; break;
    default:
        if (ch < 0x20u || (ch >= 0x7Fu && ch < 0xA0u)) {
            int k = snprintf(buf + n, sizeof buf - n, "\\u{%x}", (unsigned)ch);
            if (k > 0) n += (size_t)k;
        } else if (ch < 0x80u) {
            buf[n++] = (char)ch;
        } else if (ch < 0x800u) {
            buf[n++] = (char)(0xC0u | (ch >> 6));
            buf[n++] = (char)(0x80u | (ch & 0x3Fu));
        } else if (ch < 0x10000u) {
            buf[n++] = (char)(0xE0u | (ch >> 12));
            buf[n++] = (char)(0x80u | ((ch >> 6) & 0x3Fu));
            buf[n++] = (char)(0x80u | (ch & 0x3Fu));
        } else {
            buf[n++] = (char)(0xF0u | (ch >> 18));
            buf[n++] = (char)(0x80u | ((ch >> 12) & 0x3Fu));
            buf[n++] = (char)(0x80u | ((ch >> 6) & 0x3Fu));
            buf[n++] = (char)(0x80u | (ch & 0x3Fu));
        }
    }
    buf[n++] = '\'';
    return str_alloc_unchecked(c, buf, n);
}

KtStorage *kt_show_str(KtCtx *c, const KtStorage *s) {
    if (!s || s->dtype != KT_DTYPE_STRING) kt_trap(c, KT_ERR_INVALID, 0, "show_str dtype");
    const unsigned char *p = (const unsigned char *)s->data;
    size_t n = (size_t)s->bytes;
    size_t total = 2;
    for (size_t i = 0; i < n; i++) {
        unsigned ch = p[i];
        size_t add = (ch == '\n' || ch == '\r' || ch == '\t' || ch == '\\' || ch == '"') ? 2 : 1;
        total = sum(c, total, add);
    }
    KtStorage *out = storage_alloc(c, KT_DTYPE_STRING, total, total, 1);
    char *dst = (char *)out->data;
    size_t pos = 0;
    dst[pos++] = '"';
    for (size_t i = 0; i < n; i++) {
        switch (p[i]) {
        case '\n': dst[pos++] = '\\'; dst[pos++] = 'n'; break;
        case '\r': dst[pos++] = '\\'; dst[pos++] = 'r'; break;
        case '\t': dst[pos++] = '\\'; dst[pos++] = 't'; break;
        case '\\': dst[pos++] = '\\'; dst[pos++] = '\\'; break;
        case '"':  dst[pos++] = '\\'; dst[pos++] = '"'; break;
        default:   dst[pos++] = (char)p[i]; break;
        }
    }
    dst[pos++] = '"';
    dst[pos] = '\0';
    return out;
}

/* ---- Format specifier engine matching src/fmt_spec.rs ------------------ */

enum { FMT_ALIGN_NONE = 0, FMT_ALIGN_LEFT = 1, FMT_ALIGN_RIGHT = 2, FMT_ALIGN_CENTER = 3 };
enum { FMT_SIGN_NONE = 0, FMT_SIGN_PLUS = 1, FMT_SIGN_MINUS = 2, FMT_SIGN_SPACE = 3 };

typedef struct {
    char fill[4];
    size_t fill_len;
    int has_fill;
    int align;
    int sign;
    int alt;
    int zero_pad;
    int has_width;
    size_t width;
    char grouping;
    int has_precision;
    size_t precision;
    char ty;
} FmtSpec;

static int parse_align_cp(uint32_t cp) {
    if (cp == '<') return FMT_ALIGN_LEFT;
    if (cp == '>') return FMT_ALIGN_RIGHT;
    if (cp == '^') return FMT_ALIGN_CENTER;
    return FMT_ALIGN_NONE;
}

static void fmt_parse_spec(KtCtx *c, const char *spec, size_t spec_len, FmtSpec *out) {
    memset(out, 0, sizeof *out);
    if (!spec || spec_len == 0)
        kt_trap(c, KT_ERR_CONVERSION, 0, "empty format specifier");
    const unsigned char *p = (const unsigned char *)spec;
    if (!utf8(p, spec_len))
        kt_trap(c, KT_ERR_CONVERSION, 0, "invalid UTF-8 in format specifier");

    size_t pos = 0;
    uint32_t cp0 = 0, cp1 = 0;
    size_t w0 = utf8_decode_one(p, spec_len, &cp0);
    size_t w1 = (pos + w0 < spec_len) ? utf8_decode_one(p + w0, spec_len - w0, &cp1) : 0;
    if (w1 && parse_align_cp(cp1) != FMT_ALIGN_NONE) {
        memcpy(out->fill, p, w0);
        out->fill_len = w0;
        out->has_fill = 1;
        out->align = parse_align_cp(cp1);
        pos += w0 + w1;
    } else if (parse_align_cp(cp0) != FMT_ALIGN_NONE) {
        out->align = parse_align_cp(cp0);
        pos += w0;
    }

    if (pos < spec_len) {
        if (p[pos] == '+') { out->sign = FMT_SIGN_PLUS; ++pos; }
        else if (p[pos] == '-') { out->sign = FMT_SIGN_MINUS; ++pos; }
        else if (p[pos] == ' ') { out->sign = FMT_SIGN_SPACE; ++pos; }
    }
    if (pos < spec_len && p[pos] == '#') { out->alt = 1; ++pos; }
    if (pos < spec_len && p[pos] == '0') { out->zero_pad = 1; ++pos; }

    if (pos < spec_len && p[pos] >= '0' && p[pos] <= '9') {
        size_t w = 0;
        while (pos < spec_len && p[pos] >= '0' && p[pos] <= '9') {
            w = w * 10 + (size_t)(p[pos] - '0');
            if (w > 10000) kt_trap(c, KT_ERR_CONVERSION, 0, "format width exceeds 10000");
            ++pos;
        }
        out->has_width = 1;
        out->width = w;
    }
    if (pos < spec_len && (p[pos] == ',' || p[pos] == '_')) {
        out->grouping = (char)p[pos++];
    }
    if (pos < spec_len && p[pos] == '.') {
        ++pos;
        size_t start = pos;
        size_t pr = 0;
        while (pos < spec_len && p[pos] >= '0' && p[pos] <= '9') {
            pr = pr * 10 + (size_t)(p[pos] - '0');
            if (pr > 1000) kt_trap(c, KT_ERR_CONVERSION, 0, "format precision exceeds 1000");
            ++pos;
        }
        if (pos == start) kt_trap(c, KT_ERR_CONVERSION, 0, "missing precision digits");
        out->has_precision = 1;
        out->precision = pr;
    }
    if (pos < spec_len) {
        unsigned char ch = p[pos];
        if (ch == 'd' || ch == 'f' || ch == 'e' || ch == 'E' || ch == 'g' || ch == 'G' ||
            ch == 'x' || ch == 'X' || ch == 'b' || ch == 'o' || ch == '%' || ch == 's') {
            out->ty = (char)ch;
            ++pos;
        }
    }
    if (pos != spec_len) kt_trap(c, KT_ERR_CONVERSION, 0, "invalid format specifier");
}

static size_t utf8_count_slice(const char *p, size_t n) {
    const unsigned char *u = (const unsigned char *)p;
    size_t count = 0;
    for (size_t i = 0; i < n; i++) {
        if ((u[i] & 0xc0) != 0x80) ++count;
    }
    return count;
}

static KtStorage *fmt_apply_alignment(KtCtx *c, const char *prefix, size_t pfx_len,
                                      const char *body, size_t body_len,
                                      const FmtSpec *sp, int default_right) {
    size_t total_chars = utf8_count_slice(prefix, pfx_len) + utf8_count_slice(body, body_len);
    if (!sp->has_width || total_chars >= sp->width) {
        size_t bytes = sum(c, pfx_len, body_len);
        KtStorage *out = storage_alloc(c, KT_DTYPE_STRING, bytes, bytes, 1);
        char *dst = (char *)out->data;
        if (pfx_len) memcpy(dst, prefix, pfx_len);
        if (body_len) memcpy(dst + pfx_len, body, body_len);
        dst[bytes] = '\0';
        return out;
    }
    size_t pad_n = sp->width - total_chars;
    if (sp->zero_pad && sp->align == FMT_ALIGN_NONE && !sp->has_fill && default_right) {
        size_t bytes = sum(c, sum(c, pfx_len, pad_n), body_len);
        KtStorage *out = storage_alloc(c, KT_DTYPE_STRING, bytes, bytes, 1);
        char *dst = (char *)out->data;
        if (pfx_len) memcpy(dst, prefix, pfx_len);
        memset(dst + pfx_len, '0', pad_n);
        if (body_len) memcpy(dst + pfx_len + pad_n, body, body_len);
        dst[bytes] = '\0';
        return out;
    }
    char fill_buf[4];
    size_t fill_len = 1;
    if (sp->has_fill) {
        memcpy(fill_buf, sp->fill, sp->fill_len);
        fill_len = sp->fill_len;
    } else {
        fill_buf[0] = sp->zero_pad ? '0' : ' ';
    }
    int align = sp->align != FMT_ALIGN_NONE ? sp->align : (default_right ? FMT_ALIGN_RIGHT : FMT_ALIGN_LEFT);
    size_t left_pad = 0, right_pad = 0;
    if (align == FMT_ALIGN_LEFT) right_pad = pad_n;
    else if (align == FMT_ALIGN_RIGHT) left_pad = pad_n;
    else {
        left_pad = pad_n / 2;
        right_pad = pad_n - left_pad;
    }
    size_t pad_bytes = mul(c, pad_n, fill_len);
    size_t bytes = sum(c, sum(c, pfx_len, body_len), pad_bytes);
    KtStorage *out = storage_alloc(c, KT_DTYPE_STRING, bytes, bytes, 1);
    char *dst = (char *)out->data;
    size_t pos = 0;
    for (size_t i = 0; i < left_pad; i++) { memcpy(dst + pos, fill_buf, fill_len); pos += fill_len; }
    if (pfx_len) { memcpy(dst + pos, prefix, pfx_len); pos += pfx_len; }
    if (body_len) { memcpy(dst + pos, body, body_len); pos += body_len; }
    for (size_t i = 0; i < right_pad; i++) { memcpy(dst + pos, fill_buf, fill_len); pos += fill_len; }
    dst[pos] = '\0';
    return out;
}

static size_t grouped_len_calc(size_t d, size_t group_len) {
    return d + (d > 0 ? (d - 1) / group_len : 0);
}

static KtStorage *fmt_group_and_zero_pad(KtCtx *c, const char *prefix, size_t pfx_len,
                                         const char *int_digits, size_t int_len,
                                         const char *suffix, size_t sfx_len,
                                         char sep, size_t group_len, const FmtSpec *sp) {
    int use_zero_pad = sp->zero_pad && sp->align == FMT_ALIGN_NONE && !sp->has_fill;
    size_t d = int_len;
    if (use_zero_pad && sp->has_width) {
        size_t fixed = utf8_count_slice(prefix, pfx_len) + utf8_count_slice(suffix, sfx_len);
        size_t target = sp->width > fixed ? sp->width - fixed : 0;
        while (grouped_len_calc(d, group_len) < target) ++d;
    }
    size_t lead_zeros = d - int_len;
    size_t g_len = grouped_len_calc(d, group_len);
    size_t body_len = sum(c, g_len, sfx_len);
    /* Build body directly in a temporary stack or slab buffer; stack covers all
     * standard numbers, and for huge zero-pad width <= 10000 we use an armed buffer. */
    char small[256] = {0};
    char *body = small;
    KtResource *res = NULL;
    if (body_len > sizeof small) {
        res = kt_resource_reserve(c);
        body = malloc(body_len);
        if (!body) {
            kt_resource_disarm(c, res);
            kt_trap(c, KT_ERR_OOM, 0, "format buffer allocation failure");
        }
        kt_resource_arm(c, res, free_heap_buf, body);
    }
    size_t rem = d % group_len;
    size_t pos = 0, out_pos = 0;
    if (rem > 0) {
        for (size_t i = 0; i < rem; i++) {
            body[out_pos++] = (pos < lead_zeros) ? '0' : int_digits[pos - lead_zeros];
            ++pos;
        }
    }
    while (pos < d) {
        if (out_pos > 0) body[out_pos++] = sep;
        for (size_t i = 0; i < group_len; i++) {
            body[out_pos++] = (pos < lead_zeros) ? '0' : int_digits[pos - lead_zeros];
            ++pos;
        }
    }
    if (sfx_len) {
        memcpy(body + out_pos, suffix, sfx_len);
        out_pos += sfx_len;
    }
    KtStorage *ret = fmt_apply_alignment(c, prefix, pfx_len, body, out_pos, sp, 1);
    if (res) {
        kt_resource_disarm(c, res);
        free(body);
    }
    return ret;
}

static const char *fmt_sign_str(int is_neg, int sign) {
    if (is_neg) return "-";
    if (sign == FMT_SIGN_PLUS) return "+";
    if (sign == FMT_SIGN_SPACE) return " ";
    return "";
}

static size_t fmt_normalize_exp(char *buf, size_t len, int upper) {
    char marker = upper ? 'E' : 'e';
    char *e = memchr(buf, marker, len);
    if (!e) return len;
    size_t mant_len = (size_t)(e - buf) + 1;
    const char *exp_part = e + 1;
    size_t exp_len = len - mant_len;
    char esign = '+';
    if (exp_len > 0 && (exp_part[0] == '-' || exp_part[0] == '+')) {
        esign = exp_part[0];
        ++exp_part;
        --exp_len;
    }
    char ed[32];
    if (exp_len > sizeof ed - 1) exp_len = sizeof ed - 1;
    memcpy(ed, exp_part, exp_len);
    buf[mant_len] = esign;
    size_t out_pos = mant_len + 1;
    if (exp_len < 2) buf[out_pos++] = '0';
    memcpy(buf + out_pos, ed, exp_len);
    out_pos += exp_len;
    buf[out_pos] = '\0';
    return out_pos;
}

static KtStorage *fmt_float_impl(KtCtx *c, double x, const FmtSpec *sp) {
    if (sp->ty == 'd' || sp->ty == 'x' || sp->ty == 'X' ||
        sp->ty == 'b' || sp->ty == 'o' || sp->ty == 's')
        kt_trap(c, KT_ERR_CONVERSION, 0, "format type not supported for Float");
    if (isnan(x)) return fmt_apply_alignment(c, "", 0, "NaN", 3, sp, 1);
    int is_neg = signbit(x) != 0;
    double mag = fabs(x);
    const char *pfx = fmt_sign_str(is_neg, sp->sign);
    size_t pfx_len = strlen(pfx);
    if (isinf(mag)) return fmt_apply_alignment(c, pfx, pfx_len, "inf", 3, sp, 1);

    size_t prec = sp->has_precision ? sp->precision : 6;
    char body[2048];
    size_t body_len = 0;

    if (sp->ty == 0) {
        if (sp->has_precision) {
            int n = snprintf_c(body, sizeof body, "%.*f", (int)prec, mag);
            if (n < 0 || (size_t)n >= sizeof body) kt_trap(c, KT_ERR_CONVERSION, 0, "float format overflow");
            body_len = (size_t)n;
        } else {
            body_len = float_show_buf(body, sizeof body - 1, mag);
            body[body_len] = '\0';
        }
    } else if (sp->ty == 'f') {
        int n = snprintf_c(body, sizeof body, "%.*f", (int)prec, mag);
        if (n < 0 || (size_t)n >= sizeof body) kt_trap(c, KT_ERR_CONVERSION, 0, "float format overflow");
        body_len = (size_t)n;
    } else if (sp->ty == '%') {
        int n = snprintf_c(body, sizeof body, "%.*f%%", (int)prec, mag * 100.0);
        if (n < 0 || (size_t)n >= sizeof body) kt_trap(c, KT_ERR_CONVERSION, 0, "float format overflow");
        body_len = (size_t)n;
    } else if (sp->ty == 'e' || sp->ty == 'E') {
        int upper = (sp->ty == 'E');
        int n = snprintf_c(body, sizeof body, upper ? "%.*E" : "%.*e", (int)prec, mag);
        if (n < 0 || (size_t)n >= sizeof body - 4) kt_trap(c, KT_ERR_CONVERSION, 0, "float format overflow");
        body_len = fmt_normalize_exp(body, (size_t)n, upper);
    } else if (sp->ty == 'g' || sp->ty == 'G') {
        int upper = (sp->ty == 'G');
        size_t sig = prec > 0 ? prec : 1;
        char sci[1200];
        int sn = snprintf_c(sci, sizeof sci, "%.*e", (int)(sig - 1), mag);
        if (sn < 0 || (size_t)sn >= sizeof sci - 4) kt_trap(c, KT_ERR_CONVERSION, 0, "float format overflow");
        const char *ep = strchr(sci, 'e');
        int exp = ep ? atoi(ep + 1) : 0;
        if (exp < -4 || exp >= (int)sig) {
            int n = snprintf_c(body, sizeof body, upper ? "%.*E" : "%.*e", (int)(sig - 1), mag);
            if (n < 0 || (size_t)n >= sizeof body - 4) kt_trap(c, KT_ERR_CONVERSION, 0, "float format overflow");
            body_len = fmt_normalize_exp(body, (size_t)n, upper);
            char m = upper ? 'E' : 'e';
            char *mp = memchr(body, m, body_len);
            if (mp) {
                size_t mant_len = (size_t)(mp - body);
                size_t rest_len = body_len - mant_len; /* includes m and exp */
                int has_dot = memchr(body, '.', mant_len) != NULL;
                if (sp->alt) {
                    if (!has_dot) {
                        memmove(mp + 1, mp, rest_len + 1);
                        *mp = '.';
                        ++body_len;
                    }
                } else if (has_dot) {
                    size_t trimmed = mant_len;
                    while (trimmed > 0 && body[trimmed - 1] == '0') --trimmed;
                    if (trimmed > 0 && body[trimmed - 1] == '.') --trimmed;
                    memmove(body + trimmed, mp, rest_len + 1);
                    body_len = trimmed + rest_len;
                }
            }
        } else {
            int frac_i = (int)sig - 1 - exp;
            if (frac_i < 0) frac_i = 0;
            int n = snprintf_c(body, sizeof body, "%.*f", frac_i, mag);
            if (n < 0 || (size_t)n >= sizeof body - 2) kt_trap(c, KT_ERR_CONVERSION, 0, "float format overflow");
            body_len = (size_t)n;
            int has_dot = memchr(body, '.', body_len) != NULL;
            if (sp->alt) {
                if (!has_dot) {
                    body[body_len++] = '.';
                    body[body_len] = '\0';
                }
            } else if (has_dot) {
                while (body_len > 0 && body[body_len - 1] == '0') --body_len;
                if (body_len > 0 && body[body_len - 1] == '.') --body_len;
                body[body_len] = '\0';
            }
        }
    } else {
        kt_trap(c, KT_ERR_CONVERSION, 0, "format type not supported for Float");
    }

    if (sp->grouping) {
        size_t split = 0;
        while (split < body_len && body[split] >= '0' && body[split] <= '9') ++split;
        return fmt_group_and_zero_pad(c, pfx, pfx_len, body, split,
                                      body + split, body_len - split,
                                      sp->grouping, 3, sp);
    }
    return fmt_apply_alignment(c, pfx, pfx_len, body, body_len, sp, 1);
}

static KtStorage *fmt_int_parts_impl(KtCtx *c, int is_neg, uint64_t mag, const FmtSpec *sp) {
    if (sp->has_precision)
        kt_trap(c, KT_ERR_CONVERSION, 0, "precision not allowed on integer format");
    char ty = sp->ty ? sp->ty : 'd';
    const char *base_pfx = "";
    char digits[80];
    size_t dlen = 0;
    size_t group_len = 3;
    if (ty == 'd') {
        int n = snprintf(digits, sizeof digits, "%" PRIu64, mag);
        dlen = (size_t)n;
        group_len = 3;
    } else if (ty == 'x' || ty == 'X') {
        base_pfx = sp->alt ? (ty == 'x' ? "0x" : "0X") : "";
        int n = snprintf(digits, sizeof digits, ty == 'x' ? "%" PRIx64 : "%" PRIX64, mag);
        dlen = (size_t)n;
        group_len = 4;
    } else if (ty == 'o') {
        base_pfx = sp->alt ? "0o" : "";
        int n = snprintf(digits, sizeof digits, "%" PRIo64, mag);
        dlen = (size_t)n;
        group_len = 4;
    } else if (ty == 'b') {
        base_pfx = sp->alt ? "0b" : "";
        if (mag == 0) {
            digits[0] = '0';
            dlen = 1;
        } else {
            char rev[64];
            size_t k = 0;
            uint64_t t = mag;
            while (t) {
                rev[k++] = (char)('0' + (t & 1ULL));
                t >>= 1;
            }
            for (size_t i = 0; i < k; i++) digits[i] = rev[k - 1 - i];
            dlen = k;
        }
        digits[dlen] = '\0';
        group_len = 4;
    } else {
        kt_trap(c, KT_ERR_CONVERSION, 0, "format type not supported for Int");
    }

    const char *spfx = fmt_sign_str(is_neg, sp->sign);
    char prefix[8];
    size_t pfx_len = 0;
    while (*spfx) prefix[pfx_len++] = *spfx++;
    while (*base_pfx) prefix[pfx_len++] = *base_pfx++;
    prefix[pfx_len] = '\0';

    if (sp->grouping) {
        if (sp->grouping == ',' && ty != 'd')
            kt_trap(c, KT_ERR_CONVERSION, 0, "comma grouping only valid for decimal");
        return fmt_group_and_zero_pad(c, prefix, pfx_len, digits, dlen, "", 0, sp->grouping, group_len, sp);
    }
    return fmt_apply_alignment(c, prefix, pfx_len, digits, dlen, sp, 1);
}

KtStorage *kt_format_spec_i64(KtCtx *c, int64_t v, const char *spec, size_t spec_len) {
    FmtSpec sp;
    fmt_parse_spec(c, spec, spec_len, &sp);
    if (sp.ty == 'f' || sp.ty == 'e' || sp.ty == 'E' || sp.ty == 'g' || sp.ty == 'G' || sp.ty == '%')
        return fmt_float_impl(c, (double)v, &sp);
    int is_neg = v < 0;
    uint64_t mag = is_neg ? (0ULL - (uint64_t)v) : (uint64_t)v;
    return fmt_int_parts_impl(c, is_neg, mag, &sp);
}

KtStorage *kt_format_spec_u64(KtCtx *c, uint64_t v, const char *spec, size_t spec_len) {
    FmtSpec sp;
    fmt_parse_spec(c, spec, spec_len, &sp);
    if (sp.ty == 'f' || sp.ty == 'e' || sp.ty == 'E' || sp.ty == 'g' || sp.ty == 'G' || sp.ty == '%')
        return fmt_float_impl(c, (double)v, &sp);
    return fmt_int_parts_impl(c, 0, v, &sp);
}

KtStorage *kt_format_spec_f64(KtCtx *c, double v, const char *spec, size_t spec_len) {
    FmtSpec sp;
    fmt_parse_spec(c, spec, spec_len, &sp);
    return fmt_float_impl(c, v, &sp);
}

static KtStorage *fmt_cstr_impl(KtCtx *c, const char *s, size_t slen, const FmtSpec *sp) {
    if (sp->ty && sp->ty != 's')
        kt_trap(c, KT_ERR_CONVERSION, 0, "format type not supported for String");
    if (sp->sign != FMT_SIGN_NONE || sp->alt || sp->zero_pad || sp->grouping)
        kt_trap(c, KT_ERR_CONVERSION, 0, "numeric format flags not allowed on String");
    size_t trunc_bytes = slen;
    if (sp->has_precision) {
        const unsigned char *p = (const unsigned char *)s;
        size_t k = 0, chars = 0;
        while (k < slen && chars < sp->precision) {
            size_t w = utf8_decode_one(p + k, slen - k, NULL);
            if (!w) kt_trap(c, KT_ERR_INVALID, 0, "invalid UTF-8");
            k += w;
            ++chars;
        }
        trunc_bytes = k;
    }
    return fmt_apply_alignment(c, "", 0, s, trunc_bytes, sp, 0);
}

KtStorage *kt_format_spec_str(KtCtx *c, const KtStorage *v, const char *spec, size_t spec_len) {
    if (!v || v->dtype != KT_DTYPE_STRING) kt_trap(c, KT_ERR_INVALID, 0, "format_spec_str dtype");
    FmtSpec sp;
    fmt_parse_spec(c, spec, spec_len, &sp);
    return fmt_cstr_impl(c, (const char *)v->data, (size_t)v->bytes, &sp);
}

KtStorage *kt_format_spec_bool(KtCtx *c, int v, const char *spec, size_t spec_len) {
    FmtSpec sp;
    fmt_parse_spec(c, spec, spec_len, &sp);
    const char *s = v ? "true" : "false";
    return fmt_cstr_impl(c, s, strlen(s), &sp);
}

/* ---- 4. Checked & Fixed-Width Numeric Helpers -------------------------- */

int64_t kt_i64_saturating_add(int64_t a, int64_t b) {
    int64_t r = 0;
    if (kt_i64_checked_add(a, b, &r)) return r;
    return b > 0 ? INT64_MAX : INT64_MIN;
}

int64_t kt_i64_saturating_sub(int64_t a, int64_t b) {
    int64_t r = 0;
    if (kt_i64_checked_sub(a, b, &r)) return r;
    return b < 0 ? INT64_MAX : INT64_MIN;
}

int64_t kt_i64_saturating_mul(int64_t a, int64_t b) {
    int64_t r = 0;
    if (kt_i64_checked_mul(a, b, &r)) return r;
    return ((a < 0) != (b < 0)) ? INT64_MIN : INT64_MAX;
}

int64_t kt_f64_to_i64(KtCtx *c, double x) {
    if (!isfinite(x) || x < -0x1p63 || x >= 0x1p63)
        kt_trap(c, KT_ERR_CONVERSION, 0, "conversion: to_int");
    return (int64_t)x;
}

int kt_f64_approx(double a, double b, double tol) {
    return fabs(a - b) <= tol ? 1 : 0;
}

/* Fixed-width signed integers (i8, i16, i32) via exact int64_t range checks */
#define KT_DEF_SIGNED_INT(name, ctype, utype, lo, hi) \
    int kt_##name##_checked_add(ctype a, ctype b, ctype *out) { \
        int64_t r = (int64_t)a + (int64_t)b; \
        if (r < (lo) || r > (hi)) return 0; \
        if (out) *out = (ctype)r; \
        return 1; \
    } \
    int kt_##name##_checked_sub(ctype a, ctype b, ctype *out) { \
        int64_t r = (int64_t)a - (int64_t)b; \
        if (r < (lo) || r > (hi)) return 0; \
        if (out) *out = (ctype)r; \
        return 1; \
    } \
    int kt_##name##_checked_mul(ctype a, ctype b, ctype *out) { \
        int64_t r = (int64_t)a * (int64_t)b; \
        if (r < (lo) || r > (hi)) return 0; \
        if (out) *out = (ctype)r; \
        return 1; \
    } \
    ctype kt_##name##_add(KtCtx *c, ctype a, ctype b) { \
        ctype r = 0; \
        if (!kt_##name##_checked_add(a, b, &r)) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: " #name " overflow"); \
        return r; \
    } \
    ctype kt_##name##_sub(KtCtx *c, ctype a, ctype b) { \
        ctype r = 0; \
        if (!kt_##name##_checked_sub(a, b, &r)) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: " #name " overflow"); \
        return r; \
    } \
    ctype kt_##name##_mul(KtCtx *c, ctype a, ctype b) { \
        ctype r = 0; \
        if (!kt_##name##_checked_mul(a, b, &r)) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: " #name " overflow"); \
        return r; \
    } \
    ctype kt_##name##_div(KtCtx *c, ctype a, ctype b) { \
        if (b == 0) kt_trap(c, KT_ERR_DIVZERO, 0, "arithmetic: division by zero"); \
        if ((int64_t)a == (lo) && (int64_t)b == -1) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: " #name " div overflow"); \
        return (ctype)((int64_t)a / (int64_t)b); \
    } \
    ctype kt_##name##_neg(KtCtx *c, ctype a) { \
        int64_t r = -(int64_t)a; \
        if (r < (lo) || r > (hi)) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: " #name " neg overflow"); \
        return (ctype)r; \
    } \
    ctype kt_##name##_from_i64(KtCtx *c, int64_t x) { \
        if (x < (lo) || x > (hi)) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: " #name " range overflow"); \
        return (ctype)x; \
    } \
    ctype kt_##name##_from_f64(KtCtx *c, double x) { \
        if (!isfinite(x) || trunc(x) != x) kt_trap(c, KT_ERR_CONVERSION, 0, "conversion: " #name); \
        if (x < (double)(lo) || x > (double)(hi)) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: " #name " range overflow"); \
        return (ctype)(int64_t)x; \
    } \
    ctype kt_##name##_wrapping_add(ctype a, ctype b) { \
        utype u = (utype)((uint64_t)(utype)a + (uint64_t)(utype)b); \
        ctype r; memcpy(&r, &u, sizeof r); return r; \
    } \
    ctype kt_##name##_wrapping_sub(ctype a, ctype b) { \
        utype u = (utype)((uint64_t)(utype)a - (uint64_t)(utype)b); \
        ctype r; memcpy(&r, &u, sizeof r); return r; \
    } \
    ctype kt_##name##_wrapping_mul(ctype a, ctype b) { \
        utype u = (utype)((uint64_t)(utype)a * (uint64_t)(utype)b); \
        ctype r; memcpy(&r, &u, sizeof r); return r; \
    } \
    ctype kt_##name##_saturating_add(ctype a, ctype b) { \
        int64_t r = (int64_t)a + (int64_t)b; \
        return (ctype)(r < (lo) ? (lo) : r > (hi) ? (hi) : r); \
    } \
    ctype kt_##name##_saturating_sub(ctype a, ctype b) { \
        int64_t r = (int64_t)a - (int64_t)b; \
        return (ctype)(r < (lo) ? (lo) : r > (hi) ? (hi) : r); \
    } \
    ctype kt_##name##_saturating_mul(ctype a, ctype b) { \
        int64_t r = (int64_t)a * (int64_t)b; \
        return (ctype)(r < (lo) ? (lo) : r > (hi) ? (hi) : r); \
    }

KT_DEF_SIGNED_INT(i8,  int8_t,  uint8_t,  INT8_MIN,  INT8_MAX)
KT_DEF_SIGNED_INT(i16, int16_t, uint16_t, INT16_MIN, INT16_MAX)
KT_DEF_SIGNED_INT(i32, int32_t, uint32_t, INT32_MIN, INT32_MAX)
#undef KT_DEF_SIGNED_INT

/* Fixed-width unsigned integers (u8, u16, u32) via exact uint64_t math */
#define KT_DEF_UNSIGNED_SMALL(name, ctype, hi) \
    int kt_##name##_checked_add(ctype a, ctype b, ctype *out) { \
        uint64_t r = (uint64_t)a + (uint64_t)b; \
        if (r > (hi)) return 0; \
        if (out) *out = (ctype)r; \
        return 1; \
    } \
    int kt_##name##_checked_sub(ctype a, ctype b, ctype *out) { \
        if (a < b) return 0; \
        if (out) *out = (ctype)((uint64_t)a - (uint64_t)b); \
        return 1; \
    } \
    int kt_##name##_checked_mul(ctype a, ctype b, ctype *out) { \
        uint64_t r = (uint64_t)a * (uint64_t)b; \
        if (r > (hi)) return 0; \
        if (out) *out = (ctype)r; \
        return 1; \
    } \
    ctype kt_##name##_add(KtCtx *c, ctype a, ctype b) { \
        ctype r = 0; \
        if (!kt_##name##_checked_add(a, b, &r)) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: " #name " overflow"); \
        return r; \
    } \
    ctype kt_##name##_sub(KtCtx *c, ctype a, ctype b) { \
        ctype r = 0; \
        if (!kt_##name##_checked_sub(a, b, &r)) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: " #name " overflow"); \
        return r; \
    } \
    ctype kt_##name##_mul(KtCtx *c, ctype a, ctype b) { \
        ctype r = 0; \
        if (!kt_##name##_checked_mul(a, b, &r)) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: " #name " overflow"); \
        return r; \
    } \
    ctype kt_##name##_div(KtCtx *c, ctype a, ctype b) { \
        if (b == 0) kt_trap(c, KT_ERR_DIVZERO, 0, "arithmetic: division by zero"); \
        return (ctype)((uint64_t)a / (uint64_t)b); \
    } \
    ctype kt_##name##_neg(KtCtx *c, ctype a) { \
        if (a != 0) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: " #name " neg overflow"); \
        return 0; \
    } \
    ctype kt_##name##_from_i64(KtCtx *c, int64_t x) { \
        if (x < 0 || (uint64_t)x > (hi)) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: " #name " range overflow"); \
        return (ctype)x; \
    } \
    ctype kt_##name##_from_f64(KtCtx *c, double x) { \
        if (!isfinite(x) || trunc(x) != x) kt_trap(c, KT_ERR_CONVERSION, 0, "conversion: " #name); \
        if (x < 0.0 || x > (double)(hi)) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: " #name " range overflow"); \
        return (ctype)(uint64_t)x; \
    } \
    ctype kt_##name##_wrapping_add(ctype a, ctype b) { return (ctype)((uint64_t)a + (uint64_t)b); } \
    ctype kt_##name##_wrapping_sub(ctype a, ctype b) { return (ctype)((uint64_t)a - (uint64_t)b); } \
    ctype kt_##name##_wrapping_mul(ctype a, ctype b) { return (ctype)((uint64_t)a * (uint64_t)b); } \
    ctype kt_##name##_saturating_add(ctype a, ctype b) { \
        uint64_t r = (uint64_t)a + (uint64_t)b; \
        return (ctype)(r > (hi) ? (hi) : r); \
    } \
    ctype kt_##name##_saturating_sub(ctype a, ctype b) { \
        return a >= b ? (ctype)((uint64_t)a - (uint64_t)b) : 0; \
    } \
    ctype kt_##name##_saturating_mul(ctype a, ctype b) { \
        uint64_t r = (uint64_t)a * (uint64_t)b; \
        return (ctype)(r > (hi) ? (hi) : r); \
    }

KT_DEF_UNSIGNED_SMALL(u8,  uint8_t,  UINT8_MAX)
KT_DEF_UNSIGNED_SMALL(u16, uint16_t, UINT16_MAX)
KT_DEF_UNSIGNED_SMALL(u32, uint32_t, UINT32_MAX)
#undef KT_DEF_UNSIGNED_SMALL

/* u64 helpers */
int kt_u64_checked_add(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > UINT64_MAX - b) return 0;
    if (out) *out = a + b;
    return 1;
}

int kt_u64_checked_sub(uint64_t a, uint64_t b, uint64_t *out) {
    if (a < b) return 0;
    if (out) *out = a - b;
    return 1;
}

int kt_u64_checked_mul(uint64_t a, uint64_t b, uint64_t *out) {
    if (b && a > UINT64_MAX / b) return 0;
    if (out) *out = a * b;
    return 1;
}

uint64_t kt_u64_add(KtCtx *c, uint64_t a, uint64_t b) {
    uint64_t r = 0;
    if (!kt_u64_checked_add(a, b, &r)) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: u64 overflow");
    return r;
}

uint64_t kt_u64_sub(KtCtx *c, uint64_t a, uint64_t b) {
    uint64_t r = 0;
    if (!kt_u64_checked_sub(a, b, &r)) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: u64 overflow");
    return r;
}

uint64_t kt_u64_mul(KtCtx *c, uint64_t a, uint64_t b) {
    uint64_t r = 0;
    if (!kt_u64_checked_mul(a, b, &r)) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: u64 overflow");
    return r;
}

uint64_t kt_u64_div(KtCtx *c, uint64_t a, uint64_t b) {
    if (b == 0) kt_trap(c, KT_ERR_DIVZERO, 0, "arithmetic: division by zero");
    return a / b;
}

uint64_t kt_u64_neg(KtCtx *c, uint64_t a) {
    if (a != 0) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: u64 neg overflow");
    return 0;
}

uint64_t kt_u64_from_i64(KtCtx *c, int64_t x) {
    if (x < 0) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: u64 range overflow");
    return (uint64_t)x;
}

uint64_t kt_u64_from_f64(KtCtx *c, double x) {
    if (!isfinite(x) || trunc(x) != x) kt_trap(c, KT_ERR_CONVERSION, 0, "conversion: u64");
    if (x < 0.0 || x >= 0x1p64) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: u64 range overflow");
    return (uint64_t)x;
}

uint64_t kt_u64_wrapping_add(uint64_t a, uint64_t b) { return a + b; }
uint64_t kt_u64_wrapping_sub(uint64_t a, uint64_t b) { return a - b; }
uint64_t kt_u64_wrapping_mul(uint64_t a, uint64_t b) { return a * b; }

uint64_t kt_u64_saturating_add(uint64_t a, uint64_t b) {
    return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

uint64_t kt_u64_saturating_sub(uint64_t a, uint64_t b) {
    return a >= b ? a - b : 0;
}

uint64_t kt_u64_saturating_mul(uint64_t a, uint64_t b) {
    return (b && a > UINT64_MAX / b) ? UINT64_MAX : a * b;
}

/* ---- 5. Host Effects & Confined Dirfd Handles -------------------------- */

void kt_host_print(const KtStorage *s) {
    if (s && s->bytes) (void)fwrite(s->data, 1, (size_t)s->bytes, stdout);
    (void)fflush(stdout);
}

void kt_host_println(const KtStorage *s) {
    if (s && s->bytes) (void)fwrite(s->data, 1, (size_t)s->bytes, stdout);
    (void)fputc('\n', stdout);
}

void kt_host_eprint(const KtStorage *s) {
    if (s && s->bytes) (void)fwrite(s->data, 1, (size_t)s->bytes, stderr);
    (void)fflush(stderr);
}

void kt_host_eprintln(const KtStorage *s) {
    if (s && s->bytes) (void)fwrite(s->data, 1, (size_t)s->bytes, stderr);
    (void)fputc('\n', stderr);
    (void)fflush(stderr);
}

KtStorage *kt_host_read_line(KtCtx *c) {
    (void)fflush(stdout);
    KtResource *res = kt_resource_reserve(c);
    size_t cap = 128, len = 0;
    char *buf = malloc(cap);
    if (!buf) {
        kt_resource_disarm(c, res);
        kt_trap(c, KT_ERR_OOM, 0, "read_line allocation failure");
    }
    kt_resource_arm(c, res, free_heap_buf, buf);
    int ch;
    while ((ch = fgetc(stdin)) != EOF) {
        if (ch == '\n') break;
        if (len == cap) {
            if (cap > SIZE_MAX / 2) kt_trap(c, KT_ERR_OVERFLOW, 0, "read_line overflow");
            size_t ncap = cap * 2;
            char *nb = realloc(buf, ncap);
            if (!nb) kt_trap(c, KT_ERR_OOM, 0, "read_line allocation failure");
            buf = nb;
            cap = ncap;
            res->arg = buf;
        }
        buf[len++] = (char)ch;
    }
    if (ferror(stdin)) kt_trap(c, KT_ERR_IO, 0, "io: read_line failed");
    if (len > 0 && buf[len - 1] == '\r') --len;
    if (len && !utf8((const unsigned char *)buf, len))
        kt_trap(c, KT_ERR_IO, 0, "io: invalid UTF-8 in read_line");
    KtStorage *out = str_alloc_unchecked(c, buf, len);
    kt_resource_disarm(c, res);
    free(buf);
    return out;
}

int64_t kt_host_now_ms(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_REALTIME, &t) != 0) return 0;
    return (int64_t)t.tv_sec * INT64_C(1000) + (int64_t)(t.tv_nsec / 1000000L);
}

double kt_host_rand_uniform(KtCtx *c) {
    return (double)(kt_rng_next(c) >> 11) * (1.0 / 9007199254740992.0);
}

int64_t kt_host_rand_int(KtCtx *c, int64_t lo, int64_t hi) {
    if (hi < lo) kt_trap(c, KT_ERR_BOUNDS, 0, "bounds: random range");
    uint64_t width = (uint64_t)hi - (uint64_t)lo + 1ULL;
    uint64_t x = kt_rng_next(c);
    if (width) {
        uint64_t threshold = (0ULL - width) % width;
        while (x < threshold) x = kt_rng_next(c);
        x %= width;
    }
    return kt_u64_to_i64((uint64_t)lo + x);
}

void kt_host_bench_reset_stats(KtCtx *c) {
    if (!c || !owner(c) || c->poisoned) return;
    c->slab->stats.allocations = 0;
    c->slab->stats.adt_allocs = 0;
    c->slab->stats.reuses = 0;
    c->slab->stats.adt_reuses = 0;
    c->slab->stats.frees = 0;
    c->slab->stats.node_copies = 0;
    c->slab->stats.cont_allocs = 0;
    c->slab->stats.cont_frame_reuses = 0;
}

void kt_host_bench_report_stats(const KtCtx *c, const KtStorage *label) {
    if (!c || !c->stats_enabled) return;
    fputs("STATS label=", stdout);
    if (label && label->data) {
        const unsigned char *s = (const unsigned char *)label->data;
        for (size_t i = 0; i < (size_t)label->bytes; i++) {
            unsigned ch = s[i];
            if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                (ch >= '0' && ch <= '9') || ch == '_' || ch == '-' || ch == '.')
                fputc((int)ch, stdout);
            else
                printf("%%%02X", ch);
        }
    }
    KtStats st = kt_stats(c);
    printf(" allocs=%" PRIu64 " adt_allocs=%" PRIu64 " reuses=%" PRIu64
           " adt_reuses=%" PRIu64 " frees=%" PRIu64 " live_bytes=%" PRIu64
           " continuation_allocs=%" PRIu64 " shared_cells=%" PRIu64 " snapshot_bytes=%" PRIu64 "\n",
           st.allocations, st.adt_allocs, st.reuses, st.adt_reuses, st.frees, st.live_bytes,
           st.cont_allocs, st.shared_cells, st.snapshot_bytes);
}

void kt_host_debug_trace(const KtStorage *label, const KtStorage *shown) {
    fputs("[debug_trace] ", stderr);
    if (label && label->bytes) (void)fwrite(label->data, 1, (size_t)label->bytes, stderr);
    fputs(": ", stderr);
    if (shown && shown->bytes) (void)fwrite(shown->data, 1, (size_t)shown->bytes, stderr);
    fputc('\n', stderr);
    (void)fflush(stderr);
}

static int errno_to_io_kind(int e) {
    switch (e) {
    case ENOENT: return KT_IO_NOT_FOUND;
    case EACCES:
    case EPERM: return KT_IO_PERMISSION_DENIED;
    case EEXIST: return KT_IO_ALREADY_EXISTS;
    case ELOOP:
    case EXDEV: return KT_IO_PATH_ESCAPE;
    case EINVAL: return KT_IO_INVALID_INPUT;
    default: return KT_IO_OTHER;
    }
}

/* An OS error's message as the reference evaluator renders it (Rust's
 * `io::Error` display): "<strerror text> (os error <errno>)". Valid until the
 * next call on this thread; callers copy it into a Ker string at once. */
/* Thread-safe strerror: glibc with _GNU_SOURCE has the GNU variant
 * (returns the message), everything else the XSI one (fills buf). */
static const char *err_text(int e, char *buf, size_t n) {
#if defined(__GLIBC__) && defined(_GNU_SOURCE)
    return strerror_r(e, buf, n);
#else
    if (strerror_r(e, buf, n) != 0) snprintf(buf, n, "unknown error");
    return buf;
#endif
}
static const char *os_err_msg(int e) {
    static _Thread_local char buf[256];
    char text[192];
    snprintf(buf, sizeof buf, "%s (os error %d)", err_text(e, text, sizeof text), e);
    return buf;
}

static void set_io_err(KtCtx *c, KtStorage **out_err, const char *msg) {
    if (!out_err) return;
    size_t n = strlen(msg);
    if (utf8((const unsigned char *)msg, n)) *out_err = str_alloc_unchecked(c, msg, n);
    else *out_err = str_alloc_unchecked(c, "io error", 8);
}

/* An OS error of the ambient file operations, worded as the evaluator's
 * host words it ("cannot read: No such file or directory (os error 2)"). */
static void set_host_os_err(KtCtx *c, KtStorage **out_err, const char *what, int e) {
    char msg[320];
    snprintf(msg, sizeof msg, "%s: %s", what, os_err_msg(e));
    set_io_err(c, out_err, msg);
}

static int read_all_fd(int fd, unsigned char **out_buf, size_t *out_len) {
    size_t cap = 4096, len = 0;
    unsigned char *buf = malloc(cap);
    if (!buf) return ENOMEM;
    for (;;) {
        if (len == cap) {
            if (cap > SIZE_MAX / 2) { free(buf); return ENOMEM; }
            size_t ncap = cap * 2;
            unsigned char *nb = realloc(buf, ncap);
            if (!nb) { free(buf); return ENOMEM; }
            buf = nb;
            cap = ncap;
        }
        ssize_t r = read(fd, buf + len, cap - len);
        if (r < 0) {
            if (errno == EINTR) continue;
            int e = errno;
            free(buf);
            return e;
        }
        if (r == 0) break;
        len += (size_t)r;
    }
    *out_buf = buf;
    *out_len = len;
    return 0;
}

static int write_all_fd(int fd, const unsigned char *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, data + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        off += (size_t)w;
    }
    return 0;
}

static int path_to_cstr(const KtStorage *path, char *small, size_t small_cap, char **out_cpath) {
    if (!path || path->dtype != KT_DTYPE_STRING || path->bytes == 0) return 0;
    size_t n = (size_t)path->bytes;
    if (memchr(path->data, '\0', n)) return 0;
    if (n + 1 <= small_cap) {
        memcpy(small, path->data, n);
        small[n] = '\0';
        *out_cpath = small;
        return 1;
    }
    char *p = malloc(n + 1);
    if (!p) return 0;
    memcpy(p, path->data, n);
    p[n] = '\0';
    *out_cpath = p;
    return 1;
}

/* ---- ker.caps directory scopes (matching `caps_probe_spec` in src/host.rs) ----
 * In package mode the compiler puts a probe in front of each file operation
 * a dependency performs: `kt_caps_probe(spec, path)`, where `spec` is
 * pkg "\1" mode "\1" dirs ("\2"-separated). The answer is the resolved
 * path when it lies under a granted directory, else a denial marker ("\0ker.caps: " message) that every host file operation refuses with
 * PermissionDenied. */

static const char kt_caps_denied[] = "\000ker.caps: ";
#define KT_CAPS_DENIED_LEN (sizeof kt_caps_denied - 1)

static int caps_has_prefix(const KtStorage *path, const char *pre, size_t n) {
    return path && path->dtype == KT_DTYPE_STRING && (size_t)path->bytes >= n && memcmp(path->data, pre, n) == 0;
}

static int caps_denied_err(KtCtx *c, const KtStorage *path, KtStorage **out_err) {
    size_t n = (size_t)path->bytes - KT_CAPS_DENIED_LEN;
    char msg[512];
    if (n > 400) n = 400;
    snprintf(msg, sizeof msg, "ker.caps: %.*s", (int)n, (const char *)path->data + KT_CAPS_DENIED_LEN);
    set_io_err(c, out_err, msg);
    return KT_IO_PERMISSION_DENIED;
}

/* ---- v1.2 `Args` / `Env` ------------------------------------------------ */
static size_t caps_put(char *buf, size_t at, const char *s, size_t n);
#if defined(__APPLE__)
#include <crt_externs.h>
#define host_environ (*_NSGetEnviron())
#else
extern char **environ;
#define host_environ environ
#endif

int kt_ctx_set_args(KtCtx *c, int argc, const char *const *argv) {
    if (!c) return -1;
    size_t n=argc>0?(size_t)argc:0U;
    char **v=host_strv_dup(argv,n);
    if (!v) return -1;
    host_strv_free(c->host_argv,(size_t)(c->host_argc>0?c->host_argc:0));
    c->host_argv=v; c->host_argc=(int)n;
    return 0;
}

int kt_ctx_set_env(KtCtx *c, const char *const *entries, size_t n) {
    if (!c) return -1;
    char **v=host_strv_dup(entries,n);
    if (!v) return -1;
    host_strv_free(c->host_env,c->host_env_len);
    c->host_env=v; c->host_env_len=n; c->host_env_isolated=1;
    return 0;
}

static pthread_mutex_t host_env_snap_mu=PTHREAD_MUTEX_INITIALIZER;
static char **host_env_snap;
static size_t host_env_snap_len;

int kt_env_snapshot_process(void) {
    int rc=0;
    pthread_mutex_lock(&host_env_snap_mu);
    if (!host_env_snap) {
        size_t n=0;
        for (char **e=host_environ;e && *e;e++) n++;
        host_env_snap=host_strv_dup((const char *const *)host_environ,n);
        if (host_env_snap) host_env_snap_len=n; else rc=-1;
    }
    pthread_mutex_unlock(&host_env_snap_mu);
    return rc;
}

int kt_ctx_inherit_env(KtCtx *c) {
    if (!c || kt_env_snapshot_process()!=0) return -1;
    pthread_mutex_lock(&host_env_snap_mu);
    char **v=host_strv_dup((const char *const *)host_env_snap,host_env_snap_len);
    size_t n=host_env_snap_len;
    pthread_mutex_unlock(&host_env_snap_mu);
    if (!v) return -1;
    host_strv_free(c->host_env,c->host_env_len);
    c->host_env=v; c->host_env_len=n; c->host_env_isolated=0;
    return 0;
}

int kt_args_first_invalid_utf8(int argc, char *const *argv) {
    for (int i=1;i<argc;i++) {
        const char *a=argv[i] ? argv[i] : "";
        if (!utf8((const unsigned char *)a,strlen(a))) return i-1;
    }
    return -1;
}

KtStorage *kt_host_args(KtCtx *c) {
    size_t n=c->host_argc>0?(size_t)c->host_argc:0U;
    KtStorage *arr=storage_alloc(c,KT_DTYPE_VAL,0,mul(c,n,sizeof(KtValue)),0);
    KtValue *dst=(KtValue *)arr->data;
    for (size_t i=0;i<n;i++) {
        const char *a=c->host_argv[i];
        size_t l=strlen(a);
        /* kt_args_first_invalid_utf8 ran before main; an embedder's
         * non-UTF-8 argument reads as "" rather than invalid string data. */
        KtStorage *s=utf8((const unsigned char *)a,l)?str_alloc_unchecked(c,a,l):str_alloc_unchecked(c,"",0);
        dst[i]=kt_ref(&s->h);
        arr->bytes=(uint64_t)(i+1)*sizeof(KtValue);
    }
    return arr;
}

static const char kt_env_name_msg[]="E_ENV_NAME: an environment variable name must be non-empty and contain no `=` or NUL";

int32_t kt_host_env_var(KtCtx *c, const KtStorage *name, uint8_t *present, KtStorage **value, KtStorage **err, KtStorage **path) {
    *present=0;
    *value=str_alloc_unchecked(c,"",0);
    *err=str_alloc_unchecked(c,"",0);
    *path=str_alloc_unchecked(c,"",0);
    const char *nm=name?(const char *)name->data:"";
    size_t nl=name?(size_t)name->bytes:0U;
    if (name && caps_has_prefix(name,kt_caps_denied,KT_CAPS_DENIED_LEN)) {
        kt_drop(c,&(*err)->h);
        *err=str_alloc_unchecked(c,nm+KT_CAPS_DENIED_LEN,nl-KT_CAPS_DENIED_LEN);
        return KT_IO_PERMISSION_DENIED;
    }
    kt_drop(c,&(*path)->h);
    *path=str_alloc_unchecked(c,nm,nl);
    if (nl==0 || memchr(nm,'=',nl) || memchr(nm,'\0',nl)) {
        kt_drop(c,&(*err)->h);
        *err=str_alloc_unchecked(c,kt_env_name_msg,sizeof kt_env_name_msg-1);
        return KT_IO_INVALID_INPUT;
    }
    for (size_t i=0;c->host_env && i<c->host_env_len;i++) {
        const char *e=c->host_env[i];
        if (strncmp(e,nm,nl)==0 && e[nl]=='=') {
            const char *v=e+nl+1;
            size_t vl=strlen(v);
            if (!utf8((const unsigned char *)v,vl)) {
                static const char pre[]="E_ENV_NOT_UTF8: the value of `", post[]="` is not valid UTF-8";
                char *m=malloc(sizeof pre+nl+sizeof post);
                kt_drop(c,&(*err)->h);
                if (m) {
                    size_t o=0;
                    memcpy(m,pre,sizeof pre-1); o+=sizeof pre-1;
                    memcpy(m+o,nm,nl); o+=nl;
                    memcpy(m+o,post,sizeof post-1); o+=sizeof post-1;
                    *err=str_alloc_unchecked(c,m,o);
                    free(m);
                } else {
                    *err=str_alloc_unchecked(c,"E_ENV_NOT_UTF8",14);
                }
                return KT_IO_INVALID_INPUT;
            }
            kt_drop(c,&(*value)->h);
            *value=str_alloc_unchecked(c,v,vl);
            *present=1;
            return KT_IO_OK;
        }
    }
    return KT_IO_OK;
}

/* Whether `item` is one of the \2-separated items of a chain entry. */
static int caps_chain_has(const char *items, size_t il, const char *item, size_t n) {
    const char *d=items, *end=items+il;
    while (d<end) {
        const char *e=memchr(d,'\002',(size_t)(end-d));
        if (!e) e=end;
        if ((size_t)(e-d)==n && memcmp(d,item,n)==0) return 1;
        d=e+1;
    }
    return 0;
}

KtStorage *kt_caps_check_env(KtCtx *c, const KtStorage *spec, const KtStorage *name) {
    const char *nm=(const char *)name->data;
    size_t nl=(size_t)name->bytes;
    if (caps_has_prefix(name,kt_caps_denied,KT_CAPS_DENIED_LEN)) return str_alloc_unchecked(c,nm,nl);
    const char *s=(const char *)spec->data, *end=s+spec->bytes;
    while (s<end) {
        const char *e=memchr(s,'\003',(size_t)(end-s));
        if (!e) e=end;
        if (e>s) {
            const char *sep=memchr(s,'\001',(size_t)(e-s));
            const char *pkg=s;
            size_t pl=sep?(size_t)(sep-s):(size_t)(e-s);
            const char *items=sep?sep+1:e;
            size_t il=(size_t)(e-items);
            if (!caps_chain_has(items,il,nm,nl)) {
                fprintf(stderr,"ker.caps: denied: dependency `%.*s` may not read environment variable `",(int)pl,pkg);
                for (size_t i=0;i<nl;i++) {
                    if (nm[i]=='\0') fputs("\\0",stderr);
                    else fputc(nm[i],stderr);
                }
                fputs("`\n",stderr);
                static const char pre[]="E_ENV_DENIED: ker.caps: dependency `", post[]="` may not read this environment variable";
                size_t cap=KT_CAPS_DENIED_LEN+sizeof pre+pl+sizeof post;
                char *m=malloc(cap);
                if (!m) return str_alloc_unchecked(c,kt_caps_denied,KT_CAPS_DENIED_LEN);
                size_t o=caps_put(m,0,kt_caps_denied,KT_CAPS_DENIED_LEN);
                o=caps_put(m,o,pre,sizeof pre-1);
                o=caps_put(m,o,pkg,pl);
                o=caps_put(m,o,post,sizeof post-1);
                KtStorage *out=str_alloc_unchecked(c,m,o);
                free(m);
                return out;
            }
        }
        s=e+1;
    }
    return str_alloc_unchecked(c,nm,nl);
}

/* The pending spawn scope of this thread: the \2-separated names a
 * restricted dependency's next child may inherit (kt_caps_check_spawn). */
static _Thread_local char *tl_spawn_allow;
static _Thread_local int tl_spawn_scoped;

void kt_caps_check_spawn(KtCtx *c, const KtStorage *spec) {
    (void)c;
    free(tl_spawn_allow); tl_spawn_allow=NULL;
    /* The intersection: the first package's names every other one grants. */
    const char *s=(const char *)spec->data, *end=s+spec->bytes;
    while (s<end && *s=='\003') s++;
    if (s>=end) { tl_spawn_scoped=0; return; }
    tl_spawn_scoped=1;
    const char *first=NULL; size_t fl=0;
    {
        const char *e=memchr(s,'\003',(size_t)(end-s));
        if (!e) e=end;
        const char *sep=memchr(s,'\001',(size_t)(e-s));
        if (sep) { first=sep+1; fl=(size_t)(e-first); }
    }
    char *out=malloc(fl+1);
    if (!out) return; /* scoped with no names: the child inherits nothing */
    size_t o=0;
    const char *d=first, *dend=first?first+fl:NULL;
    while (d && d<dend) {
        const char *ne=memchr(d,'\002',(size_t)(dend-d));
        if (!ne) ne=dend;
        size_t n=(size_t)(ne-d);
        int all=n>0;
        const char *q=s;
        while (all && q<end) {
            const char *qe=memchr(q,'\003',(size_t)(end-q));
            if (!qe) qe=end;
            if (qe>q) {
                const char *sep=memchr(q,'\001',(size_t)(qe-q));
                const char *items=sep?sep+1:qe;
                if (!caps_chain_has(items,(size_t)(qe-items),d,n)) all=0;
            }
            q=qe+1;
        }
        if (all) {
            if (o) out[o++]='\002';
            memcpy(out+o,d,n); o+=n;
        }
        d=ne+1;
    }
    out[o]='\0';
    tl_spawn_allow=out;
}

static char *caps_dup(const char *p, size_t n) {
    char *s = malloc(n + 1);
    if (!s) return NULL;
    memcpy(s, p, n);
    s[n] = '\0';
    return s;
}

/* A growable string for caps_resolve. */
typedef struct { char *s; size_t n, cap; } CapsBuf;

static int caps_buf_reserve(CapsBuf *b, size_t extra) {
    if (b->n + extra + 1 <= b->cap) return 1;
    size_t cap = b->cap ? b->cap : 64;
    while (cap < b->n + extra + 1) {
        if (cap > ((size_t)1 << 30)) return 0;
        cap *= 2;
    }
    char *s = realloc(b->s, cap);
    if (!s) return 0;
    b->s = s;
    b->cap = cap;
    return 1;
}

#define KT_CAPS_MAX_SYMLINKS 40

/* Resolve absolute `abs` as the kernel would open it, without requiring it
 * to exist (matching `caps_resolve` in src/host.rs): walk it component by
 * component from the root, lstat every component including the last, and
 * follow every symlink found, even a dangling one (its target relative to
 * the link's directory, at most KT_CAPS_MAX_SYMLINKS links). Components that
 * do not exist are kept as written. NULL when it cannot be resolved (audit
 * N2: `.shared/dang -> ../secret/x` resolves to `secret/x`). */
static char *caps_resolve(const char *abs) {
    CapsBuf out = { NULL, 0, 0 };
    char *rest = caps_dup(abs, strlen(abs));
    if (!rest || !caps_buf_reserve(&out, 1)) {
        free(rest);
        free(out.s);
        return NULL;
    }
    out.s[0] = '\0';
    int links = 0;
    size_t i = 0;
    for (;;) {
        while (rest[i] == '/') i++;
        if (!rest[i]) break;
        size_t j = i;
        while (rest[j] && rest[j] != '/') j++;
        size_t cn = j - i;
        const char *comp = rest + i;
        if (cn == 1 && comp[0] == '.') {
            i = j;
            continue;
        }
        if (cn == 2 && comp[0] == '.' && comp[1] == '.') {
            while (out.n > 0 && out.s[out.n - 1] != '/') out.n--;
            if (out.n > 0) out.n--;
            out.s[out.n] = '\0';
            i = j;
            continue;
        }
        size_t prev = out.n;
        if (!caps_buf_reserve(&out, cn + 1)) goto fail;
        out.s[out.n++] = '/';
        memcpy(out.s + out.n, comp, cn);
        out.n += cn;
        out.s[out.n] = '\0';
        struct stat st;
        if (lstat(out.s, &st) == 0) {
            if (S_ISLNK(st.st_mode)) {
                if (++links > KT_CAPS_MAX_SYMLINKS) goto fail;
                size_t tcap = st.st_size > 0 ? (size_t)st.st_size + 1 : 256;
                char *target = NULL;
                ssize_t tn;
                for (;;) {
                    char *t = realloc(target, tcap);
                    if (!t) {
                        free(target);
                        goto fail;
                    }
                    target = t;
                    tn = readlink(out.s, target, tcap);
                    if (tn < 0) {
                        free(target);
                        goto fail;
                    }
                    if ((size_t)tn < tcap) break;
                    if (tcap > 65536) {
                        free(target);
                        goto fail;
                    }
                    tcap *= 2;
                }
                /* A symlink with an empty target (`.d/e -> ""`) names
                 * nothing the kernel can open: unresolvable, so denied (the
                 * evaluator's `caps_resolve` agrees). */
                if (tn == 0) {
                    free(target);
                    goto fail;
                }
                /* A target that is not UTF-8 cannot be a Ker path: denied,
                 * as the evaluator's `caps_resolve` does (v0.4-rc5). */
                if (!utf8((const unsigned char *)target, (size_t)tn)) {
                    free(target);
                    goto fail;
                }
                /* Continue from the link's directory (or the root) with the
                 * link's target followed by the unprocessed remainder. */
                size_t rn = strlen(rest + j);
                char *next = malloc((size_t)tn + rn + 1);
                if (!next) {
                    free(target);
                    goto fail;
                }
                memcpy(next, target, (size_t)tn);
                memcpy(next + tn, rest + j, rn + 1);
                free(target);
                free(rest);
                rest = next;
                out.n = rest[0] == '/' ? 0 : prev;
                out.s[out.n] = '\0';
                i = 0;
                continue;
            }
        } else if (errno != ENOENT && errno != ENOTDIR) {
            goto fail;
        }
        i = j;
    }
    free(rest);
    if (out.n == 0) {
        out.s[0] = '/';
        out.s[1] = '\0';
    }
    return out.s;
fail:
    free(rest);
    free(out.s);
    return NULL;
}

/* The fully resolved absolute form of `path` (caps_resolve), relative to
 * the working directory. NULL when it cannot be resolved. */
static char *caps_canonical(const char *path) {
    size_t pn = strlen(path);
    char *abs;
    if (path[0] == '/') {
        abs = caps_dup(path, pn);
    } else {
        size_t cap = 256;
        char *cwd = NULL;
        for (;;) {
            cwd = malloc(cap);
            if (!cwd) return NULL;
            if (getcwd(cwd, cap)) break;
            free(cwd);
            if (errno != ERANGE || cap > 65536) return NULL;
            cap *= 2;
        }
        size_t cn = strlen(cwd);
        abs = malloc(cn + 1 + pn + 1);
        if (abs) {
            memcpy(abs, cwd, cn);
            abs[cn] = '/';
            memcpy(abs + cn + 1, path, pn + 1);
        }
        free(cwd);
    }
    if (!abs) return NULL;
    char *r = caps_resolve(abs);
    free(abs);
    return r;
}

/* Whether canonical `p` is directory `d` (length `dn`) or lies beneath it. */
static int caps_under(const char *p, const char *d, size_t dn) {
    while (dn > 1 && d[dn - 1] == '/') dn--;
    if (strlen(p) < dn || memcmp(p, d, dn) != 0) return 0;
    return p[dn] == '\0' || p[dn] == '/' || (dn == 1 && d[0] == '/');
}

static size_t caps_put(char *buf, size_t at, const char *s, size_t n) {
    memcpy(buf + at, s, n);
    return at + n;
}

static int caps_ascii_ieq(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char x = (unsigned char)a[i], y = (unsigned char)b[i];
        if (x >= 'A' && x <= 'Z') x = (unsigned char)(x - 'A' + 'a');
        if (y >= 'A' && y <= 'Z') y = (unsigned char)(y - 'A' + 'a');
        if (x != y) return 0;
    }
    return 1;
}

/* Strict dotted quad (no leading zeros, as Rust's Ipv4Addr parser). */
static int host_ipv4(const char *h, size_t n, uint8_t out[4]) {
    size_t i = 0;
    for (int part = 0; part < 4; part++) {
        if (i >= n || h[i] < '0' || h[i] > '9') return 0;
        size_t st = i;
        unsigned v = 0;
        while (i < n && h[i] >= '0' && h[i] <= '9' && i - st < 4) { v = v * 10 + (unsigned)(h[i] - '0'); i++; }
        size_t len = i - st;
        if (len > 3 || v > 255 || (len > 1 && h[st] == '0')) return 0;
        out[part] = (uint8_t)v;
        if (part < 3) {
            if (i >= n || h[i] != '.') return 0;
            i++;
        }
    }
    return i == n;
}

int kt_host_ip_literal(const char *h, size_t n, int *family, uint8_t addr[16]) {
    memset(addr, 0, 16);
    if (n && memchr(h, '\0', n)) return 0;
    if (host_ipv4(h, n, addr)) { *family = 4; return 1; }
    const char *s = h;
    size_t sl = n;
    if (n >= 2 && h[0] == '[' && h[n - 1] == ']') { s = h + 1; sl = n - 2; }
    if (!sl || sl > 63 || !memchr(s, ':', sl) || memchr(s, '%', sl)) return 0;
    if (memchr(s, '.', sl)) {
        /* an embedded dotted quad is as strict as a bare one */
        const char *col = s + sl;
        while (col > s && col[-1] != ':') col--;
        uint8_t tail[4];
        if (!host_ipv4(col, (size_t)(s + sl - col), tail)) return 0;
    }
    /* a group has at most four digits, whatever the platform's inet_pton takes */
    for (size_t i = 0, digits = 0; i < sl; i++) {
        digits = s[i] == ':' || s[i] == '.' ? 0 : digits + 1;
        if (digits > 4) return 0;
    }
    char buf[64];
    memcpy(buf, s, sl);
    buf[sl] = '\0';
    struct in6_addr a6;
    if (inet_pton(AF_INET6, buf, &a6) != 1) return 0;
    memcpy(addr, &a6, 16);
    *family = 6;
    return 1;
}

int kt_host_numeric_label(const char *s, size_t len) {
    if (len == 0) return 0;
    int digits = 1;
    for (size_t j = 0; j < len; j++) {
        if (s[j] < '0' || s[j] > '9') { digits = 0; break; }
    }
    if (digits) return 1;
    if (len >= 3 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        for (size_t j = 2; j < len; j++) {
            unsigned char c = (unsigned char)s[j];
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return 0;
        }
        return 1;
    }
    return 0;
}

int kt_host_matches(const char *p, size_t pl, const char *h, size_t hl) {
    int pf = 0, hf = 0;
    uint8_t pa[16], ha[16];
    int pip = kt_host_ip_literal(p, pl, &pf, pa), hip = kt_host_ip_literal(h, hl, &hf, ha);
    if (pip && hip) return pf == hf && !memcmp(pa, ha, 16);
    if (hip) return 0;
    if (pl >= 2 && p[0] == '*' && p[1] == '.') {
        size_t sl = pl - 2;
        const char *last = h + hl;
        while (last > h && last[-1] != '.') last--;
        if (kt_host_numeric_label(last, (size_t)(h + hl - last))) return 0;
        return hl > sl + 1 && h[hl - sl - 1] == '.' && caps_ascii_ieq(h + hl - sl, p + 2, sl);
    }
    return pl == hl && caps_ascii_ieq(p, h, pl);
}

/* The v0.6 `net_hosts` probe (modes "connect to" / "listen on"): the
 * "dirs" field holds host patterns and the path is the host; deny by
 * default. Same answers and messages as caps_probe_spec in src/host.rs. */
static int caps_probe_net(KtCtx *c, const char *const f[4], const size_t fl[4], KtStorage **out_content) {
    const char *host = f[3];
    size_t hl = fl[3];
    int allowed = 0;
    if (hl > 0 && !memchr(host, '\0', hl) && !memchr(host, '\001', hl) && !memchr(host, '\002', hl)) {
        const char *d = f[2], *end = f[2] + fl[2];
        while (d < end && !allowed) {
            const char *e = memchr(d, '\002', (size_t)(end - d));
            if (!e) e = end;
            if (e > d && kt_host_matches(d, (size_t)(e - d), host, hl)) allowed = 1;
            d = e + 1;
        }
    }
    KtStorage *out;
    if (allowed) {
        out = str_alloc_unchecked(c, host, hl);
    } else {
        /* "dependency `P` may M only `H1`, `H2` (not `HOST`)" */
        size_t cap = KT_CAPS_DENIED_LEN + 96 + fl[0] + fl[1] + 4 * fl[2] + 2 * hl;
        char *m = malloc(cap);
        if (!m) {
            out = str_alloc_unchecked(c, kt_caps_denied, KT_CAPS_DENIED_LEN);
        } else {
            size_t o = caps_put(m, 0, kt_caps_denied, KT_CAPS_DENIED_LEN);
            o = caps_put(m, o, "dependency `", 12);
            o = caps_put(m, o, f[0], fl[0]);
            o = caps_put(m, o, "` may ", 6);
            o = caps_put(m, o, f[1], fl[1]);
            int any = 0;
            const char *d = f[2], *end = f[2] + fl[2];
            while (d < end) {
                const char *e = memchr(d, '\002', (size_t)(end - d));
                if (!e) e = end;
                if (e > d) {
                    o = caps_put(m, o, any ? "`, `" : " only `", any ? 4 : 7);
                    o = caps_put(m, o, d, (size_t)(e - d));
                    any = 1;
                }
                d = e + 1;
            }
            if (any) m[o++] = '`';
            else o = caps_put(m, o, " no host", 8);
            o = caps_put(m, o, " (not `", 7);
            for (size_t i = 0; i < hl; i++) {
                if (host[i] == '\0') o = caps_put(m, o, "\\0", 2);
                else m[o++] = host[i];
            }
            o = caps_put(m, o, "`)", 2);
            fprintf(stderr, "ker.caps: denied: %.*s\n", (int)(o - KT_CAPS_DENIED_LEN), m + KT_CAPS_DENIED_LEN);
            out = str_alloc_unchecked(c, m, o);
            free(m);
        }
    }
    if (out_content) *out_content = out;
    else kt_drop(c, &out->h);
    return KT_IO_OK;
}

/* Set by `ker test` for a `test` that has to run natively: it has in-memory
 * files only, so every real file and directory is refused. */
static int host_is_hermetic(void) { return getenv("KER_HERMETIC_TEST") != NULL; }

static KtStorage *caps_probe_parts(KtCtx *c,
                                   const char *pkg, size_t pl,
                                   const char *mode, size_t ml,
                                   const char *dirs, size_t dl,
                                   const char *rel, size_t rl) {
    const char *f[4] = { pkg, mode, dirs, rel };
    const size_t fl[4] = { pl, ml, dl, rl };
    /* v1.2: a call chain probes once per restricted package; a path an
     * earlier package already refused stays refused, with its message. */
    if (rl >= KT_CAPS_DENIED_LEN && memcmp(rel, kt_caps_denied, KT_CAPS_DENIED_LEN) == 0) {
        return str_alloc_unchecked(c, rel, rl);
    }
    if ((ml == 10 && memcmp(mode, "connect to", 10) == 0) || (ml == 9 && memcmp(mode, "listen on", 9) == 0)) {
        KtStorage *out = NULL;
        (void)caps_probe_net(c, f, fl, &out);
        return out ? out : str_alloc_unchecked(c, kt_caps_denied, KT_CAPS_DENIED_LEN);
    }
    /* In-memory files keep the names the program wrote. */
    if (host_is_hermetic()) return str_alloc_unchecked(c, rel, rl);
    int allowed = 0;
    /* An allowed path is answered with its fully resolved form, so the
     * operation that follows opens exactly the file the check approved,
     * never a dangling symlink's target outside the scope (audit N2). */
    char *canon = NULL;
    if (rl > 0 && !memchr(rel, '\0', rl)) {
        char *rp = caps_dup(rel, rl);
        canon = rp ? caps_canonical(rp) : NULL;
        if (canon) {
            const char *d = dirs, *end = dirs + dl;
            while (d < end && !allowed) {
                const char *e = memchr(d, '\002', (size_t)(end - d));
                if (!e) e = end;
                if (e > d && caps_under(canon, d, (size_t)(e - d))) allowed = 1;
                d = e + 1;
            }
        }
        free(rp);
    }
    KtStorage *out;
    if (allowed) {
        out = str_alloc_unchecked(c, canon, strlen(canon));
        free(canon);
    } else {
        free(canon);
        /* "dependency `P` may M only under `D1`, `D2` (not `REL`)" */
        size_t cap = KT_CAPS_DENIED_LEN + 96 + pl + ml + 4 * dl + 2 * rl;
        char *m = malloc(cap);
        if (!m) {
            out = str_alloc_unchecked(c, kt_caps_denied, KT_CAPS_DENIED_LEN);
        } else {
            size_t o = caps_put(m, 0, kt_caps_denied, KT_CAPS_DENIED_LEN);
            o = caps_put(m, o, "dependency `", 12);
            o = caps_put(m, o, pkg, pl);
            o = caps_put(m, o, "` may ", 6);
            o = caps_put(m, o, mode, ml);
            if (dl == 0) {
                o = caps_put(m, o, " no directory", 13);
            } else {
                o = caps_put(m, o, " only under `", 13);
                for (size_t i = 0; i < dl; i++) {
                    if (dirs[i] == '\002') o = caps_put(m, o, "`, `", 4);
                    else m[o++] = dirs[i];
                }
                m[o++] = '`';
            }
            o = caps_put(m, o, " (not `", 7);
            for (size_t i = 0; i < rl; i++) {
                if (rel[i] == '\0') o = caps_put(m, o, "\\0", 2);
                else m[o++] = rel[i];
            }
            o = caps_put(m, o, "`)", 2);
            fprintf(stderr, "ker.caps: denied: %.*s\n", (int)(o - KT_CAPS_DENIED_LEN), m + KT_CAPS_DENIED_LEN);
            out = str_alloc_unchecked(c, m, o);
            free(m);
        }
    }
    return out;
}

KtStorage *kt_caps_probe(KtCtx *c, const KtStorage *spec, const KtStorage *path) {
    const char *s = (const char *)spec->data;
    size_t n = (size_t)spec->bytes;
    const char *f[3] = { s, s, s };
    size_t fl[3] = { 0, 0, 0 };
    size_t start = 0;
    int k = 0;
    for (size_t i = 0; i <= n && k < 3; i++) {
        if (k < 2 ? (i == n || s[i] == '\001') : i == n) {
            f[k] = s + start;
            fl[k] = i - start;
            k++;
            start = i + 1;
        }
    }
    return caps_probe_parts(c, f[0], fl[0], f[1], fl[1], f[2], fl[2], (const char *)path->data, (size_t)path->bytes);
}

/* v1.2 Wave 6A (DB-1): the dynamic `ker.caps` scope (runtime_v2.h), the same
 * stack as src/caps_scope.rs, so both backends refuse the same operations.
 * An entry is its packages (\1-separated) followed by a KtCapsEntry. */
static int caps_list_has(const char *s, size_t sl, const char *p, size_t pl) {
    const char *d = s, *end = s + sl;
    while (d < end) {
        const char *e = memchr(d, '\001', (size_t)(end - d));
        if (!e) e = end;
        if ((size_t)(e - d) == pl && memcmp(d, p, pl) == 0) return 1;
        d = e + 1;
    }
    return 0;
}
typedef struct {
    uint64_t token;
    uint64_t suspends;  /* the performer's entry this one sets aside, or 0 */
    size_t len;         /* bytes of packages before this record */
} KtCapsEntry;
static KtCapsEntry caps_entry(const char *at, size_t end) {
    KtCapsEntry e;
    memcpy(&e, at + end - sizeof e, sizeof e);
    return e;
}
static size_t caps_below(const char *at, size_t end) { return end - sizeof(KtCapsEntry) - caps_entry(at, end).len; }
static void caps_scope_add(KtCtx *c, const char *bytes, size_t n) {
    KtCapsScope *s = &c->caps_scope;
    if (s->cap - s->len < n) {
        size_t cap = sum(c, sum(c, s->len, s->len), n);
        char *at = realloc(s->at, cap);
        if (!at) kt_trap(c, KT_ERR_OOM, 0, "out of memory entering a ker.caps scope");
        s->at = at; s->cap = cap;
    }
    memcpy(s->at + s->len, bytes, n);
    s->len += n;
}
static uint64_t caps_scope_enter(KtCtx *c, const char *pkgs, size_t n) {
    KtCapsEntry e = { ++c->caps_last, 0, n };
    if (n) caps_scope_add(c, pkgs, n);
    caps_scope_add(c, (const char *)&e, sizeof e);
    return e.token;
}
static uint64_t caps_scope_mark(const KtCtx *c) {
    return c->caps_scope.len ? caps_entry(c->caps_scope.at, c->caps_scope.len).token : 0;
}
/* The end of the innermost entry `token`, or 0. */
static size_t caps_scope_find(const KtCtx *c, uint64_t token) {
    size_t end = c->caps_scope.len;
    while (end && caps_entry(c->caps_scope.at, end).token != token) end = caps_below(c->caps_scope.at, end);
    return end;
}
/* Pops the innermost entry `token` and everything above it, which belongs to
 * frames that are gone (an abort skips their own leave). */
static void caps_scope_leave(KtCtx *c, uint64_t token) {
    size_t end = caps_scope_find(c, token);
    if (end) c->caps_scope.len = caps_below(c->caps_scope.at, end);
}
/* The active packages of the entries above `from`, outermost first, each
 * once, \1-separated and malloc-owned (NULL when none). */
static char *caps_scope_active(KtCtx *c, size_t from, size_t *len) {
    const char *at = c->caps_scope.at;
    size_t entries = 0, bytes = 0, o = 0;
    *len = 0;
    for (size_t end = c->caps_scope.len; end > from; end = caps_below(at, end)) {
        entries++;
        bytes += caps_entry(at, end).len + 1;
    }
    if (bytes == entries) return NULL;
    size_t *on = malloc(mul(c, entries, sizeof *on));
    uint64_t *aside = malloc(mul(c, entries, sizeof *aside));
    char *out = malloc(bytes);
    if (!on || !aside || !out) kt_trap(c, KT_ERR_OOM, 0, "out of memory reading the ker.caps scope");
    size_t non = 0, na = 0;
    for (size_t end = c->caps_scope.len; end > from; end = caps_below(at, end)) {
        KtCapsEntry e = caps_entry(at, end);
        size_t i = na;
        while (i && aside[i - 1] != e.token) i--;
        if (i) {
            memmove(aside + i - 1, aside + i, (na - i) * sizeof *aside);
            na--;
        } else if (e.len) {
            on[non++] = end;
        }
        if (e.suspends) aside[na++] = e.suspends;
    }
    while (non) {
        size_t end = on[--non], n = caps_entry(at, end).len;
        const char *s = at + caps_below(at, end), *stop = s + n;
        while (s < stop) {
            const char *e = memchr(s, '\001', (size_t)(stop - s));
            if (!e) e = stop;
            size_t pl = (size_t)(e - s);
            if (pl && !caps_list_has(out, o, s, pl)) {
                if (o) out[o++] = '\001';
                memcpy(out + o, s, pl);
                o += pl;
            }
            s = e + 1;
        }
    }
    free(on);
    free(aside);
    *len = o;
    return out;
}
/* Takes the entries above the handler at `mark` for continuation k. The
 * handler's clause runs for whoever performed the operation, so those
 * packages stay in force for it, as one entry that resuming k sets aside: the
 * performer is then back on the stack itself, or has returned. */
static void caps_scope_capture(KtCtx *c, KtCont *k, uint64_t mark) {
    KtCapsScope *s = &c->caps_scope;
    k->caps = NULL; k->caps_len = 0;
    if (!s->len) return;
    size_t from = caps_scope_find(c, mark), n = s->len - from, pn;
    char *performer = caps_scope_active(c, from, &pn);
    k->caps_len = sum(c, n, sizeof(KtCapsEntry));
    k->caps = malloc(k->caps_len);
    if (!k->caps) kt_trap(c, KT_ERR_OOM, 0, "out of memory capturing a ker.caps scope");
    memcpy(k->caps + sizeof(KtCapsEntry), s->at + from, n);
    /* A handler that is not on this stack keeps every entry in force. */
    if (from || !mark) s->len = from;
    KtCapsEntry e = { mark, pn ? caps_scope_enter(c, performer, pn) : 0, 0 };
    memcpy(k->caps, &e, sizeof e);
    free(performer);
}
/* Puts k's entries on top. A clause that resumes in tail position is done:
 * its handler's entry is on top again, and k goes on from there. */
static void caps_scope_resume(KtCtx *c, const KtCont *k) {
    KtCapsScope *s = &c->caps_scope;
    if (!k->caps_len) return;
    KtCapsEntry h = caps_entry(k->caps, sizeof h);
    size_t n = s->len;
    if (h.suspends && n && caps_entry(s->at, n).token == h.suspends) n = caps_below(s->at, n);
    if (n && caps_entry(s->at, n).token == h.token) {
        s->len = n;
        caps_scope_add(c, k->caps + sizeof h, k->caps_len - sizeof h);
    } else {
        caps_scope_add(c, k->caps, k->caps_len);
    }
}
/* The entry "pkg\1items" of package `p` in a \3-separated table. */
static const char *caps_table_entry(const KtStorage *t, const char *p, size_t pl, size_t *el) {
    const char *d = (const char *)t->data, *end = d + t->bytes;
    while (d < end) {
        const char *e = memchr(d, '\003', (size_t)(end - d));
        if (!e) e = end;
        if (e > d) {
            const char *sep = memchr(d, '\001', (size_t)(e - d));
            size_t nl = sep ? (size_t)(sep - d) : (size_t)(e - d);
            if (nl == pl && memcmp(d, p, pl) == 0) { *el = (size_t)(e - d); return d; }
        }
        d = e + 1;
    }
    return NULL;
}
KtStorage *kt_caps_dyn_enter(KtCtx *c, const KtStorage *pkgs) {
    uint64_t token = caps_scope_enter(c, (const char *)pkgs->data, (size_t)pkgs->bytes);
    return str_alloc_unchecked(c, (const char *)&token, sizeof token);
}
void kt_caps_dyn_leave(KtCtx *c, const KtStorage *token) {
    uint64_t t;
    if (token->bytes != sizeof t) kt_trap(c, KT_ERR_INVALID, 0, "ker.caps scope token");
    memcpy(&t, token->data, sizeof t);
    caps_scope_leave(c, t);
}
KtStorage *kt_caps_dyn_path(KtCtx *c, const KtStorage *table, const KtStorage *mode, const KtStorage *path) {
    KtStorage *cur = str_alloc_unchecked(c, (const char *)path->data, (size_t)path->bytes);
    size_t n;
    char *pkgs = caps_scope_active(c, 0, &n);
    if (!pkgs) return cur;
    for (const char *s = pkgs, *end = pkgs + n; s < end;) {
        const char *e = memchr(s, '\001', (size_t)(end - s));
        if (!e) e = end;
        size_t pl = (size_t)(e - s), el = 0;
        const char *ent = caps_table_entry(table, s, pl, &el);
        if (ent) {
            const char *dirs = el > pl ? ent + pl + 1 : ent + el;
            size_t dl = el > pl ? el - pl - 1 : 0;
            KtStorage *out = caps_probe_parts(c, s, pl, (const char *)mode->data, (size_t)mode->bytes, dirs, dl, (const char *)cur->data, (size_t)cur->bytes);
            kt_drop(c, &cur->h);
            cur = out ? out : str_alloc_unchecked(c, kt_caps_denied, KT_CAPS_DENIED_LEN);
        }
        s = e + 1;
    }
    free(pkgs);
    return cur;
}
KtStorage *kt_caps_dyn_view(KtCtx *c, const KtStorage *table) {
    size_t n, o = 0;
    char *pkgs = caps_scope_active(c, 0, &n);
    if (!pkgs) return str_alloc_unchecked(c, "", 0);
    /* Each package once, and each names one entry of the table. */
    char *buf = malloc(sum(c, (size_t)table->bytes, 1));
    if (!buf) kt_trap(c, KT_ERR_OOM, 0, "out of memory reading the ker.caps scope");
    for (const char *s = pkgs, *end = pkgs + n; s < end;) {
        const char *e = memchr(s, '\001', (size_t)(end - s));
        if (!e) e = end;
        size_t el = 0;
        const char *ent = caps_table_entry(table, s, (size_t)(e - s), &el);
        if (ent) {
            buf[o] = '\003';
            memcpy(buf + o + 1, ent, el);
            o += el + 1;
        }
        s = e + 1;
    }
    KtStorage *out = str_alloc_unchecked(c, buf, o);
    free(buf);
    free(pkgs);
    return out;
}

int kt_host_read_file(KtCtx *c, const KtStorage *path, KtStorage **out_content, KtStorage **out_err) {
    if (out_content) *out_content = NULL;
    if (out_err) *out_err = NULL;
    if (caps_has_prefix(path, kt_caps_denied, KT_CAPS_DENIED_LEN)) return caps_denied_err(c, path, out_err);
    char small[512];
    char *cpath = NULL;
    if (!path_to_cstr(path, small, sizeof small, &cpath)) {
        set_io_err(c, out_err, "invalid path");
        return KT_IO_INVALID_INPUT;
    }
    int fd = host_is_hermetic() ? (errno = EACCES, -1) : open(cpath, O_RDONLY | O_CLOEXEC);
    int open_err = fd < 0 ? errno : 0;
    if (cpath != small) free(cpath);
    if (fd < 0) {
        set_host_os_err(c, out_err, "cannot read", open_err);
        return errno_to_io_kind(open_err);
    }
    unsigned char *buf = NULL;
    size_t len = 0;
    int rerr = read_all_fd(fd, &buf, &len);
    (void)close(fd);
    if (rerr != 0) {
        set_host_os_err(c, out_err, "cannot read", rerr);
        return errno_to_io_kind(rerr);
    }
    if (len && !utf8(buf, len)) {
        free(buf);
        set_io_err(c, out_err, "invalid UTF-8");
        return KT_IO_INVALID_INPUT;
    }
    KtResource *res = kt_resource_reserve(c);
    kt_resource_arm(c, res, free_heap_buf, buf);
    KtStorage *s = str_alloc_unchecked(c, (const char *)buf, len);
    kt_resource_disarm(c, res);
    free(buf);
    if (out_content) *out_content = s;
    else kt_drop(c, &s->h);
    return KT_IO_OK;
}

int kt_host_write_file(KtCtx *c, const KtStorage *path, const KtStorage *content, KtStorage **out_err) {
    if (out_err) *out_err = NULL;
    if (!content || (content->dtype != KT_DTYPE_STRING && content->dtype != KT_DTYPE_BYTES)) {
        set_io_err(c, out_err, "invalid content");
        return KT_IO_INVALID_INPUT;
    }
    if (caps_has_prefix(path, kt_caps_denied, KT_CAPS_DENIED_LEN)) return caps_denied_err(c, path, out_err);
    char small[512];
    char *cpath = NULL;
    if (!path_to_cstr(path, small, sizeof small, &cpath)) {
        set_io_err(c, out_err, "invalid path");
        return KT_IO_INVALID_INPUT;
    }
    int fd = host_is_hermetic() ? (errno = EACCES, -1) : open(cpath, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
    int open_err = fd < 0 ? errno : 0;
    if (cpath != small) free(cpath);
    if (fd < 0) {
        set_host_os_err(c, out_err, "cannot write", open_err);
        return errno_to_io_kind(open_err);
    }
    int werr = write_all_fd(fd, (const unsigned char *)content->data, (size_t)content->bytes);
    int cerr = close(fd) < 0 ? errno : 0;
    int err = werr ? werr : cerr;
    if (err != 0) {
        set_host_os_err(c, out_err, "cannot write", err);
        return errno_to_io_kind(err);
    }
    return KT_IO_OK;
}

/* ---- v0.6 std::process (matching run_process in src/host.rs) ------------
 * fork + execve by argv (never a shell), with Rust's `Command` semantics:
 * a changed environment is the parent's (or an empty one) plus the given
 * variables, sorted by name; a program without `/` is searched in the given
 * PATH, else the parent's; stdin is fed and stdout/stderr drained while the
 * child runs; the timeout covers the child's lifetime. */
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#if defined(__APPLE__)
/* A dylib (the bindgen library mode) cannot reference `environ` directly. */
#include <crt_externs.h>
#define ps_environ (*_NSGetEnviron())
#else
extern char **environ;
#define ps_environ environ
#endif

typedef struct { unsigned char *p; size_t n, cap; } KtPsBuf;

static int ps_put(KtPsBuf *b, const void *d, size_t n) {
    if (b->cap - b->n < n) {
        size_t nc = b->cap ? b->cap : 256;
        while (nc - b->n < n) {
            if (nc > SIZE_MAX / 2) return 0;
            nc *= 2;
        }
        unsigned char *q = realloc(b->p, nc);
        if (!q) return 0;
        b->p = q;
        b->cap = nc;
    }
    if (n) memcpy(b->p + b->n, d, n);
    b->n += n;
    return 1;
}

/* String::from_utf8_lossy: each maximal invalid subsequence (and an
 * incomplete sequence at the end) becomes one U+FFFD. */
static KtStorage *ps_lossy(KtCtx *c, const unsigned char *s, size_t n) {
    static const unsigned char rep[3] = { 0xEF, 0xBF, 0xBD };
    KtPsBuf b = { NULL, 0, 0 };
    size_t i = 0;
    int ok = 1;
    while (i < n && ok) {
        unsigned char x = s[i];
        if (x < 0x80) {
            ok = ps_put(&b, &x, 1);
            i++;
            continue;
        }
        size_t w = (x >= 0xC2 && x <= 0xDF) ? 2 : (x >= 0xE0 && x <= 0xEF) ? 3 : (x >= 0xF0 && x <= 0xF4) ? 4 : 0;
        if (w == 0) {
            ok = ps_put(&b, rep, 3);
            i++;
            continue;
        }
        unsigned char lo = 0x80, hi = 0xBF;
        if (x == 0xE0) lo = 0xA0;
        else if (x == 0xED) hi = 0x9F;
        else if (x == 0xF0) lo = 0x90;
        else if (x == 0xF4) hi = 0x8F;
        size_t k = 1;
        if (i + 1 < n && s[i + 1] >= lo && s[i + 1] <= hi) {
            k = 2;
            while (k < w && i + k < n && (s[i + k] & 0xC0) == 0x80) k++;
        }
        if (k == w) {
            ok = ps_put(&b, s + i, w);
            i += w;
        } else {
            ok = ps_put(&b, rep, 3);
            i += k;
        }
    }
    KtStorage *r = ok ? str_alloc_unchecked(c, (const char *)b.p, b.n) : str_alloc_unchecked(c, "", 0);
    free(b.p);
    return r;
}

static size_t ps_arr_len(const KtStorage *a) {
    return a && a->dtype == KT_DTYPE_VAL ? (size_t)(a->bytes / sizeof(KtValue)) : 0;
}
static const KtStorage *ps_arr_str(const KtStorage *a, size_t i) {
    const KtValue *e = (const KtValue *)a->data;
    const KtStorage *s = e[i].tag == KT_REF ? (const KtStorage *)(const void *)e[i].u.p : NULL;
    return s && s->dtype == KT_DTYPE_STRING ? s : NULL;
}
/* The strings of the `(String, String)` tuple at element i of an env array.
 * A tuple of two pointers is a fixed-layout heap cell whose pointer fields
 * follow the header in order (lower_lir `build_heap_layout_from_fields`);
 * its descriptor is checked before the fields are read. */
_Static_assert(sizeof(KtHeader) == 16, "ps_env_pair: tuple fields start after a 16-byte header");
static int ps_env_pair(const KtCtx *c, const KtStorage *env, size_t i, const KtStorage **k, const KtStorage **v) {
    const KtValue *e = (const KtValue *)env->data;
    *k = *v = NULL;
    if (e[i].tag != KT_REF || !e[i].u.p) return 0;
    const KtHeader *t = e[i].u.p;
    uint32_t id = t->desc_id;
    if (!c->image || id < KT_D_BUILTIN_COUNT || id >= c->image->ndescs) return 0;
    const KtTypeDesc *d = &c->image->descs[id];
    if (d->scan_kind != KT_SCAN_FIXED || d->nstrong < 2 || d->bytes < sizeof(KtHeader) + 2 * sizeof(KtHeader *)) return 0;
    KtHeader *const *f = (KtHeader *const *)(const void *)((const unsigned char *)t + sizeof(KtHeader));
    for (int j = 0; j < 2; j++) {
        if (!f[j] || f[j]->desc_id != KT_D_STORAGE || ((const KtStorage *)(const void *)f[j])->dtype != KT_DTYPE_STRING) return 0;
    }
    *k = (const KtStorage *)(const void *)f[0];
    *v = (const KtStorage *)(const void *)f[1];
    return 1;
}
static int ps_has_nul(const KtStorage *s) {
    return s && s->bytes && memchr(s->data, '\0', (size_t)s->bytes) != NULL;
}
/* A NUL-terminated copy of the string (NULL: ""), or NULL when out of memory. */
static char *ps_cstr(const KtStorage *s) {
    size_t n = s ? (size_t)s->bytes : 0;
    char *r = malloc(n + 1);
    if (!r) return NULL;
    if (n) memcpy(r, s->data, n);
    r[n] = '\0';
    return r;
}
/* "key=value" of two strings. */
static char *ps_kv(const KtStorage *k, const KtStorage *v) {
    size_t kn = k ? (size_t)k->bytes : 0, vn = v ? (size_t)v->bytes : 0;
    char *r = malloc(kn + vn + 2);
    if (!r) return NULL;
    if (kn) memcpy(r, k->data, kn);
    r[kn] = '=';
    if (vn) memcpy(r + kn + 1, v->data, vn);
    r[kn + 1 + vn] = '\0';
    return r;
}
static size_t ps_keylen(const char *e) {
    const char *q = strchr(e, '=');
    return q ? (size_t)(q - e) : strlen(e);
}
static int ps_keycmp(const void *a, const void *b) {
    const char *x = *(const char *const *)a, *y = *(const char *const *)b;
    size_t xn = ps_keylen(x), yn = ps_keylen(y);
    int r = memcmp(x, y, xn < yn ? xn : yn);
    return r ? r : (xn < yn ? -1 : xn > yn ? 1 : 0);
}
static void ps_free_list(char **v) {
    if (!v) return;
    for (char **p = v; *p; p++) free(*p);
    free(v);
}
static int64_t ps_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + (int64_t)(ts.tv_nsec / 1000000);
}
static void ps_close(int *fd) {
    if (*fd >= 0) close(*fd);
    *fd = -1;
}
/* "cannot start `PROGRAM`: WHAT" */
static KtStorage *ps_spawn_msg(KtCtx *c, const KtStorage *program, const char *what) {
    KtPsBuf b = { NULL, 0, 0 };
    int ok = ps_put(&b, "cannot start `", 14) && ps_put(&b, program ? program->data : "", program ? (size_t)program->bytes : 0) &&
             ps_put(&b, "`: ", 3) && ps_put(&b, what, strlen(what));
    KtStorage *r = ok ? str_alloc_unchecked(c, (const char *)b.p, b.n) : str_alloc_unchecked(c, "cannot start", 12);
    free(b.p);
    return r;
}

/* Programs that interpret their arguments as code (std::process `SHELLS`,
 * plus `ash`): refused by base name, ignoring ASCII case, so `/BIN/SH` or
 * `Bash` cannot smuggle a command line past an argv-only runner. */
static int ps_is_shell(const KtStorage *program) {
    static const char *const shells[] = {
        "sh", "bash", "zsh", "dash", "ash", "ksh", "fish", "csh", "tcsh",
        "cmd", "cmd.exe", "powershell", "pwsh", "env"
    };
    if (!program) return 0;
    const char *p = (const char *)program->data;
    size_t n = (size_t)program->bytes, b = n;
    while (b > 0 && p[b - 1] != '/' && p[b - 1] != '\\') b--;
    if (n - b > 4 && strncasecmp(p + n - 4, ".exe", 4) == 0) n -= 4;
    for (size_t i = 0; i < sizeof shells / sizeof shells[0]; i++) {
        size_t sl = strlen(shells[i]), j = 0;
        if (n - b != sl) continue;
        while (j < sl) {
            char ch = p[b + j];
            if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
            if (ch != shells[i][j]) break;
            j++;
        }
        if (j == sl) return 1;
    }
    return 0;
}
/* Whether child `pid` has ended, without reaping it: an unreaped leader
 * keeps its pid (and so its process group id) from being reused, so a
 * later kill(-pid) can only reach this child's group. */
static int ps_ended(pid_t pid) {
    siginfo_t si;
    memset(&si, 0, sizeof si);
    while (waitid(P_PID, (id_t)pid, &si, WEXITED | WNOHANG | WNOWAIT) != 0) {
        if (errno != EINTR) return 1;
    }
    return si.si_pid == pid;
}

static int ps_spawn(KtCtx *c, const KtStorage *program, const KtStorage *args,
                    const KtStorage *env, int clear_env,
                    const KtStorage *cwd, const KtStorage *stdin_text, int64_t timeout_ms,
                    int64_t *status, KtStorage **out, KtStorage **err,
                    KtStorage **code, KtStorage **msg, int scoped, const char *allow);

/* v1.2: whether environment entry `e` ("NAME=VALUE") is one of the
 * \2-separated names in `allow`. */
static int ps_env_allowed(const char *e, const char *allow) {
    size_t kl = ps_keylen(e);
    const char *d = allow ? allow : "";
    while (*d) {
        const char *x = strchr(d, '\002');
        size_t n = x ? (size_t)(x - d) : strlen(d);
        if (n == kl && memcmp(d, e, kl) == 0) return 1;
        if (!x) break;
        d = x + 1;
    }
    return 0;
}

int kt_host_process_spawn(KtCtx *c, const KtStorage *program, const KtStorage *args,
                          const KtStorage *env, int clear_env,
                          const KtStorage *cwd, const KtStorage *stdin_text, int64_t timeout_ms,
                          int64_t *status, KtStorage **out, KtStorage **err,
                          KtStorage **code, KtStorage **msg) {
    /* v1.2: take this thread's pending spawn scope (a restricted
     * dependency's child inherits only its granted variables). */
    int scoped = tl_spawn_scoped;
    char *allow = tl_spawn_allow;
    tl_spawn_scoped = 0;
    tl_spawn_allow = NULL;
    int r = ps_spawn(c, program, args, env, clear_env, cwd, stdin_text, timeout_ms, status, out, err, code, msg, scoped, allow);
    free(allow);
    return r;
}

static int ps_spawn(KtCtx *c, const KtStorage *program, const KtStorage *args,
                    const KtStorage *env, int clear_env,
                    const KtStorage *cwd, const KtStorage *stdin_text, int64_t timeout_ms,
                    int64_t *status, KtStorage **out, KtStorage **err,
                    KtStorage **code, KtStorage **msg, int scoped, const char *allow) {
    *status = -1;
    *out = str_alloc_unchecked(c, "", 0);
    *err = str_alloc_unchecked(c, "", 0);
    *code = NULL;
    *msg = NULL;
    if (program->bytes == 0) {
        *code = str_alloc_unchecked(c, "E_PROCESS_SPEC", 14);
        *msg = str_alloc_unchecked(c, "empty program", 13);
        return 0;
    }
    if (ps_is_shell(program)) {
        static const char tail[] = "` interprets its arguments as code; run the program directly with an argv";
        KtPsBuf b = { NULL, 0, 0 };
        int ok = ps_put(&b, "`", 1) && ps_put(&b, program->data, (size_t)program->bytes) && ps_put(&b, tail, sizeof tail - 1);
        *code = str_alloc_unchecked(c, "E_PROCESS_SHELL", 15);
        *msg = ok ? str_alloc_unchecked(c, (const char *)b.p, b.n) : str_alloc_unchecked(c, "shell refused", 13);
        free(b.p);
        return 0;
    }
    size_t na = ps_arr_len(args), nk = ps_arr_len(env);
    char **argv = NULL, **envp = NULL, **cands = NULL;
    char *cwd_c = NULL, *prog_c = NULL;
    const KtStorage **env_k = NULL, **env_v = NULL;
    int pin[2] = { -1, -1 }, pout[2] = { -1, -1 }, perr[2] = { -1, -1 }, pex[2] = { -1, -1 };
    int spawn_errno = 0, ran = 0;
    const char *spawn_what = NULL;
    KtPsBuf bo = { NULL, 0, 0 }, be = { NULL, 0, 0 };

    env_k = calloc(nk + 1, sizeof *env_k);
    env_v = calloc(nk + 1, sizeof *env_v);
    if (!env_k || !env_v) goto oom;
    for (size_t i = 0; i < nk; i++) {
        if (!ps_env_pair(c, env, i, &env_k[i], &env_v[i])) {
            spawn_what = "malformed environment";
            goto failed;
        }
        if (env_k[i]->bytes == 0 || memchr(env_k[i]->data, '=', (size_t)env_k[i]->bytes)) {
            static const char what[] = "an environment variable name is empty or contains `=`";
            free(env_k);
            free(env_v);
            *code = str_alloc_unchecked(c, "E_PROCESS_SPEC", 14);
            *msg = str_alloc_unchecked(c, what, sizeof what - 1);
            return 0;
        }
    }
    int nul = !program || ps_has_nul(program) || ps_has_nul(cwd);
    for (size_t i = 0; i < na; i++) nul |= ps_has_nul(ps_arr_str(args, i));
    for (size_t i = 0; i < nk; i++) nul |= ps_has_nul(env_k[i]) || ps_has_nul(env_v[i]);
    if (nul) {
        spawn_what = "nul byte found in provided data";
        goto failed;
    }
    prog_c = ps_cstr(program);
    argv = calloc(na + 2, sizeof *argv);
    if (!prog_c || !argv || !(argv[0] = ps_cstr(program))) goto oom;
    for (size_t i = 0; i < na; i++)
        if (!(argv[i + 1] = ps_cstr(ps_arr_str(args, i)))) goto oom;
    if (cwd && !(cwd_c = ps_cstr(cwd))) goto oom;

    /* The environment, when changed: sorted by name, the last value wins. */
    const char *user_path = NULL;
    /* v1.2: an isolated context's environment replaces the process's, and
     * a scoped (restricted dependency's) child inherits only the granted
     * variables of it. */
    char **base_env = c->host_env_isolated ? c->host_env : ps_environ;
    if (clear_env || nk > 0 || scoped || c->host_env_isolated) {
        size_t base = 0;
        if (!clear_env) for (char **e = base_env; e && *e; e++) base++;
        envp = calloc(base + nk + 1, sizeof *envp);
        if (!envp) goto oom;
        size_t ne = 0;
        if (!clear_env)
            for (char **e = base_env; e && *e; e++) {
                if (scoped && !ps_env_allowed(*e, allow)) continue;
                if (!(envp[ne++] = strdup(*e))) goto oom;
            }
        for (size_t i = 0; i < nk; i++) {
            char *kv = ps_kv(env_k[i], env_v[i]);
            if (!kv) goto oom;
            size_t kl = ps_keylen(kv), w = 0;
            for (size_t j = 0; j < ne; j++) {
                if (ps_keylen(envp[j]) == kl && memcmp(envp[j], kv, kl) == 0) free(envp[j]);
                else envp[w++] = envp[j];
            }
            ne = w;
            envp[ne++] = kv;
            envp[ne] = NULL;
        }
        envp[ne] = NULL;
        qsort(envp, ne, sizeof *envp, ps_keycmp);
        for (size_t j = 0; j < ne; j++)
            if (strncmp(envp[j], "PATH=", 5) == 0) user_path = envp[j] + 5;
        /* Only a PATH the spec sets itself replaces the parent's for the search. */
        int set_path = 0;
        for (size_t i = 0; i < nk; i++) {
            const KtStorage *k = env_k[i];
            if (k && k->bytes == 4 && memcmp(k->data, "PATH", 4) == 0) set_path = 1;
        }
        if (!set_path) user_path = NULL;
    }
    int has_slash = strchr(prog_c, '/') != NULL;
    size_t ncand = 0;
    if (!has_slash) {
        const char *path = user_path ? user_path : getenv("PATH");
        if (!path) path = "/usr/bin:/bin";
        size_t parts = 1;
        for (const char *q = path; *q; q++) parts += *q == ':';
        cands = calloc(parts + 1, sizeof *cands);
        if (!cands) goto oom;
        const char *d = path;
        for (;;) {
            const char *e = strchr(d, ':');
            size_t dl = e ? (size_t)(e - d) : strlen(d);
            size_t pl = strlen(prog_c);
            char *cand = malloc(dl + pl + 3);
            if (!cand) goto oom;
            if (dl == 0) {
                memcpy(cand, "./", 2);
                memcpy(cand + 2, prog_c, pl + 1);
            } else {
                memcpy(cand, d, dl);
                cand[dl] = '/';
                memcpy(cand + dl + 1, prog_c, pl + 1);
            }
            cands[ncand++] = cand;
            if (!e) break;
            d = e + 1;
        }
    }

    if (pipe(pin) != 0 || pipe(pout) != 0 || pipe(perr) != 0 || pipe(pex) != 0) {
        spawn_errno = errno;
        goto failed;
    }
    int *all[8] = { &pin[0], &pin[1], &pout[0], &pout[1], &perr[0], &perr[1], &pex[0], &pex[1] };
    for (int i = 0; i < 8; i++) (void)fcntl(*all[i], F_SETFD, FD_CLOEXEC);
    struct sigaction ign, old_pipe;
    memset(&ign, 0, sizeof ign);
    ign.sa_handler = SIG_IGN;
    sigemptyset(&ign.sa_mask);
    sigaction(SIGPIPE, &ign, &old_pipe);
    pid_t pid = fork();
    if (pid < 0) {
        spawn_errno = errno;
        sigaction(SIGPIPE, &old_pipe, NULL);
        goto failed;
    }
    if (pid == 0) {
        /* Its own process group, so a timeout kills whatever it started. */
        (void)setpgid(0, 0);
        struct sigaction dfl;
        memset(&dfl, 0, sizeof dfl);
        dfl.sa_handler = SIG_DFL;
        sigemptyset(&dfl.sa_mask);
        sigaction(SIGPIPE, &dfl, NULL);
        int e = 0;
        if (dup2(pin[0], 0) < 0 || dup2(pout[1], 1) < 0 || dup2(perr[1], 2) < 0) e = errno;
        else if (cwd_c && chdir(cwd_c) != 0) e = errno;
        else {
            char **ev = envp ? envp : ps_environ;
            if (has_slash) {
                execve(prog_c, argv, ev);
                e = errno;
            } else {
                int eacces = 0;
                e = ENOENT;
                for (size_t j = 0; j < ncand; j++) {
                    execve(cands[j], argv, ev);
                    if (errno == EACCES) eacces = 1;
                    else if (errno != ENOENT && errno != ENOTDIR) {
                        e = errno;
                        break;
                    }
                }
                if (eacces && (e == ENOENT || e == ENOTDIR)) e = EACCES;
            }
        }
        if (write(pex[1], &e, sizeof e) < 0) {
            /* nothing more to report */
        }
        _exit(127);
    }
    /* Also from the parent, so the group exists before any kill(-pid)
     * (whichever runs first wins; EACCES after the exec is harmless). */
    (void)setpgid(pid, pid);
    ps_close(&pin[0]);
    ps_close(&pout[1]);
    ps_close(&perr[1]);
    ps_close(&pex[1]);
    int ex = 0;
    ssize_t r;
    do {
        r = read(pex[0], &ex, sizeof ex);
    } while (r < 0 && errno == EINTR);
    ps_close(&pex[0]);
    if (r == (ssize_t)sizeof ex) {
        int st;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        sigaction(SIGPIPE, &old_pipe, NULL);
        spawn_errno = ex;
        goto failed;
    }

    const unsigned char *in = stdin_text ? (const unsigned char *)stdin_text->data : NULL;
    size_t in_n = stdin_text ? (size_t)stdin_text->bytes : 0, in_off = 0;
    if (in_n == 0) ps_close(&pin[1]);
    else (void)fcntl(pin[1], F_SETFL, fcntl(pin[1], F_GETFL) | O_NONBLOCK);
    (void)fcntl(pout[0], F_SETFL, fcntl(pout[0], F_GETFL) | O_NONBLOCK);
    (void)fcntl(perr[0], F_SETFL, fcntl(perr[0], F_GETFL) | O_NONBLOCK);
    if (timeout_ms > INT64_C(1000000000000)) timeout_ms = INT64_C(1000000000000);
    int64_t deadline = timeout_ms > 0 ? ps_now_ms() + timeout_ms : 0;
    int exited = 0, wst = 0, timed_out = 0, mem_ok = 1;
    unsigned char chunk[16384];
    /* The child is reaped only after the loop (ps_ended leaves it a
     * zombie), and the deadline also covers draining its pipes after it
     * exits: a descendant still holding stdout or stderr open must not hang
     * the caller past its timeout. A timeout kills the child's whole group. */
    for (;;) {
        if (!exited) exited = ps_ended(pid);
        int64_t now = ps_now_ms();
        if (timeout_ms > 0 && now >= deadline) {
            kill(-pid, SIGKILL);
            if (!exited) kill(pid, SIGKILL);
            timed_out = 1;
            break;
        }
        if (exited) ps_close(&pin[1]);
        if (exited && pout[0] < 0 && perr[0] < 0) break;
        struct pollfd pf[3];
        nfds_t np = 0;
        int ix_in = -1, ix_out = -1, ix_err = -1;
        if (pin[1] >= 0) { pf[np].fd = pin[1]; pf[np].events = POLLOUT; pf[np].revents = 0; ix_in = (int)np++; }
        if (pout[0] >= 0) { pf[np].fd = pout[0]; pf[np].events = POLLIN; pf[np].revents = 0; ix_out = (int)np++; }
        if (perr[0] >= 0) { pf[np].fd = perr[0]; pf[np].events = POLLIN; pf[np].revents = 0; ix_err = (int)np++; }
        int wait_ms = exited ? -1 : 10;
        if (timeout_ms > 0) {
            int64_t left = deadline - now;
            if (left > 1000000) left = 1000000; /* fits an int; the loop re-polls */
            if (wait_ms < 0 || left < wait_ms) wait_ms = (int)left;
        }
        int pr = poll(np ? pf : NULL, np, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            /* cannot wait on the pipes: stop the child rather than block
             * in the reaping waitpid below */
            if (!exited) {
                kill(-pid, SIGKILL);
                kill(pid, SIGKILL);
            }
            break;
        }
        int *rfd[2] = { &pout[0], &perr[0] };
        int rix[2] = { ix_out, ix_err };
        KtPsBuf *rb[2] = { &bo, &be };
        for (int q = 0; q < 2; q++) {
            if (rix[q] < 0 || !pf[rix[q]].revents) continue;
            ssize_t g = read(*rfd[q], chunk, sizeof chunk);
            if (g > 0) mem_ok &= ps_put(rb[q], chunk, (size_t)g);
            else if (g == 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) ps_close(rfd[q]);
        }
        if (ix_in >= 0 && pf[ix_in].revents) {
            if (pf[ix_in].revents & (POLLERR | POLLHUP | POLLNVAL)) {
                ps_close(&pin[1]);
            } else {
                ssize_t w = write(pin[1], in + in_off, in_n - in_off);
                if (w > 0) {
                    in_off += (size_t)w;
                    if (in_off == in_n) ps_close(&pin[1]);
                } else if (w < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                    ps_close(&pin[1]);
                }
            }
        }
    }
    ps_close(&pin[1]);
    ps_close(&pout[0]);
    ps_close(&perr[0]);
    while (waitpid(pid, &wst, 0) < 0 && errno == EINTR) {}
    sigaction(SIGPIPE, &old_pipe, NULL);
    if (timed_out) {
        char tail[96];
        snprintf(tail, sizeof tail, "` ran longer than %" PRId64 " ms", timeout_ms);
        KtPsBuf b = { NULL, 0, 0 };
        int ok = ps_put(&b, "`", 1) && ps_put(&b, program->data, (size_t)program->bytes) && ps_put(&b, tail, strlen(tail));
        *code = str_alloc_unchecked(c, "E_PROCESS_TIMEOUT", 17);
        *msg = ok ? str_alloc_unchecked(c, (const char *)b.p, b.n) : str_alloc_unchecked(c, "timeout", 7);
        free(b.p);
        goto done;
    }
    if (!mem_ok) goto oom;
    ran = 1;
    *status = WIFEXITED(wst) ? (int64_t)WEXITSTATUS(wst) : -1;
    kt_drop(c, &(*out)->h);
    kt_drop(c, &(*err)->h);
    *out = ps_lossy(c, bo.p, bo.n);
    *err = ps_lossy(c, be.p, be.n);
    goto done;

oom:
    spawn_errno = ENOMEM;
failed:
    for (int i = 0; i < 2; i++) {
        ps_close(&pin[i]);
        ps_close(&pout[i]);
        ps_close(&perr[i]);
        ps_close(&pex[i]);
    }
    *code = str_alloc_unchecked(c, "E_PROCESS_SPAWN", 15);
    if (spawn_what) {
        *msg = ps_spawn_msg(c, program, spawn_what);
    } else {
        char what[256];
        snprintf(what, sizeof what, "%s (os error %d)", strerror(spawn_errno), spawn_errno);
        *msg = ps_spawn_msg(c, program, what);
    }
done:
    if (!*code) *code = str_alloc_unchecked(c, "", 0);
    if (!*msg) *msg = str_alloc_unchecked(c, "", 0);
    free(bo.p);
    free(be.p);
    ps_free_list(argv);
    ps_free_list(envp);
    ps_free_list(cands);
    free(env_k);
    free(env_v);
    free(cwd_c);
    free(prog_c);
    return ran;
}

/* ---- Confined Directory Capabilities (matching src/os_fs.rs) ----------- */

struct KtDir {
    int fd;
    int writable;
    uint64_t dev;
    KtResource *res;
};

int kt_dir_open(KtCtx *c, const KtStorage *path, int writable, KtDir **out_dir, KtStorage **out_err) {
    if (out_dir) *out_dir = NULL;
    if (out_err) *out_err = NULL;
    if (caps_has_prefix(path, kt_caps_denied, KT_CAPS_DENIED_LEN)) return caps_denied_err(c, path, out_err);
    if (host_is_hermetic()) {
        set_io_err(c, out_err, "hermetic host cannot open OS directories");
        return KT_IO_PERMISSION_DENIED;
    }
    char small[512];
    char *cpath = NULL;
    if (!path_to_cstr(path, small, sizeof small, &cpath)) {
        set_io_err(c, out_err, "cannot open directory: invalid path");
        return KT_IO_INVALID_INPUT;
    }
    KtResource *res = kt_resource_reserve(c);
    KtDir *d = mem_new(c, sizeof *d);
    int fd = open(cpath, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    int err = fd < 0 ? errno : 0;
    if (cpath != small) free(cpath);
    if (fd < 0) {
        kt_resource_disarm(c, res);
        mem_free(c, d);
        set_io_err(c, out_err, os_err_msg(err));
        int kind = errno_to_io_kind(err);
        return kind == KT_IO_PATH_ESCAPE ? KT_IO_INVALID_INPUT : kind;
    }
    struct stat st;
    if (fstat(fd, &st) < 0) {
        err = errno;
        (void)close(fd);
        kt_resource_disarm(c, res);
        mem_free(c, d);
        set_io_err(c, out_err, os_err_msg(err));
        return errno_to_io_kind(err);
    }
    kt_resource_arm_fd(c, res, fd);
    d->fd = fd;
    d->writable = writable ? 1 : 0;
    d->dev = (uint64_t)st.st_dev;
    d->res = res;
    if (out_dir) *out_dir = d;
    else kt_dir_close(c, d);
    return KT_IO_OK;
}

void kt_dir_close(KtCtx *c, KtDir *dir) {
    if (!dir) return;
    if (dir->fd >= 0) {
        int fd = dir->fd;
        KtResource *res = dir->res;
        dir->fd = -1;
        dir->res = NULL;
        if (res) kt_resource_disarm(c, res);
        (void)close(fd);
    }
    mem_free(c, dir);
}

int kt_dir_fd(const KtDir *dir) {
    return dir ? dir->fd : -1;
}

/* Validate relative path components and classify escape vs invalid input. */
static int dir_validate_rel(const KtStorage *rel, int allow_dot, const char **err_msg) {
    if (!rel || rel->dtype != KT_DTYPE_STRING) {
        *err_msg = "expected relative path string";
        return KT_IO_INVALID_INPUT;
    }
    const char *p = (const char *)rel->data;
    size_t n = (size_t)rel->bytes;
    if (allow_dot && n == 1 && p[0] == '.') return KT_IO_OK;
    /* The evaluator's classification (os_fs::components, HostIoError::from_os_fs):
     * a NUL or an empty, `.` or `..` component (a trailing slash leaves an empty
     * last one) makes the path invalid, and an escape when it is absolute or
     * has a `..` component. */
    int invalid = n == 0 || memchr(p, '\0', n) != NULL;
    int escape = n > 0 && p[0] == '/';
    size_t i = 0;
    while (n > 0) {
        size_t start = i;
        while (i < n && p[i] != '/') ++i;
        size_t seg_len = i - start;
        if (seg_len == 0 || (seg_len == 1 && p[start] == '.')) invalid = 1;
        if (seg_len == 2 && p[start] == '.' && p[start + 1] == '.') {
            invalid = 1;
            escape = 1;
        }
        if (i == n) break;
        ++i;
        if (i == n) {
            invalid = 1;
            break;
        }
    }
    if (!invalid) return KT_IO_OK;
    *err_msg = "expected a nonempty relative path without dot or empty components";
    return escape ? KT_IO_PATH_ESCAPE : KT_IO_INVALID_INPUT;
}

static int dir_check_leaf(int parent_fd, const char *leaf, uint64_t root_dev,
                          struct stat *out_st, const char **err_msg) {
    struct stat st;
    if (fstatat(parent_fd, leaf, &st, AT_SYMLINK_NOFOLLOW) < 0) {
        int e = errno;
        *err_msg = os_err_msg(e);
        return errno_to_io_kind(e);
    }
    if (S_ISLNK(st.st_mode)) {
        *err_msg = "symlink in capability path";
        return KT_IO_PATH_ESCAPE;
    }
    if ((uint64_t)st.st_dev != root_dev) {
        *err_msg = "directory capability cannot cross devices";
        return KT_IO_PATH_ESCAPE;
    }
    if (out_st) *out_st = st;
    return KT_IO_OK;
}

static int dir_require_regular(mode_t mode, const char **err_msg) {
    if (S_ISREG(mode)) return KT_IO_OK;
    if (S_ISLNK(mode)) {
        *err_msg = "symlink in capability path";
        return KT_IO_PATH_ESCAPE;
    }
    if (S_ISDIR(mode)) {
        *err_msg = "expected regular file, found directory";
        return KT_IO_OTHER;
    }
    *err_msg = "only regular files support byte I/O";
    return KT_IO_OTHER;
}

/* Walk directory components of rel (all components if walk_all, or all except
 * the final leaf if !walk_all). Caller owns returned *out_fd and must close it.
 * If !walk_all, *out_leaf receives a pointer into rel->data (which is already
 * NUL-terminated for KT_DTYPE_STRING, so the final leaf is a valid C string!). */
static int dir_walk(const KtDir *dir, const KtStorage *rel, int walk_all,
                    int *out_fd, const char **out_leaf, const char **err_msg) {
    *out_fd = -1;
    if (out_leaf) *out_leaf = NULL;
    if (!dir || dir->fd < 0) {
        *err_msg = "closed directory capability";
        return KT_IO_INVALID_INPUT;
    }
    int vrc = dir_validate_rel(rel, walk_all, err_msg);
    if (vrc != KT_IO_OK) return vrc;

    int cur = openat(dir->fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (cur < 0) {
        int e = errno;
        *err_msg = os_err_msg(e);
        return errno_to_io_kind(e);
    }
    const char *p = (const char *)rel->data;
    size_t n = (size_t)rel->bytes;
    if (walk_all && n == 1 && p[0] == '.') {
        *out_fd = cur;
        return KT_IO_OK;
    }

    size_t i = 0;
    while (i < n) {
        size_t start = i;
        while (i < n && p[i] != '/') ++i;
        int is_last = (i == n);
        if (is_last && !walk_all) {
            *out_fd = cur;
            if (out_leaf) *out_leaf = p + start;
            return KT_IO_OK;
        }
        size_t seg_len = i - start;
        char seg_small[256];
        char *seg = seg_small;
        if (seg_len + 1 > sizeof seg_small) {
            seg = malloc(seg_len + 1);
            if (!seg) {
                (void)close(cur);
                *err_msg = "out of memory";
                return KT_IO_OTHER;
            }
        }
        memcpy(seg, p + start, seg_len);
        seg[seg_len] = '\0';

        struct stat st;
        int lrc = dir_check_leaf(cur, seg, dir->dev, &st, err_msg);
        if (lrc != KT_IO_OK) {
            if (seg != seg_small) free(seg);
            (void)close(cur);
            return lrc;
        }
        if (!S_ISDIR(st.st_mode)) {
            if (seg != seg_small) free(seg);
            (void)close(cur);
            *err_msg = "non-directory path component";
            return KT_IO_OTHER;
        }
        int next = openat(cur, seg, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        int oerr = next < 0 ? errno : 0;
        if (seg != seg_small) free(seg);
        (void)close(cur);
        if (next < 0) {
            *err_msg = os_err_msg(oerr);
            return errno_to_io_kind(oerr);
        }
        if (fstat(next, &st) < 0) {
            int e = errno;
            (void)close(next);
            *err_msg = os_err_msg(e);
            return errno_to_io_kind(e);
        }
        if ((uint64_t)st.st_dev != dir->dev) {
            (void)close(next);
            *err_msg = "directory capability cannot cross devices";
            return KT_IO_PATH_ESCAPE;
        }
        cur = next;
        if (!is_last) ++i;
    }
    *out_fd = cur;
    return KT_IO_OK;
}

static int dir_open_regular(const KtDir *dir, const KtStorage *rel_path,
                            int *out_fd, struct stat *st, const char **msg) {
    int parent_fd = -1;
    const char *leaf = NULL;
    int rc = dir_walk(dir, rel_path, 0, &parent_fd, &leaf, msg);
    if (rc != KT_IO_OK) return rc;
    rc = dir_check_leaf(parent_fd, leaf, dir->dev, st, msg);
    if (rc == KT_IO_OK) rc = dir_require_regular(st->st_mode, msg);
    if (rc != KT_IO_OK) {
        (void)close(parent_fd);
        return rc;
    }
    int fd = openat(parent_fd, leaf, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    int oerr = fd < 0 ? errno : 0;
    (void)close(parent_fd);
    if (fd < 0) {
        *msg = os_err_msg(oerr);
        return errno_to_io_kind(oerr);
    }
    if (fstat(fd, st) < 0) {
        int e = errno;
        (void)close(fd);
        *msg = os_err_msg(e);
        return errno_to_io_kind(e);
    }
    if ((uint64_t)st->st_dev != dir->dev) {
        (void)close(fd);
        *msg = "directory capability cannot cross devices";
        return KT_IO_PATH_ESCAPE;
    }
    rc = dir_require_regular(st->st_mode, msg);
    if (rc != KT_IO_OK) {
        (void)close(fd);
        return rc;
    }
    *out_fd = fd;
    return KT_IO_OK;
}

static int pread_exact(int fd, unsigned char *buf, size_t len, int64_t offset) {
    size_t pos = 0;
    while (pos < len) {
        size_t left = len - pos;
        size_t count = left > (size_t)SSIZE_MAX ? (size_t)SSIZE_MAX : left;
        ssize_t got = pread(fd, buf + pos, count, (off_t)(offset + (int64_t)pos));
        if (got < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        if (got == 0) return EIO;
        pos += (size_t)got;
    }
    return 0;
}

static int dir_read_common(KtCtx *c, const KtDir *dir, const KtStorage *rel_path,
                           int as_text, const int64_t *range, KtStorage **out_val, KtStorage **out_err) {
    if (out_val) *out_val = NULL;
    if (out_err) *out_err = NULL;
    const char *bad_range = "byte range is outside the file";
    if (range && (range[0] < 0 || range[1] < 0 || range[1] > INT64_MAX - range[0])) {
        set_io_err(c, out_err, bad_range);
        return KT_IO_INVALID_INPUT;
    }
    /* Reserve before acquiring the descriptor or any temporary buffer. */
    KtResource *res = kt_resource_reserve(c);
    int fd = -1;
    const char *msg = "io error";
    struct stat st;
    int rc = dir_open_regular(dir, rel_path, &fd, &st, &msg);
    if (rc != KT_IO_OK) {
        kt_resource_disarm(c, res);
        set_io_err(c, out_err, msg);
        return rc;
    }

    unsigned char *buf = NULL;
    size_t len = 0;
    int rerr = 0;
    if (range) {
        if (st.st_size < 0 || (uint64_t)(range[0] + range[1]) > (uint64_t)st.st_size ||
            (uint64_t)range[1] > SIZE_MAX) {
            (void)close(fd);
            kt_resource_disarm(c, res);
            set_io_err(c, out_err, bad_range);
            return KT_IO_INVALID_INPUT;
        }
        len = (size_t)range[1];
        if (len) {
            buf = malloc(len);
            rerr = buf ? pread_exact(fd, buf, len, range[0]) : ENOMEM;
        }
    } else {
        rerr = read_all_fd(fd, &buf, &len);
    }
    (void)close(fd);
    if (rerr != 0 || (as_text && len && !utf8(buf, len))) {
        free(buf);
        kt_resource_disarm(c, res);
        set_io_err(c, out_err, rerr ? os_err_msg(rerr) : "invalid UTF-8");
        return rerr ? errno_to_io_kind(rerr) : KT_IO_INVALID_INPUT;
    }
    kt_resource_arm(c, res, free_heap_buf, buf);
    KtStorage *s = as_text ? str_alloc_unchecked(c, (const char *)buf, len)
                           : kt_bytes_new(c, buf, len);
    kt_resource_disarm(c, res);
    free(buf);
    if (out_val) *out_val = s;
    else kt_drop(c, &s->h);
    return KT_IO_OK;
}

int kt_dir_read_text(KtCtx *c, const KtDir *dir, const KtStorage *rel_path,
                     KtStorage **out_text, KtStorage **out_err) {
    return dir_read_common(c, dir, rel_path, 1, NULL, out_text, out_err);
}

int kt_dir_read_bytes(KtCtx *c, const KtDir *dir, const KtStorage *rel_path,
                      KtStorage **out_bytes, KtStorage **out_err) {
    return dir_read_common(c, dir, rel_path, 0, NULL, out_bytes, out_err);
}

int kt_dir_read_range(KtCtx *c, const KtDir *dir, const KtStorage *rel_path, int64_t offset, int64_t len,
                      KtStorage **out_bytes, KtStorage **out_err) {
    const int64_t range[] = {offset, len};
    return dir_read_common(c, dir, rel_path, 0, range, out_bytes, out_err);
}

static int dir_write_common(KtCtx *c, const KtDir *dir, const KtStorage *rel_path,
                            const KtStorage *data, KtStorage **out_err) {
    if (out_err) *out_err = NULL;
    if (!dir || !dir->writable) {
        set_io_err(c, out_err, "directory capability is read-only");
        return KT_IO_PERMISSION_DENIED;
    }
    if (!data || (data->dtype != KT_DTYPE_STRING && data->dtype != KT_DTYPE_BYTES)) {
        set_io_err(c, out_err, "invalid write data");
        return KT_IO_INVALID_INPUT;
    }
    int parent_fd = -1;
    const char *leaf = NULL;
    const char *msg = "io error";
    int rc = dir_walk(dir, rel_path, 0, &parent_fd, &leaf, &msg);
    if (rc != KT_IO_OK) {
        set_io_err(c, out_err, msg);
        return rc;
    }
    struct stat st;
    rc = dir_check_leaf(parent_fd, leaf, dir->dev, &st, &msg);
    if (rc == KT_IO_OK) {
        rc = dir_require_regular(st.st_mode, &msg);
        if (rc != KT_IO_OK) {
            (void)close(parent_fd);
            set_io_err(c, out_err, msg);
            return rc;
        }
    } else if (rc != KT_IO_NOT_FOUND) {
        (void)close(parent_fd);
        set_io_err(c, out_err, msg);
        return rc;
    }
    int ffd = openat(parent_fd, leaf, O_WRONLY | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0666);
    int oerr = ffd < 0 ? errno : 0;
    (void)close(parent_fd);
    if (ffd < 0) {
        set_io_err(c, out_err, os_err_msg(oerr));
        return errno_to_io_kind(oerr);
    }
    if (fstat(ffd, &st) < 0) {
        int e = errno;
        (void)close(ffd);
        set_io_err(c, out_err, os_err_msg(e));
        return errno_to_io_kind(e);
    }
    if ((uint64_t)st.st_dev != dir->dev) {
        (void)close(ffd);
        set_io_err(c, out_err, "directory capability cannot cross devices");
        return KT_IO_PATH_ESCAPE;
    }
    rc = dir_require_regular(st.st_mode, &msg);
    if (rc != KT_IO_OK) {
        (void)close(ffd);
        set_io_err(c, out_err, msg);
        return rc;
    }
    if (ftruncate(ffd, 0) < 0) {
        int e = errno;
        (void)close(ffd);
        set_io_err(c, out_err, os_err_msg(e));
        return errno_to_io_kind(e);
    }
    int werr = write_all_fd(ffd, (const unsigned char *)data->data, (size_t)data->bytes);
    int cerr = close(ffd) < 0 ? errno : 0;
    int err = werr ? werr : cerr;
    if (err != 0) {
        set_io_err(c, out_err, os_err_msg(err));
        return errno_to_io_kind(err);
    }
    return KT_IO_OK;
}

int kt_dir_write_text(KtCtx *c, const KtDir *dir, const KtStorage *rel_path,
                      const KtStorage *text, KtStorage **out_err) {
    if (!text || text->dtype != KT_DTYPE_STRING) {
        set_io_err(c, out_err, "expected string");
        return KT_IO_INVALID_INPUT;
    }
    return dir_write_common(c, dir, rel_path, text, out_err);
}

int kt_dir_write_bytes(KtCtx *c, const KtDir *dir, const KtStorage *rel_path,
                       const KtStorage *bytes, KtStorage **out_err) {
    return dir_write_common(c, dir, rel_path, bytes, out_err);
}

static int cmp_val_str(const void *a, const void *b) {
    const KtValue *va = (const KtValue *)a;
    const KtValue *vb = (const KtValue *)b;
    return kt_str_cmp((const KtStorage *)va->u.p, (const KtStorage *)vb->u.p);
}

int kt_dir_list(KtCtx *c, const KtDir *dir, const KtStorage *rel_path,
                KtStorage **out_arr, KtStorage **out_err) {
    if (out_arr) *out_arr = NULL;
    if (out_err) *out_err = NULL;
    int dfd = -1;
    const char *msg = "io error";
    int rc = dir_walk(dir, rel_path, 1, &dfd, NULL, &msg);
    if (rc != KT_IO_OK) {
        set_io_err(c, out_err, msg);
        return rc;
    }
    DIR *dp = fdopendir(dfd);
    if (!dp) {
        int e = errno;
        (void)close(dfd);
        set_io_err(c, out_err, os_err_msg(e));
        return errno_to_io_kind(e);
    }
    /* Collect NUL-separated names into a flat heap buffer, then close dp before
     * any potentially trapping slab allocation. */
    size_t cap = 256, used = 0, count = 0;
    char *flat = malloc(cap);
    if (!flat) {
        (void)closedir(dp);
        set_io_err(c, out_err, "out of memory");
        return KT_IO_OTHER;
    }
    int rerr = 0, bad_utf8 = 0;
    for (;;) {
        errno = 0;
        struct dirent *de = readdir(dp);
        if (!de) {
            if (errno != 0) rerr = errno;
            break;
        }
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        size_t nlen = strlen(de->d_name);
        if (!utf8((const unsigned char *)de->d_name, nlen)) {
            bad_utf8 = 1;
            break;
        }
        if (used + nlen + 1 > cap) {
            size_t ncap = cap;
            while (ncap < used + nlen + 1) {
                if (ncap > SIZE_MAX / 2) { rerr = ENOMEM; break; }
                ncap *= 2;
            }
            if (rerr) break;
            char *nf = realloc(flat, ncap);
            if (!nf) { rerr = ENOMEM; break; }
            flat = nf;
            cap = ncap;
        }
        memcpy(flat + used, de->d_name, nlen + 1);
        used += nlen + 1;
        ++count;
    }
    (void)closedir(dp);
    if (bad_utf8) {
        free(flat);
        set_io_err(c, out_err, "invalid UTF-8 filename");
        return KT_IO_OTHER;
    }
    if (rerr) {
        free(flat);
        set_io_err(c, out_err, os_err_msg(rerr));
        return errno_to_io_kind(rerr);
    }
    KtResource *res = kt_resource_reserve(c);
    kt_resource_arm(c, res, free_heap_buf, flat);
    size_t arr_bytes = mul(c, count, sizeof(KtValue));
    KtStorage *arr = storage_alloc(c, KT_DTYPE_VAL, 0, arr_bytes, 0);
    KtValue *dst = (KtValue *)arr->data;
    size_t pos = 0, idx = 0;
    while (pos < used) {
        size_t nlen = strlen(flat + pos);
        KtStorage *name = str_alloc_unchecked(c, flat + pos, nlen);
        dst[idx++] = kt_ref(&name->h);
        arr->bytes = (uint64_t)idx * sizeof(KtValue);
        pos += nlen + 1;
    }
    kt_resource_disarm(c, res);
    free(flat);
    if (count > 1) qsort(dst, count, sizeof(KtValue), cmp_val_str);
    if (out_arr) *out_arr = arr;
    else kt_drop(c, &arr->h);
    return KT_IO_OK;
}

int kt_dir_exists(KtCtx *c, const KtDir *dir, const KtStorage *rel_path,
                  int *out_exists, KtStorage **out_err) {
    if (out_exists) *out_exists = 0;
    if (out_err) *out_err = NULL;
    int parent_fd = -1;
    const char *leaf = NULL;
    const char *msg = "io error";
    int rc = dir_walk(dir, rel_path, 0, &parent_fd, &leaf, &msg);
    if (rc == KT_IO_NOT_FOUND) return KT_IO_OK;
    if (rc != KT_IO_OK) {
        set_io_err(c, out_err, msg);
        return rc;
    }
    rc = dir_check_leaf(parent_fd, leaf, dir->dev, NULL, &msg);
    (void)close(parent_fd);
    if (rc == KT_IO_NOT_FOUND) return KT_IO_OK;
    if (rc != KT_IO_OK) {
        set_io_err(c, out_err, msg);
        return rc;
    }
    if (out_exists) *out_exists = 1;
    return KT_IO_OK;
}

int kt_dir_create_dir(KtCtx *c, const KtDir *dir, const KtStorage *rel_path, KtStorage **out_err) {
    if (out_err) *out_err = NULL;
    if (!dir || !dir->writable) {
        set_io_err(c, out_err, "directory capability is read-only");
        return KT_IO_PERMISSION_DENIED;
    }
    int parent_fd = -1;
    const char *leaf = NULL;
    const char *msg = "io error";
    int rc = dir_walk(dir, rel_path, 0, &parent_fd, &leaf, &msg);
    if (rc != KT_IO_OK) {
        set_io_err(c, out_err, msg);
        return rc;
    }
    rc = dir_check_leaf(parent_fd, leaf, dir->dev, NULL, &msg);
    if (rc == KT_IO_OK) {
        (void)close(parent_fd);
        set_io_err(c, out_err, "directory entry already exists");
        return KT_IO_ALREADY_EXISTS;
    }
    if (rc != KT_IO_NOT_FOUND) {
        (void)close(parent_fd);
        set_io_err(c, out_err, msg);
        return rc;
    }
    int mrc = mkdirat(parent_fd, leaf, 0777);
    int merr = mrc < 0 ? errno : 0;
    (void)close(parent_fd);
    if (mrc < 0) {
        set_io_err(c, out_err, os_err_msg(merr));
        return errno_to_io_kind(merr);
    }
    return KT_IO_OK;
}

static int dir_remove_common(KtCtx *c, const KtDir *dir, const KtStorage *rel_path,
                             int is_dir, KtStorage **out_err) {
    if (out_err) *out_err = NULL;
    if (!dir || !dir->writable) {
        set_io_err(c, out_err, "directory capability is read-only");
        return KT_IO_PERMISSION_DENIED;
    }
    int parent_fd = -1;
    const char *leaf = NULL;
    const char *msg = "io error";
    int rc = dir_walk(dir, rel_path, 0, &parent_fd, &leaf, &msg);
    if (rc != KT_IO_OK) {
        set_io_err(c, out_err, msg);
        return rc;
    }
    rc = dir_check_leaf(parent_fd, leaf, dir->dev, NULL, &msg);
    if (rc != KT_IO_OK) {
        (void)close(parent_fd);
        set_io_err(c, out_err, msg);
        return rc;
    }
    int urc = unlinkat(parent_fd, leaf, is_dir ? AT_REMOVEDIR : 0);
    int uerr = urc < 0 ? errno : 0;
    (void)close(parent_fd);
    if (urc < 0) {
        set_io_err(c, out_err, os_err_msg(uerr));
        return errno_to_io_kind(uerr);
    }
    return KT_IO_OK;
}

int kt_dir_remove_file(KtCtx *c, const KtDir *dir, const KtStorage *rel_path, KtStorage **out_err) {
    return dir_remove_common(c, dir, rel_path, 0, out_err);
}

int kt_dir_remove_dir(KtCtx *c, const KtDir *dir, const KtStorage *rel_path, KtStorage **out_err) {
    return dir_remove_common(c, dir, rel_path, 1, out_err);
}

int kt_dir_rename(KtCtx *c, const KtDir *dir, const KtStorage *from_rel,
                  const KtStorage *to_rel, KtStorage **out_err) {
    if (out_err) *out_err = NULL;
    if (!dir || !dir->writable) {
        set_io_err(c, out_err, "directory capability is read-only");
        return KT_IO_PERMISSION_DENIED;
    }
    int src_fd = -1, dst_fd = -1;
    const char *from_leaf = NULL, *to_leaf = NULL, *msg = "io error";
    int rc = dir_walk(dir, from_rel, 0, &src_fd, &from_leaf, &msg);
    if (rc != KT_IO_OK) {
        set_io_err(c, out_err, msg);
        return rc;
    }
    rc = dir_walk(dir, to_rel, 0, &dst_fd, &to_leaf, &msg);
    if (rc != KT_IO_OK) {
        (void)close(src_fd);
        set_io_err(c, out_err, msg);
        return rc;
    }
    rc = dir_check_leaf(src_fd, from_leaf, dir->dev, NULL, &msg);
    if (rc != KT_IO_OK) {
        (void)close(src_fd);
        (void)close(dst_fd);
        set_io_err(c, out_err, msg);
        return rc;
    }
    rc = dir_check_leaf(dst_fd, to_leaf, dir->dev, NULL, &msg);
    if (rc != KT_IO_OK && rc != KT_IO_NOT_FOUND) {
        (void)close(src_fd);
        (void)close(dst_fd);
        set_io_err(c, out_err, msg);
        return rc;
    }
    int rrc = renameat(src_fd, from_leaf, dst_fd, to_leaf);
    int rerr = rrc < 0 ? errno : 0;
    (void)close(src_fd);
    (void)close(dst_fd);
    if (rrc < 0) {
        set_io_err(c, out_err, os_err_msg(rerr));
        return errno_to_io_kind(rerr);
    }
    return KT_IO_OK;
}

/* ---- 6. Canonical Set Convenience Wrappers (over KtSortedDict) --------- */

KtSet *kt_set_new(KtCtx *c, const KtOrd *ord) {
    return kt_sorted_new(c, ord);
}

KtSet *kt_set_insert(KtCtx *c, KtSet *set, KtValue elem) {
    return kt_sorted_put(c, set, elem, kt_unit());
}

KtSet *kt_set_remove(KtCtx *c, KtSet *set, KtValue elem) {
    return kt_sorted_remove(c, set, elem);
}

int kt_set_contains(const KtSet *set, KtValue elem) {
    return kt_sorted_get(set, elem, NULL);
}

size_t kt_set_size(const KtSet *set) {
    return kt_sorted_size(set);
}
