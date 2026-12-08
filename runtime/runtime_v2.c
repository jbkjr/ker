#include "runtime_v2.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#if defined(__has_feature)
# if __has_feature(address_sanitizer)
#  include <sanitizer/asan_interface.h>
# endif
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
typedef struct SlabPage SlabPage;
struct SlabPage { SlabPage *next; size_t bytes; };
struct KtSlab {
    pthread_t owner;
    Block *all, *bins[NCLASS];
    SlabPage *pages;
    KtStats stats;
    uint64_t fail_after;
    size_t live_bytes, max_bytes;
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
static void *mem_new(KtCtx *c,size_t n) {
    KtSlab *s=c->slab;
    if (s->fail_after==0) kt_trap(c,KT_ERR_OOM,0,"allocation failure");
    if (s->fail_after!=UINT64_MAX) --s->fail_after;
    size_t cap; unsigned k=size_class(n,&cap);
    if (cap>s->max_bytes-s->live_bytes) kt_trap(c,KT_ERR_OOM,0,"context memory limit");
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
    b->link=NULL; b->live=1; b->token=0;
    ++s->stats.allocations; ++s->stats.live_blocks;
    s->live_bytes+=cap;
    void *p=(unsigned char *)b+64;
    ASAN_UNPOISON_MEMORY_REGION(p,b->size);
    if (n<b->size) ASAN_POISON_MEMORY_REGION((unsigned char *)p+n,b->size-n);
    return p;
}
static void mem_free(KtCtx *c,void *p) {
    if (!p) return;
    KtSlab *s=c->slab; Block *b=block(p);
    b->live=0; b->token=0; ++s->stats.frees; --s->stats.live_blocks;
    s->live_bytes-=b->size;
    size_t cap; unsigned k=size_class(b->size,&cap);
    if (k<NCLASS) { ASAN_POISON_MEMORY_REGION(p,b->size); b->link=s->bins[k]; s->bins[k]=b; }
    else {
        if (b->prev) b->prev->next=b->next; else s->all=b->next;
        if (b->next) b->next->prev=b->prev;
        free(b);
    }
}
static void bulk_free(KtCtx *c) {
    KtSlab *s=c->slab;
    Block *b=s->all;
    while (b) { Block *next=b->next; ASAN_UNPOISON_MEMORY_REGION((unsigned char *)b+64,b->size); free(b); b=next; }
    s->all=NULL;
    SlabPage *page=s->pages;
    while (page) { SlabPage *next=page->next; ASAN_UNPOISON_MEMORY_REGION(page,page->bytes); free(page); page=next; }
    s->pages=NULL; memset(s->bins,0,sizeof s->bins);
    s->stats.frees+=s->stats.live_blocks; s->stats.live_blocks=0; s->live_bytes=0;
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
KtCtx *kt_ctx_new(void) {
    KtCtx *c=calloc(1,sizeof *c);
    if (!c) return NULL;
    c->slab=calloc(1,sizeof *c->slab);
    if (!c->slab || !entropy(c->sip_key,sizeof c->sip_key)) {
        free(c->slab); free(c); return NULL;
    }
    c->slab->owner=pthread_self(); c->slab->fail_after=UINT64_MAX; c->slab->max_bytes=SIZE_MAX;
    c->rng[0]=UINT64_C(0x9e3779b97f4a7c15);
    c->next_generation=1; c->embedded=1;
    return c;
}
static int owner(const KtCtx *c) { return pthread_equal(c->slab->owner,pthread_self()); }
void kt_ctx_free(KtCtx *c) {
    if (!c) return;
    if (!owner(c) || c->active || c->draining) return;
    kt_resource_drain(c); bulk_free(c); free(c->slab); free(c);
}
int32_t kt_ctx_poisoned(const KtCtx *c) { return c->poisoned; }
int32_t kt_ctx_error(const KtCtx *c,uint32_t *code,uint32_t *span,const char **message) {
    if (code) *code=c->error.code;
    if (span) *span=c->error.span;
    if (message) *message=c->error.static_message;
    return c->error.code!=0;
}
void kt_ctx_set_memory_limit(KtCtx *c,size_t max_bytes) {
    if (!c || !owner(c) || c->poisoned) return;
    c->slab->max_bytes=max_bytes;
}
int32_t kt_ctx_run(KtCtx *c,KtEntry entry,void *arg) {
    if (!c || !owner(c) || c->active || c->poisoned || c->draining || c->status!=K_OK)
        return K_TRAP;
    KtBoundary b; b.outer=c->boundary; b.saved_prompts=c->prompts;
    c->boundary=&b; c->active=1; c->status=K_OK;
    /* Only context-owned mutable state is read after the jump. */
    if (setjmp(b.jump)==0) {
        entry(c,arg);
        if (c->finalizer_trapped && !c->finalizer_boundary) kt_finalizer_finish(c);
    }
    c->boundary=b.outer; c->active=0;
    return (int32_t)c->status;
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
    return trapped?K_TRAP:(int32_t)c->status;
}
void kt_finalizer_finish(KtCtx *c) {
    if (c && c->finalizer_trapped && !c->finalizer_boundary) {
        KtError err=c->deferred_trap;
        c->finalizer_trapped=0; c->deferred_trap=(KtError){0};
        kt_trap(c,err.code,err.span,err.static_message);
    }
}
_Noreturn void kt_trap(KtCtx *c,uint32_t code,uint32_t span,const char *msg) {
    if (!c->poisoned && !c->draining && c->finalizer_boundary) {
        if (!c->finalizer_trapped) {
            c->finalizer_trapped=1; c->deferred_trap=(KtError){code,span,msg};
        }
        longjmp(c->finalizer_boundary->jump,1);
    }
    if (!c->poisoned) {
        c->poisoned=1; c->status=K_TRAP; c->error=(KtError){code,span,msg};
        c->finalizer_boundary=NULL; c->finalizer_trapped=0; c->deferred_trap=(KtError){0};
        kt_resource_drain(c); bulk_free(c);
        c->prompts=NULL; c->abort=(KtAbort){0};
    }
    if (c->boundary) longjmp(c->boundary->jump,1);
    fprintf(stderr,"Ker trap %u at %u: %s\n",code,span,msg);
    exit(3);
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
KtStats kt_stats(const KtCtx *c) { return c->slab->stats; }
void kt_ctx_set_sip_key(KtCtx *c,uint64_t k0,uint64_t k1) {
    if (c->slab->stats.live_blocks) kt_trap(c,KT_ERR_INVALID,0,"sip key already in use");
    c->sip_key[0]=k0; c->sip_key[1]=k1;
}
void kt_fail_after(KtCtx *c,uint64_t n) { c->slab->fail_after=n; }
void kt_ctx_set_image(KtCtx *c,const KtImage *im) {
    if (c->slab->stats.live_blocks) kt_trap(c,KT_ERR_INVALID,0,"image already in use");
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
static const KtTypeDesc *desc(KtCtx *c,uint32_t id) {
    if (id<KT_D_BUILTIN_COUNT) return &builtin[id];
    if (!c->image || id>=c->image->ndescs) kt_trap(c,KT_ERR_INVALID,0,"descriptor id");
    return &c->image->descs[id];
}
static void hdr(KtHeader *h,uint32_t d,uint16_t tag) {
    atomic_init(&h->rc,1); h->desc_id=d; h->tag=tag; h->flags=0;
}
static KtHeader *cell(KtCtx *c,size_t bytes,uint32_t d,uint16_t tag) {
    KtHeader *h=mem_new(c,bytes); hdr(h,d,tag); return h;
}
KtHeader *kt_alloc(KtCtx *c,uint32_t d,uint16_t tag) {
    const KtTypeDesc *t=desc(c,d);
    if (t->scan_kind!=KT_SCAN_FIXED || t->bytes<sizeof(KtHeader) ||
        !t->align || t->align>64 || (t->align&(t->align-1)) ||
        t->nstrong>(t->bytes-sizeof(KtHeader))/sizeof(KtHeader *))
        kt_trap(c,KT_ERR_INVALID,0,"fixed descriptor");
    return cell(c,t->bytes,d,tag);
}
int kt_unique(const KtHeader *h) { return h && atomic_load_explicit(&h->rc,memory_order_relaxed)==1; }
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
KtValue kt_int(int64_t i) { return (KtValue){KT_INT,{.i=i}}; }
KtValue kt_float(double f) { return (KtValue){KT_FLOAT,{.f=f}}; }
KtValue kt_ref(KtHeader *p) { return (KtValue){KT_REF,{.p=p}}; }
KtValue kt_unit(void) { return (KtValue){KT_UNIT,{.i=0}}; }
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
    case KT_SCAN_STORAGE: { KtStorage *s=(KtStorage *)h; f(c,(KtHeader *)s->lease,a); break; }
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
    default: kt_trap(c,KT_ERR_INVALID,0,"scanner");
    }
}
static void enqueue(Block **work,KtHeader *h) {
    Block *b=block(h); b->link=*work; *work=b;
}
static void drop_visit(KtCtx *c,KtHeader *h,void *a) {
    (void)c; if (release(h)) enqueue(a,h);
}
static void destroy(KtCtx *c,Block *work) {
    while (work) {
        Block *b=work; work=b->link;
        KtHeader *h=(KtHeader *)((unsigned char *)b+64);
        scan(c,h,drop_visit,&work);
        /* Inline data is freed with its header; external data belongs to its owner. */
        mem_free(c,h);
    }
}
void kt_drop_slow(KtCtx *c,KtHeader *h) { Block *w=NULL; enqueue(&w,h); destroy(c,w); }
void kt_drop(KtCtx *c,KtHeader *h) { if (release(h)) kt_drop_slow(c,h); }
static void shared_visit(KtCtx *c,KtHeader *h,void *a) {
    (void)c; if (!h) return;
    int64_t r=atomic_load_explicit(&h->rc,memory_order_relaxed);
    if (r>0) { atomic_store_explicit(&h->rc,-r,memory_order_relaxed); enqueue(a,h); }
}
void kt_mark_shared(KtCtx *c,KtHeader *h) {
    Block *w=NULL; shared_visit(c,h,&w);
    while (w) {
        Block *b=w; w=b->link; scan(c,(KtHeader *)((unsigned char *)b+64),shared_visit,&w);
    }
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
    block(h)->token=0; ++c->slab->stats.reuses; hdr(h,d,tag); return h;
}
void kt_free_token(KtCtx *c,KtHeader *h) {
    if (h) { if (!block(h)->token) kt_trap(c,KT_ERR_INVALID,0,"not a token"); mem_free(c,h); }
}
KtCons *kt_cons(KtCtx *c,KtHeader *tail,int64_t head) {
    KtCons *p=(KtCons *)kt_alloc(c,KT_D_CONS,0); p->tail=tail; p->head=head; return p;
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
KtStorage *kt_storage_new(KtCtx *c,uint16_t dtype,const void *src,size_t bytes) {
    if ((bytes && !src) || (dtype==KT_DTYPE_F64 && bytes%8) ||
        (dtype==KT_DTYPE_STRING && !utf8(src,bytes)) ||
        (dtype!=KT_DTYPE_F64 && dtype!=KT_DTYPE_STRING && dtype!=KT_DTYPE_BYTES))
        kt_trap(c,KT_ERR_INVALID,0,"storage");
    KtStorage *s=(KtStorage *)cell(c,sum(c,sizeof *s,bytes),KT_D_STORAGE,0);
    s->lease=NULL; s->bytes=s->capacity=bytes; s->epoch=0; s->borrows=0;
    s->dtype=dtype; s->flags=KT_STORAGE_INLINE; s->data=(unsigned char *)s+sizeof *s;
    if (dtype==KT_DTYPE_F64) {
        double *p=s->data; const unsigned char *q=src;
        for (size_t i=0;i<bytes/8;i++) {
            double v; memcpy(&v,q+i*sizeof v,sizeof v); p[i]=v;
        }
    } else if (bytes) memcpy(s->data,src,bytes);
    return s;
}
const double *kt_array_f64(const KtStorage *s,size_t *n) {
    if (s->dtype!=KT_DTYPE_F64 || s->bytes%8) return NULL;
    if (n) *n=s->bytes/8;
    return s->data;
}
int kt_storage_donatable(const KtStorage *s) {
    if (!s || !kt_unique(&s->h) || s->borrows) return 0;
    if (s->flags&KT_STORAGE_INLINE) return 1;
    return s->lease && kt_unique(&s->lease->h) && !s->lease->released &&
           !s->lease->fence && s->lease->epoch==s->epoch &&
           (s->lease->flags&KT_LEASE_EXCLUSIVE) &&
           !(s->lease->flags&KT_LEASE_IMMUTABLE);
}
KtShape *kt_shape_new(KtCtx *c,uint32_t n,const int64_t *dims,const int64_t *strides) {
    KtShape *s=(KtShape *)cell(c,sum(c,sizeof *s,mul(c,n,16)),KT_D_SHAPE,0);
    s->ndim=n; s->reserved=0;
    for (uint32_t i=0;i<n;i++) {
        if (dims[i]<0) kt_trap(c,KT_ERR_INVALID,0,"negative dimension");
        s->dims_strides[i]=dims[i]; s->dims_strides[(size_t)n+(size_t)i]=strides[i];
    } return s;
}
KtTensor *kt_tensor_new(KtCtx *c,KtStorage *s,KtShape *shape,uint64_t offset) {
    uint64_t elem=s->dtype==KT_DTYPE_F64?8:1, lo=0,hi=0;
    int empty=0;
    for (uint32_t i=0;i<shape->ndim;i++) if (!shape->dims_strides[i]) empty=1;
    for (uint32_t i=0;i<shape->ndim && !empty;i++) {
        int64_t stride=shape->dims_strides[(size_t)shape->ndim+(size_t)i];
        uint64_t mag=stride<0?0-(uint64_t)stride:(uint64_t)stride;
        uint64_t d=(uint64_t)shape->dims_strides[i]-1;
        uint64_t extent=mul(c,mul(c,mag,d),elem);
        if (stride<0) lo=sum(c,lo,extent); else hi=sum(c,hi,extent);
    }
    if (offset%elem || offset>s->bytes || (!empty && (lo>offset || hi>s->bytes-offset ||
        elem>s->bytes-offset-hi))) kt_trap(c,KT_ERR_INVALID,0,"tensor extent");
    KtTensor *t=(KtTensor *)cell(c,sizeof *t,KT_D_TENSOR,0);
    t->storage=s; t->shape=shape; t->byte_offset=offset; t->ndim=shape->ndim; t->flags=0; return t;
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

size_t kt_evidence_skip(KtEvidence ev,uint64_t label_key) {
    uint64_t skip=0;
    for (const KtEvFrame *f=(const KtEvFrame *)ev; f; f=f->parent) {
        if (f->label_key!=label_key) continue;
        if (f->delta>0) {
            uint64_t d=(uint64_t)f->delta;
            skip=skip>UINT64_MAX-d?UINT64_MAX:skip+d;
        } else if (f->delta<0) {
            uint64_t d=(uint64_t)0-(uint64_t)f->delta;
            skip=skip>d?skip-d:0;
        }
    }
    return skip>(uint64_t)SIZE_MAX?SIZE_MAX:(size_t)skip;
}
KtPrompt *kt_prompt_find_ev(const KtCtx *c,KtEvidence ev,uint64_t label_key) {
    const KtEvFrame *f=(const KtEvFrame *)ev;
    uint64_t skip=0;
    for (KtPrompt *p=c->prompts; p; p=p->parent) {
        while (f) {
            /* below_gen==0 is a legacy sentinel for 3-field C initializers (before all prompts). */
            uint64_t eff_below=f->below_gen?f->below_gen:UINT64_MAX;
            if (eff_below<=p->generation) break;
            if (f->label_key==label_key) {
                if (f->delta>0) {
                    uint64_t d=(uint64_t)f->delta;
                    skip=skip>UINT64_MAX-d?UINT64_MAX:skip+d;
                } else if (f->delta<0) {
                    uint64_t d=(uint64_t)0-(uint64_t)f->delta;
                    skip=skip>d?skip-d:0;
                }
            }
            f=f->parent;
        }
        if (p->label_key!=label_key) continue;
        if (skip>0) {
            --skip;
            continue;
        }
        return p;
    }
    return NULL;
}
void kt_prompt_push(KtCtx *c,KtPrompt *p,uint64_t label,KtEvidence ev,KtValue state,const KtClause *clauses) {
    if (c->next_generation==UINT64_MAX) kt_trap(c,KT_ERR_OVERFLOW,0,"prompt generation");
    *p=(KtPrompt){c->prompts,ev,label,c->next_generation++,state,1,clauses,NULL};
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
KtValue kt_prompt_take(KtCtx *c,KtPrompt *p) {
    if (!p->occupied) kt_trap(c,KT_ERR_INVALID,0,"empty state");
    p->occupied=0; return p->state_slot;
}
void kt_prompt_resume(KtCtx *c,KtPrompt *p,KtValue v,KtValue state,KtValue *out) {
    if (p->occupied) kt_trap(c,KT_ERR_INVALID,0,"occupied state");
    p->state_slot=state; p->occupied=1; *out=v; c->status=K_OK;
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
void kt_prompt_pop(KtCtx *c,KtPrompt *p) {
    if (c->prompts!=p) kt_trap(c,KT_ERR_INVALID,0,"prompt nesting");
    if (c->status==K_ABORT && c->abort.target==p)
        kt_trap(c,KT_ERR_INVALID,0,"popped pending abort target");
    while (p->tape) {
        KtTape *t=p->tape; p->tape=t->next;
        for (size_t i=0;i<t->n;i++) kt_value_drop(c,t->caps[i]);
        mem_free(c,t);
    }
    if (p->occupied) kt_value_drop(c,p->state_slot);
    c->prompts=p->parent;
}
