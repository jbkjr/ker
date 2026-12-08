#include "runtime_v2.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>

static const KtOrd ints={.h={.desc_id=KT_D_ORD},.kind=KT_KEY_INT},
                   floats={.h={.desc_id=KT_D_ORD},.kind=KT_KEY_FLOAT},
                   strings={.h={.desc_id=KT_D_ORD},.kind=KT_KEY_STRING},
                   bytes_ord={.h={.desc_id=KT_D_ORD},.kind=KT_KEY_BYTES};
_Static_assert(sizeof(KtDictEntry)==24,"compact Dict entry");
static void test_key(KtCtx *c) {
    kt_ctx_set_sip_key(c,UINT64_C(0x0706050403020100),UINT64_C(0x0f0e0d0c0b0a0908));
}
static double from_bits(uint64_t u) { double x; memcpy(&x,&u,8); return x; }
static uint64_t bits(double x) { uint64_t u; memcpy(&u,&x,8); return u; }
static void no_leaks(KtCtx *c) { assert(kt_stats(c).live_blocks==0); }
static uint64_t allocations(KtCtx *c) { return kt_stats(c).allocations; }
static KtHeader *reverse(KtCtx *c,KtHeader *p) {
    KtHeader *q=NULL;
    while (p) {
        KtCons *x=(KtCons *)p; int64_t v=x->head;
        KtHeader *tail=x->tail; kt_retain(c,tail);
        KtHeader *token=kt_drop_reuse(c,p);
        x=(KtCons *)kt_alloc_reuse(c,token,KT_D_CONS,0);
        x->head=v; x->tail=q; q=&x->h; p=tail;
    }
    return q;
}
static void rc_test(KtCtx *c) {
    KtHeader immortal={0}; atomic_init(&immortal.rc,0);
    kt_retain(c,&immortal); kt_drop(c,&immortal); kt_mark_shared(c,&immortal);
    assert(atomic_load(&immortal.rc)==0 && !kt_unique(&immortal));
    KtHeader *p=NULL;
    for (int i=0;i<100000;i++) p=&kt_cons(c,p,i)->h;
    assert(kt_stats(c).system_allocations<1000); /* batched slab pages */
    uint64_t before=allocations(c);
    p=reverse(c,p); assert(allocations(c)==before);
    KtHeader *q=p;
    for (int i=0;i<100000;i++,q=((KtCons *)q)->tail) assert(((KtCons *)q)->head==i);
    assert(!q);
    kt_retain(c,p); q=reverse(c,p);
    assert(((KtCons *)p)->head==0 && ((KtCons *)q)->head==99999);
    kt_drop(c,q);
    kt_mark_shared(c,p); assert(atomic_load(&p->rc)==-1);
    assert(atomic_load(&((KtCons *)p)->tail->rc)==-1);
    kt_retain(c,p); assert(atomic_load(&p->rc)==-2);
    assert(!kt_unique(p)); assert(!kt_drop_reuse(c,p));
    assert(atomic_load(&p->rc)==-1);
    kt_drop(c,p); no_leaks(c);
    puts("PASS RC/100k iterative drop, unique FBIP reversal, shared preservation");
}
static void storage_test(KtCtx *c) {
    uint64_t before=allocations(c), frees=kt_stats(c).frees;
    KtStorage *string=kt_storage_new(c,KT_DTYPE_STRING,"hello",5);
    assert(allocations(c)==before+1 && kt_stats(c).live_blocks==1);
    assert(string->flags&KT_STORAGE_INLINE);
    assert(string->data==(unsigned char *)string+64 && !memcmp(string->data,"hello",5));
    kt_drop(c,&string->h);
    assert(kt_stats(c).frees==frees+1); no_leaks(c);
    unsigned char b[]={0,1,255};
    before=allocations(c);
    KtStorage *bytes=kt_storage_new(c,KT_DTYPE_BYTES,b,sizeof b);
    assert(allocations(c)==before+1 && bytes->data==(unsigned char *)bytes+64);
    assert(!memcmp(bytes->data,b,sizeof b)); kt_drop(c,&bytes->h); no_leaks(c);
    /* A non-inline storage header must not free the external pointer and is NOT donatable without a lease. */
    KtStorage *external=kt_storage_new(c,KT_DTYPE_BYTES,NULL,0);
    external->flags=0; external->data=b; external->bytes=external->capacity=sizeof b;
    assert(!kt_storage_donatable(external));
    KtLease lease={0}; atomic_init(&lease.h.rc,1);
    lease.h.desc_id=KT_D_LEASE; lease.epoch=7; external->epoch=7;
    external->lease=&lease;
    lease.flags=KT_LEASE_EXCLUSIVE|KT_LEASE_IMMUTABLE;
    assert(!kt_storage_donatable(external));
    lease.flags=KT_LEASE_EXCLUSIVE;
    assert(kt_storage_donatable(external));
    external->lease=NULL;
    kt_drop(c,&external->h); assert(b[2]==255); no_leaks(c);
    /* Unaligned byte-backed F64 import must not UB under strict aliasing or alignment checks. */
    double a[]={1.5,2.5,3.5};
    unsigned char unaligned[sizeof a + 1];
    memcpy(unaligned + 1, a, sizeof a);
    before=allocations(c);
    KtStorage *s=kt_storage_new(c,KT_DTYPE_F64,unaligned+1,sizeof a);
    assert(allocations(c)==before+1 && s->data==(unsigned char *)s+64);
    size_t n=0; const double *p=kt_array_f64(s,&n);
    assert(n==3 && ((uintptr_t)p%64)==0 && ((uintptr_t)s%64)==0);
    assert((uintptr_t)(p+1)-(uintptr_t)p==8 && p[2]==3.5 && p==s->data);
    assert(kt_storage_donatable(s)); s->borrows=1; assert(!kt_storage_donatable(s)); s->borrows=0;
    int64_t dims[]={3},strides[]={-1};
    KtShape *shape=kt_shape_new(c,1,dims,strides);
    KtTensor *t=kt_tensor_new(c,s,shape,16);
    assert(t->byte_offset==16 && t->ndim==1);
    kt_drop(c,&t->h); no_leaks(c);
    puts("PASS one-allocation inline String/Bytes/F64, external data ownership, alignment and tensor");
}
typedef struct { int fd; pthread_mutex_t lock; int order[4],count; } TrapData;
typedef struct { TrapData *d; int id; } Observer;
static void observe(void *p) {
    Observer *o=p; TrapData *d=o->d;
    d->order[d->count++]=o->id;
    if (o->id==2) {
        assert(fcntl(d->fd,F_GETFD)>=0); /* FD still open */
        assert(pthread_mutex_trylock(&d->lock)==EBUSY);
    } else {
        assert(fcntl(d->fd,F_GETFD)==-1 && errno==EBADF);
        assert(!pthread_mutex_trylock(&d->lock));
        assert(!pthread_mutex_unlock(&d->lock));
    }
}
typedef struct { TrapData d; Observer first,last; } TrapFixture;
static void trap_entry(KtCtx *c,void *arg) {
    TrapFixture *f=arg; TrapData *d=&f->d;
    KtResource *a=kt_resource_reserve(c); kt_resource_arm(c,a,observe,&f->first);
    KtResource *b=kt_resource_reserve(c); d->fd=open("/dev/null",O_RDONLY);
    assert(d->fd>=0); kt_resource_arm_fd(c,b,d->fd);
    KtResource *l=kt_resource_reserve(c); assert(!pthread_mutex_lock(&d->lock));
    kt_resource_arm_lock(c,l,&d->lock);
    KtResource *z=kt_resource_reserve(c); kt_resource_arm(c,z,observe,&f->last);
    (void)kt_cons(c,NULL,42);
    kt_fail_after(c,0); (void)kt_cons(c,NULL,43);
    abort();
}
static void healthy(KtCtx *c,void *arg) { (void)arg; kt_drop(c,&kt_cons(c,NULL,1)->h); }
static void traps(KtCtx *healthy_ctx) {
    KtCtx *c=kt_ctx_new(); assert(c);
    test_key(c);
    assert(!memcmp(c->sip_key,healthy_ctx->sip_key,16));
    assert(!memcmp(c->rng,healthy_ctx->rng,sizeof c->rng));
    kt_rng_seed(c,0); kt_rng_seed(healthy_ctx,0);
    assert(kt_rng_next(c)==UINT64_C(0xe220a8397b1dcdaf));
    assert(kt_rng_next(healthy_ctx)==UINT64_C(0xe220a8397b1dcdaf));
    TrapFixture f={0}; f.first=(Observer){&f.d,1}; f.last=(Observer){&f.d,2};
    assert(!pthread_mutex_init(&f.d.lock,NULL));
    assert(kt_ctx_run(c,trap_entry,&f)==K_TRAP);
    assert(f.d.count==2 && f.d.order[0]==2 && f.d.order[1]==1);
    assert(kt_ctx_poisoned(c) && !kt_ctx_poisoned(healthy_ctx)); no_leaks(c);
    uint32_t code,span; const char *message=NULL;
    assert(kt_ctx_error(c,&code,&span,&message) && code==KT_ERR_OOM && span==0);
    assert(message && !strcmp(message,"allocation failure"));
    assert(kt_ctx_error(c,NULL,NULL,NULL));
    message=NULL; assert(kt_ctx_error(c,NULL,NULL,&message) && !strcmp(message,"allocation failure"));
    assert(!kt_ctx_error(healthy_ctx,&code,&span,&message) && !code && !span && !message);
    assert(kt_ctx_run(c,healthy,NULL)==K_TRAP);
    assert(kt_ctx_run(healthy_ctx,healthy,NULL)==K_OK); no_leaks(healthy_ctx);
    assert(!pthread_mutex_destroy(&f.d.lock)); kt_ctx_free(c);
    puts("PASS context isolation, OOM trap, real FD/lock LIFO cleanup and poison");
}
static int custom_cmp(KtValue a,KtValue b,const void *data) {
    (void)data; int64_t x=a.u.i/10,y=b.u.i/10; return (x>y)-(x<y);
}
static const KtOrd custom={.h={.desc_id=KT_D_ORD},.kind=KT_KEY_GENERIC,.cmp=custom_cmp};
static void dict_test(KtCtx *c) {
    KtDict *d=kt_dict_new(c,&floats,KT_FLOAT,KT_INT);
    double nan1=from_bits(UINT64_C(0x7ff8000000000001)),nan2=from_bits(UINT64_C(0xfff8000000000002));
    d=kt_dict_put(c,d,kt_float(0.0),kt_int(1));
    d=kt_dict_put(c,d,kt_float(nan1),kt_int(2));
    d=kt_dict_put(c,d,kt_float(1.0),kt_int(3));
    d=kt_dict_put(c,d,kt_float(2.0),kt_int(4));
    uint64_t before=allocations(c);
    d=kt_dict_put(c,d,kt_float(-0.0),kt_int(10));
    d=kt_dict_put(c,d,kt_float(nan2),kt_int(20));
    assert(allocations(c)==before && kt_dict_size(d)==4);
    KtValue k,v; size_t i=0;
    assert(kt_dict_next(d,&i,&k,&v) && bits(k.u.f)==0 && v.u.i==10);
    assert(kt_dict_next(d,&i,&k,&v) && bits(k.u.f)==bits(nan1) && v.u.i==20);
    d=kt_dict_put(c,d,kt_float(3.0),kt_int(5));
    d=kt_dict_put(c,d,kt_float(4.0),kt_int(6)); /* 6/8 hash occupancy */
    before=allocations(c); d=kt_dict_put(c,d,kt_float(4.0),kt_int(6));
    assert(allocations(c)==before);
    KtDict *snap=d; kt_retain(c,(KtHeader *)snap);
    d=kt_dict_remove(c,d,kt_float(-0.0));
    d=kt_dict_put(c,d,kt_float(-0.0),kt_int(10));
    assert(!kt_dict_eq(c,d,snap,NULL,NULL));
    assert(kt_dict_cmp(c,d,snap,NULL,NULL)!=0);
    assert(kt_dict_same_bindings(c,d,snap,NULL,NULL));
    assert(kt_dict_eq(c,snap,snap,NULL,NULL) && kt_dict_cmp(c,snap,snap,NULL,NULL)==0);
    i=0; unsigned count=0;
    while (kt_dict_next(d,&i,&k,&v)) ++count;
    assert(count==6 && bits(k.u.f)==(1ULL<<63));
    i=0; assert(kt_dict_next(snap,&i,&k,&v) && bits(k.u.f)==0);
    kt_drop(c,(KtHeader *)d); kt_drop(c,(KtHeader *)snap);
    d=kt_dict_new(c,&ints,KT_INT,KT_INT);
    for (int j=0;j<50000;j++) d=kt_dict_put(c,d,kt_int(j),kt_int(j+1));
    for (int j=0;j<50000;j++) assert(kt_dict_get(c,d,kt_int(j),&v) && v.u.i==j+1);
    for (int j=0;j<50000;j+=2) d=kt_dict_remove(c,d,kt_int(j));
    for (int j=0;j<50000;j+=2) d=kt_dict_put(c,d,kt_int(j),kt_int(-j));
    i=0; for (int j=1;j<50000;j+=2) assert(kt_dict_next(d,&i,&k,&v) && k.u.i==j);
    for (int j=0;j<50000;j+=2) assert(kt_dict_next(d,&i,&k,&v) && k.u.i==j && v.u.i==-j);
    assert(!kt_dict_next(d,&i,&k,&v)); kt_drop(c,(KtHeader *)d);
    d=kt_dict_new(c,&custom,KT_INT,KT_INT);
    for (int j=99;j>=0;j--) d=kt_dict_put(c,d,kt_int(j),kt_int(j));
    assert(kt_dict_size(d)==10 && kt_dict_get(c,d,kt_int(55),&v) && v.u.i==50);
    i=0; for (int j=99;j>=9;j-=10) assert(kt_dict_next(d,&i,&k,&v) && k.u.i==j);
    kt_drop(c,(KtHeader *)d); no_leaks(c);
    puts("PASS Dict canonical keys, insertion order, 0-alloc overwrite, COW/Eq, 50k, custom Ord");
}
static uint64_t collision(const uint64_t key[2],KtValue v,const void *p) {
    (void)v; (void)p; return kt_siphash13(key,"collision",9);
}
static int exact_cmp(KtValue a,KtValue b,const void *p) {
    (void)p; return (a.u.i>b.u.i)-(a.u.i<b.u.i);
}
static void collision_refs(KtCtx *c) {
    const KtOrd ord={.h={.desc_id=KT_D_ORD},.kind=KT_KEY_GENERIC,.cmp=exact_cmp,.hash=collision};
    KtDict *d=kt_dict_new(c,&ord,KT_INT,KT_REF);
    for (int i=0;i<1000;i++) d=kt_dict_put(c,d,kt_int(i),kt_ref(&kt_cons(c,NULL,i)->h));
    KtDict *s=d; kt_retain(c,(KtHeader *)s);
    for (int i=0;i<1000;i+=2) d=kt_dict_remove(c,d,kt_int(i));
    for (int i=0;i<1000;i+=2) d=kt_dict_put(c,d,kt_int(i),kt_ref(&kt_cons(c,NULL,-i)->h));
    KtValue v;
    for (int i=0;i<1000;i++) {
        assert(kt_dict_get(c,d,kt_int(i),&v)&&((KtCons *)v.u.p)->head==(i%2?i:-i));
        assert(kt_dict_get(c,s,kt_int(i),&v)&&((KtCons *)v.u.p)->head==i);
    }
    kt_drop(c,(KtHeader *)s); kt_drop(c,(KtHeader *)d); no_leaks(c);
    KtSortedDict *tree=kt_sorted_new(c,&ints);
    for (int i=0;i<5000;i++) tree=kt_sorted_put(c,tree,kt_int(i),kt_ref(&kt_cons(c,NULL,i)->h));
    KtSortedDict *saved=tree; kt_retain(c,(KtHeader *)saved);
    for (int i=0;i<5000;i+=2) tree=kt_sorted_remove(c,tree,kt_int(i));
    for (int i=1;i<5000;i+=2) tree=kt_sorted_put(c,tree,kt_int(i),kt_ref(&kt_cons(c,NULL,-i)->h));
    for (int i=0;i<5000;i++) {
        assert(kt_sorted_get(saved,kt_int(i),&v)&&((KtCons*)v.u.p)->head==i);
        if (i%2) assert(kt_sorted_get(tree,kt_int(i),&v)&&((KtCons*)v.u.p)->head==-i);
        else assert(!kt_sorted_get(tree,kt_int(i),NULL));
    }
    kt_drop(c,(KtHeader *)tree); kt_drop(c,(KtHeader *)saved); no_leaks(c);
    puts("PASS forced hash collisions, tombstone probing and ref-valued Dict/SortedDict snapshot ownership");
}
static int captured_cmp(KtValue a,KtValue b,const void *data) {
    const KtCons *p=data;
    assert(p->head==42);
    return exact_cmp(a,b,NULL);
}
static void raw_ref_dict_test(KtCtx *c) {
    KtDict *d=kt_dict_new(c,&strings,KT_REF,KT_REF);
    KtStorage *first=kt_storage_new(c,KT_DTYPE_STRING,"first",5);
    KtCons *val=kt_cons(c,NULL,1);
    d=kt_dict_put(c,d,kt_ref(&first->h),kt_ref(&val->h));
    KtDict *saved=d; kt_retain(c,(KtHeader *)saved);
    KtStorage *equal=kt_storage_new(c,KT_DTYPE_STRING,"first",5);
    KtCons *replacement=kt_cons(c,NULL,2);
    d=kt_dict_put(c,d,kt_ref(&equal->h),kt_ref(&replacement->h));
    for (unsigned i=0;i<32;i++) {
        char key[8]; int n=snprintf(key,sizeof key,"k%u",i);
        d=kt_dict_put(c,d,kt_ref(&kt_storage_new(c,KT_DTYPE_STRING,key,(size_t)n)->h),
                      kt_ref(&kt_cons(c,NULL,i)->h));
    }
    KtValue k,v; size_t pos=0;
    assert(kt_dict_next(d,&pos,&k,&v) && k.tag==KT_REF && k.u.p==&first->h &&
           v.tag==KT_REF && v.u.p==&replacement->h);
    assert(kt_dict_get(c,saved,k,&v) && v.u.p==&val->h);
    assert(kt_dict_get(c,d,k,&v) && v.u.p==&replacement->h);
    d=kt_dict_remove(c,d,k); /* borrowed key; snapshot still holds original */
    assert(!kt_dict_get(c,d,k,NULL) && kt_dict_get(c,saved,k,&v));
    kt_drop(c,(KtHeader *)d); kt_drop(c,(KtHeader *)saved); no_leaks(c);
    puts("PASS compact Dict ref key/value identity across overwrite, growth, snapshot and deletion");
}
static void ord_test(KtCtx *c) {
    assert(atomic_load(&ints.h.rc)==0);
    KtDict *d=kt_dict_new(c,&ints,KT_INT,KT_UNIT);
    d=kt_dict_put(c,d,kt_int(INT64_MIN),kt_unit());
    KtValue v;
    assert(kt_dict_get(c,d,kt_int(INT64_MIN),&v) && v.tag==KT_UNIT);
    kt_mark_shared(c,(KtHeader *)d);
    kt_drop(c,(KtHeader *)d);
    assert(atomic_load(&ints.h.rc)==0); no_leaks(c);
    KtCons *capture=kt_cons(c,NULL,42);
    KtOrd *ord=kt_ord_new(c,KT_KEY_GENERIC,captured_cmp,collision,capture,&capture->h);
    assert(atomic_load(&ord->h.rc)==1 && atomic_load(&capture->h.rc)==2);
    kt_drop(c,&capture->h);
    d=kt_dict_new(c,ord,KT_INT,KT_FLOAT);
    KtSortedDict *tree=kt_sorted_new(c,ord);
    assert(atomic_load(&ord->h.rc)==3);
    kt_drop(c,&ord->h); /* only the maps own the evidence now */
    double nan=from_bits(UINT64_C(0x7ff800000000002a));
    d=kt_dict_put(c,d,kt_int(10),kt_float(nan));
    tree=kt_sorted_put(c,tree,kt_int(10),kt_int(100));
    KtDict *saved=d; kt_retain(c,(KtHeader *)saved);
    KtSortedDict *saved_tree=tree; kt_retain(c,(KtHeader *)saved_tree);
    d=kt_dict_put(c,d,kt_int(20),kt_float(-0.0));
    tree=kt_sorted_put(c,tree,kt_int(20),kt_int(200));
    assert(atomic_load(&ord->h.rc)==4);
    assert(kt_dict_get(c,d,kt_int(10),&v) && v.tag==KT_FLOAT && bits(v.u.f)==bits(nan));
    assert(kt_dict_get(c,d,kt_int(20),&v) && bits(v.u.f)==(UINT64_C(1)<<63));
    assert(!kt_dict_get(c,saved,kt_int(20),NULL));
    assert(kt_sorted_get(saved_tree,kt_int(10),&v) && v.u.i==100);
    kt_drop(c,(KtHeader *)saved);
    kt_drop(c,(KtHeader *)saved_tree);
    assert(atomic_load(&ord->h.rc)==2);
    kt_mark_shared(c,(KtHeader *)d);
    assert(atomic_load(&ord->h.rc)==-2 && atomic_load(&capture->h.rc)==-1);
    kt_drop(c,(KtHeader *)d);
    assert(atomic_load(&ord->h.rc)==-1);
    assert(kt_sorted_get(tree,kt_int(20),&v) && v.u.i==200);
    kt_drop(c,(KtHeader *)tree); no_leaks(c);
    puts("PASS immortal/heap Ord with owned capture, Dict/SortedDict COW and shared graph lifetime");
}
static void verify_ints(const KtSortedDict *d,int step,int offset,int n) {
    KtSortedIter it; kt_sorted_iter(d,&it);
    KtValue k,v;
    for (int i=0;i<n;i++) {
        assert(kt_sorted_next(&it,&k,&v));
        assert(k.u.i==offset+i*step);
    }
    assert(!kt_sorted_next(&it,&k,&v));
}
static void sorted_int_test(KtCtx *c) {
    KtSortedDict *d=kt_sorted_new(c,&ints);
    /* coprime permutation, then mixed delete orders */
    for (int i=0;i<50000;i++) { int k=(i*UINT64_C(7919))%50000; d=kt_sorted_put(c,d,kt_int(k),kt_int(k)); }
    assert(kt_sorted_size(d)==50000); verify_ints(d,1,0,50000);
    KtValue k,v; assert(kt_sorted_min(d,&k,&v)&&k.u.i==0);
    assert(kt_sorted_max(d,&k,&v)&&k.u.i==49999);
    for (int i=0;i<50000;i++) assert(kt_sorted_get(d,kt_int(i),&v) && v.u.i==i);
    uint64_t before=allocations(c); d=kt_sorted_put(c,d,kt_int(100),kt_int(99));
    assert(allocations(c)==before);
    KtSortedDict *saved=d; kt_retain(c,(KtHeader *)saved);
    uint64_t copies=kt_stats(c).node_copies;
    d=kt_sorted_put(c,d,kt_int(0),kt_int(-1)); assert(kt_stats(c).node_copies>copies);
    copies=kt_stats(c).node_copies; before=allocations(c);
    d=kt_sorted_put(c,d,kt_int(1),kt_int(-2));
    assert(kt_stats(c).node_copies==copies && allocations(c)==before);
    assert(kt_sorted_get(saved,kt_int(0),&v)&&v.u.i==0);
    assert(kt_sorted_get(saved,kt_int(1),&v)&&v.u.i==1);
    assert(kt_sorted_get(d,kt_int(1),&v)&&v.u.i==-2);
    KtSortedIter it; kt_sorted_range(d,kt_int(123),kt_int(321),&it);
    for (int j=123;j<321;j++) assert(kt_sorted_next(&it,&k,&v)&&k.u.i==j);
    assert(!kt_sorted_next(&it,&k,&v));
    for (int i=0;i<50000;i+=2) d=kt_sorted_remove(c,d,kt_int(i));
    verify_ints(d,2,1,25000); verify_ints(saved,1,0,50000);
    kt_drop(c,(KtHeader *)saved);
    for (int i=49999;i>=1;i-=2) d=kt_sorted_remove(c,d,kt_int(i));
    assert(!kt_sorted_size(d) && !kt_sorted_min(d,&k,&v) && !kt_sorted_max(d,&k,&v));
    kt_drop(c,(KtHeader *)d); no_leaks(c);
    puts("PASS SortedDict Int: 50k shuffled insert/delete, snapshots, same-leaf zero copies, range/min/max");
}
static void edge_keys(KtCtx *c) {
    KtSortedDict *d=kt_sorted_new(c,&ints);
    int64_t ns[]={INT64_MIN,-100,-1,0,INT64_MAX};
    for (size_t i=5;i--;) d=kt_sorted_put(c,d,kt_int(ns[i]),kt_int(i));
    KtSortedIter it; kt_sorted_iter(d,&it); KtValue k,v;
    for (size_t i=0;i<5;i++) assert(kt_sorted_next(&it,&k,&v)&&k.u.i==ns[i]);
    kt_drop(c,(KtHeader *)d);
    d=kt_sorted_new(c,&bytes_ord);
    unsigned char b[10]={'a',0,0,0,0,0,0,0,0,1};
    for (size_t i=10;i--;) {
        KtStorage *st=kt_storage_new(c,KT_DTYPE_BYTES,b,i+1);
        d=kt_sorted_put(c,d,kt_ref(&st->h),kt_int(i+1));
    }
    kt_sorted_iter(d,&it);
    for (size_t i=1;i<=10;i++) assert(kt_sorted_next(&it,&k,&v)&&v.u.i==(int64_t)i);
    assert(!kt_sorted_next(&it,&k,&v));
    kt_drop(c,(KtHeader *)d); no_leaks(c);
    puts("PASS signed integer extremes and zero-padded byte-head tie/length resolution");
}
static void sorted_float_test(KtCtx *c) {
    KtSortedDict *d=kt_sorted_new(c,&floats);
    double nan1=from_bits(UINT64_C(0x7ff8000000000001)),nan2=from_bits(UINT64_C(0xfff8000000000002));
    d=kt_sorted_put(c,d,kt_float(nan1),kt_int(1));
    d=kt_sorted_put(c,d,kt_float(0.0),kt_int(2));
    d=kt_sorted_put(c,d,kt_float(INFINITY),kt_int(3));
    d=kt_sorted_put(c,d,kt_float(-INFINITY),kt_int(4));
    uint64_t n=allocations(c);
    d=kt_sorted_put(c,d,kt_float(nan2),kt_int(5));
    d=kt_sorted_put(c,d,kt_float(-0.0),kt_int(6));
    assert(allocations(c)==n && kt_sorted_size(d)==4);
    KtSortedIter it; kt_sorted_iter(d,&it); KtValue k,v;
    assert(kt_sorted_next(&it,&k,&v)&&k.u.f==-INFINITY);
    assert(kt_sorted_next(&it,&k,&v)&&bits(k.u.f)==0&&v.u.i==6);
    assert(kt_sorted_next(&it,&k,&v)&&k.u.f==INFINITY);
    assert(kt_sorted_next(&it,&k,&v)&&bits(k.u.f)==bits(nan1)&&v.u.i==5);
    assert(!kt_sorted_next(&it,&k,&v));
    kt_drop(c,(KtHeader *)d); no_leaks(c);
    puts("PASS SortedDict Float: NaN last, original zero and NaN representatives, zero allocation overwrite");
}
static KtValue string_key(KtCtx *c,int i,int kind) {
    unsigned char b[132]; memset(b,'x',128);
    b[128]=0; b[129]=(unsigned char)(i/100); b[130]=(unsigned char)(i%100); b[131]=0;
    return kt_ref(&kt_storage_new(c,kind,b,sizeof b)->h);
}
static void sorted_strings(KtCtx *c,const KtOrd *ord,int kind) {
    KtSortedDict *d=kt_sorted_new(c,ord);
    for (int i=999;i>=0;i--) d=kt_sorted_put(c,d,string_key(c,i,kind),kt_int(i));
    KtSortedDict *s=d; kt_retain(c,(KtHeader *)s);
    for (int i=0;i<1000;i+=3) {
        KtValue key=string_key(c,i,kind); d=kt_sorted_remove(c,d,key); kt_value_drop(c,key);
    }
    KtSortedIter it; KtValue k,v; kt_sorted_iter(d,&it);
    for (int i=0;i<1000;i++) if (i%3) {
        assert(kt_sorted_next(&it,&k,&v)&&v.u.i==i);
        KtStorage *p=(KtStorage *)k.u.p; unsigned char *b=p->data;
        assert(p->bytes==132 && b[128]==0 && b[129]==i/100 && b[130]==i%100 && b[131]==0);
    }
    assert(!kt_sorted_next(&it,&k,&v));
    assert(kt_sorted_size(s)==1000);
    KtValue key=string_key(c,41,kind); uint64_t n=allocations(c);
    /* snapshot may share leaf: first write makes local, next write costs zero */
    d=kt_sorted_put(c,d,key,kt_int(5)); key=string_key(c,41,kind); n=allocations(c);
    d=kt_sorted_put(c,d,key,kt_int(6)); assert(allocations(c)==n);
    key=string_key(c,41,kind);
    assert(kt_sorted_get(s,key,&v)&&v.u.i==41); kt_value_drop(c,key);
    kt_drop(c,(KtHeader *)d); kt_drop(c,(KtHeader *)s); no_leaks(c);
}
static void generic_test(KtCtx *c) {
    KtSortedDict *d=kt_sorted_new(c,&custom);
    for (int i=9999;i>=0;i--) d=kt_sorted_put(c,d,kt_int(i),kt_int(i));
    assert(kt_sorted_size(d)==1000);
    KtSortedIter it; kt_sorted_iter(d,&it); KtValue k,v;
    for (int j=9;j<10000;j+=10) assert(kt_sorted_next(&it,&k,&v)&&k.u.i==j&&v.u.i==j-9);
    for (int i=1;i<10000;i+=10) d=kt_sorted_remove(c,d,kt_int(i));
    assert(!kt_sorted_size(d)); kt_drop(c,(KtHeader *)d); no_leaks(c);
    puts("PASS SortedDict String/Bytes 128-byte prefixes/embedded NUL, COW and generic comparator");
}
static void *wrong_thread(void *arg) {
    KtCtx *c=arg; assert(kt_ctx_run(c,healthy,NULL)==K_TRAP); return NULL;
}
static void reentrant(KtCtx *c,void *arg) {
    (void)arg; assert(kt_ctx_run(c,healthy,NULL)==K_TRAP);
}
static void fail_tree(KtCtx *c,void *arg) {
    (void)arg;
    KtSortedDict *d=kt_sorted_new(c,&strings);
    for (int i=0;i<120;i++) d=kt_sorted_put(c,d,string_key(c,i,KT_DTYPE_STRING),kt_int(i));
    KtSortedDict *s=d; kt_retain(c,(KtHeader *)s);
    for (int i=0;i<120;i++) {
        KtValue k=string_key(c,i,KT_DTYPE_STRING);
        d=kt_sorted_remove(c,d,k); kt_value_drop(c,k);
    }
    kt_drop(c,(KtHeader *)s); kt_drop(c,(KtHeader *)d);
}
static void fail_dict(KtCtx *c,void *arg) {
    (void)arg;
    KtDict *d=kt_dict_new(c,&strings,KT_REF,KT_INT);
    for (int i=0;i<64;i++) d=kt_dict_put(c,d,string_key(c,i,KT_DTYPE_STRING),kt_int(i));
    KtDict *s=d; kt_retain(c,(KtHeader *)s);
    for (int i=0;i<64;i++) {
        KtValue k=string_key(c,i,KT_DTYPE_STRING);
        d=kt_dict_remove(c,d,k); kt_value_drop(c,k);
    }
    kt_drop(c,(KtHeader *)s); kt_drop(c,(KtHeader *)d);
}
static void exhaustive_faults(KtEntry f) {
    KtCtx *trial=kt_ctx_new(); assert(trial); test_key(trial);
    assert(kt_ctx_run(trial,f,NULL)==K_OK); no_leaks(trial);
    uint64_t n=allocations(trial); kt_ctx_free(trial);
    for (uint64_t i=0;i<n;i++) {
        KtCtx *c=kt_ctx_new(); assert(c); test_key(c); kt_fail_after(c,i);
        assert(kt_ctx_run(c,f,NULL)==K_TRAP && kt_ctx_poisoned(c));
        no_leaks(c); assert(c->error.code==KT_ERR_OOM); kt_ctx_free(c);
    }
    printf("  allocation failure positions exercised: %llu\n",(unsigned long long)n);
}
static void deterministic_test(void) {
    KtCtx *a=kt_ctx_new(),*b=kt_ctx_new();
    assert(a && b);
    test_key(a); test_key(b);
    assert(!memcmp(a->sip_key,b->sip_key,sizeof a->sip_key));
    assert(kt_siphash13(a->sip_key,NULL,0)==UINT64_C(0xabac0158050fc4dc));
    assert(kt_ctx_run(a,fail_dict,NULL)==K_OK && kt_ctx_run(b,fail_dict,NULL)==K_OK);
    KtStats x=kt_stats(a),y=kt_stats(b);
    assert(x.allocations==y.allocations && x.reuses==y.reuses && x.frees==y.frees &&
           x.node_copies==y.node_copies && x.system_allocations==y.system_allocations &&
           x.live_blocks==y.live_blocks);
    no_leaks(a); no_leaks(b); kt_ctx_free(a); kt_ctx_free(b);
    puts("PASS explicitly seeded deterministic SipHash and map allocation statistics");
}
static void reject_entry_test(KtCtx *c) {
    pthread_t t; assert(!pthread_create(&t,NULL,wrong_thread,c));
    assert(!pthread_join(t,NULL));
    assert(kt_ctx_run(c,reentrant,NULL)==K_OK && !kt_ctx_poisoned(c));
    exhaustive_faults(fail_tree); exhaustive_faults(fail_dict);
    puts("PASS wrong-thread/reentrant boundary rejection and exhaustive map allocation-failure cleanup");
}
static KtValue plus(KtCtx *c,KtValue x,KtValue *caps,size_t n) {
    (void)c; assert(n==1); return kt_int(x.u.i+caps[0].u.i);
}
static void tape_test(KtCtx *c) {
    KtPrompt p,q,r,s; kt_prompt_push(c,&p,1,NULL,kt_int(0),NULL);
    kt_prompt_push(c,&q,2,NULL,kt_unit(),NULL);
    kt_prompt_push(c,&r,1,NULL,kt_unit(),NULL);
    kt_prompt_push(c,&s,3,NULL,kt_unit(),NULL);
    assert(kt_prompt_find(c,1,0)==&r && kt_prompt_find(c,1,1)==&p);
    assert(!kt_prompt_find(c,1,2) && !kt_prompt_find(c,4,0));
    assert(kt_prompt_find(c,2,0)==&q && !kt_prompt_find(c,2,1));
    kt_prompt_pop(c,&s); kt_prompt_pop(c,&r); kt_prompt_pop(c,&q);
    assert(kt_prompt_find(c,1,0)==&p && !kt_prompt_find(c,1,1));
    KtValue state=kt_prompt_take(c,&p),out; assert(state.u.i==0);
    KtValue cap=kt_int(1);
    kt_tape_push(c,&p,plus,&cap,1); kt_prompt_resume(c,&p,kt_int(7),kt_int(1),&out);
    assert(out.u.i==7);
    kt_prompt_push(c,&q,2,NULL,kt_unit(),NULL);
    KtHeader *packet=&kt_cons(c,NULL,40)->h;
    kt_abort_set(c,&p,99,packet); assert(!kt_abort_claim(c,&q,NULL));
    kt_prompt_pop(c,&q); uint32_t op;
    assert(kt_abort_claim(c,&p,&op)==packet&&op==99); kt_drop(c,packet);
    assert(kt_tape_fold(c,&p,kt_int(40)).u.i==41);
    for (int i=0;i<1000000;i++) kt_tape_push(c,&p,plus,&cap,1);
    assert(kt_tape_fold(c,&p,kt_int(0)).u.i==1000000);
    kt_prompt_pop(c,&p); no_leaks(c);
    puts("PASS prompt interned label matching/skip depth, state, targeted abort and million-record tape");
}
static void orig_release(void *p) { *(int *)p += 10; }
static void bogus_release(void *p) { *(int *)p += 1000; }
static void double_arm_entry(KtCtx *c,void *arg) {
    int *hits=arg;
    KtResource *r=kt_resource_reserve(c);
    kt_resource_arm(c,r,orig_release,hits);
    kt_resource_arm(c,r,bogus_release,hits); /* must trap before overwriting release/arg */
}
static void pop_abort_entry(KtCtx *c,void *arg) {
    (void)arg;
    KtPrompt p; kt_prompt_push(c,&p,7,NULL,kt_unit(),NULL);
    KtHeader *pkt=&kt_cons(c,NULL,1)->h;
    kt_abort_set(c,&p,1,pkt);
    kt_prompt_pop(c,&p); /* must trap rather than leaving dangling abort target */
}
static void escape_abort_entry(KtCtx *c,void *arg) {
    KtPrompt *p=arg;
    kt_prompt_push(c,p,9,NULL,kt_unit(),NULL);
    KtHeader *pkt=&kt_cons(c,NULL,99)->h;
    kt_abort_set(c,p,5,pkt);
    /* intentionally leave status=K_ABORT; test discards cleanly afterwards */
}
typedef struct { int log[4], count; } FinState;
static void fin_inner(KtCtx *c,void *arg) {
    FinState *s=arg; s->log[s->count++]=1;
    kt_trap(c,KT_ERR_INVALID,11,"first finalizer trap");
}
static void fin_outer(KtCtx *c,void *arg) {
    FinState *s=arg; s->log[s->count++]=2;
    kt_trap(c,KT_ERR_OVERFLOW,22,"second finalizer trap");
}
static void fin_drain_entry(KtCtx *c,void *arg) {
    FinState *s=arg;
    assert(kt_finalizer_run(c,fin_inner,s)==K_TRAP);
    assert(kt_finalizer_run(c,fin_outer,s)==K_TRAP);
    kt_finalizer_finish(c);
    abort(); /* unreachable */
}
static int cons_cmp(KtValue a,KtValue b,const void *data) {
    (void)data;
    int64_t x=((const KtCons *)a.u.p)->head, y=((const KtCons *)b.u.p)->head;
    return (x>y)-(x<y);
}
static void missing_ref_cmp_entry(KtCtx *c,void *arg) {
    (void)arg;
    KtSortedDict *a=kt_sorted_new(c,&ints),*b=kt_sorted_new(c,&ints);
    a=kt_sorted_put(c,a,kt_int(1),kt_ref(&kt_cons(c,NULL,1)->h));
    b=kt_sorted_put(c,b,kt_int(1),kt_ref(&kt_cons(c,NULL,2)->h));
    (void)kt_sorted_cmp(c,a,b,NULL,NULL);
}
static void incompat_ord_entry(KtCtx *c,void *arg) {
    (void)arg;
    const KtOrd alt={.h={.desc_id=KT_D_ORD},.kind=KT_KEY_GENERIC,.cmp=exact_cmp,.hash=collision};
    KtDict *a=kt_dict_new(c,&custom,KT_INT,KT_INT);
    KtDict *b=kt_dict_new(c,&alt,KT_INT,KT_INT);
    (void)kt_dict_eq(c,a,b,NULL,NULL);
}
static void fin_prompt_inner(KtCtx *c,void *arg) {
    (void)arg;
    KtPrompt inner;
    kt_prompt_push(c,&inner,0xBEEF,NULL,kt_unit(),NULL);
    kt_trap(c,KT_ERR_INVALID,77,"inner prompt finalizer trap");
}
static void fin_prompt_outer_entry(KtCtx *c,void *arg) {
    int *saw_outer=(int *)arg;
    KtPrompt outer;
    kt_prompt_push(c,&outer,0xBEEF,NULL,kt_unit(),NULL);
    int32_t r=kt_finalizer_run(c,fin_prompt_inner,NULL);
    assert(r==K_TRAP);
    /* Sol F1: ctx->prompts must be restored to &outer (never dangling inner!). */
    assert(kt_prompt_find(c,0xBEEF,0)==&outer);
    *saw_outer=1;
    kt_prompt_pop(c,&outer);
    /* Return normally: kt_ctx_run flushes deferred trap cleanly! */
}
static void mem_limit_entry(KtCtx *c,void *arg) {
    (void)arg;
    KtHeader *h=NULL;
    for (int i=0;i<64;i++) h=&kt_cons(c,h,i)->h;
    kt_drop(c,h);
}
static void review_fixes_test(KtCtx *healthy_ctx) {
    /* 1. Double-arm drains original callback, never replacement */
    {
        KtCtx *c=kt_ctx_new(); assert(c);
        int hits=0;
        assert(kt_ctx_run(c,double_arm_entry,&hits)==K_TRAP && kt_ctx_poisoned(c));
        assert(hits==10); no_leaks(c); kt_ctx_free(c);
    }
    /* 2. Popping pending abort target traps cleanly */
    {
        KtCtx *c=kt_ctx_new(); assert(c);
        assert(kt_ctx_run(c,pop_abort_entry,NULL)==K_TRAP && kt_ctx_poisoned(c));
        no_leaks(c); kt_ctx_free(c);
    }
    /* 3. Unclaimed abort blocks re-entry until discarded, with zero leaks */
    {
        KtCtx *c=kt_ctx_new(); assert(c);
        KtPrompt p;
        assert(kt_ctx_run(c,escape_abort_entry,&p)==K_ABORT);
        assert(kt_ctx_run(c,healthy,NULL)==K_TRAP); /* rejected while status!=K_OK */
        kt_ctx_abort_discard(c);
        kt_prompt_pop(c,&p);
        assert(kt_ctx_run(c,healthy,NULL)==K_OK);
        no_leaks(c); kt_ctx_free(c);
    }
    /* 4. Finalizer drain runs outer language finalizer after inner trap and keeps first error */
    {
        KtCtx *c=kt_ctx_new(); assert(c);
        FinState s={0};
        assert(kt_ctx_run(c,fin_drain_entry,&s)==K_TRAP && kt_ctx_poisoned(c));
        assert(s.count==2 && s.log[0]==1 && s.log[1]==2);
        uint32_t code=0,span=0; const char *msg=NULL;
        assert(kt_ctx_error(c,&code,&span,&msg) && code==KT_ERR_INVALID && span==11 &&
               msg && !strcmp(msg,"first finalizer trap"));
        no_leaks(c); kt_ctx_free(c);
    }
    /* 5. Ref-valued SortedDict cmp requires explicit vcmp and is antisymmetric */
    {
        KtSortedDict *a=kt_sorted_new(healthy_ctx,&ints),*b=kt_sorted_new(healthy_ctx,&ints);
        a=kt_sorted_put(healthy_ctx,a,kt_int(1),kt_ref(&kt_cons(healthy_ctx,NULL,10)->h));
        b=kt_sorted_put(healthy_ctx,b,kt_int(1),kt_ref(&kt_cons(healthy_ctx,NULL,20)->h));
        assert(kt_sorted_cmp(healthy_ctx,a,b,cons_cmp,NULL)<0);
        assert(kt_sorted_cmp(healthy_ctx,b,a,cons_cmp,NULL)>0);
        assert(!kt_sorted_eq(healthy_ctx,a,b,cons_cmp,NULL));
        kt_drop(healthy_ctx,(KtHeader *)a); kt_drop(healthy_ctx,(KtHeader *)b);
        no_leaks(healthy_ctx);
        KtCtx *c=kt_ctx_new(); assert(c);
        assert(kt_ctx_run(c,missing_ref_cmp_entry,NULL)==K_TRAP && kt_ctx_poisoned(c));
        no_leaks(c); kt_ctx_free(c);
        KtCtx *c2=kt_ctx_new(); assert(c2);
        assert(kt_ctx_run(c2,incompat_ord_entry,NULL)==K_TRAP && kt_ctx_poisoned(c2));
        no_leaks(c2); kt_ctx_free(c2);
    }
    /* 6. Sol F1: trapping inner finalizer restores ctx->prompts & flushes at kt_ctx_run exit */
    {
        KtCtx *c=kt_ctx_new(); assert(c);
        int saw_outer=0;
        assert(kt_ctx_run(c,fin_prompt_outer_entry,&saw_outer)==K_TRAP && kt_ctx_poisoned(c));
        assert(saw_outer==1);
        uint32_t code=0,span=0; const char *msg=NULL;
        assert(kt_ctx_error(c,&code,&span,&msg) && code==KT_ERR_INVALID && span==77);
        no_leaks(c); kt_ctx_free(c);
    }
    /* 7. Council #1: per-KtCtx memory cap traps with KT_ERR_OOM and 0 leaks */
    {
        KtCtx *c=kt_ctx_new(); assert(c);
        kt_ctx_set_memory_limit(c,256);
        assert(kt_ctx_run(c,mem_limit_entry,NULL)==K_TRAP && kt_ctx_poisoned(c));
        uint32_t code=0; const char *msg=NULL;
        assert(kt_ctx_error(c,&code,NULL,&msg) && code==KT_ERR_OOM && msg && !strcmp(msg,"context memory limit"));
        no_leaks(c); kt_ctx_free(c);
    }
    /* 8. Sol F3: KtEvFrame Mask/Dup skip-depth lookup */
    {
        KtPrompt p1,p2;
        kt_prompt_push(healthy_ctx,&p1,0xAA,NULL,kt_unit(),NULL);
        kt_prompt_push(healthy_ctx,&p2,0xAA,NULL,kt_unit(),NULL);
        /* Normative innermost-out merge-walk: dup sits OUTSIDE mask (`dup { mask { perform } }`). */
        KtEvFrame mask1={NULL,0xAA,+1,0};
        KtEvFrame dup_outer={NULL,0xAA,-1,0};
        KtEvFrame mask_inner={&dup_outer,0xAA,+1,0};
        KtEvFrame other={&mask1,0xBB,+1,0};
        assert(kt_prompt_find_ev(healthy_ctx,NULL,0xAA)==&p2);
        assert(kt_prompt_find_ev(healthy_ctx,&mask1,0xAA)==&p1);
        assert(kt_prompt_find_ev(healthy_ctx,&other,0xAA)==&p1);
        assert(kt_prompt_find_ev(healthy_ctx,&mask_inner,0xAA)==&p2);
        /* Fable H1: mask pushed BEFORE inner prompt p3 must NOT skip p3! */
        KtEvFrame gen_mask;
        KtEvidence ev_m=kt_ev_push_mask(healthy_ctx,&gen_mask,NULL,0xAA,+1);
        KtPrompt p3;
        kt_prompt_push(healthy_ctx,&p3,0xAA,NULL,kt_unit(),NULL);
        assert(kt_prompt_find_ev(healthy_ctx,ev_m,0xAA)==&p3);
        kt_prompt_pop(healthy_ctx,&p3);
        assert(kt_prompt_find_ev(healthy_ctx,ev_m,0xAA)==&p1);
        kt_prompt_pop(healthy_ctx,&p2);
        kt_prompt_pop(healthy_ctx,&p1);
        no_leaks(healthy_ctx);
    }
    puts("PASS Astra+Sol review fixes & isolate memory cap");
}
int main(void) {
    KtCtx *c=kt_ctx_new(); assert(c);
    uint64_t key[]={UINT64_C(0x0706050403020100),UINT64_C(0x0f0e0d0c0b0a0908)};
    assert(kt_siphash13(key,NULL,0)==UINT64_C(0xabac0158050fc4dc));
    test_key(c); rc_test(c); storage_test(c); traps(c); dict_test(c); collision_refs(c); raw_ref_dict_test(c); ord_test(c); sorted_int_test(c);
    edge_keys(c); sorted_float_test(c); sorted_strings(c,&strings,KT_DTYPE_STRING);
    sorted_strings(c,&bytes_ord,KT_DTYPE_BYTES); generic_test(c); deterministic_test(); reject_entry_test(c); tape_test(c);
    review_fixes_test(c);
    kt_ctx_free(c);
    puts("ALL RUNTIME V2 TESTS PASSED");
    return 0;
}
