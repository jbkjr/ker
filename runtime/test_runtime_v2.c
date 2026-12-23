#if defined(__APPLE__)
# ifndef _DARWIN_C_SOURCE
#  define _DARWIN_C_SOURCE 1
# endif
#else
/* Linux glibc under -std=c11 hides POSIX/XSI declarations (realpath,
 * lstat, readlink, symlink) unless a feature-test macro asks for them. */
# ifndef _POSIX_C_SOURCE
#  define _POSIX_C_SOURCE 200809L
# endif
# ifndef _XOPEN_SOURCE
#  define _XOPEN_SOURCE 700
# endif
#endif
#include "runtime_v2.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <sys/stat.h>
#include <locale.h>
#include <pthread.h>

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
/* Refused while the owner keeps entering and leaving c: the refusal must
 * not read c's state (a data race under -fsanitize=thread). */
static void *wrong_thread_loop(void *arg) {
    KtCtx *c=arg;
    for (int i=0;i<2000;i++) assert(kt_ctx_run(c,healthy,NULL)==K_TRAP);
    return NULL;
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
    kt_ctx_set_stack_margins(c,(size_t)2<<20,(size_t)512<<10);
    assert(!pthread_create(&t,NULL,wrong_thread_loop,c));
    for (int i=0;i<2000;i++) assert(kt_ctx_run(c,healthy,NULL)==K_OK);
    assert(!pthread_join(t,NULL));
    kt_ctx_set_stack_margins(c,0,0);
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
    (void)kt_finalizer_run(c,fin_inner,s); /* a trap is fatal: never returns */
    (void)kt_finalizer_run(c,fin_outer,s);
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
    *saw_outer=1;
    (void)kt_finalizer_run(c,fin_prompt_inner,NULL);
    *saw_outer=2; /* unreachable: the trap returns to the kt_ctx_run boundary */
    kt_prompt_pop(c,&outer);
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
    /* 4. A trap inside a finalizer is fatal: no outer finalizer runs, first error kept */
    {
        KtCtx *c=kt_ctx_new(); assert(c);
        FinState s={0};
        assert(kt_ctx_run(c,fin_drain_entry,&s)==K_TRAP && kt_ctx_poisoned(c));
        assert(s.count==1 && s.log[0]==1);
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
    /* 6. A trapping inner finalizer clears the prompt stack and returns to kt_ctx_run */
    {
        KtCtx *c=kt_ctx_new(); assert(c);
        int saw_outer=0;
        assert(kt_ctx_run(c,fin_prompt_outer_entry,&saw_outer)==K_TRAP && kt_ctx_poisoned(c));
        assert(saw_outer==1 && c->prompts==NULL);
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
    /* 8. KtEvFrame Mask/Reindex skip-depth lookup */
    {
        KtPrompt p1,p2;
        kt_prompt_push(healthy_ctx,&p1,0xAA,NULL,kt_unit(),NULL);
        kt_prompt_push(healthy_ctx,&p2,0xAA,NULL,kt_unit(),NULL);
        /* Normative innermost-out merge-walk: a contraction sits OUTSIDE mask. */
        KtEvFrame mask1={.parent=NULL,.label_key=0xAA,.delta=+1,.below_gen=0,.behind=0};
        static const uint32_t contract[]={0};
        KtEvFrame con_outer={.parent=NULL,.label_key=0xAA,.delta=KT_EV_REINDEX,.map_len=1,.map=contract};
        KtEvFrame mask_inner={.parent=&con_outer,.label_key=0xAA,.delta=+1,.below_gen=0,.behind=0};
        KtEvFrame other={.parent=&mask1,.label_key=0xBB,.delta=+1,.below_gen=0,.behind=0};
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
    /* 9. Fable rc3 B1: MaskBehind[L, k] lifts only a lookup already >= k
     * skips deep (an L from the callee's tail), composes with Reindex and
     * Barrier frames, and behind = 0 is a plain Mask. */
    {
        KtPrompt p1,p2,p3,p4; /* p4 innermost */
        kt_prompt_push(healthy_ctx,&p1,0xAA,NULL,kt_unit(),NULL);
        kt_prompt_push(healthy_ctx,&p2,0xAA,NULL,kt_unit(),NULL);
        kt_prompt_push(healthy_ctx,&p3,0xAA,NULL,kt_unit(),NULL);
        kt_prompt_push(healthy_ctx,&p4,0xAA,NULL,kt_unit(),NULL);
        /* behind = 0 via the helper: identical to kt_ev_push_mask. */
        KtEvFrame b0, m0;
        KtEvidence ev_b0=kt_ev_push_mask_behind(healthy_ctx,&b0,NULL,0xAA,+1,0u);
        KtEvidence ev_m0=kt_ev_push_mask(healthy_ctx,&m0,NULL,0xAA,+1);
        assert(b0.behind==0 && m0.behind==0);
        assert(kt_prompt_find_ev(healthy_ctx,ev_b0,0xAA)==&p3);
        assert(kt_prompt_find_ev(healthy_ctx,ev_m0,0xAA)==&p3);
        /* behind = 1: the callee's own L (skip 0) is not lifted... */
        KtEvFrame mb1;
        KtEvidence ev_mb1=kt_ev_push_mask_behind(healthy_ctx,&mb1,NULL,0xAA,+1,1u);
        assert(mb1.behind==1);
        assert(kt_prompt_find_ev(healthy_ctx,ev_mb1,0xAA)==&p4);
        assert(kt_evidence_skip(ev_mb1,0xAA)==0);
        /* ...a tail L (one inner mask: skip 1) is: 1 -> 2. */
        KtEvFrame t_mb1={.parent=NULL,.label_key=0xAA,.delta=+1,.below_gen=0,.behind=1};
        KtEvFrame t_m0={.parent=&t_mb1,.label_key=0xAA,.delta=+1,.below_gen=0,.behind=0};
        assert(kt_prompt_find_ev(healthy_ctx,&t_m0,0xAA)==&p2);
        assert(kt_evidence_skip(&t_m0,0xAA)==2);
        /* behind = 2: skip 0 and 1 pass unchanged, skip 2 -> 3. */
        KtEvFrame t_mb2={.parent=NULL,.label_key=0xAA,.delta=+1,.below_gen=0,.behind=2};
        KtEvFrame t2_m0a={.parent=&t_mb2,.label_key=0xAA,.delta=+1,.below_gen=0,.behind=0};
        KtEvFrame t2_m0b={.parent=&t2_m0a,.label_key=0xAA,.delta=+1,.below_gen=0,.behind=0};
        assert(kt_prompt_find_ev(healthy_ctx,&t_mb2,0xAA)==&p4);
        assert(kt_prompt_find_ev(healthy_ctx,&t2_m0a,0xAA)==&p3);
        assert(kt_prompt_find_ev(healthy_ctx,&t2_m0b,0xAA)==&p1);
        /* Two nested MaskBehind[L, 1]: skip 0 -> 0 -> 0, skip 1 -> 2 -> 3. */
        KtEvFrame n_outer={.parent=NULL,.label_key=0xAA,.delta=+1,.below_gen=0,.behind=1};
        KtEvFrame n_inner={.parent=&n_outer,.label_key=0xAA,.delta=+1,.below_gen=0,.behind=1};
        KtEvFrame n_m0={.parent=&n_inner,.label_key=0xAA,.delta=+1,.below_gen=0,.behind=0};
        assert(kt_prompt_find_ev(healthy_ctx,&n_inner,0xAA)==&p4);
        assert(kt_prompt_find_ev(healthy_ctx,&n_m0,0xAA)==&p1);
        /* A contraction composes: 1 -> 0 -mb1-> 0; 2 -> 1 -mb1-> 2. */
        static const uint32_t contract[]={0};
        KtEvFrame d_mb1={.parent=NULL,.label_key=0xAA,.delta=+1,.below_gen=0,.behind=1};
        KtEvFrame d_con={.parent=&d_mb1,.label_key=0xAA,.delta=KT_EV_REINDEX,.map_len=1,.map=contract};
        KtEvFrame d_m0a={.parent=&d_con,.label_key=0xAA,.delta=+1,.below_gen=0,.behind=0};
        KtEvFrame d_m0b={.parent=&d_m0a,.label_key=0xAA,.delta=+1,.below_gen=0,.behind=0};
        assert(kt_prompt_find_ev(healthy_ctx,&d_m0a,0xAA)==&p4);
        assert(kt_prompt_find_ev(healthy_ctx,&d_m0b,0xAA)==&p2);
        /* Another label's frames are ignored. */
        KtEvFrame o_mb0={.parent=NULL,.label_key=0xBB,.delta=+1,.below_gen=0,.behind=0};
        KtEvFrame o_m0={.parent=&o_mb0,.label_key=0xAA,.delta=+1,.below_gen=0,.behind=0};
        assert(kt_prompt_find_ev(healthy_ctx,&o_m0,0xAA)==&p3);
        /* Barrier (a clause of p3's handler: hides p4) under MaskBehind[L, 1]. */
        KtEvFrame bar;
        KtEvidence ev_bar=kt_ev_push_barrier(healthy_ctx,&bar,NULL,&p3);
        assert(bar.behind==0);
        KtEvFrame bb_mb1={.parent=(const KtEvFrame *)ev_bar,.label_key=0xAA,.delta=+1,.below_gen=0,.behind=1};
        KtEvFrame bb_m0={.parent=&bb_mb1,.label_key=0xAA,.delta=+1,.below_gen=0,.behind=0};
        assert(kt_prompt_find_ev(healthy_ctx,&bb_mb1,0xAA)==&p3); /* own L: nearest visible */
        assert(kt_prompt_find_ev(healthy_ctx,&bb_m0,0xAA)==&p1);  /* tail L: 1 -> 2, p4 hidden */
        kt_prompt_pop(healthy_ctx,&p4);
        kt_prompt_pop(healthy_ctx,&p3);
        kt_prompt_pop(healthy_ctx,&p2);
        kt_prompt_pop(healthy_ctx,&p1);
        no_leaks(healthy_ctx);
    }
    puts("PASS Astra+Sol review fixes & isolate memory cap");
}

/* ---- Wave 2b-2A Tests --------------------------------------------------- */

static void assert_str_eq_c(const KtStorage *s, const char *expected) {
    assert(s && s->dtype == KT_DTYPE_STRING);
    size_t n = strlen(expected);
    assert(s->bytes == n);
    assert(((const char *)s->data)[n] == '\0');
    assert(memcmp(s->data, expected, n) == 0);
}

typedef struct { uint32_t expected_code; void (*fn)(KtCtx *); } TrapCase;
static void trap_case_entry(KtCtx *c, void *arg) {
    TrapCase *tc = (TrapCase *)arg;
    tc->fn(c);
}
static void expect_trap(void (*fn)(KtCtx *), uint32_t expected_code) {
    KtCtx *c = kt_ctx_new(); assert(c);
    TrapCase tc = { expected_code, fn };
    assert(kt_ctx_run(c, trap_case_entry, &tc) == K_TRAP);
    assert(kt_ctx_poisoned(c));
    uint32_t code = 0;
    assert(kt_ctx_error(c, &code, NULL, NULL) && code == expected_code);
    assert(kt_stats(c).live_blocks == 0 && kt_stats(c).live_bytes == 0);
    kt_ctx_free(c);
}

/* 1. Stats, error codes, and per-KtCtx globals isolation */
static void trap_uninit_global(KtCtx *c) {
    kt_ctx_init_globals(c, 3);
    (void)kt_ctx_get_global(c, 1);
}
static void trap_oob_global(KtCtx *c) {
    kt_ctx_init_globals(c, 2);
    (void)kt_ctx_get_global(c, 2);
}
static void trap_after_globals(KtCtx *c) {
    kt_ctx_init_globals(c, 2);
    kt_ctx_set_global(c, 0, kt_ref(&kt_str_new(c, "secret", 6)->h));
    kt_trap(c, KT_ERR_EXPLICIT, 5, "explicit");
}
static void stats_and_globals_test(void) {
    /* Verify error code ABI stability and additions */
    assert(KT_ERR_OOM == 1 && KT_ERR_OVERFLOW == 2 && KT_ERR_INVALID == 3 && KT_ERR_THREAD == 4);
    assert(KT_ERR_BOUNDS > KT_ERR_THREAD && KT_ERR_CONTRACT != KT_ERR_BOUNDS &&
           KT_ERR_DIVZERO != KT_ERR_CONTRACT && KT_ERR_KEY != KT_ERR_DIVZERO &&
           KT_ERR_IO != KT_ERR_KEY && KT_ERR_EXPLICIT != KT_ERR_IO &&
           KT_ERR_CONVERSION != KT_ERR_EXPLICIT && KT_ERR_STACK != KT_ERR_CONVERSION);

    /* Custom ADT descriptor + Cons ADT alloc/reuse/live_bytes tracking */
    KtCtx *c = kt_ctx_new(); assert(c);
    KtTypeDesc descs[KT_D_BUILTIN_COUNT + 1];
    memset(descs, 0, sizeof descs);
    descs[KT_D_BUILTIN_COUNT] = (KtTypeDesc){ sizeof(KtCons), _Alignof(KtCons), 1, KT_SCAN_FIXED };
    KtImage img = { descs, KT_D_BUILTIN_COUNT + 1 };
    kt_ctx_set_image(c, &img);

    KtCons *node = kt_cons(c, NULL, 7);
    assert(kt_stats(c).adt_allocs == 1 && kt_stats(c).live_bytes > 0);
    KtHeader *tok = kt_drop_reuse(c, &node->h);
    assert(tok != NULL);
    KtHeader *reused = kt_alloc_reuse(c, tok, KT_D_BUILTIN_COUNT, 1);
    ((KtCons *)reused)->tail = NULL;
    assert(kt_stats(c).adt_reuses == 1 && kt_stats(c).reuses == 1);
    KtHeader *custom_adt = kt_alloc(c, KT_D_BUILTIN_COUNT, 2);
    ((KtCons *)custom_adt)->tail = NULL;
    assert(kt_stats(c).adt_allocs == 2);
    KtStorage *st = kt_str_new(c, "not-adt", 7);
    assert(kt_stats(c).adt_allocs == 2); /* storage is not an ADT */
    kt_drop(c, &st->h);
    kt_drop(c, reused);
    kt_drop(c, custom_adt);
    assert(kt_stats(c).live_blocks == 0 && kt_stats(c).live_bytes == 0);

    /* bench_reset_stats & bench_report_stats (capture stdout via temp file) */
    kt_host_bench_reset_stats(c);
    assert(kt_stats(c).allocations == 0 && kt_stats(c).adt_allocs == 0 &&
           kt_stats(c).reuses == 0 && kt_stats(c).adt_reuses == 0 && kt_stats(c).frees == 0);
    KtCons *n1 = kt_cons(c, NULL, 1);
    KtStorage *lbl = kt_str_new(c, "my test/1", 9);
    int saved_out = dup(STDOUT_FILENO); assert(saved_out >= 0);
    char stats_path[] = "/tmp/ker_stats_test_XXXXXX";
    int cap_fd = mkstemp(stats_path); assert(cap_fd >= 0);
    fflush(stdout);
    assert(dup2(cap_fd, STDOUT_FILENO) >= 0);
    /* Disabled by default -> no output */
    kt_host_bench_report_stats(c, lbl);
    fflush(stdout);
    /* Enable -> exact STATS line */
    kt_ctx_set_stats_enabled(c, 1);
    kt_host_bench_report_stats(c, lbl);
    fflush(stdout);
    assert(dup2(saved_out, STDOUT_FILENO) >= 0);
    close(saved_out);
    char sbuf[512];
    assert(lseek(cap_fd, 0, SEEK_SET) == 0);
    ssize_t sn = read(cap_fd, sbuf, sizeof sbuf - 1); assert(sn > 0);
    sbuf[sn] = '\0';
    close(cap_fd);
    unlink(stats_path);
    assert(strstr(sbuf, "STATS label=my%20test%2F1 allocs=") == sbuf);
    assert(strstr(sbuf, " adt_allocs=1 ") != NULL);
    assert(strstr(sbuf, " reuses=0 adt_reuses=0 frees=0 live_bytes=") != NULL);
    assert(strstr(sbuf, " continuation_allocs=0 shared_cells=0 snapshot_bytes=0\n") != NULL);
    kt_drop(c, &lbl->h);
    kt_drop(c, &n1->h);
    assert(kt_stats(c).live_blocks == 0 && kt_stats(c).live_bytes == 0);
    kt_ctx_free(c);

    /* Two contexts with completely isolated globals */
    KtCtx *a = kt_ctx_new(), *b = kt_ctx_new(); assert(a && b);
    kt_ctx_init_globals(a, 3);
    kt_ctx_init_globals(b, 3);
    kt_ctx_set_global(a, 0, kt_ref(&kt_str_new(a, "ctx-A", 5)->h));
    kt_ctx_set_global(b, 0, kt_ref(&kt_str_new(b, "ctx-B", 5)->h));
    kt_ctx_set_global(a, 1, kt_unit());
    kt_ctx_set_global(b, 1, kt_int(99));
    KtValue ga0 = kt_ctx_get_global(a, 0), gb0 = kt_ctx_get_global(b, 0);
    assert_str_eq_c((const KtStorage *)ga0.u.p, "ctx-A");
    assert_str_eq_c((const KtStorage *)gb0.u.p, "ctx-B");
    assert(kt_ctx_get_global(a, 1).tag == KT_UNIT);
    assert(kt_ctx_get_global(b, 1).u.i == 99);
    kt_value_drop(a, ga0); kt_value_drop(b, gb0);
    /* Overwrite slot 0 drops old string cleanly */
    kt_ctx_set_global(a, 0, kt_int(7));
    assert(kt_ctx_get_global(a, 0).u.i == 7);
    assert(kt_stats(a).live_blocks == 0 && kt_stats(a).live_bytes == 0);
    kt_ctx_free(a);
    /* b is still intact after a is freed */
    gb0 = kt_ctx_get_global(b, 0);
    assert_str_eq_c((const KtStorage *)gb0.u.p, "ctx-B");
    kt_value_drop(b, gb0);
    kt_ctx_free(b);

    expect_trap(trap_uninit_global, KT_ERR_INVALID);
    expect_trap(trap_oob_global, KT_ERR_INVALID);
    expect_trap(trap_after_globals, KT_ERR_EXPLICIT);
    puts("PASS Wave 2b-2A stats (adt_allocs/reuses/live_bytes), STATS format & per-KtCtx globals");
}

/* 2. 1,000,000-node KtCons strictly iterative drop (no stack overflow) */
static void million_cons_drop_test(KtCtx *c) {
    KtHeader *p = NULL;
    for (int i = 0; i < 1000000; i++) p = &kt_cons(c, p, i)->h;
    assert(kt_stats(c).live_blocks == 1000000 && kt_stats(c).live_bytes > 0);
    kt_drop(c, p);
    assert(kt_stats(c).live_blocks == 0 && kt_stats(c).live_bytes == 0);
    puts("PASS 1,000,000-node KtCons iterative drop (0 stack overflow, 0 leaks)");
}

/* 3. Dynamic / COW / Unique-In-Place KtArray + nested grid[i][j] = v */
static void trap_array_oob_get(KtCtx *c) {
    double xs[] = {1.0, 2.0};
    KtStorage *a = kt_array_new_f64(c, xs, 2);
    (void)kt_array_get_f64(c, a, 2);
}
static void trap_array_oob_neg(KtCtx *c) {
    int64_t xs[] = {1, 2};
    KtStorage *a = kt_array_new_i64(c, xs, 2);
    (void)kt_array_get_i64(c, a, -1);
}
static void trap_array_dot_mismatch(KtCtx *c) {
    double x[] = {1.0, 2.0}, y[] = {3.0};
    KtStorage *a = kt_array_new_f64(c, x, 2), *b = kt_array_new_f64(c, y, 1);
    (void)kt_array_dot_f64(c, a, b);
}
static void trap_array_sum_i64_ovf(KtCtx *c) {
    int64_t x[] = {INT64_MAX, 1};
    KtStorage *a = kt_array_new_i64(c, x, 2);
    (void)kt_array_sum_i64(c, a);
}
static void trap_nested_take_oob(KtCtx *c) {
    double r0[] = {1.0, 2.0};
    KtStorage *row = kt_array_new_f64(c, r0, 2);
    KtValue v = kt_ref(&row->h);
    KtStorage *grid = kt_array_new_val(c, &v, 1);
    kt_drop(c, &row->h);
    grid = kt_array_ensure_unique_val(c, grid);
    KtValue taken = kt_array_take_slot_val(c, grid, 0);
    /* Inner OOB trap while grid[0] is kt_unit() must clean up with 0 double-free */
    (void)kt_array_set_f64(c, (KtStorage *)taken.u.p, 99, 5.0);
}
static void array_test(KtCtx *c) {
    /* F64 stride-8 64B-aligned zero-copy + unique 0-alloc overwrite + COW */
    double f_init[] = {1.0, 2.0, 3.0};
    KtStorage *fa = kt_array_new_f64(c, f_init, 3);
    size_t fn = 0;
    const double *fp = kt_array_f64(fa, &fn);
    assert(fn == 3 && ((uintptr_t)fp % 64) == 0 && (uintptr_t)(fp + 1) - (uintptr_t)fp == 8);
    uint64_t before = allocations(c);
    fa = kt_array_set_f64(c, fa, 1, 20.0);
    assert(allocations(c) == before && kt_array_get_f64(c, fa, 1) == 20.0);
    /* Borrowed prevents in-place mutation even when RC == 1 */
    fa->borrows = 1;
    KtStorage *fa_cow = kt_array_set_f64(c, fa, 1, 99.0);
    assert(fa_cow != fa && kt_array_get_f64(c, fa_cow, 1) == 99.0);
    kt_drop(c, &fa_cow->h);

    /* Shared COW snapshot */
    fa = kt_array_new_f64(c, f_init, 3);
    KtStorage *fsnap = fa; kt_retain(c, &fsnap->h);
    fa = kt_array_set_f64(c, fa, 0, 10.0);
    assert(kt_array_get_f64(c, fsnap, 0) == 1.0 && kt_array_get_f64(c, fa, 0) == 10.0);
    /* Now fa is unique -> scale in place with 0 allocations */
    before = allocations(c);
    fa = kt_array_scale_f64(c, fa, 2.0);
    assert(allocations(c) == before && kt_array_get_f64(c, fa, 0) == 20.0 && kt_array_get_f64(c, fa, 2) == 6.0);
    assert(kt_array_sum_f64(fa) == 30.0);
    assert(kt_array_dot_f64(c, fa, fsnap) == 20.0 * 1.0 + 4.0 * 2.0 + 6.0 * 3.0);
    kt_drop(c, &fsnap->h); kt_drop(c, &fa->h);

    /* Push amortized 2x doubling & 0-alloc in-place pushes */
    KtStorage *ia = kt_array_new_i64(c, NULL, 0);
    ia = kt_array_push_i64(c, ia, 10); /* allocates cap=4 */
    before = allocations(c);
    ia = kt_array_push_i64(c, ia, 20);
    ia = kt_array_push_i64(c, ia, 30);
    ia = kt_array_push_i64(c, ia, 40);
    assert(allocations(c) == before && kt_array_len(ia) == 4); /* 3 in-place 0-alloc pushes! */
    ia = kt_array_push_i64(c, ia, 50); /* grows to cap=8 */
    before = allocations(c);
    ia = kt_array_push_i64(c, ia, 60);
    ia = kt_array_push_i64(c, ia, 70);
    ia = kt_array_push_i64(c, ia, 80);
    assert(allocations(c) == before && kt_array_len(ia) == 8);
    assert(kt_array_sum_i64(c, ia) == 360);
    KtStorage *rng = kt_array_range(c, -2, 3);
    assert(kt_array_len(rng) == 5 && kt_array_get_i64(c, rng, 0) == -2 && kt_array_get_i64(c, rng, 4) == 2);
    ia = kt_array_concat_i64(c, ia, rng);
    assert(kt_array_len(ia) == 13 && kt_array_get_i64(c, ia, 8) == -2 && kt_array_get_i64(c, ia, 12) == 2);
    KtStorage *empty_rng = kt_array_range(c, 5, 5);
    assert(kt_array_len(empty_rng) == 0);
    kt_drop(c, &empty_rng->h); kt_drop(c, &rng->h); kt_drop(c, &ia->h);

    /* KT_DTYPE_VAL ownership, set/push/concat, zero-leak drop, mark_shared */
    KtStorage *s0 = kt_str_new(c, "alpha", 5);
    KtStorage *s1 = kt_str_new(c, "beta", 4);
    KtValue init_v[2] = { kt_ref(&s0->h), kt_ref(&s1->h) };
    KtStorage *va = kt_array_new_val(c, init_v, 2); /* retains s0, s1 */
    kt_drop(c, &s0->h); kt_drop(c, &s1->h);
    assert(kt_unique(&s0->h)); /* only va owns s0 now */
    before = allocations(c);
    KtStorage *s2 = kt_str_new(c, "gamma", 5);
    uint64_t after_s2 = allocations(c);
    va = kt_array_set_val(c, va, 0, kt_ref(&s2->h)); /* 0 extra allocs, drops alpha */
    assert(allocations(c) == after_s2);
    KtValue got = kt_array_get_val(c, va, 0);
    assert_str_eq_c((const KtStorage *)got.u.p, "gamma");
    kt_value_drop(c, got);
    va = kt_array_push_val(c, va, kt_ref(&kt_str_new(c, "delta", 5)->h));
    assert(kt_array_len(va) == 3);
    KtStorage *vb = kt_array_new_val(c, NULL, 0);
    vb = kt_array_push_val(c, vb, kt_ref(&kt_str_new(c, "eps", 3)->h));
    va = kt_array_concat_val(c, va, vb);
    assert(kt_array_len(va) == 4);
    kt_mark_shared(c, &va->h);
    kt_drop(c, &vb->h);
    kt_drop(c, &va->h);
    assert(kt_stats(c).live_blocks == 0 && kt_stats(c).live_bytes == 0);

    /* Unique nested-array update (`grid[i][j] = v`) with 0 copies */
    double r0_vals[] = {1.0, 2.0}, r1_vals[] = {3.0, 4.0};
    KtStorage *row0 = kt_array_new_f64(c, r0_vals, 2);
    KtStorage *row1 = kt_array_new_f64(c, r1_vals, 2);
    KtValue rows[2] = { kt_ref(&row0->h), kt_ref(&row1->h) };
    KtStorage *grid = kt_array_new_val(c, rows, 2);
    kt_drop(c, &row0->h); kt_drop(c, &row1->h);
    before = allocations(c);
    grid = kt_array_ensure_unique_val(c, grid);
    KtValue slot = kt_array_take_slot_val(c, grid, 1);
    assert(kt_unique(slot.u.p));
    KtStorage *mod_row = kt_array_set_f64(c, (KtStorage *)slot.u.p, 0, 33.0);
    grid = kt_array_set_val(c, grid, 1, kt_ref(&mod_row->h));
    assert(allocations(c) == before); /* ZERO allocations for grid[1][0] = 33.0! */
    /* Shared grid snapshot: COW clones outer + row 1 only, snapshot preserved */
    KtStorage *gsnap = grid; kt_retain(c, &gsnap->h);
    grid = kt_array_ensure_unique_val(c, grid);
    slot = kt_array_take_slot_val(c, grid, 1);
    mod_row = kt_array_set_f64(c, (KtStorage *)slot.u.p, 1, 44.0);
    grid = kt_array_set_val(c, grid, 1, kt_ref(&mod_row->h));
    /* Next update to grid[1][0] is unique again -> 0 allocations! */
    before = allocations(c);
    grid = kt_array_ensure_unique_val(c, grid);
    slot = kt_array_take_slot_val(c, grid, 1);
    mod_row = kt_array_set_f64(c, (KtStorage *)slot.u.p, 0, 55.0);
    grid = kt_array_set_val(c, grid, 1, kt_ref(&mod_row->h));
    assert(allocations(c) == before);
    /* Verify grid vs gsnap */
    KtValue gv = kt_array_get_val(c, grid, 1), sv = kt_array_get_val(c, gsnap, 1);
    assert(kt_array_get_f64(c, (const KtStorage *)gv.u.p, 0) == 55.0);
    assert(kt_array_get_f64(c, (const KtStorage *)gv.u.p, 1) == 44.0);
    assert(kt_array_get_f64(c, (const KtStorage *)sv.u.p, 0) == 33.0);
    assert(kt_array_get_f64(c, (const KtStorage *)sv.u.p, 1) == 4.0);
    kt_value_drop(c, gv); kt_value_drop(c, sv);
    kt_drop(c, &grid->h); kt_drop(c, &gsnap->h);
    assert(kt_stats(c).live_blocks == 0 && kt_stats(c).live_bytes == 0);

    expect_trap(trap_array_oob_get, KT_ERR_BOUNDS);
    expect_trap(trap_array_oob_neg, KT_ERR_BOUNDS);
    expect_trap(trap_array_dot_mismatch, KT_ERR_BOUNDS);
    expect_trap(trap_array_sum_i64_ovf, KT_ERR_OVERFLOW);
    expect_trap(trap_nested_take_oob, KT_ERR_BOUNDS);
    puts("PASS KtArray F64/I64/VAL: 0-alloc unique overwrite, 2x push, COW, nested grid[i][j]=v, 0 leaks");
}

/* 4. UTF-8 String/Bytes, show_float parity, format_spec parity */
static void trap_invalid_utf8(KtCtx *c) { (void)kt_str_new(c, "\xff\xfe", 2); }
static void trap_slice_oob(KtCtx *c) {
    KtStorage *s = kt_str_new(c, "abc", 3);
    (void)kt_str_slice(c, s, 0, 4);
}
static void trap_empty_split(KtCtx *c) {
    KtStorage *s = kt_str_new(c, "abc", 3), *sep = kt_str_new(c, "", 0);
    (void)kt_str_split(c, s, sep);
}
static void trap_bad_fmt_spec_empty(KtCtx *c) { (void)kt_format_spec_i64(c, 1, "", 0); }
static void trap_bad_fmt_spec_str_float(KtCtx *c) {
    KtStorage *s = kt_str_new(c, "hi", 2);
    (void)kt_format_spec_str(c, s, ".4f", 3);
}
static void trap_bad_fmt_spec_int_prec(KtCtx *c) { (void)kt_format_spec_i64(c, 1, ".2d", 3); }
static void trap_bad_fmt_spec_float_int(KtCtx *c) { (void)kt_format_spec_f64(c, 1.0, "d", 1); }

static void check_show_float(KtCtx *c, double v, const char *expected) {
    KtStorage *s = kt_show_float(c, v);
    assert_str_eq_c(s, expected);
    kt_drop(c, &s->h);
}
static void check_fmt_i64(KtCtx *c, int64_t v, const char *spec, const char *expected) {
    KtStorage *s = kt_format_spec_i64(c, v, spec, strlen(spec));
    assert_str_eq_c(s, expected);
    kt_drop(c, &s->h);
}
static void check_fmt_u64(KtCtx *c, uint64_t v, const char *spec, const char *expected) {
    KtStorage *s = kt_format_spec_u64(c, v, spec, strlen(spec));
    assert_str_eq_c(s, expected);
    kt_drop(c, &s->h);
}
static void check_fmt_f64(KtCtx *c, double v, const char *spec, const char *expected) {
    KtStorage *s = kt_format_spec_f64(c, v, spec, strlen(spec));
    assert_str_eq_c(s, expected);
    kt_drop(c, &s->h);
}
static void check_fmt_str(KtCtx *c, const char *v, const char *spec, const char *expected) {
    KtStorage *in = kt_str_new(c, v, strlen(v));
    KtStorage *s = kt_format_spec_str(c, in, spec, strlen(spec));
    assert_str_eq_c(s, expected);
    kt_drop(c, &s->h); kt_drop(c, &in->h);
}

static void string_and_format_test(KtCtx *c) {
    /* UTF-8 byte_len, char_len, slice, chars, concat */
    const char *u = "h\xc3\xa9llo \xf0\x9f\x8c\x8d"; /* "héllo 🌍": 11 bytes, 7 chars */
    KtStorage *s = kt_str_new(c, u, strlen(u));
    assert(kt_str_byte_len(s) == 11 && kt_str_char_len(s) == 7);
    assert(((const char *)s->data)[11] == '\0');
    KtStorage *sl = kt_str_slice(c, s, 1, 7);
    assert_str_eq_c(sl, "\xc3\xa9llo \xf0\x9f\x8c\x8d");
    KtStorage *ch_arr = kt_str_chars(c, s);
    assert(kt_array_len(ch_arr) == 7);
    KtValue c1 = kt_array_get_val(c, ch_arr, 1), c6 = kt_array_get_val(c, ch_arr, 6);
    assert_str_eq_c((const KtStorage *)c1.u.p, "\xc3\xa9");
    assert_str_eq_c((const KtStorage *)c6.u.p, "\xf0\x9f\x8c\x8d");
    kt_value_drop(c, c1); kt_value_drop(c, c6);
    KtStorage *empty_sep = kt_str_new(c, "", 0);
    KtStorage *rejoined = kt_str_join(c, ch_arr, empty_sep);
    assert(kt_str_eq(s, rejoined));
    kt_drop(c, &rejoined->h); kt_drop(c, &empty_sep->h);
    kt_drop(c, &ch_arr->h); kt_drop(c, &sl->h); kt_drop(c, &s->h);

    /* starts_with / ends_with / contains / concat / cmp */
    KtStorage *a = kt_str_new(c, "hello", 5), *b = kt_str_new(c, " world", 6);
    KtStorage *ab = kt_str_concat(c, a, b);
    assert_str_eq_c(ab, "hello world");
    assert(kt_str_starts_with(ab, a) && kt_str_ends_with(ab, b) && kt_str_contains(ab, b));
    assert(!kt_str_starts_with(ab, b) && kt_str_cmp(a, ab) < 0 && kt_str_cmp(ab, a) > 0);
    kt_drop(c, &a->h); kt_drop(c, &b->h); kt_drop(c, &ab->h);

    /* trim (ASCII + Unicode whitespace: NBSP U+00A0, EM SPACE U+2003, IDEOGRAPHIC U+3000) */
    const char *ws = " \t\n\xc2\xa0\xe2\x80\x83hello\xe3\x80\x80\r ";
    KtStorage *w = kt_str_new(c, ws, strlen(ws));
    KtStorage *tr = kt_str_trim(c, w);
    assert_str_eq_c(tr, "hello");
    kt_drop(c, &w->h); kt_drop(c, &tr->h);

    /* split & join */
    KtStorage *csv = kt_str_new(c, "a,b,,c", 6), *comma = kt_str_new(c, ",", 1);
    KtStorage *parts = kt_str_split(c, csv, comma);
    assert(kt_array_len(parts) == 4);
    KtStorage *dash = kt_str_new(c, "-", 1);
    KtStorage *joined = kt_str_join(c, parts, dash);
    assert_str_eq_c(joined, "a-b--c");
    kt_drop(c, &joined->h); kt_drop(c, &dash->h); kt_drop(c, &parts->h);
    kt_drop(c, &csv->h); kt_drop(c, &comma->h);
    KtStorage *aaa = kt_str_new(c, "aaa", 3), *aa = kt_str_new(c, "aa", 2);
    parts = kt_str_split(c, aaa, aa);
    assert(kt_array_len(parts) == 2);
    KtValue p0 = kt_array_get_val(c, parts, 0), p1 = kt_array_get_val(c, parts, 1);
    assert_str_eq_c((const KtStorage *)p0.u.p, "");
    assert_str_eq_c((const KtStorage *)p1.u.p, "a");
    kt_value_drop(c, p0); kt_value_drop(c, p1);
    kt_drop(c, &parts->h); kt_drop(c, &aaa->h); kt_drop(c, &aa->h);

    /* parse_int & parse_float */
    int64_t pi = 0; double pf = 0.0;
    KtStorage *t1 = kt_str_new(c, " -9223372036854775808 ", 22);
    assert(kt_parse_int(t1, &pi) && pi == INT64_MIN); kt_drop(c, &t1->h);
    t1 = kt_str_new(c, "9223372036854775808", 19);
    assert(!kt_parse_int(t1, &pi)); kt_drop(c, &t1->h);
    t1 = kt_str_new(c, "  +42\xc2\xa0", 7);
    assert(kt_parse_int(t1, &pi) && pi == 42); kt_drop(c, &t1->h);
    t1 = kt_str_new(c, "  3.25e2 ", 9);
    assert(kt_parse_float(t1, &pf) && pf == 325.0); kt_drop(c, &t1->h);
    t1 = kt_str_new(c, "-inf", 4);
    assert(kt_parse_float(t1, &pf) && isinf(pf) && signbit(pf)); kt_drop(c, &t1->h);
    t1 = kt_str_new(c, "NaN", 3);
    assert(kt_parse_float(t1, &pf) && isnan(pf)); kt_drop(c, &t1->h);
    t1 = kt_str_new(c, "0x1p0", 5);
    assert(!kt_parse_float(t1, &pf)); kt_drop(c, &t1->h);
    t1 = kt_str_new(c, "12abc", 5);
    assert(!kt_parse_float(t1, &pf)); kt_drop(c, &t1->h);

    /* show_int / show_u64 / show_str */
    KtStorage *si = kt_show_int(c, INT64_MIN); assert_str_eq_c(si, "-9223372036854775808"); kt_drop(c, &si->h);
    KtStorage *su = kt_show_u64(c, UINT64_MAX); assert_str_eq_c(su, "18446744073709551615"); kt_drop(c, &su->h);
    KtStorage *raw = kt_str_new(c, "a\nb\tc\rd\"e\\f", 11);
    KtStorage *sh = kt_show_str(c, raw);
    assert_str_eq_c(sh, "\"a\\nb\\tc\\rd\\\"e\\\\f\"");
    kt_drop(c, &sh->h); kt_drop(c, &raw->h);

    /* show_float edge floats matching Rust `{:?}` bit-for-bit */
    check_show_float(c, 0.0, "0.0");
    check_show_float(c, -0.0, "-0.0");
    check_show_float(c, (double)NAN, "NaN");
    check_show_float(c, (double)INFINITY, "inf");
    check_show_float(c, -(double)INFINITY, "-inf");
    check_show_float(c, 0.1 + 0.2, "0.30000000000000004");
    check_show_float(c, 1.0, "1.0");
    check_show_float(c, 1e-4, "0.0001");
    check_show_float(c, 1e-5, "1e-5");
    check_show_float(c, 1e15, "1000000000000000.0");
    check_show_float(c, 1e16, "1e16");
    check_show_float(c, nextafter(1.0, 2.0), "1.0000000000000002");
    check_show_float(c, 0x1p-10, "0.0009765625");

    /* format_spec parity with src/fmt_spec.rs tests */
    check_fmt_i64(c, 42, "04d", "0042");
    check_fmt_i64(c, -5, "04d", "-005");
    check_fmt_i64(c, INT64_MIN, "d", "-9223372036854775808");
    check_fmt_i64(c, 1234567, ",", "1,234,567");
    check_fmt_i64(c, 42, "#06x", "0x002a");
    check_fmt_i64(c, 10, "b", "1010");
    check_fmt_i64(c, 7, "+d", "+7");
    check_fmt_i64(c, 7, ">5", "    7");
    check_fmt_i64(c, 7, "*^5", "**7**");
    check_fmt_f64(c, 0.123456, ".4f", "0.1235");
    check_fmt_f64(c, -0.0, ".2f", "-0.00");
    check_fmt_f64(c, 0.125, ".1%", "12.5%");
    check_fmt_f64(c, 1234.5, ".2e", "1.23e+03");
    check_fmt_f64(c, 0.00123, ".2E", "1.23E-03");
    check_fmt_f64(c, 1234567.89, ",.2f", "1,234,567.89");
    check_fmt_f64(c, (double)NAN, ".2f", "NaN");
    check_fmt_f64(c, (double)INFINITY, "+.2f", "+inf");
    check_fmt_f64(c, -(double)INFINITY, ".2f", "-inf");
    check_fmt_f64(c, 123.456, ".4g", "123.5");
    check_fmt_f64(c, 123456.0, ".3g", "1.23e+05");
    /* Python edge cases from fmt_spec.rs */
    check_fmt_i64(c, 1234, "010,d", "00,001,234");
    check_fmt_i64(c, 1234, "09,d", "0,001,234");
    check_fmt_i64(c, 1234, "08,d", "0,001,234");
    check_fmt_i64(c, 1234, "07,d", "001,234");
    check_fmt_i64(c, -1234, "010,d", "-0,001,234");
    check_fmt_i64(c, 42, "#010_x", "0x000_002a");
    check_fmt_i64(c, 42, "#07_x", "0x0_002a");
    check_fmt_f64(c, 1234.5, "012,.2f", "0,001,234.50");
    check_fmt_f64(c, 1234.5, "011,.2f", "0,001,234.50");
    check_fmt_f64(c, 999.9, ".3g", "1e+03");
    check_fmt_f64(c, 999.9, "#.3g", "1.00e+03");
    check_fmt_f64(c, 999.99, ".4g", "1000");
    check_fmt_f64(c, 999.99, "#.4g", "1000.");
    check_fmt_f64(c, 0.00009999, ".3g", "0.0001");
    check_fmt_f64(c, 0.00009999, "#.3g", "0.000100");
    check_fmt_f64(c, 1.0, ",.0e", "1e+00");
    check_fmt_f64(c, 1.0, ",.0E", "1E+00");
    check_fmt_f64(c, 1.0, "010,.0e", "00,001e+00");
    check_fmt_u64(c, UINT64_MAX, "030,d", "00,018,446,744,073,709,551,615");
    check_fmt_i64(c, 1234, ">08d", "00001234");
    check_fmt_i64(c, -5, ">08d", "000000-5");
    check_fmt_i64(c, 1234, "<08d", "12340000");
    check_fmt_i64(c, 1234, "^08d", "00123400");
    check_fmt_i64(c, 1234, ">010,d", "000001,234");
    check_fmt_f64(c, 12.5, ">08.1f", "000012.5");
    check_fmt_str(c, "hi", "0>8s", "000000hi");
    check_fmt_str(c, "hi", ">5", "   hi");
    check_fmt_str(c, "hello", ".3", "hel");
    check_fmt_str(c, "h\xc3\xa9llo", ".2", "h\xc3\xa9");
    check_fmt_str(c, "x", "\xe2\x98\x85^3", "\xe2\x98\x85x\xe2\x98\x85");
    KtStorage *bf = kt_format_spec_bool(c, 1, "^6", 2);
    assert_str_eq_c(bf, " true "); kt_drop(c, &bf->h);

    /* Bytes */
    uint8_t raw_b[] = {0, 0xff, 0x80, 0x00};
    KtStorage *bs = kt_bytes_new(c, raw_b, sizeof raw_b);
    assert(bs->dtype == KT_DTYPE_BYTES && bs->bytes == 4 && memcmp(bs->data, raw_b, 4) == 0);
    uint64_t before = kt_stats(c).allocations;
    KtStorage *ints = kt_bytes_to_i64_array(c, bs);
    assert(kt_stats(c).allocations == before + 1 && kt_array_len(ints) == sizeof raw_b);
    for (size_t i = 0; i < sizeof raw_b; ++i) assert(kt_array_get_i64(c, ints, i) == raw_b[i]);
    kt_drop(c, &ints->h);
    kt_drop(c, &bs->h);

    assert(kt_stats(c).live_blocks == 0 && kt_stats(c).live_bytes == 0);
    expect_trap(trap_invalid_utf8, KT_ERR_INVALID);
    expect_trap(trap_slice_oob, KT_ERR_BOUNDS);
    expect_trap(trap_empty_split, KT_ERR_INVALID);
    expect_trap(trap_bad_fmt_spec_empty, KT_ERR_CONVERSION);
    expect_trap(trap_bad_fmt_spec_str_float, KT_ERR_CONVERSION);
    expect_trap(trap_bad_fmt_spec_int_prec, KT_ERR_CONVERSION);
    expect_trap(trap_bad_fmt_spec_float_int, KT_ERR_CONVERSION);
    puts("PASS UTF-8 String/Bytes, trim/split/join/parse, show_float & fmt_spec parity");
}

/* 5. Checked & fixed-width numeric helpers */
static void trap_i64_add_ovf(KtCtx *c) { (void)kt_i64_add(c, INT64_MAX, 1); }
static void trap_i64_sub_ovf(KtCtx *c) { (void)kt_i64_sub(c, INT64_MIN, 1); }
static void trap_i64_mul_ovf(KtCtx *c) { (void)kt_i64_mul(c, INT64_MIN, -1); }
static void trap_i64_neg_ovf(KtCtx *c) { (void)kt_i64_neg(c, INT64_MIN); }
static void trap_i64_quot_ovf(KtCtx *c) { (void)kt_i64_quot(c, INT64_MIN, -1); }
static void trap_i64_quot_zero(KtCtx *c) { (void)kt_i64_quot(c, 1, 0); }
static void trap_i64_rem_zero(KtCtx *c) { (void)kt_i64_rem(c, 1, 0); }
static void trap_i64_shl_oob(KtCtx *c) { (void)kt_i64_shl(c, 1, 64); }
static void trap_i64_shr_neg(KtCtx *c) { (void)kt_i64_shr(c, 1, -1); }
static void trap_f64_to_i64_nan(KtCtx *c) { (void)kt_f64_to_i64(c, (double)NAN); }
static void trap_f64_to_i64_hi(KtCtx *c) { (void)kt_f64_to_i64(c, 0x1p63); }
static void trap_i8_ovf(KtCtx *c) { (void)kt_i8_add(c, 127, 1); }
static void trap_u8_neg(KtCtx *c) { (void)kt_u8_neg(c, 1); }
static void trap_u64_sub(KtCtx *c) { (void)kt_u64_sub(c, 0, 1); }

static void numeric_test(KtCtx *c) {
    assert(kt_i64_add(c, 10, -3) == 7);
    assert(kt_i64_sub(c, 10, 25) == -15);
    assert(kt_i64_mul(c, -6, 7) == -42);
    assert(kt_i64_neg(c, -42) == 42);
    assert(kt_i64_quot(c, -7, 3) == -2);
    assert(kt_i64_rem(c, -7, 3) == -1);
    assert(kt_i64_rem(c, INT64_MIN, -1) == 0);
    assert(kt_i64_floor_mod(c, INT64_MIN, -1) == 0);
    assert(kt_i64_floor_mod(c, -7, 3) == 2);
    assert(kt_i64_floor_mod(c, 7, -3) == -2);
    assert(kt_i64_floor_mod(c, -7, -3) == -1);
    assert(kt_i64_floor_mod(c, 6, 3) == 0);
    assert(kt_i64_shl(c, 1, 63) == INT64_MIN);
    assert(kt_i64_shr(c, -1, 63) == 1);
    assert(kt_i64_wrapping_add(INT64_MAX, 1) == INT64_MIN);
    assert(kt_i64_saturating_add(INT64_MAX, 10) == INT64_MAX);
    assert(kt_i64_saturating_mul(INT64_MAX, -2) == INT64_MIN);
    int64_t chk = 0;
    assert(!kt_i64_checked_add(INT64_MAX, 1, &chk));
    assert(kt_i64_checked_mul(-1, INT64_MAX, &chk) && chk == -INT64_MAX);
    assert(kt_f64_to_i64(c, -3.9) == -3);
    assert(kt_f64_to_i64(c, -0x1p63) == INT64_MIN);
    assert(kt_f64_approx(0.1 + 0.2, 0.3, 1e-12) == 1);
    assert(kt_f64_approx(0.1, 0.2, 1e-12) == 0);
    assert(kt_f64_approx((double)NAN, 0.0, 1.0) == 0);

    /* Fixed-width I8/I16/I32/U8/U16/U32/U64 + F32 */
    assert(kt_i8_wrapping_add(127, 1) == -128);
    assert(kt_i8_saturating_add(100, 100) == 127);
    assert(kt_i8_saturating_sub(-100, 100) == -128);
    int8_t o8 = 0; assert(!kt_i8_checked_mul(16, 16, &o8));
    assert(kt_i16_from_i64(c, -32768) == INT16_MIN);
    assert(kt_i32_div(c, -10, 3) == -3);
    assert(kt_u8_neg(c, 0) == 0);
    assert(kt_u8_saturating_sub(3, 10) == 0);
    assert(kt_u16_wrapping_mul(65535, 65535) == 1); /* zero UBSan promotion overflow */
    assert(kt_u32_saturating_mul(100000U, 100000U) == UINT32_MAX);
    assert(kt_u64_wrapping_add(UINT64_MAX, 1) == 0);
    assert(kt_u64_saturating_add(UINT64_MAX, 5) == UINT64_MAX);
    assert(kt_u64_from_i64(c, 42) == 42);
    assert(kt_f32_add(1.5f, 2.25f) == 3.75f);
    assert(kt_f32_sqrt(9.0f) == 3.0f);
    assert(fabsf(kt_f32_log(kt_f32_exp(1.0f)) - 1.0f) < 1e-5f);

    expect_trap(trap_i64_add_ovf, KT_ERR_OVERFLOW);
    expect_trap(trap_i64_sub_ovf, KT_ERR_OVERFLOW);
    expect_trap(trap_i64_mul_ovf, KT_ERR_OVERFLOW);
    expect_trap(trap_i64_neg_ovf, KT_ERR_OVERFLOW);
    expect_trap(trap_i64_quot_ovf, KT_ERR_OVERFLOW);
    expect_trap(trap_i64_quot_zero, KT_ERR_DIVZERO);
    expect_trap(trap_i64_rem_zero, KT_ERR_DIVZERO);
    expect_trap(trap_i64_shl_oob, KT_ERR_BOUNDS);
    expect_trap(trap_i64_shr_neg, KT_ERR_BOUNDS);
    expect_trap(trap_f64_to_i64_nan, KT_ERR_CONVERSION);
    expect_trap(trap_f64_to_i64_hi, KT_ERR_CONVERSION);
    expect_trap(trap_i8_ovf, KT_ERR_OVERFLOW);
    expect_trap(trap_u8_neg, KT_ERR_OVERFLOW);
    expect_trap(trap_u64_sub, KT_ERR_OVERFLOW);
    puts("PASS checked i64, INT64_MIN/-1, floor_mod, shifts, f64_to_i64 & fixed-width numerics");
}

/* 6. Host effects & confined dirfd handles + trap cleanup */
static void trap_rand_bad_range(KtCtx *c) { (void)kt_host_rand_int(c, 10, 5); }
typedef struct { const char *dir_path; int recorded_fd; } DirTrapArg;
static void dir_trap_entry(KtCtx *c, void *arg) {
    DirTrapArg *a = (DirTrapArg *)arg;
    KtStorage *p = kt_str_new(c, a->dir_path, strlen(a->dir_path));
    KtDir *d = NULL;
    assert(kt_dir_open(c, p, 0, &d, NULL) == KT_IO_OK && d != NULL);
    a->recorded_fd = kt_dir_fd(d);
    assert(fcntl(a->recorded_fd, F_GETFD) >= 0);
    kt_trap(c, KT_ERR_EXPLICIT, 99, "dirfd trap cleanup test");
}
static void dir_range_oom_entry(KtCtx *c, void *arg) {
    DirTrapArg *a = arg;
    KtStorage *root = kt_str_new(c, a->dir_path, strlen(a->dir_path));
    KtStorage *path = kt_str_new(c, "sub/weights", 11);
    KtDir *dir = NULL;
    assert(kt_dir_open(c, root, 0, &dir, NULL) == KT_IO_OK && dir);
    a->recorded_fd = kt_dir_fd(dir);
    /* The range read can reserve its cleanup entry, then fail to allocate Bytes. */
    kt_fail_after(c, 1);
    KtStorage *out = NULL;
    (void)kt_dir_read_range(c, dir, path, 1, 2, &out, NULL);
    assert(!"expected range read to trap on allocation");
}
static void host_and_dir_test(KtCtx *c) {
    assert(kt_host_now_ms() > 0);
    kt_rng_seed(c, 12345);
    double u = kt_host_rand_uniform(c);
    assert(u >= 0.0 && u < 1.0);
    for (int i = 0; i < 64; i++) {
        int64_t r = kt_host_rand_int(c, -5, 5);
        assert(r >= -5 && r <= 5);
    }
    assert(kt_host_rand_int(c, 7, 7) == 7);
    expect_trap(trap_rand_bad_range, KT_ERR_BOUNDS);

    /* Host read_line with CRLF + LF + EOF */
    int pfd[2]; assert(pipe(pfd) == 0);
    const char *in_data = "first\r\nsecond\nlast";
    assert(write(pfd[1], in_data, strlen(in_data)) == (ssize_t)strlen(in_data));
    close(pfd[1]);
    int saved_in = dup(STDIN_FILENO); assert(saved_in >= 0);
    assert(dup2(pfd[0], STDIN_FILENO) >= 0);
    close(pfd[0]);
    clearerr(stdin);
    KtStorage *l1 = kt_host_read_line(c);
    KtStorage *l2 = kt_host_read_line(c);
    KtStorage *l3 = kt_host_read_line(c);
    assert(dup2(saved_in, STDIN_FILENO) >= 0);
    close(saved_in);
    clearerr(stdin);
    assert_str_eq_c(l1, "first");
    assert_str_eq_c(l2, "second");
    assert_str_eq_c(l3, "last");
    kt_drop(c, &l1->h); kt_drop(c, &l2->h); kt_drop(c, &l3->h);

    /* Temp directory fixture for host file I/O and confined KtDir */
    char base[] = "/tmp/ker_dir_test_XXXXXX", root[160], outside[160], sym_file[192], sym_dir[192];
    assert(mkdtemp(base) != NULL);
    snprintf(root, sizeof root, "%s/root", base);
    snprintf(outside, sizeof outside, "%s/outside.txt", base);
    snprintf(sym_file, sizeof sym_file, "%s/escape_link", root);
    snprintf(sym_dir, sizeof sym_dir, "%s/dir_link", root);
    (void)mkdir(root, 0700);

    /* Host read_file / write_file (non-trapping on error!) */
    KtStorage *p_out = kt_str_new(c, outside, strlen(outside));
    KtStorage *p_content = kt_str_new(c, "outside-secret", 14);
    KtStorage *err = NULL, *got = NULL;
    assert(kt_host_write_file(c, p_out, p_content, &err) == KT_IO_OK && !err);
    assert(kt_host_read_file(c, p_out, &got, &err) == KT_IO_OK && !err);
    assert_str_eq_c(got, "outside-secret");
    kt_drop(c, &got->h); kt_drop(c, &p_content->h); kt_drop(c, &p_out->h);
    char missing[160];
    snprintf(missing, sizeof missing, "%s/missing", base);
    KtStorage *p_missing = kt_str_new(c, missing, strlen(missing));
    assert(kt_host_read_file(c, p_missing, &got, &err) == KT_IO_NOT_FOUND && !got && err);
    kt_drop(c, &err->h); kt_drop(c, &p_missing->h);

    /* Confined KtDir operations */
    KtStorage *p_root = kt_str_new(c, root, strlen(root));
    KtDir *wdir = NULL, *rdir = NULL;
    assert(kt_dir_open(c, p_root, 1, &wdir, &err) == KT_IO_OK && wdir && !err);
    assert(kt_dir_open(c, p_root, 0, &rdir, &err) == KT_IO_OK && rdir && !err);

    KtStorage *sub = kt_str_new(c, "sub", 3);
    KtStorage *f1 = kt_str_new(c, "sub/hello.txt", 13);
    KtStorage *f2 = kt_str_new(c, "sub/moved.txt", 13);
    KtStorage *body = kt_str_new(c, "hello confined!", 15);
    assert(kt_dir_create_dir(c, wdir, sub, &err) == KT_IO_OK);
    assert(kt_dir_write_text(c, wdir, f1, body, &err) == KT_IO_OK);
    /* Read-only handle rejects writes */
    assert(kt_dir_write_text(c, rdir, f1, body, &err) == KT_IO_PERMISSION_DENIED && err);
    kt_drop(c, &err->h);
    /* Read back through read-only handle */
    int ex = 0;
    assert(kt_dir_exists(c, rdir, f1, &ex, &err) == KT_IO_OK && ex == 1);
    assert(kt_dir_read_text(c, rdir, f1, &got, &err) == KT_IO_OK);
    assert_str_eq_c(got, "hello confined!");
    kt_drop(c, &got->h);
    const uint8_t raw[] = {0, 255, 128, 1};
    KtStorage *binary_path = kt_str_new(c, "sub/weights", 11);
    KtStorage *binary = kt_bytes_new(c, raw, sizeof raw);
    assert(kt_dir_write_bytes(c, wdir, binary_path, binary, &err) == KT_IO_OK && !err);
    assert(kt_dir_read_bytes(c, rdir, binary_path, &got, &err) == KT_IO_OK && !err);
    assert(got->dtype == KT_DTYPE_BYTES && got->bytes == sizeof raw && memcmp(got->data, raw, sizeof raw) == 0);
    kt_drop(c, &got->h);
    assert(kt_dir_read_range(c, rdir, binary_path, 1, 2, &got, &err) == KT_IO_OK && !err);
    assert(got->dtype == KT_DTYPE_BYTES && got->bytes == 2 && memcmp(got->data, raw + 1, 2) == 0);
    kt_drop(c, &got->h);
    assert(kt_dir_read_range(c, rdir, binary_path, 2, 2, &got, &err) == KT_IO_OK && !err);
    assert(got->bytes == 2 && memcmp(got->data, raw + 2, 2) == 0);
    kt_drop(c, &got->h);
    assert(kt_dir_read_range(c, rdir, binary_path, 4, 0, &got, &err) == KT_IO_OK && !err);
    assert(got->dtype == KT_DTYPE_BYTES && got->bytes == 0);
    kt_drop(c, &got->h);
    const int64_t invalid_ranges[][2] = {{3, 2}, {5, 0}, {-1, 0}, {0, -1}, {INT64_MAX, 1}};
    for (size_t i = 0; i < sizeof invalid_ranges / sizeof invalid_ranges[0]; i++) {
        assert(kt_dir_read_range(c, rdir, binary_path, invalid_ranges[i][0], invalid_ranges[i][1],
                                 &got, &err) == KT_IO_INVALID_INPUT && !got && err);
        kt_drop(c, &err->h);
    }
    {
        KtCtx *tc = kt_ctx_new(); assert(tc);
        DirTrapArg arg = { root, -1 };
        assert(kt_ctx_run(tc, dir_range_oom_entry, &arg) == K_TRAP);
        uint32_t code = 0;
        assert(kt_ctx_error(tc, &code, NULL, NULL) && code == KT_ERR_OOM);
        assert(arg.recorded_fd >= 0 && fcntl(arg.recorded_fd, F_GETFD) == -1 && errno == EBADF);
        assert(kt_stats(tc).live_blocks == 0 && kt_stats(tc).live_bytes == 0);
        kt_ctx_free(tc);
    }
    assert(kt_dir_remove_file(c, wdir, binary_path, &err) == KT_IO_OK && !err);
    kt_drop(c, &binary->h);
    kt_drop(c, &binary_path->h);

    /* Rename & list */
    assert(kt_dir_rename(c, wdir, f1, f2, &err) == KT_IO_OK);
    KtStorage *entries_arr = NULL;
    assert(kt_dir_list(c, rdir, sub, &entries_arr, &err) == KT_IO_OK);
    assert(kt_array_len(entries_arr) == 1);
    KtValue e0 = kt_array_get_val(c, entries_arr, 0);
    assert_str_eq_c((const KtStorage *)e0.u.p, "moved.txt");
    kt_value_drop(c, e0); kt_drop(c, &entries_arr->h);

    /* Escape rejections: absolute, .., NUL, symlink file, symlink dir */
    assert(symlink(outside, sym_file) == 0);
    assert(symlink(base, sym_dir) == 0);
    KtStorage *esc_abs = kt_str_new(c, "/etc/passwd", 11);
    KtStorage *esc_dotdot = kt_str_new(c, "../outside.txt", 14);
    KtStorage *esc_mid = kt_str_new(c, "sub/../outside.txt", 18);
    KtStorage *esc_nul = kt_str_new(c, "a\0b", 3);
    KtStorage *esc_sym = kt_str_new(c, "escape_link", 11);
    KtStorage *esc_sdir = kt_str_new(c, "dir_link/outside.txt", 20);
    assert(kt_dir_read_text(c, rdir, esc_abs, &got, &err) == KT_IO_PATH_ESCAPE); kt_drop(c, &err->h);
    assert(kt_dir_read_text(c, rdir, esc_dotdot, &got, &err) == KT_IO_PATH_ESCAPE); kt_drop(c, &err->h);
    assert(kt_dir_read_text(c, rdir, esc_mid, &got, &err) == KT_IO_PATH_ESCAPE); kt_drop(c, &err->h);
    assert(kt_dir_read_text(c, rdir, esc_nul, &got, &err) == KT_IO_INVALID_INPUT); kt_drop(c, &err->h);
    assert(kt_dir_read_text(c, rdir, esc_sym, &got, &err) == KT_IO_PATH_ESCAPE); kt_drop(c, &err->h);
    assert(kt_dir_read_text(c, rdir, esc_sdir, &got, &err) == KT_IO_PATH_ESCAPE); kt_drop(c, &err->h);
    assert(kt_dir_read_bytes(c, rdir, esc_sym, &got, &err) == KT_IO_PATH_ESCAPE && !got && err);
    kt_drop(c, &err->h);
    assert(kt_dir_read_range(c, rdir, esc_sym, 0, 0, &got, &err) == KT_IO_PATH_ESCAPE && !got && err);
    kt_drop(c, &err->h);
    assert(kt_dir_read_range(c, rdir, esc_dotdot, 0, 0, &got, &err) == KT_IO_PATH_ESCAPE && !got && err);
    kt_drop(c, &err->h);
    kt_drop(c, &esc_abs->h); kt_drop(c, &esc_dotdot->h); kt_drop(c, &esc_mid->h);
    kt_drop(c, &esc_nul->h); kt_drop(c, &esc_sym->h); kt_drop(c, &esc_sdir->h);

    /* Trap closes armed KtDir dirfd automatically */
    {
        KtCtx *tc = kt_ctx_new(); assert(tc);
        DirTrapArg arg = { root, -1 };
        assert(kt_ctx_run(tc, dir_trap_entry, &arg) == K_TRAP && kt_ctx_poisoned(tc));
        assert(arg.recorded_fd >= 0);
        assert(fcntl(arg.recorded_fd, F_GETFD) == -1 && errno == EBADF);
        assert(kt_stats(tc).live_blocks == 0 && kt_stats(tc).live_bytes == 0);
        kt_ctx_free(tc);
    }

    /* Clean up fixture via confined API + unlink/rmdir */
    assert(kt_dir_remove_file(c, wdir, f2, &err) == KT_IO_OK);
    assert(kt_dir_remove_dir(c, wdir, sub, &err) == KT_IO_OK);
    kt_dir_close(c, rdir);
    kt_dir_close(c, wdir);
    kt_drop(c, &p_root->h); kt_drop(c, &sub->h); kt_drop(c, &f1->h);
    kt_drop(c, &f2->h); kt_drop(c, &body->h);
    (void)unlink(sym_file); (void)unlink(sym_dir); (void)unlink(outside);
    (void)rmdir(root); (void)rmdir(base);
    assert(kt_stats(c).live_blocks == 0 && kt_stats(c).live_bytes == 0);
    puts("PASS host effects, scoped binary/range reads, symlink rejection & trap cleanup");
}

/* 7. Canonical Set wrappers over KtSortedDict */

/* rc2 audit: memory limit lowered below live bytes, locale-independent
 * floats, handle ownership checks and the shared-library stack bound. */
static void rc2_entry_cons(KtCtx *c,void *arg) {
    KtHeader **out=arg;
    *out=&kt_cons(c,NULL,7)->h;
}
static void rc2_alloc_entry(KtCtx *c,void *arg) {
    (void)arg;
    kt_drop(c,&kt_cons(c,NULL,1)->h);
}
static void rc2_locale_entry(KtCtx *c,void *arg) {
    int *ok=arg;
    KtStorage *s=kt_show_float(c,3.14159);
    *ok=kt_str_byte_len(s)==7 && !memcmp(s->data,"3.14159",7);
    kt_drop(c,&s->h);
    KtStorage *f=kt_format_spec_f64(c,2.5,".2",2);
    *ok=*ok && kt_str_byte_len(f)==4 && !memcmp(f->data,"2.50",4);
    kt_drop(c,&f->h);
    KtStorage *e=kt_format_spec_f64(c,1234.5,"e",1);
    *ok=*ok && memchr(e->data,',',kt_str_byte_len(e))==NULL;
    kt_drop(c,&e->h);
    KtStorage *in=kt_str_new(c,"2.5",3);
    double d=0.0;
    *ok=*ok && kt_parse_float(in,&d) && d==2.5;
    kt_drop(c,&in->h);
    KtStorage *bad=kt_str_new(c,"2,5",3);
    *ok=*ok && !kt_parse_float(bad,&d);
    kt_drop(c,&bad->h);
}
static void *rc2_locale_thread(void *arg) {
    KtCtx *c=kt_ctx_new();
    assert(c);
    assert(kt_ctx_run(c,rc2_locale_entry,arg)==K_OK);
    no_leaks(c); kt_ctx_free(c);
    return NULL;
}
static void rc2_audit_test(void) {
    /* mem_new: a limit lowered below live_bytes traps instead of wrapping */
    {
        KtCtx *c=kt_ctx_new(); assert(c);
        KtHeader *h=NULL;
        assert(kt_ctx_run(c,rc2_entry_cons,&h)==K_OK && h);
        kt_ctx_set_memory_limit(c,1); /* below the 64 live bytes */
        assert(kt_ctx_run(c,rc2_alloc_entry,NULL)==K_TRAP);
        uint32_t code=0; const char *msg=NULL;
        assert(kt_ctx_error(c,&code,NULL,&msg) && code==KT_ERR_OOM && !strcmp(msg,"context memory limit"));
        kt_ctx_free(c);
    }
    /* floats ignore a comma-decimal host locale, on this thread and another */
    {
        const char *names[]={"de_DE.UTF-8","fr_FR.UTF-8","de_DE","fr_FR","de_DE.utf8","fr_FR.utf8"};
        const char *set=NULL;
        for (size_t i=0;i<sizeof names/sizeof names[0] && !set;i++) set=setlocale(LC_ALL,names[i]);
        char setname[64]="unavailable";
        if (set) { snprintf(setname,sizeof setname,"%s",set); assert(strcmp(localeconv()->decimal_point,".")!=0); }
        int ok=0;
        KtCtx *c=kt_ctx_new(); assert(c);
        assert(kt_ctx_run(c,rc2_locale_entry,&ok)==K_OK && ok);
        no_leaks(c); kt_ctx_free(c);
        int ok2=0; pthread_t t;
        assert(pthread_create(&t,NULL,rc2_locale_thread,&ok2)==0 && pthread_join(t,NULL)==0 && ok2);
        setlocale(LC_ALL,"C");
        printf("PASS locale-independent show/format/parse_float (host locale %s)\n",setname);
    }
    /* handle ownership: live object yes; freed, foreign, interior, NULL no */
    {
        KtCtx *a=kt_ctx_new(),*b=kt_ctx_new(); assert(a && b);
        KtHeader *h=NULL,*g=NULL;
        assert(kt_ctx_run(a,rc2_entry_cons,&h)==K_OK);
        assert(kt_ctx_run(b,rc2_entry_cons,&g)==K_OK);
        kt_handle_issue(a,h); kt_handle_issue(b,g);
        assert(kt_ctx_owns_header(a,h) && kt_ctx_owns_header(b,g));
        assert(!kt_ctx_owns_header(a,g) && !kt_ctx_owns_header(b,h));
        assert(!kt_ctx_owns_header(a,NULL) && !kt_ctx_owns_header(a,(const KtHeader *)(const void *)((const char *)h+64)));
        static KtCons immortal={.h={.desc_id=KT_D_CONS}};
        assert(!kt_ctx_owns_header(a,&immortal.h));
        /* foreign handle: trap on a, b untouched */
        assert(kt_handle_drop(a,NULL)==K_OK);
        assert(kt_handle_drop(a,(KtOpaqueHandle *)(void *)g)==K_TRAP && kt_ctx_poisoned(a));
        assert(kt_ctx_owns_header(b,g) && !kt_ctx_poisoned(b));
        assert(kt_handle_drop(b,(KtOpaqueHandle *)(void *)g)==K_OK);
        assert(!kt_ctx_owns_header(b,g)); /* freed */
        assert(kt_handle_drop(b,(KtOpaqueHandle *)(void *)g)==K_TRAP && kt_ctx_poisoned(b)); /* double drop */
        kt_ctx_free(a); kt_ctx_free(b);
        /* 100k create/drop cycles keep the heap bounded */
        KtCtx *c=kt_ctx_new(); assert(c);
        for (int i=0;i<100000;i++) {
            KtHeader *x=NULL;
            assert(kt_ctx_run(c,rc2_entry_cons,&x)==K_OK);
            kt_handle_issue(c,x);
            assert(kt_handle_drop(c,(KtOpaqueHandle *)(void *)x)==K_OK);
        }
        assert(kt_stats(c).live_bytes==0);
        kt_ctx_free(c);
    }
    /* The host-handle table tracks both immortal (rc 0) and heap (rc > 0)
     * handles with exact issue counts, canonical type tags, and O(1) lookup */
    {
        static KtCons imm={.h={.desc_id=KT_D_CONS}};
        KtCtx *a=kt_ctx_new(),*b=kt_ctx_new(); assert(a && b);
        assert(!kt_handle_valid(a,&imm.h) && !kt_handle_valid(b,&imm.h));
        kt_handle_issue(a,&imm.h); kt_handle_issue(a,&imm.h);
        assert(kt_handle_valid(a,&imm.h) && !kt_handle_valid(b,&imm.h));
        assert(kt_handle_drop(b,(KtOpaqueHandle *)(void *)&imm.h)==K_TRAP && kt_ctx_poisoned(b));
        assert(kt_handle_drop(a,(KtOpaqueHandle *)(void *)&imm.h)==K_OK && kt_handle_valid(a,&imm.h));
        assert(kt_handle_drop(a,(KtOpaqueHandle *)(void *)&imm.h)==K_OK && !kt_handle_valid(a,&imm.h));
        assert(!kt_ctx_poisoned(a));
        assert(kt_handle_drop(a,(KtOpaqueHandle *)(void *)&imm.h)==K_TRAP && kt_ctx_poisoned(a)); /* double drop */
        kt_ctx_free(a); kt_ctx_free(b);
        /* a trap clears all issued handles (heap and immortal) */
        KtCtx *c=kt_ctx_new(); assert(c);
        KtHeader *x=NULL;
        assert(kt_ctx_run(c,rc2_entry_cons,&x)==K_OK);
        kt_handle_issue(c,x); kt_handle_issue(c,&imm.h);
        assert(kt_handle_valid(c,x) && kt_handle_valid(c,&imm.h));
        assert(kt_handle_drop(c,(KtOpaqueHandle *)(void *)x)==K_OK && !kt_handle_valid(c,x));
        assert(kt_handle_drop(c,(KtOpaqueHandle *)(void *)x)==K_TRAP);
        assert(!kt_handle_valid(c,&imm.h));
        assert(kt_stats(c).live_bytes==0);
        kt_ctx_free(c);
        /* A shared rc > 1 heap object drops only once per issue; a 2nd drop traps without UAF */
        c=kt_ctx_new(); assert(c);
        KtHeader *shared=NULL;
        assert(kt_ctx_run(c,rc2_entry_cons,&shared)==K_OK);
        kt_retain(c,shared); /* rc == 2, simulating a global holding a ref */
        kt_handle_issue_typed(c,shared,UINT64_C(0x1111));
        assert(kt_handle_valid(c,shared));
        assert(kt_handle_valid_typed(c,shared,UINT64_C(0x1111)));
        assert(!kt_handle_valid_typed(c,shared,UINT64_C(0x2222)));
        assert(kt_handle_drop(c,(KtOpaqueHandle *)(void *)shared)==K_OK);
        assert(!kt_handle_valid(c,shared) && kt_ctx_owns_header(c,shared));
        assert(kt_handle_drop(c,(KtOpaqueHandle *)(void *)shared)==K_TRAP && kt_ctx_poisoned(c));
        kt_ctx_free(c);
        /* One object issued with two tags matches both, and no third, until
         * its last handle is dropped, in either drop order */
        c=kt_ctx_new(); assert(c);
        for (int heap=0;heap<2;heap++) {
            KtHeader *two=&imm.h;
            if (heap) { assert(kt_ctx_run(c,rc2_entry_cons,&two)==K_OK); kt_retain(c,two); }
            kt_handle_issue_typed(c,two,UINT64_C(0x1111));
            assert(!kt_handle_valid_typed(c,two,UINT64_C(0x2222)));
            kt_handle_issue_typed(c,two,UINT64_C(0x2222));
            assert(kt_handle_valid_typed(c,two,UINT64_C(0x1111)) && kt_handle_valid_typed(c,two,UINT64_C(0x2222)));
            assert(!kt_handle_valid_typed(c,two,UINT64_C(0x3333)) && kt_handle_valid(c,two));
            assert(kt_handle_drop(c,(KtOpaqueHandle *)(void *)two)==K_OK);
            assert(kt_handle_valid_typed(c,two,UINT64_C(0x1111)) && kt_handle_valid_typed(c,two,UINT64_C(0x2222)));
            assert(kt_handle_drop(c,(KtOpaqueHandle *)(void *)two)==K_OK);
            assert(!kt_handle_valid(c,two) && !kt_handle_valid_typed(c,two,UINT64_C(0x1111)));
            assert(!kt_ctx_poisoned(c) && kt_stats(c).live_bytes==0);
        }
        kt_handle_issue_typed(c,&imm.h,UINT64_C(0x3333)); /* no tag is left from before */
        assert(!kt_handle_valid_typed(c,&imm.h,UINT64_C(0x1111)) && kt_handle_valid_typed(c,&imm.h,UINT64_C(0x3333)));
        assert(kt_handle_drop(c,(KtOpaqueHandle *)(void *)&imm.h)==K_OK);
        assert(kt_handle_drop(c,(KtOpaqueHandle *)(void *)&imm.h)==K_TRAP); /* one drop too many */
        kt_ctx_free(c);
        /* Scale: 20k simultaneously live typed handles with interleaved drops */
        c=kt_ctx_new(); assert(c);
        const size_t N=20000;
        KtHeader **hs=malloc(N*sizeof *hs); assert(hs);
        for (size_t i=0;i<N;i++) {
            assert(kt_ctx_run(c,rc2_entry_cons,&hs[i])==K_OK);
            kt_handle_issue_typed(c,hs[i],UINT64_C(0x1000)+(uint64_t)(i&3));
        }
        for (size_t i=0;i<N;i++) {
            uint64_t tag=UINT64_C(0x1000)+(uint64_t)(i&3);
            assert(kt_handle_valid_typed(c,hs[i],tag));
            assert(!kt_handle_valid_typed(c,hs[i],tag^1));
        }
        for (size_t i=0;i<N;i+=2) {
            assert(kt_handle_drop(c,(KtOpaqueHandle *)(void *)hs[i])==K_OK);
        }
        for (size_t i=0;i<N;i++) {
            uint64_t tag=UINT64_C(0x1000)+(uint64_t)(i&3);
            if (i&1) assert(kt_handle_valid_typed(c,hs[i],tag));
            else assert(!kt_handle_valid(c,hs[i]));
        }
        for (size_t i=1;i<N;i+=2) {
            assert(kt_handle_drop(c,(KtOpaqueHandle *)(void *)hs[i])==K_OK);
        }
        free(hs);
        assert(kt_stats(c).live_bytes==0);
        kt_ctx_free(c);
        /* NULL ctx guards fail closed without dereferencing */
        assert(kt_ctx_poisoned(NULL)==1);
        uint32_t ecode=7, espan=8; const char *emsg="x";
        assert(kt_ctx_error(NULL,&ecode,&espan,&emsg)==0 && ecode==0 && espan==0 && emsg==NULL);
        assert(kt_ctx_error(NULL,NULL,NULL,NULL)==0);
        puts("PASS host handle table (immortal, shared rc>1, typed tags, two tags, 20k live, NULL ctx)");
    }
    /* stack bounds of this thread contain the current frame */
    {
        uintptr_t lo=0,hi=0;
        uintptr_t here=(uintptr_t)__builtin_frame_address(0); /* not a local: ASan may move those */
        assert(kt_thread_stack_bounds(&lo,&hi));
        assert(lo<here && here<hi);
    }
    puts("PASS rc2: memory-limit underflow, locale-free floats, handle ownership/drop, stack bounds");
}

static void set_test(KtCtx *c) {
    KtSet *s = kt_set_new(c, &ints);
    int64_t vals[] = {30, 10, 20, 10, -5, 20};
    for (size_t i = 0; i < 6; i++) s = kt_set_insert(c, s, kt_int(vals[i]));
    assert(kt_set_size(s) == 4);
    assert(kt_set_contains(s, kt_int(-5)) && kt_set_contains(s, kt_int(30)) && !kt_set_contains(s, kt_int(99)));
    KtSet *snap = s; kt_retain(c, (KtHeader *)snap);
    s = kt_set_remove(c, s, kt_int(10));
    assert(kt_set_size(s) == 3 && !kt_set_contains(s, kt_int(10)));
    assert(kt_set_size(snap) == 4 && kt_set_contains(snap, kt_int(10)));
    /* Verify canonical sorted order: -5, 20, 30 */
    KtSortedIter it; kt_sorted_iter(s, &it);
    KtValue k, v;
    int64_t expected[] = {-5, 20, 30};
    for (size_t i = 0; i < 3; i++) {
        assert(kt_sorted_next(&it, &k, &v) && k.u.i == expected[i] && v.tag == KT_UNIT);
    }
    assert(!kt_sorted_next(&it, &k, &v));
    kt_drop(c, (KtHeader *)snap); kt_drop(c, (KtHeader *)s);

    /* String Set canonical order & ref cleanup */
    KtSet *ss = kt_set_new(c, &strings);
    ss = kt_set_insert(c, ss, kt_ref(&kt_str_new(c, "pear", 4)->h));
    ss = kt_set_insert(c, ss, kt_ref(&kt_str_new(c, "apple", 5)->h));
    ss = kt_set_insert(c, ss, kt_ref(&kt_str_new(c, "pear", 4)->h));
    assert(kt_set_size(ss) == 2);
    kt_sorted_iter(ss, &it);
    assert(kt_sorted_next(&it, &k, &v)); assert_str_eq_c((const KtStorage *)k.u.p, "apple");
    assert(kt_sorted_next(&it, &k, &v)); assert_str_eq_c((const KtStorage *)k.u.p, "pear");
    assert(!kt_sorted_next(&it, &k, &v));
    kt_drop(c, (KtHeader *)ss);
    assert(kt_stats(c).live_blocks == 0 && kt_stats(c).live_bytes == 0);
    puts("PASS canonical Set over KtSortedDict (dedup, COW snapshot, sorted order, 0 leaks)");
}

/* =========================================================================
 * v0.3 Wave 3-1: continuations (K_YIELD, KtCont, KtContFrame) and the
 * KtTailBounce trampoline. Every test ends with live_bytes == 0.
 * ========================================================================= */
static void cont_no_leaks(KtCtx *c) {
    KtStats s=kt_stats(c);
    assert(s.live_blocks==0 && s.live_bytes==0);
}
static void cont_expect_trap(KtEntry entry,void *arg,uint32_t code) {
    KtCtx *c=kt_ctx_new(); assert(c);
    assert(kt_ctx_run(c,entry,arg)==K_TRAP && kt_ctx_poisoned(c));
    uint32_t got=0;
    assert(kt_ctx_error(c,&got,NULL,NULL) && got==code);
    cont_no_leaks(c);
    kt_ctx_free(c);
}
static int64_t rc_of(const KtHeader *h) { return atomic_load_explicit(&h->rc,memory_order_relaxed); }
typedef struct { int v[32]; int n; } V3Trace;
static void trace_add(V3Trace *t,int x) { assert(t->n<32); t->v[t->n++]=x; }

/* ---- 1. Bayesian sprinkler: exact multi-shot enumeration ---------------- */
enum { V3_LBL_DIST=0x3100, V3_OP_FLIP=1, V3_OP_REJECT=2 };
typedef struct { int64_t rain, sprinkler; } SprinklerLocals;
static KtValue sprinkler_step(KtCtx *c,uint32_t pc,SprinklerLocals l,KtValue v);
static KtValue sprinkler_resume(KtCtx *c,KtContFrame *f,KtEvidence rev,KtPrompt *rp,KtValue v,int is_multi) { (void)rev; (void)rp;
    (void)is_multi; /* scalar locals only: nothing to retain on replay */
    assert(!f->next);
    SprinklerLocals l; memcpy(&l,kt_cont_frame_payload(f),sizeof l);
    return sprinkler_step(c,f->pc,l,v);
}
static KtValue sprinkler_flip(KtCtx *c,double prob,uint32_t resume_pc,SprinklerLocals l) {
    KtPrompt *p=kt_prompt_find(c,V3_LBL_DIST,0); assert(p);
    KtValue arg=kt_float(prob);
    kt_yield_start(c,p,V3_OP_FLIP,&arg,1);
    KtContFrame *f=kt_cont_frame_new(c,sprinkler_resume,NULL,NULL,resume_pc,0,(uint32_t)sizeof l);
    memcpy(kt_cont_frame_payload(f),&l,sizeof l);
    kt_yield_push_frame(c,f);
    return kt_unit();
}
/* rain = flip(0.2); sprinkler = flip(rain ? 0.01 : 0.4);
 * wet = flip(P(wet | sprinkler, rain)); if (!wet) reject(); rain */
static KtValue sprinkler_step(KtCtx *c,uint32_t pc,SprinklerLocals l,KtValue v) {
    switch (pc) {
    case 0: return sprinkler_flip(c,0.2,1,l);
    case 1: l.rain=v.u.i; return sprinkler_flip(c,l.rain?0.01:0.4,2,l);
    case 2:
        l.sprinkler=v.u.i;
        return sprinkler_flip(c,(l.sprinkler && l.rain)?0.99:l.sprinkler?0.9:l.rain?0.8:0.0,3,l);
    default:
        if (v.u.i) return kt_int(l.rain);
        kt_yield_start(c,kt_prompt_find(c,V3_LBL_DIST,0),V3_OP_REJECT,NULL,0);
        return kt_unit();
    }
}
typedef struct { double hit, mass; } V3Dist;
static V3Dist v3_enumerate(KtCtx *c,KtPrompt *p,KtValue out) {
    if (c->status==K_OK) return (V3Dist){out.u.i?1.0:0.0,1.0};
    uint32_t op=0; KtValue arg[1]={kt_unit()};
    KtCont *k=kt_yield_claim(c,p,KT_CONT_MULTI,&op,arg,1);
    assert(k && c->status==K_OK && p->active_conts==k);
    V3Dist r={0.0,0.0};
    if (op==V3_OP_FLIP) {
        double prob=arg[0].u.f;
        V3Dist r1=v3_enumerate(c,p,kt_cont_resume(c,k,NULL,kt_int(1)));
        V3Dist r0=v3_enumerate(c,p,kt_cont_resume(c,k,NULL,kt_int(0)));
        r=(V3Dist){prob*r1.hit+(1.0-prob)*r0.hit,prob*r1.mass+(1.0-prob)*r0.mass};
    } else assert(op==V3_OP_REJECT && !k->frames);
    kt_drop(c,&k->hdr);
    return r;
}
static void v3_sprinkler_test(void) {
    KtCtx *c=kt_ctx_new(); assert(c);
    KtPrompt p; kt_prompt_push(c,&p,V3_LBL_DIST,NULL,kt_unit(),NULL);
    SprinklerLocals l0={0,0};
    V3Dist r=v3_enumerate(c,&p,sprinkler_step(c,0,l0,kt_unit()));
    assert(c->status==K_OK && !p.active_conts);
    kt_prompt_pop(c,&p);
    assert(fabs(r.hit-0.16038)<1e-12 && fabs(r.mass-0.44838)<1e-12);
    assert(fabs(r.hit/r.mass-0.16038/0.44838)<1e-12);
    KtStats s=kt_stats(c);
    assert(s.cont_allocs>0 && s.cont_frame_reuses>0);
    cont_no_leaks(c); kt_ctx_free(c);
    puts("PASS v0.3 Bayesian sprinkler multi-shot: 0.16038/0.44838 exact (0 leaks)");
}

/* ---- 2. var + Many: COW inside the continuation, shared outside -------- */
enum { V3_LBL_VAR=0x3200, V3_LBL_MANY=0x3201, V3_OP_CHOOSE=1 };
static void var_frame_drop(KtCtx *c,KtContFrame *f) {
    KtValue x; memcpy(&x,kt_cont_frame_payload(f),sizeof x);
    kt_value_drop(c,x);
}
/* After `choose()`: `x[0] += 1` on the captured local array x, then
 * `y[0] += 1` on the outer var y (the state of an enclosing var prompt, not
 * part of the continuation). Answers x[0]*10 + y[0]. */
static KtValue var_many_resume(KtCtx *c,KtContFrame *f,KtEvidence rev,KtPrompt *rp,KtValue v,int is_multi) { (void)rev; (void)rp;
    (void)v; assert(!f->next);
    KtValue xv; memcpy(&xv,kt_cont_frame_payload(f),sizeof xv);
    KtStorage *x=(KtStorage *)xv.u.p;
    if (is_multi) kt_retain(c,&x->h); /* replay: the frame keeps its x */
    else { KtValue moved=kt_unit(); memcpy(kt_cont_frame_payload(f),&moved,sizeof moved); }
    x=kt_array_set_i64(c,x,0,kt_array_get_i64(c,x,0)+1); /* copies only when shared */
    int64_t local=kt_array_get_i64(c,x,0);
    kt_drop(c,&x->h);
    KtPrompt *pv=kt_prompt_find(c,V3_LBL_VAR,0); assert(pv);
    KtStorage *y=(KtStorage *)kt_prompt_take(c,pv).u.p;
    y=kt_array_set_i64(c,y,0,kt_array_get_i64(c,y,0)+1);
    int64_t outer=kt_array_get_i64(c,y,0);
    KtValue unused;
    kt_prompt_resume(c,pv,kt_unit(),kt_ref(&y->h),&unused);
    return kt_int(local*10+outer);
}
static KtCont *var_many_capture(KtCtx *c,KtPrompt *pm,uint8_t mode,KtStorage **out_x) {
    int64_t zero=0;
    KtStorage *x=kt_array_new_i64(c,&zero,1); /* var x = [0] inside the handled body */
    kt_yield_start(c,pm,V3_OP_CHOOSE,NULL,0);
    KtContFrame *f=kt_cont_frame_new(c,var_many_resume,NULL,var_frame_drop,1,0,(uint32_t)sizeof(KtValue));
    KtValue xv=kt_ref(&x->h); memcpy(kt_cont_frame_payload(f),&xv,sizeof xv);
    kt_yield_push_frame(c,f);
    *out_x=x;
    return kt_yield_claim(c,pm,mode,NULL,NULL,0);
}
static void v3_var_many_test(void) {
    KtCtx *c=kt_ctx_new(); assert(c);
    int64_t zero=0;
    KtPrompt pv; kt_prompt_push(c,&pv,V3_LBL_VAR,NULL,kt_ref(&kt_array_new_i64(c,&zero,1)->h),NULL);
    KtPrompt pm; kt_prompt_push(c,&pm,V3_LBL_MANY,NULL,kt_unit(),NULL);
    KtStorage *x=NULL;
    KtCont *k=var_many_capture(c,&pm,KT_CONT_MULTI,&x);
    assert(k && k->mode==KT_CONT_MULTI && k->state==KT_CONT_ACTIVE && pm.active_conts==k);
    assert(kt_ctx_owns_header(c,&k->hdr) && kt_ctx_owns_header(c,&k->frames->hdr));
    KtValue b1=kt_cont_resume(c,k,NULL,kt_unit());
    KtValue b2=kt_cont_resume(c,k,NULL,kt_unit());
    /* local x: (1, 1), each branch on its own copy; outer y: (1, 2), shared */
    assert(b1.u.i==11 && b2.u.i==12);
    assert(kt_array_get_i64(c,x,0)==0 && kt_unique(&x->h) && kt_unique(&k->frames->hdr));
    assert(k->state==KT_CONT_ACTIVE);
    kt_drop(c,&k->hdr);
    assert(!pm.active_conts);
    kt_prompt_pop(c,&pm);

    /* One-shot: x moves out of the frame and both updates happen in place. */
    kt_prompt_push(c,&pm,V3_LBL_MANY,NULL,kt_unit(),NULL);
    k=var_many_capture(c,&pm,KT_CONT_ONESHOT,&x);
    KtContFrame *fr=k->frames;
    KtStats before=kt_stats(c);
    KtValue b3=kt_cont_resume(c,k,NULL,kt_unit());
    KtStats after=kt_stats(c);
    assert(b3.u.i==13 && after.allocations==before.allocations); /* 0 copies */
    assert(k->state==KT_CONT_CONSUMED && !k->frames && !pm.active_conts);
    assert(!kt_ctx_owns_header(c,&fr->hdr)); /* freed into the frame cache */
    KtContFrame *again=kt_cont_frame_new(c,var_many_resume,NULL,var_frame_drop,0,0,(uint32_t)sizeof(KtValue));
    assert(again==fr && kt_stats(c).cont_frame_reuses==after.cont_frame_reuses+1);
    kt_drop(c,&again->hdr);
    kt_drop(c,&k->hdr);
    kt_prompt_pop(c,&pm);
    kt_prompt_pop(c,&pv);
    cont_no_leaks(c); kt_ctx_free(c);
    puts("PASS v0.3 var + Many: local COW (1,1), outer shared var (1,2), one-shot moves in place (0 leaks)");
}

/* ---- 3. Aliased one-shot (rc == 2) still resumes at most once ---------- */
static KtValue add10_resume(KtCtx *c,KtContFrame *f,KtEvidence rev,KtPrompt *rp,KtValue v,int is_multi) { (void)rev; (void)rp;
    (void)c; (void)is_multi; assert(!f->next);
    return kt_int(v.u.i+10);
}
static void oneshot_alias_entry(KtCtx *c,void *arg) {
    int *stage=arg;
    KtPrompt p; kt_prompt_push(c,&p,0x3300,NULL,kt_unit(),NULL);
    kt_yield_start(c,&p,1,NULL,0);
    kt_yield_push_frame(c,kt_cont_frame_new(c,add10_resume,NULL,NULL,0,0,0));
    KtCont *k=kt_yield_claim(c,&p,KT_CONT_ONESHOT,NULL,NULL,0);
    kt_retain(c,&k->hdr);
    assert(rc_of(&k->hdr)==2);
    assert(kt_cont_resume(c,k,NULL,kt_int(32)).u.i==42);
    assert(k->state==KT_CONT_CONSUMED && !k->linked && !k->frames && rc_of(&k->hdr)==2);
    *stage=1;
    (void)kt_cont_resume(c,k,NULL,kt_int(99)); /* traps KT_ERR_CONT_CONSUMED */
    *stage=2;
}
static void v3_oneshot_alias_test(void) {
    int stage=0;
    cont_expect_trap(oneshot_alias_entry,&stage,KT_ERR_CONT_CONSUMED);
    assert(stage==1);
    puts("PASS v0.3 aliased one-shot (rc == 2) traps KT_ERR_CONT_CONSUMED on 2nd resume (0 leaks)");
}

/* ---- 4. Eager LIFO finally on prompt exit, ABA guard, fatal-trap rule --- */
typedef struct { V3Trace *trace; KtPrompt *top; int64_t tag; } FinLocals;
static void fin_hook(KtCtx *c,KtContFrame *f,KtEvidence rev) { (void)rev;
    FinLocals l; memcpy(&l,kt_cont_frame_payload(f),sizeof l);
    assert(c->status==K_OK && c->prompts==l.top); /* the exiting prompt is still live */
    trace_add(l.trace,(int)l.tag);
}
static KtValue fin_resume(KtCtx *c,KtContFrame *f,KtEvidence rev,KtPrompt *rp,KtValue v,int is_multi) { (void)rev; (void)rp;
    v=kt_cont_frame_resume(c,f->next,rev,rp,v,is_multi);
    if (c->status!=K_OK) return v;
    FinLocals l; memcpy(&l,kt_cont_frame_payload(f),sizeof l);
    return kt_int(v.u.i+l.tag);
}
/* A yield to p through frames tags[0] (innermost) .. tags[n-1]. */
static KtCont *fin_capture(KtCtx *c,KtPrompt *p,uint8_t mode,V3Trace *t,const int64_t *tags,size_t n) {
    kt_yield_start(c,p,7,NULL,0);
    for (size_t i=0;i<n;i++) {
        FinLocals l={t,p,tags[i]};
        KtContFrame *f=kt_cont_frame_new(c,fin_resume,fin_hook,NULL,(uint32_t)i,0,(uint32_t)sizeof l);
        memcpy(kt_cont_frame_payload(f),&l,sizeof l);
        kt_yield_push_frame(c,f);
    }
    return kt_yield_claim(c,p,mode,NULL,NULL,0);
}
static void aba_entry(KtCtx *c,void *arg) {
    V3Trace *t=arg;
    KtPrompt p; kt_prompt_push(c,&p,0x3401,NULL,kt_unit(),NULL);
    int64_t tags[]={1};
    KtCont *k=fin_capture(c,&p,KT_CONT_ONESHOT,t,tags,1);
    assert(kt_cont_resume(c,k,NULL,kt_int(5)).u.i==6 && t->n==0); /* resumed, not unwound */
    uint64_t old_gen=p.generation;
    kt_prompt_pop(c,&p);
    kt_prompt_push(c,&p,0x3401,NULL,kt_unit(),NULL); /* same address, new generation */
    assert(k->prompt==&p && k->prompt_generation==old_gen && p.generation!=old_gen);
    assert(!kt_prompt_is_live(c,&p,old_gen) && kt_prompt_is_live(c,&p,p.generation));
    trace_add(t,100);
    (void)kt_cont_resume(c,k,NULL,kt_int(1)); /* traps KT_ERR_CONT_EXPIRED */
    trace_add(t,200);
}
static void unwound_entry(KtCtx *c,void *arg) {
    V3Trace *t=arg;
    KtPrompt p; kt_prompt_push(c,&p,0x3402,NULL,kt_unit(),NULL);
    int64_t tags[]={1};
    KtCont *k=fin_capture(c,&p,KT_CONT_MULTI,t,tags,1);
    kt_cont_unwind(c,k);
    assert(k->state==KT_CONT_UNWOUND && !k->prompt && !k->linked && t->n==1);
    (void)kt_cont_resume(c,k,NULL,kt_int(0)); /* traps KT_ERR_CONT_EXPIRED */
    trace_add(t,200);
}
static void fatal_trap_entry(KtCtx *c,void *arg) {
    V3Trace *t=arg;
    KtPrompt p; kt_prompt_push(c,&p,0x3403,NULL,kt_unit(),NULL);
    int64_t tags[]={1,2};
    KtCont *k=fin_capture(c,&p,KT_CONT_ONESHOT,t,tags,2);
    kt_drop(c,&k->hdr); /* parked: its finally blocks are still owed */
    kt_trap(c,KT_ERR_EXPLICIT,0,"explicit trap with suspended finally blocks");
}
static void unhandled_yield_entry(KtCtx *c,void *arg) {
    (void)arg;
    KtPrompt p; kt_prompt_push(c,&p,0x3404,NULL,kt_unit(),NULL);
    kt_yield_start(c,&p,1,NULL,0);
    kt_yield_push_frame(c,kt_cont_frame_new(c,add10_resume,NULL,NULL,0,0,0));
    /* returns to kt_ctx_run with the yield unclaimed */
}
static void v3_unwind_and_aba_test(void) {
    KtCtx *c=kt_ctx_new(); assert(c);
    V3Trace t={{0},0};
    KtPrompt outer; kt_prompt_push(c,&outer,0x3400,NULL,kt_unit(),NULL);
    KtPrompt p; kt_prompt_push(c,&p,0x3401,NULL,kt_unit(),NULL);
    int64_t tags1[]={3,2,1}, tags2[]={5,4}, tags3[]={7,6};
    KtCont *k1=fin_capture(c,&p,KT_CONT_ONESHOT,&t,tags1,3);
    kt_retain(c,&k1->hdr); /* an escaped alias */
    KtCont *k2=fin_capture(c,&p,KT_CONT_MULTI,&t,tags2,2);
    KtCont *k3=fin_capture(c,&p,KT_CONT_ONESHOT,&t,tags3,2);
    kt_drop(c,&k3->hdr); /* last reference: parked on p, not skipped */
    assert(p.active_conts==k3 && k3->parked && !kt_ctx_owns_header(c,&k3->hdr));
    kt_prompt_pop(c,&p); /* newest continuation first, innermost frame first */
    int want[]={7,6,5,4,3,2,1};
    assert(t.n==7 && !memcmp(t.v,want,sizeof want));
    assert(k1->state==KT_CONT_UNWOUND && !k1->prompt && !k1->frames && rc_of(&k1->hdr)==2);
    assert(k2->state==KT_CONT_UNWOUND && !k2->prompt && !k2->frames);
    kt_drop(c,&k1->hdr); kt_drop(c,&k1->hdr); kt_drop(c,&k2->hdr);
    kt_prompt_pop(c,&outer);
    cont_no_leaks(c); kt_ctx_free(c);

    V3Trace ta={{0},0};
    cont_expect_trap(aba_entry,&ta,KT_ERR_CONT_EXPIRED);
    assert(ta.n==1 && ta.v[0]==100);
    V3Trace tu={{0},0};
    cont_expect_trap(unwound_entry,&tu,KT_ERR_CONT_EXPIRED);
    assert(tu.n==1 && tu.v[0]==1);
    V3Trace tf={{0},0};
    cont_expect_trap(fatal_trap_entry,&tf,KT_ERR_EXPLICIT);
    assert(tf.n==0); /* fatal-trap rule: no suspended finally ran */
    cont_expect_trap(unhandled_yield_entry,NULL,KT_ERR_INVALID);
    puts("PASS v0.3 eager LIFO finally unwind, parked drop, ABA generation guard, fatal-trap rule (0 leaks)");
}

/* ---- 5. Fable B1: a suspended inner handler is reinstalled to unwind ---- */
enum { V3_LBL_LOG=0x3500, V3_LBL_Y=0x3501 };
/* Log.bump(): the nearest Log handler records its id (its state) and counts. */
static void v3_perform_log(KtCtx *c,V3Trace *t) {
    KtPrompt *h=kt_prompt_find(c,V3_LBL_LOG,0); assert(h);
    KtValue st=kt_prompt_take(c,h);
    trace_add(t,(int)st.u.i);
    KtValue unused;
    kt_prompt_resume(c,h,kt_unit(),kt_int(st.u.i+1),&unused);
}
typedef struct { V3Trace *trace; } InnermostLocals;
typedef struct { KtPromptSaved saved; V3Trace *trace; } InnerHandlerLocals;
static void innermost_finally(KtCtx *c,KtContFrame *f,KtEvidence rev) { (void)rev;
    InnermostLocals l; memcpy(&l,kt_cont_frame_payload(f),sizeof l);
    v3_perform_log(c,l.trace); /* must reach InnerHandler, not the outer Log handler */
}
static KtValue innermost_resume(KtCtx *c,KtContFrame *f,KtEvidence rev,KtPrompt *rp,KtValue v,int is_multi) { (void)rev; (void)rp;
    (void)is_multi; assert(!f->next);
    InnermostLocals l; memcpy(&l,kt_cont_frame_payload(f),sizeof l);
    v3_perform_log(c,l.trace);
    return kt_int(v.u.i+1);
}
static void inner_handler_unwind(KtCtx *c,KtContFrame *f,KtEvidence rev) { (void)rev;
    InnerHandlerLocals *l=kt_cont_frame_payload(f);
    KtPrompt inner;
    kt_prompt_restore(c,&inner,&l->saved,NULL,0); /* reinstall the suspended handler */
    kt_cont_unwind_lifo(c,f->next,rev);              /* its body's finally runs under it */
    assert(c->status==K_OK && c->prompts==&inner);
    KtValue st=kt_prompt_take(c,&inner);
    trace_add(l->trace,(int)st.u.i);
    KtValue unused;
    kt_prompt_resume(c,&inner,kt_unit(),st,&unused);
    kt_prompt_pop(c,&inner);
    trace_add(l->trace,-1); /* InnerHandler's own finally, under the outer stack */
    v3_perform_log(c,l->trace);
}
static KtValue inner_handler_resume(KtCtx *c,KtContFrame *f,KtEvidence rev,KtPrompt *rp,KtValue v,int is_multi) { (void)rev; (void)rp;
    InnerHandlerLocals *l=kt_cont_frame_payload(f);
    KtPrompt inner;
    kt_prompt_restore(c,&inner,&l->saved,NULL,is_multi);
    KtValue r=kt_cont_frame_resume(c,f->next,rev,rp,v,is_multi);
    assert(c->status==K_OK && c->prompts==&inner);
    kt_prompt_pop(c,&inner);
    return r;
}
static void inner_handler_drop(KtCtx *c,KtContFrame *f) {
    InnerHandlerLocals *l=kt_cont_frame_payload(f);
    kt_prompt_saved_drop(c,&l->saved);
}
/* `handle Log (id 2000) { try { Y.suspend() } finally { Log.bump() } }`,
 * run until the yield to the Y handler has captured both frames. */
static void inner_handler_body(KtCtx *c,V3Trace *t) {
    KtPrompt inner; kt_prompt_push(c,&inner,V3_LBL_LOG,NULL,kt_int(2000),NULL);
    kt_yield_start(c,kt_prompt_find(c,V3_LBL_Y,0),1,NULL,0);
    InnermostLocals il={t};
    KtContFrame *f=kt_cont_frame_new(c,innermost_resume,innermost_finally,NULL,1,0,(uint32_t)sizeof il);
    memcpy(kt_cont_frame_payload(f),&il,sizeof il);
    kt_yield_push_frame(c,f);
    /* The yield passes through `inner`: suspend it into a prompt frame. */
    assert(c->status==K_YIELD && !kt_yield_pending(c,&inner,NULL,NULL));
    KtContFrame *hf=kt_cont_frame_new(c,inner_handler_resume,inner_handler_unwind,inner_handler_drop,
                                      1,KT_FRAME_FLAG_PROMPT,(uint32_t)sizeof(InnerHandlerLocals));
    InnerHandlerLocals *hl=kt_cont_frame_payload(hf);
    hl->trace=t;
    kt_prompt_suspend(c,&inner,&hl->saved);
    kt_yield_push_frame(c,hf);
}
static void v3_fable_b1_test(void) {
    KtCtx *c=kt_ctx_new(); assert(c);
    V3Trace t={{0},0};
    KtPrompt outer_log; kt_prompt_push(c,&outer_log,V3_LBL_LOG,NULL,kt_int(1000),NULL);
    KtPrompt outer; kt_prompt_push(c,&outer,V3_LBL_Y,NULL,kt_unit(),NULL);
    inner_handler_body(c,&t);
    assert(c->prompts==&outer);
    KtCont *k=kt_yield_claim(c,&outer,KT_CONT_ONESHOT,NULL,NULL,0);
    assert(k && (k->frames->flags&KT_FRAME_FLAG_PROMPT) && k->frames->next && !k->frames->next->next);
    kt_drop(c,&k->hdr); /* OuterHandler's clause discards k: parked until `outer` exits */
    assert(outer.active_conts==k && k->parked);
    kt_prompt_pop(c,&outer);
    /* 2000: the innermost finally's Log reached the reinstalled InnerHandler;
     * 2001: InnerHandler counted it; -1, 1000: InnerHandler's own finally ran
     * after it was popped again, and its Log reached the outer handler. */
    int want[]={2000,2001,-1,1000};
    assert(t.n==4 && !memcmp(t.v,want,sizeof want));
    KtValue st=kt_prompt_take(c,&outer_log), unused;
    assert(st.u.i==1001);
    kt_prompt_resume(c,&outer_log,kt_unit(),st,&unused);
    kt_prompt_pop(c,&outer_log);
    cont_no_leaks(c);

    /* Resuming instead: the restored InnerHandler still catches the Log. */
    t.n=0;
    kt_prompt_push(c,&outer_log,V3_LBL_LOG,NULL,kt_int(1000),NULL);
    kt_prompt_push(c,&outer,V3_LBL_Y,NULL,kt_unit(),NULL);
    inner_handler_body(c,&t);
    k=kt_yield_claim(c,&outer,KT_CONT_ONESHOT,NULL,NULL,0);
    assert(kt_cont_resume(c,k,NULL,kt_int(41)).u.i==42);
    assert(c->prompts==&outer && t.n==1 && t.v[0]==2000);
    kt_drop(c,&k->hdr);
    kt_prompt_pop(c,&outer);
    assert(t.n==1); /* consumed: nothing left to unwind */
    kt_prompt_pop(c,&outer_log);
    cont_no_leaks(c); kt_ctx_free(c);
    puts("PASS v0.3 Fable B1: suspended inner handler reinstalled for its body's finally, then its own (0 leaks)");
}

/* ---- 6. An abort raised in a suspended finally replaces the one in flight */
typedef struct { V3Trace *trace; KtPrompt *abort_to; int64_t tag; } AbortFinLocals;
static void abort_fin(KtCtx *c,KtContFrame *f,KtEvidence rev) { (void)rev;
    AbortFinLocals l; memcpy(&l,kt_cont_frame_payload(f),sizeof l);
    assert(c->status==K_OK); /* a finally starts with no abort in flight */
    trace_add(l.trace,(int)l.tag);
    if (l.abort_to) kt_abort_set(c,l.abort_to,(uint32_t)l.tag,&kt_str_new(c,"new",3)->h);
}
static void v3_abort_replace_test(void) {
    KtCtx *c=kt_ctx_new(); assert(c);
    V3Trace t={{0},0};
    KtPrompt pa; kt_prompt_push(c,&pa,0x3600,NULL,kt_unit(),NULL);
    KtPrompt py; kt_prompt_push(c,&py,0x3601,NULL,kt_unit(),NULL);
    kt_yield_start(c,&py,1,NULL,0);
    AbortFinLocals inner={&t,&pa,2}, outer={&t,NULL,1};
    KtContFrame *fi=kt_cont_frame_new(c,add10_resume,abort_fin,NULL,0,0,(uint32_t)sizeof inner);
    memcpy(kt_cont_frame_payload(fi),&inner,sizeof inner);
    kt_yield_push_frame(c,fi);
    KtContFrame *fo=kt_cont_frame_new(c,add10_resume,abort_fin,NULL,0,0,(uint32_t)sizeof outer);
    memcpy(kt_cont_frame_payload(fo),&outer,sizeof outer);
    kt_yield_push_frame(c,fo);
    KtCont *k=kt_yield_claim(c,&py,KT_CONT_ONESHOT,NULL,NULL,0);
    /* Y's clause aborts to A without resuming k; Y exits. */
    kt_abort_set(c,&pa,77,&kt_str_new(c,"old",3)->h);
    kt_prompt_pop(c,&py);
    int want[]={2,1};
    assert(t.n==2 && !memcmp(t.v,want,sizeof want));
    assert(c->status==K_ABORT && k->state==KT_CONT_UNWOUND);
    uint32_t op=0;
    KtHeader *packet=kt_abort_claim(c,&pa,&op);
    assert(packet && op==2 && c->status==K_OK);
    assert_str_eq_c((const KtStorage *)packet,"new"); /* "old" was dropped */
    kt_drop(c,packet);
    kt_drop(c,&k->hdr);
    kt_prompt_pop(c,&pa);
    cont_no_leaks(c); kt_ctx_free(c);
    puts("PASS v0.3 abort raised in a suspended finally replaces the abort in flight (0 leaks)");
}

/* ---- 7. KtTailBounce: mutual and indirect tail calls in O(1) C stack ---- */
#if defined(__GNUC__) || defined(__clang__)
# define V3_FRAME() ((uintptr_t)__builtin_frame_address(0))
#else
# define V3_FRAME() ((uintptr_t)0)
#endif
typedef struct { uintptr_t lo, hi; uint64_t steps; KtTailFn table[3]; KtPrompt *abort_to; } TcoEnv;
static void tco_note(void *env,uintptr_t fp) {
    TcoEnv *e=env;
    if (!e->steps || fp<e->lo) e->lo=fp;
    if (!e->steps || fp>e->hi) e->hi=fp;
    ++e->steps;
}
static KtTailBounce tco_odd(KtCtx *c,KtValue *a,uint32_t n,void *env);
static KtTailBounce tco_even(KtCtx *c,KtValue *a,uint32_t n,void *env) {
    (void)c; assert(n==2); tco_note(env,V3_FRAME());
    int64_t left=a[0].u.i, acc=a[1].u.i;
    if (!left) return kt_tail_return(a,kt_int(acc+1));
    a[0]=kt_int(left-1); a[1]=kt_int(acc+1);
    return kt_tail_call(tco_odd,env,2);
}
static KtTailBounce tco_odd(KtCtx *c,KtValue *a,uint32_t n,void *env) {
    (void)c; assert(n==2); tco_note(env,V3_FRAME());
    int64_t left=a[0].u.i, acc=a[1].u.i;
    if (!left) return kt_tail_return(a,kt_int(-acc));
    a[0]=kt_int(left-1); a[1]=kt_int(acc+1);
    return kt_tail_call(tco_even,env,2);
}
/* dispatch(n, s, cell): cell[0] += 1 in place, then a tail call through a
 * closure table picked at run time. Answers s*4 + cell[0]%4. */
static KtTailBounce tco_dispatch(KtCtx *c,KtValue *a,uint32_t n,void *env) {
    assert(n==3); tco_note(env,V3_FRAME());
    TcoEnv *e=env;
    int64_t left=a[0].u.i, s=a[1].u.i;
    KtStorage *cellv=(KtStorage *)a[2].u.p;
    cellv=kt_array_set_i64(c,cellv,0,kt_array_get_i64(c,cellv,0)+1);
    if (!left) {
        int64_t count=kt_array_get_i64(c,cellv,0);
        kt_drop(c,&cellv->h);
        return kt_tail_return(a,kt_int(s*4+count%4));
    }
    a[0]=kt_int(left-1); a[1]=kt_int(s+(left&7)); a[2]=kt_ref(&cellv->h);
    return kt_tail_call(e->table[left%3],env,3);
}
static KtTailBounce tco_step(KtValue *a,void *env,int64_t add) {
    tco_note(env,V3_FRAME());
    a[1]=kt_int(a[1].u.i+add);
    return kt_tail_call(tco_dispatch,env,3);
}
static KtTailBounce tco_step_a(KtCtx *c,KtValue *a,uint32_t n,void *env) { (void)c; (void)n; return tco_step(a,env,1); }
static KtTailBounce tco_step_b(KtCtx *c,KtValue *a,uint32_t n,void *env) { (void)c; (void)n; return tco_step(a,env,2); }
static KtTailBounce tco_step_c(KtCtx *c,KtValue *a,uint32_t n,void *env) { (void)c; (void)n; return tco_step(a,env,3); }
/* Aborts mid-chain with an owned argument pending: the trampoline drops it. */
static KtTailBounce tco_abort(KtCtx *c,KtValue *a,uint32_t n,void *env) {
    TcoEnv *e=env;
    (void)n;
    kt_value_drop(c,a[0]);
    kt_abort_set(c,e->abort_to,9,NULL);
    a[0]=kt_ref(&kt_str_new(c,"pending",7)->h);
    return kt_tail_call(tco_abort,env,1);
}
static void v3_tco_test(void) {
    KtCtx *c=kt_ctx_new(); assert(c);
    const int64_t steps=2000000;
    TcoEnv e={0,0,0,{tco_step_a,tco_step_b,tco_step_c},NULL};
    KtValue args[3]={kt_int(steps),kt_int(0),kt_unit()};
    assert(kt_run_tco(c,tco_even,&e,args,2).u.i==steps+1);
    assert(e.steps==(uint64_t)steps+1 && e.hi-e.lo<4096);
    args[0]=kt_int(steps+1); e.steps=0;
    assert(kt_run_tco(c,tco_even,&e,args,2).u.i==-(steps+1));
    assert(e.steps==(uint64_t)steps+2 && e.hi-e.lo<4096);

    int64_t zero=0, expect=0;
    for (int64_t left=steps;left>0;--left) expect+=(left&7)+(left%3)+1;
    args[0]=kt_int(steps); args[1]=kt_int(0); args[2]=kt_ref(&kt_array_new_i64(c,&zero,1)->h);
    e.steps=0;
    KtStats before=kt_stats(c);
    KtValue r=kt_run_tco(c,tco_dispatch,&e,args,3);
    assert(r.u.i==expect*4+(steps+1)%4 && kt_stats(c).allocations==before.allocations);
    assert(e.steps==2*(uint64_t)steps+1 && e.hi-e.lo<4096);

    KtPrompt pa; kt_prompt_push(c,&pa,0x3700,NULL,kt_unit(),NULL);
    e.abort_to=&pa;
    args[0]=kt_ref(&kt_str_new(c,"first",5)->h);
    assert(kt_run_tco(c,tco_abort,&e,args,1).tag==KT_UNIT && c->status==K_ABORT);
    uint32_t op=0;
    assert(!kt_abort_claim(c,&pa,&op) && op==9 && c->status==K_OK);
    kt_prompt_pop(c,&pa);
    cont_no_leaks(c); kt_ctx_free(c);
    puts("PASS v0.3 KtTailBounce: 2M-step mutual + 2M-step indirect closure tail calls in O(1) C stack (0 leaks)");
}

/* ---- Wave 3-2A: detached continuations, clause end, resume state -------- */
static V3Trace w2_trace;
static KtValue w2_add_resume(KtCtx *c,KtContFrame *f,KtEvidence rev,KtPrompt *rp,KtValue v,int is_multi) {
    (void)rev; (void)rp; (void)is_multi; assert(!f->next);
    KtValue st=kt_unit();
    int64_t extra=kt_cont_take_resume_state(c,&st)?st.u.i:0;
    return kt_int(v.u.i+10+extra);
}
static void w2_unwind(KtCtx *c,KtContFrame *f,KtEvidence ev) { (void)c; (void)ev; trace_add(&w2_trace,(int)f->pc); }
/* A yield to p captured as a detached continuation of one frame. */
static KtCont *w2_capture(KtCtx *c,KtPrompt *p,uint8_t mode,uint32_t pc,int hook) {
    KtValue arg=kt_int(3);
    kt_yield_start(c,p,7,&arg,1);
    kt_yield_push_frame(c,kt_cont_frame_new(c,w2_add_resume,hook?w2_unwind:NULL,NULL,pc,0,0));
    assert(kt_yield_pending(c,p,NULL,NULL));
    uint32_t op=0; KtValue got[1]={kt_unit()};
    KtCont *k=kt_yield_claim_detached(c,p,mode,&op,got,1);
    assert(k && c->status==K_OK && op==7 && got[0].u.i==3);
    assert((k->flags&KT_CONT_F_DETACHED) && !k->linked && !p->active_conts);
    return k;
}
static void w2_oneshot_entry(KtCtx *c,void *arg) {
    int *stage=arg;
    KtPrompt p; kt_prompt_push(c,&p,0x3400,NULL,kt_unit(),NULL);
    KtCont *k=w2_capture(c,&p,KT_CONT_ONESHOT,1,1);
    /* A handler state travels to the resumed head frame, once. */
    kt_cont_set_resume_state(c,kt_int(5));
    assert(kt_cont_call(c,&k->hdr,NULL,kt_int(32)).u.i==47);
    assert(k->state==KT_CONT_CONSUMED && (k->flags&KT_CONT_F_RESUMED));
    /* Resumed: the clause's end runs no hook. */
    kt_cont_clause_end(c,k,NULL);
    assert(w2_trace.n==0);
    kt_prompt_pop(c,&p);
    *stage=1;
    (void)kt_cont_resume(c,k,NULL,kt_int(1)); /* KT_ERR_CONT_CONSUMED */
    *stage=2;
}
static void w2_expired_entry(KtCtx *c,void *arg) {
    int *stage=arg;
    KtPrompt p; kt_prompt_push(c,&p,0x3401,NULL,kt_unit(),NULL);
    KtCont *k=w2_capture(c,&p,KT_CONT_ONESHOT,9,1);
    /* Never resumed: the clause's end unwinds it (its finally runs once). */
    kt_cont_clause_end(c,k,NULL);
    kt_cont_clause_end(c,k,NULL);
    assert(k->state==KT_CONT_UNWOUND && !k->frames);
    assert(w2_trace.n==1 && w2_trace.v[0]==9);
    kt_prompt_pop(c,&p);
    *stage=1;
    (void)kt_cont_resume(c,k,NULL,kt_int(1)); /* KT_ERR_CONT_EXPIRED */
    *stage=2;
}
static void w2_uncaught_entry(KtCtx *c,void *arg) {
    (void)arg;
    KtStorage *msg=kt_str_new(c,"too big: 5",10);
    kt_trap_uncaught_throw(c,4,(KtHeader *)(void *)msg);
}
static void w2_fin_yield(KtCtx *c,void *arg) { kt_yield_start(c,(KtPrompt *)arg,1,NULL,0); }
static void w2_fin_yield_entry(KtCtx *c,void *arg) {
    int *stage=arg;
    KtPrompt p; kt_prompt_push(c,&p,0x3402,NULL,kt_unit(),NULL);
    *stage=1;
    (void)kt_finalizer_run(c,w2_fin_yield,&p); /* a yield may not escape a finally */
    *stage=2;
}
static void v3_wave2a_test(void) {
    w2_trace.n=0;
    int stage=0;
    cont_expect_trap(w2_oneshot_entry,&stage,KT_ERR_CONT_CONSUMED);
    assert(stage==1);
    stage=0;
    cont_expect_trap(w2_expired_entry,&stage,KT_ERR_CONT_EXPIRED);
    assert(stage==1);

    /* Multi-shot, no hooks: stays resumable after the clause ends; each
     * resume replays the frame. With a hook and never resumed: unwound. */
    KtCtx *c=kt_ctx_new(); assert(c);
    KtPrompt p; kt_prompt_push(c,&p,0x3403,NULL,kt_unit(),NULL);
    KtCont *k=w2_capture(c,&p,KT_CONT_MULTI,2,0);
    kt_cont_clause_end(c,k,NULL);
    assert(k->state==KT_CONT_ACTIVE && k->frames);
    assert(kt_cont_resume(c,k,NULL,kt_int(1)).u.i==11);
    assert(kt_cont_resume(c,k,NULL,kt_int(2)).u.i==12);
    kt_drop(c,&k->hdr);
    w2_trace.n=0;
    k=w2_capture(c,&p,KT_CONT_MULTI,4,1);
    kt_cont_clause_end(c,k,NULL);
    assert(k->state==KT_CONT_UNWOUND && w2_trace.n==1 && w2_trace.v[0]==4);
    kt_drop(c,&k->hdr);
    /* A replaced or untaken resume state is dropped, not leaked. */
    kt_cont_set_resume_state(c,kt_ref((KtHeader *)(void *)kt_str_new(c,"st",2)));
    kt_cont_set_resume_state(c,kt_ref((KtHeader *)(void *)kt_str_new(c,"st2",3)));
    KtValue st=kt_unit();
    assert(kt_cont_take_resume_state(c,&st) && st.tag==KT_REF);
    kt_value_drop(c,st);
    assert(!kt_cont_take_resume_state(c,&st));
    kt_prompt_pop(c,&p);
    KtStats s=kt_stats(c);
    assert(s.cont_allocs>=2); /* two continuations (plus their frames) */
    cont_no_leaks(c); kt_ctx_free(c);

    /* An uncaught `Throw` traps KT_ERR_UNCAUGHT_THROW with its message. */
    c=kt_ctx_new(); assert(c);
    assert(kt_ctx_run(c,w2_uncaught_entry,NULL)==K_TRAP);
    uint32_t code=0,span=0; const char *msg=NULL;
    assert(kt_ctx_error(c,&code,&span,&msg) && code==KT_ERR_UNCAUGHT_THROW && span==4);
    assert(msg && strcmp(msg,"Uncaught error: too big: 5")==0);
    cont_no_leaks(c); kt_ctx_free(c);

    stage=0;
    cont_expect_trap(w2_fin_yield_entry,&stage,KT_ERR_INVALID);
    assert(stage==1);
    puts("PASS v0.3 Wave 3-2A: detached one-shot CONSUMED/EXPIRED, clause end, multi replay, resume state, uncaught Throw, finalizer yield backstop (0 leaks)");
}

/* A trap raised while a resumed continuation's handler state, a pending
 * abort packet and a yield in flight are all held by the context: the heap
 * goes with the trap, and freeing the context afterwards touches none of
 * them (ASan: no use-after-free). */
static void rc2_trap_entry(KtCtx *c,void *arg) {
    (void)arg;
    KtPrompt p; kt_prompt_push(c,&p,0x3501,NULL,kt_unit(),NULL);
    kt_cont_set_resume_state(c,kt_ref((KtHeader *)(void *)kt_str_new(c,"state",5)));
    c->abort=(KtAbort){&p,p.generation,1,(KtHeader *)(void *)kt_str_new(c,"pkt",3)};
    KtValue arg0=kt_ref((KtHeader *)(void *)kt_str_new(c,"arg",3));
    kt_yield_start(c,&p,1,&arg0,1);
    kt_yield_push_frame(c,kt_cont_frame_new(c,add10_resume,NULL,NULL,0,0,0));
    kt_trap(c,KT_ERR_STACK,7,"trap inside a resumed frame");
}
static void rc2_trap_teardown_test(void) {
    KtCtx *c=kt_ctx_new(); assert(c);
    assert(kt_ctx_run(c,rc2_trap_entry,NULL)==K_TRAP && kt_ctx_poisoned(c));
    assert(!c->has_resume_state && !c->abort.packet && !c->yield.frames && c->yield.nargs==0);
    cont_no_leaks(c);
    kt_ctx_free(c);
    puts("PASS v0.3-rc2: trap teardown clears resume state, abort and yield (no use-after-free in kt_ctx_free)");
}

static void v03_wave1_tests(void) {
    rc2_trap_teardown_test();
    v3_sprinkler_test();
    v3_var_many_test();
    v3_oneshot_alias_test();
    v3_unwind_and_aba_test();
    v3_fable_b1_test();
    v3_abort_replace_test();
    v3_tco_test();
    v3_wave2a_test();
}

/* ker.caps scope probes: `kt_caps_probe` answers a probe with the resolved
 * path when it lies under a granted directory, else with a denial marker;
 * `kt_host_read_file` never dispatches in-band magic probe prefixes. */
static KtStorage *caps_probe_of(KtCtx *c, const char *dirs, const char *path) {
    char buf[1024];
    int n = snprintf(buf, sizeof buf, "dep\001read\001%s", dirs);
    assert(n > 0 && (size_t)n < sizeof buf);
    KtStorage *spec = kt_str_new(c, buf, (size_t)n);
    KtStorage *arg = kt_str_new(c, path, strlen(path));
    KtStorage *out = kt_caps_probe(c, spec, arg);
    assert(out);
    kt_drop(c, &spec->h);
    kt_drop(c, &arg->h);
    return out;
}

static void caps_probe_test(KtCtx *c) {
    char base[] = "/tmp/ker_caps_test_XXXXXX", data[160], ok[192], secret[192], fresh[192], escape[224], dirs[400];
    assert(mkdtemp(base) != NULL);
    snprintf(data, sizeof data, "%s/data", base);
    snprintf(ok, sizeof ok, "%s/ok.txt", data);
    snprintf(secret, sizeof secret, "%s/secret.txt", base);
    snprintf(fresh, sizeof fresh, "%s/new.txt", data);
    snprintf(escape, sizeof escape, "%s/../secret.txt", data);
    (void)mkdir(data, 0700);
    FILE *f = fopen(ok, "w"); assert(f); fputs("fine\n", f); fclose(f);
    f = fopen(secret, "w"); assert(f); fputs("TOP\n", f); fclose(f);
    char *real = realpath(data, NULL); assert(real);
    snprintf(dirs, sizeof dirs, "/nonexistent-dir\002%s", real);
    /* An allowed probe answers with the fully resolved path (/tmp may
     * itself be a symlink, e.g. to /private/tmp on macOS). */
    char real_ok[256], real_fresh[256], real_inner[256];
    snprintf(real_ok, sizeof real_ok, "%s/ok.txt", real);
    snprintf(real_fresh, sizeof real_fresh, "%s/new.txt", real);
    snprintf(real_inner, sizeof real_inner, "%s/inner-target.txt", real);

    KtStorage *a = caps_probe_of(c, dirs, ok);
    assert_str_eq_c(a, real_ok);
    KtStorage *content = NULL, *err = NULL;
    assert(kt_host_read_file(c, a, &content, &err) == KT_IO_OK);
    assert_str_eq_c(content, "fine\n");
    kt_drop(c, &content->h); kt_drop(c, &a->h);

    KtStorage *b = caps_probe_of(c, dirs, fresh); /* not created yet */
    assert_str_eq_c(b, real_fresh);
    kt_drop(c, &b->h);

    /* v0.4-rc3 N2: dangling symlinks are followed to their target. One
     * inside the granted directory resolves there; one leaving it (to a
     * file that does not exist yet) and a symlink loop are denied, and
     * nothing is created outside. */
    char dang_out[224], dang_in[224], loop[224], escaped[224];
    snprintf(dang_out, sizeof dang_out, "%s/dang", data);
    snprintf(dang_in, sizeof dang_in, "%s/inner", data);
    snprintf(loop, sizeof loop, "%s/loop", data);
    snprintf(escaped, sizeof escaped, "%s/escaped.txt", base);
    assert(symlink("../escaped.txt", dang_out) == 0);
    assert(symlink("inner-target.txt", dang_in) == 0);
    assert(symlink("loop", loop) == 0);
    KtStorage *in = caps_probe_of(c, dirs, dang_in);
    assert_str_eq_c(in, real_inner);
    kt_drop(c, &in->h);
    const char *dangling[2] = { dang_out, loop };
    for (int i = 0; i < 2; i++) {
        KtStorage *d = caps_probe_of(c, dirs, dangling[i]);
        assert(d->bytes > 11 && memcmp(d->data, "\000ker.caps: ", 11) == 0);
        KtStorage *body = kt_str_new(c, "x", 1);
        err = NULL;
        assert(kt_host_write_file(c, d, body, &err) == KT_IO_PERMISSION_DENIED);
        kt_drop(c, &err->h); kt_drop(c, &body->h); kt_drop(c, &d->h);
    }
    struct stat est;
    assert(lstat(escaped, &est) != 0 && errno == ENOENT);
    assert(unlink(dang_out) == 0);
    assert(unlink(dang_in) == 0);
    assert(unlink(loop) == 0);
    free(real);

    const char *denied_paths[3] = { secret, escape, "" };
    for (int i = 0; i < 3; i++) {
        KtStorage *d = caps_probe_of(c, dirs, denied_paths[i]);
        assert(d->bytes > 11 && memcmp(d->data, "\000ker.caps: ", 11) == 0);
        content = NULL; err = NULL;
        assert(kt_host_read_file(c, d, &content, &err) == KT_IO_PERMISSION_DENIED);
        assert(!content && err);
        kt_drop(c, &err->h);
        KtStorage *body = kt_str_new(c, "x", 1);
        err = NULL;
        assert(kt_host_write_file(c, d, body, &err) == KT_IO_PERMISSION_DENIED);
        assert(err);
        kt_drop(c, &err->h); kt_drop(c, &body->h);
        KtDir *dir = NULL;
        err = NULL;
        assert(kt_dir_open(c, d, 0, &dir, &err) == KT_IO_PERMISSION_DENIED);
        assert(!dir && err);
        kt_drop(c, &err->h);
        kt_drop(c, &d->h);
    }
    /* No granted directory at all. */
    KtStorage *e = caps_probe_of(c, "", ok);
    assert(e->bytes > 11 && memcmp(e->data, "\000ker.caps: ", 11) == 0);
    kt_drop(c, &e->h);

    assert(unlink(ok) == 0);
    assert(unlink(secret) == 0);
    assert(rmdir(data) == 0);
    assert(rmdir(base) == 0);
}

/* v1.2 `Args` / `Env`: a context's argument and environment copies are
 * malloc-owned outside its slab, so a trap's bulk free leaves them;
 * kt_ctx_new_child copies them and kt_ctx_free frees them. */
static void v12_args_trap_entry(KtCtx *c, void *arg) {
    (void)arg;
    KtStorage *a=kt_host_args(c); (void)a;
    kt_fail_after(c,0); (void)kt_cons(c,NULL,1);
    abort();
}
static int v12_env_is(KtCtx *c, const char *name, int32_t want_st, int want_present, const char *want) {
    uint8_t pr=9; KtStorage *v=NULL,*e=NULL,*p=NULL;
    KtStorage *n=kt_str_new(c,name,strlen(name));
    int32_t st=kt_host_env_var(c,n,&pr,&v,&e,&p);
    int ok=st==want_st && (int)pr==want_present && v && e && p;
    if (ok && want) ok=v->bytes==strlen(want) && !memcmp(v->data,want,strlen(want));
    if (ok && st!=KT_IO_OK) ok=e->bytes>0;
    kt_drop(c,&n->h); kt_drop(c,&v->h); kt_drop(c,&e->h); kt_drop(c,&p->h);
    return ok;
}
static void v12_host_args_env_test(void) {
    KtCtx *c=kt_ctx_new(); assert(c);
    KtStorage *none=kt_host_args(c); assert(kt_array_len(none)==0); kt_drop(c,&none->h);
    assert(v12_env_is(c,"PATH",KT_IO_OK,0,NULL)); /* no environment until one is set */
    const char *argv[]={"", "--flag", "x"};
    assert(kt_ctx_set_args(c,3,argv)==0);
    const char *env[]={"A=1","EMPTY=","BAD=\xff","NOEQ"};
    assert(kt_ctx_set_env(c,env,4)==0);
    KtStorage *a=kt_host_args(c);
    assert(kt_array_len(a)==3);
    KtValue v1=kt_array_get_val(c,a,1);
    KtStorage *s1=(KtStorage *)(void *)v1.u.p;
    assert(s1->bytes==6 && !memcmp(s1->data,"--flag",6));
    kt_value_drop(c,v1); kt_drop(c,&a->h);
    assert(v12_env_is(c,"A",KT_IO_OK,1,"1"));
    assert(v12_env_is(c,"EMPTY",KT_IO_OK,1,""));
    assert(v12_env_is(c,"UNSET",KT_IO_OK,0,NULL));
    assert(v12_env_is(c,"NOEQ",KT_IO_OK,0,NULL));
    assert(v12_env_is(c,"BAD",KT_IO_INVALID_INPUT,0,NULL));
    assert(v12_env_is(c,"",KT_IO_INVALID_INPUT,0,NULL));
    assert(v12_env_is(c,"A=1",KT_IO_INVALID_INPUT,0,NULL));
    /* the env_vars scope check: exact names, a marker otherwise */
    KtStorage *spec=kt_str_new(c,"dep\001A\002EMPTY",11), *nm=kt_str_new(c,"A",1), *nm2=kt_str_new(c,"a",1);
    KtStorage *ok=kt_caps_check_env(c,spec,nm), *no=kt_caps_check_env(c,spec,nm2);
    assert(ok->bytes==1 && ((const char *)ok->data)[0]=='A');
    assert(no->bytes>11 && !memcmp(no->data,"\000ker.caps: E_ENV_DENIED",23));
    uint8_t pr=9; KtStorage *v=NULL,*e=NULL,*p=NULL;
    assert(kt_host_env_var(c,no,&pr,&v,&e,&p)==KT_IO_PERMISSION_DENIED && pr==0 && p->bytes==0);
    assert(e->bytes>12 && !memcmp(e->data,"E_ENV_DENIED",12));
    kt_drop(c,&v->h); kt_drop(c,&e->h); kt_drop(c,&p->h);
    kt_drop(c,&spec->h); kt_drop(c,&nm->h); kt_drop(c,&nm2->h); kt_drop(c,&ok->h); kt_drop(c,&no->h);
    no_leaks(c);
    /* a child context carries copies */
    KtCtx *k=kt_ctx_new_child(c); assert(k);
    assert(k->host_argc==3 && k->host_argv[1]!=c->host_argv[1] && !strcmp(k->host_argv[1],"--flag"));
    assert(k->host_env_isolated==1 && k->host_env_len==4 && !strcmp(k->host_env[0],"A=1") && k->host_env[4]==NULL);
    assert(v12_env_is(k,"A",KT_IO_OK,1,"1"));
    kt_ctx_free(k);
    /* a trap's bulk free leaves them */
    assert(kt_ctx_run(c,v12_args_trap_entry,NULL)==K_TRAP);
    assert(c->host_argc==3 && !strcmp(c->host_argv[2],"x") && c->host_env_len==4 && !strcmp(c->host_env[1],"EMPTY="));
    no_leaks(c);
    kt_ctx_free(c);
    /* the process environment is snapshotted once */
    assert(setenv("KER_V12_C_TEST","first",1)==0);
    KtCtx *d=kt_ctx_new(); assert(d);
    assert(kt_ctx_inherit_env(d)==0 && d->host_env_isolated==0);
    assert(setenv("KER_V12_C_TEST","second",1)==0);
    assert(v12_env_is(d,"KER_V12_C_TEST",KT_IO_OK,1,"first"));
    KtCtx *d2=kt_ctx_new(); assert(d2 && kt_ctx_inherit_env(d2)==0);
    assert(v12_env_is(d2,"KER_V12_C_TEST",KT_IO_OK,1,"first"));
    kt_ctx_free(d2); kt_ctx_free(d);
    puts("PASS v1.2 Args/Env: context copies outside the slab (child copy, trap, free), env_var results, env_vars check, process snapshot");
}

/* v1.2 Wave 6A (DB-1): the dynamic ker.caps scope. Entering pushes an
 * entry of packages (in order, once each) and returns a token that names it;
 * leaving pops that entry and what is above it; a child context starts in
 * its parent's scope; view lists the active packages a table restricts; path
 * probes once per such package, and the first refusal stands. Everything is
 * outside the slab (no leak on free). */
static int v12_has(const KtStorage *s, const char *needle) {
    size_t n = strlen(needle);
    for (size_t i = 0; i + n <= (size_t)s->bytes; i++)
        if (memcmp((const char *)s->data + i, needle, n) == 0) return 1;
    return 0;
}
static void v12_caps_dyn_test(void) {
    KtCtx *c=kt_ctx_new(); assert(c);
    char base[] = "/tmp/ker_caps_dyn_XXXXXX", adir[160], bdir[160], fa[192], fb[192];
    assert(mkdtemp(base) != NULL);
    snprintf(adir,sizeof adir,"%s/a",base); snprintf(bdir,sizeof bdir,"%s/b",base);
    (void)mkdir(adir,0700); (void)mkdir(bdir,0700);
    snprintf(fa,sizeof fa,"%s/x.txt",adir); snprintf(fb,sizeof fb,"%s/y.txt",bdir);
    FILE *f=fopen(fa,"w"); assert(f); fputs("a\n",f); fclose(f);
    f=fopen(fb,"w"); assert(f); fputs("b\n",f); fclose(f);
    char *ra=realpath(adir,NULL), *rb=realpath(bdir,NULL); assert(ra && rb);
    char table[1024], real_fa[256], real_fb[256], view_b[600], view_ba[1024];
    int tn=snprintf(table,sizeof table,"pa\001%s\003pb\001%s\002%s",ra,ra,rb); assert(tn>0 && (size_t)tn<sizeof table);
    snprintf(real_fa,sizeof real_fa,"%s/x.txt",ra); snprintf(real_fb,sizeof real_fb,"%s/y.txt",rb);
    snprintf(view_b,sizeof view_b,"\003pb\001%s\002%s",ra,rb);
    snprintf(view_ba,sizeof view_ba,"\003pb\001%s\002%s\003pa\001%s",ra,rb,ra);
    KtStorage *t=kt_str_new(c,table,(size_t)tn), *mode=kt_str_new(c,"read",4);
    KtStorage *pa_path=kt_str_new(c,fa,strlen(fa)), *pb_path=kt_str_new(c,fb,strlen(fb));

    /* No active package: paths pass through unprobed, the view is empty. */
    KtStorage *r=kt_caps_dyn_path(c,t,mode,pb_path); assert_str_eq_c(r,fb); kt_drop(c,&r->h);
    r=kt_caps_dyn_view(c,t); assert_str_eq_c(r,""); kt_drop(c,&r->h);

    KtStorage *b=kt_str_new(c,"pb",2), *abz=kt_str_new(c,"pa\001pb\001pz",8);
    KtStorage *prev0=kt_caps_dyn_enter(c,b);
    r=kt_caps_dyn_path(c,t,mode,pb_path); assert_str_eq_c(r,real_fb); kt_drop(c,&r->h);
    r=kt_caps_dyn_view(c,t); assert_str_eq_c(r,view_b); kt_drop(c,&r->h);
    /* pb is already active; pa joins after it; pz restricts nothing here. */
    KtStorage *prev1=kt_caps_dyn_enter(c,abz);
    r=kt_caps_dyn_view(c,t); assert_str_eq_c(r,view_ba); kt_drop(c,&r->h);
    r=kt_caps_dyn_path(c,t,mode,pa_path); assert_str_eq_c(r,real_fa); kt_drop(c,&r->h);
    r=kt_caps_dyn_path(c,t,mode,pb_path);
    assert(r->bytes>11 && memcmp(r->data,"\000ker.caps: ",11)==0 && v12_has(r,"`pa`") && !v12_has(r,"`pb`"));
    KtStorage *content=NULL,*err=NULL;
    assert(kt_host_read_file(c,r,&content,&err)==KT_IO_PERMISSION_DENIED && !content && err);
    kt_drop(c,&err->h); kt_drop(c,&r->h);
    /* A child (an isolate's context) starts in the same scope, and owns its copy. */
    KtCtx *k=kt_ctx_new_child(c); assert(k);
    KtStorage *kt=kt_str_new(k,table,(size_t)tn);
    r=kt_caps_dyn_view(k,kt); assert_str_eq_c(r,view_ba); kt_drop(k,&r->h); kt_drop(k,&kt->h);
    kt_ctx_free(k);
    /* Leaving pops each entry in turn. */
    kt_caps_dyn_leave(c,prev1); kt_drop(c,&prev1->h);
    r=kt_caps_dyn_view(c,t); assert_str_eq_c(r,view_b); kt_drop(c,&r->h);
    r=kt_caps_dyn_path(c,t,mode,pb_path); assert_str_eq_c(r,real_fb); kt_drop(c,&r->h);
    kt_caps_dyn_leave(c,prev0); kt_drop(c,&prev0->h);
    r=kt_caps_dyn_view(c,t); assert_str_eq_c(r,""); kt_drop(c,&r->h);
    r=kt_caps_dyn_path(c,t,mode,pb_path); assert_str_eq_c(r,fb); kt_drop(c,&r->h);
    /* A scope still active when its context is freed is freed with it. */
    KtStorage *prev2=kt_caps_dyn_enter(c,abz); kt_drop(c,&prev2->h);

    kt_drop(c,&b->h); kt_drop(c,&abz->h); kt_drop(c,&t->h); kt_drop(c,&mode->h);
    kt_drop(c,&pa_path->h); kt_drop(c,&pb_path->h);
    kt_ctx_free(c);
    free(ra); free(rb);
    assert(unlink(fa)==0 && unlink(fb)==0 && rmdir(adir)==0 && rmdir(bdir)==0 && rmdir(base)==0);
    puts("PASS v1.2 Wave 6A dynamic ker.caps scope: enter/leave union and restore, per-package probes (first refusal stands), view, child copy");
}

/* `net_hosts` patterns: the cases host_matches in src/pkg/caps.rs also runs. */
static void host_match_test(void) {
    static const struct { const char *pattern, *host; int matches; } cases[] = {
#define HOST_CASE(pattern, host, matches) { pattern, host, matches },
#include "test_host_cases.h"
#undef HOST_CASE
    };
    size_t n = sizeof cases / sizeof *cases;
    for (size_t i = 0; i < n; i++) {
        const char *p = cases[i].pattern, *h = cases[i].host;
        if (kt_host_matches(p, strlen(p), h, strlen(h)) != cases[i].matches) {
            fprintf(stderr, "pattern `%s`, host `%s`: expected %d\n", p, h, cases[i].matches);
            abort();
        }
    }
    printf("PASS %zu host pattern cases\n", n);
}

int main(void) {
    KtCtx *c=kt_ctx_new(); assert(c);
    uint64_t key[]={UINT64_C(0x0706050403020100),UINT64_C(0x0f0e0d0c0b0a0908)};
    assert(kt_siphash13(key,NULL,0)==UINT64_C(0xabac0158050fc4dc));
    test_key(c); rc_test(c); storage_test(c); traps(c); dict_test(c); collision_refs(c); raw_ref_dict_test(c); ord_test(c); sorted_int_test(c);
    edge_keys(c); sorted_float_test(c); sorted_strings(c,&strings,KT_DTYPE_STRING);
    sorted_strings(c,&bytes_ord,KT_DTYPE_BYTES); generic_test(c); deterministic_test(); reject_entry_test(c); tape_test(c);
    review_fixes_test(c);
    stats_and_globals_test();
    million_cons_drop_test(c);
    array_test(c);
    string_and_format_test(c);
    numeric_test(c);
    host_and_dir_test(c);
    set_test(c);
    rc2_audit_test();
    v03_wave1_tests();
    caps_probe_test(c);
    v12_host_args_env_test();
    v12_caps_dyn_test();
    host_match_test();
    kt_ctx_free(c);
    puts("ALL RUNTIME V2 TESTS PASSED");
    return 0;
}
