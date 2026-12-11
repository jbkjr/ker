#if defined(__APPLE__)
# ifndef _DARWIN_C_SOURCE
#  define _DARWIN_C_SOURCE 1
# endif
#elif defined(__linux__)
# ifndef _GNU_SOURCE
#  define _GNU_SOURCE 1
# endif
#else
# ifndef _POSIX_C_SOURCE
#  define _POSIX_C_SOURCE 200809L
# endif
#endif
#include "rt_net.h"
#include "rt_async.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <time.h>
#include <poll.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__) || defined(__DragonFly__)
# include <sys/event.h>
# define KT_REACTOR_KQUEUE 1
#elif defined(__linux__)
# include <sys/epoll.h>
# define KT_REACTOR_EPOLL 1
#else
# error "rt_net: this platform has neither kqueue nor epoll"
#endif

int64_t kt_monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + (int64_t)(ts.tv_nsec / 1000000);
}

static int fd_flags(int fd) {
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl < 0 || fcntl(fd, F_SETFL, fl | O_NONBLOCK) < 0) return -1;
    int fdf = fcntl(fd, F_GETFD, 0);
    if (fdf < 0 || fcntl(fd, F_SETFD, fdf | FD_CLOEXEC) < 0) return -1;
    return 0;
}

/* ======================================================================
 * Reactor
 * ====================================================================== */

typedef struct { uint32_t events; void *udata; } Interest;
struct KtReactor {
    int fd, wake_r, wake_w;
    Interest *slots; size_t nslots;
};

const char *kt_reactor_backend(void) {
#if defined(KT_REACTOR_KQUEUE)
    return "kqueue";
#else
    return "epoll";
#endif
}

static int os_watch(KtReactor *r, int fd, uint32_t had, uint32_t want) {
#if defined(KT_REACTOR_KQUEUE)
    struct kevent ch[2]; int n = 0;
    if (want & KT_EV_READ) { EV_SET(&ch[n], (uintptr_t)fd, EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, NULL); ++n; }
    if (want & KT_EV_WRITE) { EV_SET(&ch[n], (uintptr_t)fd, EVFILT_WRITE, EV_ADD | EV_ENABLE, 0, 0, NULL); ++n; }
    if (n && kevent(r->fd, ch, n, NULL, 0, NULL) != 0) return errno;
    /* A delete may fail harmlessly (the fd was closed, which drops it). */
    if ((had & KT_EV_READ) && !(want & KT_EV_READ)) {
        EV_SET(&ch[0], (uintptr_t)fd, EVFILT_READ, EV_DELETE, 0, 0, NULL);
        (void)kevent(r->fd, ch, 1, NULL, 0, NULL);
    }
    if ((had & KT_EV_WRITE) && !(want & KT_EV_WRITE)) {
        EV_SET(&ch[0], (uintptr_t)fd, EVFILT_WRITE, EV_DELETE, 0, 0, NULL);
        (void)kevent(r->fd, ch, 1, NULL, 0, NULL);
    }
    return 0;
#else
    struct epoll_event ev;
    memset(&ev, 0, sizeof ev);
    ev.events = ((want & KT_EV_READ) ? (uint32_t)EPOLLIN : 0u) | ((want & KT_EV_WRITE) ? (uint32_t)EPOLLOUT : 0u);
    ev.data.fd = fd;
    if (!want) { if (had) (void)epoll_ctl(r->fd, EPOLL_CTL_DEL, fd, &ev); return 0; }
    /* had may be stale (the fd was closed and reused): fall back either way. */
    if (epoll_ctl(r->fd, had ? EPOLL_CTL_MOD : EPOLL_CTL_ADD, fd, &ev) == 0) return 0;
    if (errno == ENOENT && epoll_ctl(r->fd, EPOLL_CTL_ADD, fd, &ev) == 0) return 0;
    if (errno == EEXIST && epoll_ctl(r->fd, EPOLL_CTL_MOD, fd, &ev) == 0) return 0;
    return errno;
#endif
}

KtReactor *kt_reactor_new(void) {
    KtReactor *r = calloc(1, sizeof *r);
    if (!r) { errno = ENOMEM; return NULL; }
    r->fd = r->wake_r = r->wake_w = -1;
#if defined(KT_REACTOR_KQUEUE)
    r->fd = kqueue();
    if (r->fd >= 0) (void)fcntl(r->fd, F_SETFD, FD_CLOEXEC);
#else
    r->fd = epoll_create1(EPOLL_CLOEXEC);
#endif
    int p[2];
    if (r->fd < 0 || pipe(p) != 0) goto fail;
    r->wake_r = p[0]; r->wake_w = p[1];
    if (fd_flags(r->wake_r) || fd_flags(r->wake_w)) goto fail;
    if (os_watch(r, r->wake_r, 0, KT_EV_READ) != 0) goto fail;
    return r;
fail: {
        int e = errno;
        kt_reactor_free(r);
        errno = e ? e : EIO;
        return NULL;
    }
}
void kt_reactor_free(KtReactor *r) {
    if (!r) return;
    if (r->fd >= 0) close(r->fd);
    if (r->wake_r >= 0) close(r->wake_r);
    if (r->wake_w >= 0) close(r->wake_w);
    free(r->slots); free(r);
}
int kt_reactor_set(KtReactor *r, int fd, uint32_t events, void *udata) {
    if (fd < 0 || fd == r->wake_r || fd == r->wake_w) return EBADF;
    events &= KT_EV_READ | KT_EV_WRITE;
    if ((size_t)fd >= r->nslots) {
        if (!events) return 0;
        size_t n = r->nslots ? r->nslots : 64;
        while (n <= (size_t)fd) n *= 2;
        Interest *s = realloc(r->slots, n * sizeof *s);
        if (!s) return ENOMEM;
        memset(s + r->nslots, 0, (n - r->nslots) * sizeof *s);
        r->slots = s; r->nslots = n;
    }
    Interest *s = &r->slots[fd];
    int e = os_watch(r, fd, s->events, events);
    if (e) return e;
    s->events = events; s->udata = events ? udata : NULL;
    return 0;
}
static void drain_wake(KtReactor *r) {
    unsigned char buf[64];
    while (read(r->wake_r, buf, sizeof buf) > 0) {}
}
void kt_reactor_wake(KtReactor *r) {
    unsigned char b = 1;
    ssize_t w = write(r->wake_w, &b, 1); /* full pipe (EAGAIN): a wake is pending anyway */
    (void)w;
}
int kt_reactor_wait(KtReactor *r, KtReactorEvent *out, int max, int timeout_ms) {
    if (max <= 0) { errno = EINVAL; return -1; }
    int cap = max < 64 ? max : 64, k = 0;
#if defined(KT_REACTOR_KQUEUE)
    struct kevent evs[64];
    struct timespec ts, *tp = NULL;
    if (timeout_ms >= 0) { ts.tv_sec = timeout_ms / 1000; ts.tv_nsec = (long)(timeout_ms % 1000) * 1000000L; tp = &ts; }
    int n = kevent(r->fd, NULL, 0, evs, cap, tp);
    if (n < 0) return errno == EINTR ? 0 : -1;
    for (int i = 0; i < n; i++) {
        int fd = (int)evs[i].ident;
        if (fd == r->wake_r) { drain_wake(r); continue; }
        uint32_t e = evs[i].filter == EVFILT_READ ? KT_EV_READ : evs[i].filter == EVFILT_WRITE ? KT_EV_WRITE : 0u;
        if (evs[i].flags & EV_EOF) e |= KT_EV_HUP;
        if (evs[i].flags & EV_ERROR) e |= KT_EV_ERROR;
        void *ud = (size_t)fd < r->nslots ? r->slots[fd].udata : NULL;
        out[k++] = (KtReactorEvent){ fd, e, ud };
    }
#else
    struct epoll_event evs[64];
    int n = epoll_wait(r->fd, evs, cap, timeout_ms < 0 ? -1 : timeout_ms);
    if (n < 0) return errno == EINTR ? 0 : -1;
    for (int i = 0; i < n; i++) {
        int fd = evs[i].data.fd;
        if (fd == r->wake_r) { drain_wake(r); continue; }
        uint32_t m = evs[i].events, e = 0;
        uint32_t want = (size_t)fd < r->nslots ? r->slots[fd].events : 0u;
        if (m & EPOLLIN) e |= KT_EV_READ;
        if (m & EPOLLOUT) e |= KT_EV_WRITE;
        if (m & EPOLLHUP) e |= KT_EV_HUP | want; /* wake readers and writers alike */
        if (m & EPOLLERR) e |= KT_EV_ERROR | want;
        void *ud = (size_t)fd < r->nslots ? r->slots[fd].udata : NULL;
        out[k++] = (KtReactorEvent){ fd, e, ud };
    }
#endif
    return k;
}

/* ======================================================================
 * Net policy
 * ====================================================================== */

typedef struct {
    uint8_t family, prefix;   /* family 4 or 6; prefix in bits */
    uint8_t addr[16];         /* network order, zeroed past prefix */
    uint16_t lo, hi;
    uint32_t ops;
} Rule;
struct KtNetPolicy { size_t n; Rule rules[]; };

const char *kt_net_error_name(int code) {
    switch (code) {
    case KT_NET_OK: return "OK";
    case KT_NET_E_DENIED: return "E_NET_DENIED";
    case KT_NET_E_INVALID: return "E_NET_INVALID";
    case KT_NET_E_IO: return "E_NET_IO";
    case KT_NET_E_TIMEOUT: return "E_NET_TIMEOUT";
    case KT_NET_E_CANCELLED: return "E_NET_CANCELLED";
    case KT_NET_E_CLOSED: return "E_NET_CLOSED";
    case KT_NET_E_PENDING: return "E_NET_PENDING";
    case KT_NET_E_NOMEM: return "E_NET_NOMEM";
    default: return "E_NET_UNKNOWN";
    }
}

static const uint8_t v4_mapped_prefix[12] = { 0,0,0,0,0,0,0,0,0,0,0xff,0xff };
/* A host literal: family and address. "localhost" is 127.0.0.1. An
 * IPv4-mapped IPv6 address is the IPv4 address it maps (so IPv4 rules
 * govern it). 0 when host is not a literal. */
static int parse_host(const char *host, uint8_t *family, uint8_t addr[16]) {
    if (!host) return 0;
    memset(addr, 0, 16);
    if (!strcmp(host, "localhost")) { *family = 4; addr[0] = 127; addr[3] = 1; return 1; }
    struct in_addr a4; struct in6_addr a6;
    if (inet_pton(AF_INET, host, &a4) == 1) { *family = 4; memcpy(addr, &a4, 4); return 1; }
    if (inet_pton(AF_INET6, host, &a6) == 1) {
        if (!memcmp(&a6, v4_mapped_prefix, 12)) { *family = 4; memcpy(addr, (const uint8_t *)&a6 + 12, 4); return 1; }
        *family = 6; memcpy(addr, &a6, 16); return 1;
    }
    return 0;
}
static int prefix_match(const uint8_t *net, const uint8_t *addr, unsigned bits) {
    unsigned full = bits / 8, rest = bits % 8;
    if (memcmp(net, addr, full)) return 0;
    if (!rest) return 1;
    uint8_t mask = (uint8_t)(0xffu << (8 - rest));
    return (net[full] & mask) == (addr[full] & mask);
}
static void mask_addr(uint8_t *addr, unsigned bits, unsigned width) {
    for (unsigned i = 0; i < width / 8; i++) {
        unsigned lo = i * 8;
        if (lo >= bits) addr[i] = 0;
        else if (bits - lo < 8) addr[i] &= (uint8_t)(0xffu << (8 - (bits - lo)));
    }
}
/* Expands one KtNetRule into 1 or 2 internal rules; 0 when invalid. */
static size_t parse_rule(const KtNetRule *in, Rule out[2]) {
    if (!in->host || in->port_lo > in->port_hi || !in->ops || (in->ops & ~(KT_NET_CONNECT | KT_NET_LISTEN)))
        return 0;
    Rule base;
    memset(&base, 0, sizeof base);
    base.lo = in->port_lo; base.hi = in->port_hi; base.ops = in->ops;
    if (!strcmp(in->host, "localhost")) {
        out[0] = base; out[0].family = 4; out[0].prefix = 32; out[0].addr[0] = 127; out[0].addr[3] = 1;
        out[1] = base; out[1].family = 6; out[1].prefix = 128; out[1].addr[15] = 1;
        return 2;
    }
    char buf[64];
    size_t len = strlen(in->host);
    if (len == 0 || len >= sizeof buf) return 0;
    memcpy(buf, in->host, len + 1);
    long prefix = -1;
    char *slash = strchr(buf, '/');
    if (slash) {
        *slash = '\0';
        char *end = NULL;
        errno = 0;
        prefix = strtol(slash + 1, &end, 10);
        if (errno || end == slash + 1 || *end || prefix < 0) return 0;
    }
    struct in_addr a4; struct in6_addr a6;
    out[0] = base;
    if (inet_pton(AF_INET, buf, &a4) == 1) {
        if (prefix > 32) return 0;
        out[0].family = 4; out[0].prefix = (uint8_t)(prefix < 0 ? 32 : prefix);
        memcpy(out[0].addr, &a4, 4); mask_addr(out[0].addr, out[0].prefix, 32);
        return 1;
    }
    if (inet_pton(AF_INET6, buf, &a6) == 1) {
        if (prefix > 128) return 0;
        out[0].family = 6; out[0].prefix = (uint8_t)(prefix < 0 ? 128 : prefix);
        memcpy(out[0].addr, &a6, 16); mask_addr(out[0].addr, out[0].prefix, 128);
        return 1;
    }
    return 0;
}
static KtNetPolicy *policy_alloc(size_t n) {
    if (n > (SIZE_MAX - sizeof(KtNetPolicy)) / sizeof(Rule)) return NULL;
    KtNetPolicy *p = calloc(1, sizeof *p + n * sizeof(Rule));
    return p;
}
/* Parses n rules into a fresh array of at most 2n entries. */
static Rule *parse_rules(const KtNetRule *rules, size_t n, size_t *count, int *err) {
    *count = 0;
    if (n && !rules) { *err = KT_NET_E_INVALID; return NULL; }
    if (n > SIZE_MAX / (2 * sizeof(Rule))) { *err = KT_NET_E_NOMEM; return NULL; }
    Rule *r = calloc(n ? 2 * n : 1, sizeof *r);
    if (!r) { *err = KT_NET_E_NOMEM; return NULL; }
    for (size_t i = 0; i < n; i++) {
        size_t k = parse_rule(&rules[i], r + *count);
        if (!k) { free(r); *err = KT_NET_E_INVALID; return NULL; }
        *count += k;
    }
    return r;
}
KtNetPolicy *kt_net_policy_new(const KtNetRule *rules, size_t n, int *err) {
    int e = KT_NET_OK; size_t cnt;
    Rule *r = parse_rules(rules, n, &cnt, &e);
    KtNetPolicy *p = r ? policy_alloc(cnt) : NULL;
    if (!p) { free(r); if (err) *err = e ? e : KT_NET_E_NOMEM; return NULL; }
    p->n = cnt;
    if (cnt) memcpy(p->rules, r, cnt * sizeof *r);
    free(r);
    if (err) *err = KT_NET_OK;
    return p;
}
/* a ∩ b into *out (address prefix, ports, ops); 0 when empty. */
static int rule_meet(const Rule *a, const Rule *b, Rule *out) {
    if (a->family != b->family) return 0;
    const Rule *wide = a->prefix <= b->prefix ? a : b, *narrow = wide == a ? b : a;
    if (!prefix_match(wide->addr, narrow->addr, wide->prefix)) return 0;
    uint16_t lo = a->lo > b->lo ? a->lo : b->lo, hi = a->hi < b->hi ? a->hi : b->hi;
    uint32_t ops = a->ops & b->ops;
    if (lo > hi || !ops) return 0;
    *out = *narrow; out->lo = lo; out->hi = hi; out->ops = ops;
    return 1;
}
KtNetPolicy *kt_net_policy_attenuate(const KtNetPolicy *parent, const KtNetRule *rules, size_t n, int *err) {
    if (!parent) { if (err) *err = KT_NET_E_INVALID; return NULL; }
    int e = KT_NET_OK; size_t cnt;
    Rule *req = parse_rules(rules, n, &cnt, &e);
    if (!req) { if (err) *err = e; return NULL; }
    size_t cap = parent->n && cnt > SIZE_MAX / parent->n ? 0 : parent->n * cnt;
    KtNetPolicy *p = policy_alloc(cap);
    if (!p || (parent->n && cnt && !cap)) { free(p); free(req); if (err) *err = KT_NET_E_NOMEM; return NULL; }
    for (size_t i = 0; i < parent->n; i++)
        for (size_t k = 0; k < cnt; k++)
            if (rule_meet(&parent->rules[i], &req[k], &p->rules[p->n])) ++p->n;
    free(req);
    if (err) *err = KT_NET_OK;
    return p;
}
void kt_net_policy_free(KtNetPolicy *p) { free(p); }
size_t kt_net_policy_rule_count(const KtNetPolicy *p) { return p ? p->n : 0; }
static int policy_allows(const KtNetPolicy *p, uint8_t family, const uint8_t addr[16], uint16_t port, uint32_t op) {
    if (!p) return 0;
    for (size_t i = 0; i < p->n; i++) {
        const Rule *r = &p->rules[i];
        if (r->family == family && (r->ops & op) && port >= r->lo && port <= r->hi &&
            prefix_match(r->addr, addr, r->prefix)) return 1;
    }
    return 0;
}
int kt_net_policy_check(const KtNetPolicy *p, const char *host, uint16_t port, uint32_t op) {
    uint8_t family, addr[16];
    if ((op != KT_NET_CONNECT && op != KT_NET_LISTEN) || !parse_host(host, &family, addr)) return KT_NET_E_INVALID;
    return policy_allows(p, family, addr, port, op) ? KT_NET_OK : KT_NET_E_DENIED;
}

/* ======================================================================
 * Conn@s
 * ====================================================================== */

struct KtConn { int fd, connecting; KtResource *res; };
struct KtListener { int fd; uint16_t port; KtResource *res; };

static void conn_release(void *p) { KtConn *k = p; if (k->fd >= 0) close(k->fd); free(k); }
static void listener_release(void *p) { KtListener *l = p; if (l->fd >= 0) close(l->fd); free(l); }

static socklen_t make_addr(struct sockaddr_storage *ss, uint8_t family, const uint8_t addr[16], uint16_t port) {
    memset(ss, 0, sizeof *ss);
    if (family == 4) {
        struct sockaddr_in *a = (struct sockaddr_in *)(void *)ss;
        a->sin_family = AF_INET; a->sin_port = htons(port); memcpy(&a->sin_addr, addr, 4);
        return (socklen_t)sizeof *a;
    }
    struct sockaddr_in6 *a = (struct sockaddr_in6 *)(void *)ss;
    a->sin6_family = AF_INET6; a->sin6_port = htons(port); memcpy(&a->sin6_addr, addr, 16);
    return (socklen_t)sizeof *a;
}
static int new_socket(uint8_t family) {
    int fd = socket(family == 4 ? AF_INET : AF_INET6, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    if (fd_flags(fd)) { close(fd); return -1; }
#if defined(SO_NOSIGPIPE)
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
    return fd;
}
static int sock_error(int e) {
    switch (e) {
    case EAGAIN:
#if defined(EWOULDBLOCK) && EWOULDBLOCK != EAGAIN
    case EWOULDBLOCK:
#endif
        return KT_NET_E_PENDING;
    case EPIPE: case ECONNRESET: return KT_NET_E_CLOSED;
    case ENOMEM: case ENOBUFS: return KT_NET_E_NOMEM;
    default: return KT_NET_E_IO;
    }
}

int kt_net_listen(KtCtx *c, const KtNetPolicy *p, const char *host, uint16_t port, int backlog, KtListener **out) {
    *out = NULL;
    uint8_t family, addr[16];
    if (!parse_host(host, &family, addr)) return KT_NET_E_INVALID;
    if (!policy_allows(p, family, addr, port, KT_NET_LISTEN)) return KT_NET_E_DENIED; /* before any syscall */
    KtResource *res = kt_resource_reserve(c);
    KtListener *l = calloc(1, sizeof *l);
    if (!l) { kt_resource_disarm(c, res); return KT_NET_E_NOMEM; }
    l->fd = new_socket(family);
    int one = 1, rc = KT_NET_E_IO;
    struct sockaddr_storage ss; socklen_t sl = make_addr(&ss, family, addr, port);
    if (l->fd >= 0 && setsockopt(l->fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one) == 0 &&
        bind(l->fd, (struct sockaddr *)&ss, sl) == 0 && listen(l->fd, backlog > 0 ? backlog : 16) == 0) {
        sl = (socklen_t)sizeof ss;
        if (getsockname(l->fd, (struct sockaddr *)&ss, &sl) == 0) {
            l->port = ntohs(family == 4 ? ((struct sockaddr_in *)(void *)&ss)->sin_port
                                        : ((struct sockaddr_in6 *)(void *)&ss)->sin6_port);
            rc = KT_NET_OK;
        }
    } else if (l->fd >= 0) rc = sock_error(errno);
    if (rc != KT_NET_OK) {
        if (l->fd >= 0) close(l->fd);
        free(l); kt_resource_disarm(c, res);
        return rc;
    }
    l->res = res;
    kt_resource_arm(c, res, listener_release, l);
    *out = l;
    return KT_NET_OK;
}
uint16_t kt_listener_port(const KtListener *l) { return l->port; }
int kt_listener_fd(const KtListener *l) { return l->fd; }
static int conn_adopt(KtCtx *c, int fd, int connecting, KtConn **out) {
    KtResource *res = kt_resource_reserve(c);
    KtConn *k = calloc(1, sizeof *k);
    if (!k) { close(fd); kt_resource_disarm(c, res); return KT_NET_E_NOMEM; }
    k->fd = fd; k->connecting = connecting; k->res = res;
    kt_resource_arm(c, res, conn_release, k);
    *out = k;
    return KT_NET_OK;
}
int kt_listener_accept(KtCtx *c, KtListener *l, KtConn **out) {
    *out = NULL;
    for (;;) {
        int fd = accept(l->fd, NULL, NULL);
        if (fd >= 0) {
            if (fd_flags(fd)) { close(fd); return KT_NET_E_IO; }
#if defined(SO_NOSIGPIPE)
            int one = 1;
            (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
            return conn_adopt(c, fd, 0, out);
        }
        if (errno == EINTR || errno == ECONNABORTED) continue;
        return sock_error(errno);
    }
}
void kt_listener_close(KtCtx *c, KtListener *l) {
    if (!l) return;
    kt_resource_disarm(c, l->res);
    close(l->fd); free(l);
}
int kt_net_connect(KtCtx *c, const KtNetPolicy *p, const char *host, uint16_t port, KtConn **out) {
    *out = NULL;
    uint8_t family, addr[16];
    if (!parse_host(host, &family, addr)) return KT_NET_E_INVALID;
    if (!policy_allows(p, family, addr, port, KT_NET_CONNECT)) return KT_NET_E_DENIED; /* before any syscall */
    int fd = new_socket(family);
    if (fd < 0) return sock_error(errno);
    struct sockaddr_storage ss; socklen_t sl = make_addr(&ss, family, addr, port);
    int rc;
    do rc = connect(fd, (struct sockaddr *)&ss, sl); while (rc < 0 && errno == EINTR);
    if (rc < 0 && errno != EINPROGRESS) { int e = errno; close(fd); return sock_error(e); }
    return conn_adopt(c, fd, rc < 0, out);
}
int kt_conn_connected(KtConn *k) {
    if (!k->connecting) return KT_NET_OK;
    struct pollfd pf = { k->fd, POLLOUT, 0 };
    int n = poll(&pf, 1, 0);
    if (n == 0) return KT_NET_E_PENDING;
    if (n < 0) return errno == EINTR ? KT_NET_E_PENDING : KT_NET_E_IO;
    int err = 0; socklen_t len = (socklen_t)sizeof err;
    if (getsockopt(k->fd, SOL_SOCKET, SO_ERROR, &err, &len) != 0 || err) return KT_NET_E_IO;
    k->connecting = 0;
    return KT_NET_OK;
}
int kt_conn_fd(const KtConn *k) { return k->fd; }
int kt_conn_read(KtConn *k, void *buf, size_t n, size_t *got) {
    *got = 0;
    if (!n) return KT_NET_OK;
    for (;;) {
        ssize_t r = recv(k->fd, buf, n, 0);
        if (r > 0) { *got = (size_t)r; return KT_NET_OK; }
        if (r == 0) return KT_NET_E_CLOSED;
        if (errno == EINTR) continue;
        return sock_error(errno);
    }
}
int kt_conn_write(KtConn *k, const void *buf, size_t n, size_t *put) {
    *put = 0;
    if (!n) return KT_NET_OK;
#if defined(MSG_NOSIGNAL)
    int flags = MSG_NOSIGNAL;
#else
    int flags = 0;
#endif
    for (;;) {
        ssize_t r = send(k->fd, buf, n, flags);
        if (r >= 0) { *put = (size_t)r; return KT_NET_OK; }
        if (errno == EINTR) continue;
        return sock_error(errno);
    }
}
void kt_conn_close(KtCtx *c, KtConn *k) {
    if (!k) return;
    kt_resource_disarm(c, k->res);
    close(k->fd); free(k);
}

/* Shared tail of the async forms: rc is the nonblocking attempt's result. */
static int async_wait(KtAsyncTask *t, int rc, int waited, int fd, uint32_t ev, int64_t deadline_ms) {
    if (rc != KT_NET_E_PENDING) return rc;
    if (kt_async_cancelled(t)) return KT_NET_E_CANCELLED;
    if (waited == KT_WAIT_TIMEOUT || (deadline_ms >= 0 && kt_monotonic_ms() >= deadline_ms)) return KT_NET_E_TIMEOUT;
    kt_async_await_fd(t, fd, ev, deadline_ms);
    return KT_NET_E_PENDING;
}
int kt_listener_accept_async(KtAsyncTask *t, KtListener *l, KtConn **out, int64_t deadline_ms) {
    int waited = kt_async_take_wait(t);
    int rc = kt_listener_accept(kt_async_ctx(kt_async_of(t)), l, out);
    return async_wait(t, rc, waited, l->fd, KT_EV_READ, deadline_ms);
}
int kt_conn_connected_async(KtAsyncTask *t, KtConn *k, int64_t deadline_ms) {
    int waited = kt_async_take_wait(t);
    return async_wait(t, kt_conn_connected(k), waited, k->fd, KT_EV_WRITE, deadline_ms);
}
int kt_conn_read_async(KtAsyncTask *t, KtConn *k, void *buf, size_t n, size_t *got, int64_t deadline_ms) {
    int waited = kt_async_take_wait(t);
    return async_wait(t, kt_conn_read(k, buf, n, got), waited, k->fd, KT_EV_READ, deadline_ms);
}
int kt_conn_write_async(KtAsyncTask *t, KtConn *k, const void *buf, size_t n, size_t *put, int64_t deadline_ms) {
    int waited = kt_async_take_wait(t);
    return async_wait(t, kt_conn_write(k, buf, n, put), waited, k->fd, KT_EV_WRITE, deadline_ms);
}

/* ======================================================================
 * v1.2 `net_dial`: the invariants shared with src/host.rs
 * (dial_host, ip_is_public, caps_scope_dial, net_dial_addrs):
 *   1. the host is an IP literal or a lowercase LDH name (labels of 1..63
 *      [a-z0-9-] bytes, not starting or ending with `-`, at most 253 bytes,
 *      a last label that is not all digits: `0x7f.1`, `2130706433`);
 *   2. the scope chain's `net_hosts` are checked before any DNS query
 *      (`*.suffix` matches proper subdomains only);
 *   3. the name is resolved once via getaddrinfo (test-only hooks are
 *      compiled in solely under -DKER_TEST_NET_HOOKS, never in release);
 *   4. every address is classified, unwrapping ::ffff:0:0/96 and
 *      64:ff9b::/96; with public_only a non-public one refuses the whole
 *      dial (no connect), and a scoped dial needs a non-public one granted
 *      literally by every package on the chain;
 *   5. the approved addresses are connected to as they are, never
 *      resolved again.
 * ====================================================================== */
#include <netdb.h>

static const char kt_dial_denied[] = "\000ker.caps: ";
#define KT_DIAL_DENIED_LEN (sizeof kt_dial_denied - 1)

/* Strict dotted quad (no leading zeros, as Rust's Ipv4Addr parser). */
static int dial_ipv4(const char *h, size_t n, uint8_t out[4]) {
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

/* An IP literal (dotted quad, bare or bracketed IPv6 without a zone):
 * family 4 or 6 and the address; 0 when `h` is not one. */
static int dial_ip_literal(const char *h, size_t n, int *family, uint8_t addr[16]) {
    memset(addr, 0, 16);
    if (n && memchr(h, '\0', n)) return 0;
    if (dial_ipv4(h, n, addr)) { *family = 4; return 1; }
    const char *s = h;
    size_t sl = n;
    if (n >= 2 && h[0] == '[' && h[n - 1] == ']') { s = h + 1; sl = n - 2; }
    if (!sl || sl > 63 || !memchr(s, ':', sl) || memchr(s, '%', sl)) return 0;
    if (memchr(s, '.', sl)) {
        /* an embedded dotted quad is as strict as a bare one */
        const char *col = s + sl;
        while (col > s && col[-1] != ':') col--;
        uint8_t tail[4];
        if (!dial_ipv4(col, (size_t)(s + sl - col), tail)) return 0;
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

static int dial_ldh(const char *h, size_t n) {
    if (n == 0 || n > 253) return 0;
    size_t st = 0;
    for (size_t i = 0; i <= n; i++) {
        if (i == n || h[i] == '.') {
            size_t len = i - st;
            if (len == 0 || len > 63 || h[st] == '-' || h[i - 1] == '-') return 0;
            if (i == n) {
                int digits = 1;
                for (size_t j = st; j < i; j++) if (h[j] < '0' || h[j] > '9') digits = 0;
                if (digits) return 0;
            }
            st = i + 1;
            continue;
        }
        char ch = h[i];
        if (!((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '-')) return 0;
    }
    return 1;
}

/* The IPv4 address an IPv6 one embeds (mapped or NAT64 well-known). */
static int dial_embedded_v4(const uint8_t a[16], uint8_t out[4]) {
    static const uint8_t nat64[12] = { 0, 0x64, 0xff, 0x9b, 0,0,0,0, 0,0,0,0 };
    if (!memcmp(a, v4_mapped_prefix, 12) || !memcmp(a, nat64, 12)) { memcpy(out, a + 12, 4); return 1; }
    return 0;
}

static int dial_public(int family, const uint8_t a[16]) {
    if (family == 4) {
        uint8_t o0 = a[0], o1 = a[1], o2 = a[2];
        return !(o0 == 0 || o0 == 10 || (o0 == 100 && (o1 & 0xc0) == 64) || o0 == 127
                 || (o0 == 169 && o1 == 254)
                 || (o0 == 172 && (o1 & 0xf0) == 16)
                 || (o0 == 192 && o1 == 0 && o2 == 0)    /* 192.0.0.0/24 IETF protocol */
                 || (o0 == 192 && o1 == 0 && o2 == 2)    /* 192.0.2.0/24 TEST-NET-1 */
                 || (o0 == 192 && o1 == 168)
                 || (o0 == 198 && (o1 & 0xfe) == 18)     /* 198.18.0.0/15 benchmarking */
                 || (o0 == 198 && o1 == 51 && o2 == 100) /* 198.51.100.0/24 TEST-NET-2 */
                 || (o0 == 203 && o1 == 0 && o2 == 113)  /* 203.0.113.0/24 TEST-NET-3 */
                 || o0 >= 224);
    }
    uint8_t v4[16] = {0};
    if (dial_embedded_v4(a, v4)) return dial_public(4, v4);
    static const uint8_t zero12[12] = {0};
    if (!memcmp(a, zero12, 12)) return 0;                 /* ::/96 (incl. ::, ::1, ::a.b.c.d) */
    if ((a[0] & 0xfe) == 0xfc) return 0;                  /* fc00::/7 */
    if (a[0] == 0xfe && (a[1] & 0xc0) == 0x80) return 0;  /* fe80::/10 */
    if (a[0] == 0xff) return 0;                           /* ff00::/8 */
    if (a[0] == 0x20 && a[1] == 0x01 && a[2] == 0x0d && a[3] == 0xb8) return 0; /* 2001:db8::/32 doc */
    if (a[0] == 0x20 && a[1] == 0x02) return 0;                                 /* 2002::/16 6to4 */
    if (a[0] == 0x20 && a[1] == 0x01 && a[2] == 0x00 && a[3] == 0x00) return 0; /* 2001:0000::/32 Teredo */
    if (a[0] == 0x00 && a[1] == 0x64 && a[2] == 0xff && a[3] == 0x9b &&
        a[4] == 0x00 && a[5] == 0x01) return 0;                                 /* 64:ff9b:1::/48 */
    return 1;
}

static int dial_ascii_ieq(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char x = (unsigned char)a[i], y = (unsigned char)b[i];
        if (x >= 'A' && x <= 'Z') x = (unsigned char)(x - 'A' + 'a');
        if (y >= 'A' && y <= 'Z') y = (unsigned char)(y - 'A' + 'a');
        if (x != y) return 0;
    }
    return 1;
}

/* host_matches in src/pkg/caps.rs: IP literals compare as addresses; a
 * `*.suffix` pattern matches a proper subdomain of a name (never an IP);
 * anything else is equal ignoring ASCII case. */
static int dial_pattern_matches(const char *p, size_t pl, const char *h, size_t hl) {
    int pf = 0, hf = 0;
    uint8_t pa[16], ha[16];
    int pip = dial_ip_literal(p, pl, &pf, pa), hip = dial_ip_literal(h, hl, &hf, ha);
    if (pip && hip) return pf == hf && !memcmp(pa, ha, 16);
    if (hip) return 0;
    if (pl >= 2 && p[0] == '*' && p[1] == '.') {
        size_t sl = pl - 2;
        return hl > sl + 1 && h[hl - sl - 1] == '.' && dial_ascii_ieq(h + hl - sl, p + 2, sl);
    }
    return pl == hl && dial_ascii_ieq(p, h, pl);
}

/* Whether pattern `p` names the address literally (an embedded IPv4
 * address also matches its IPv4 pattern). */
static int dial_pattern_names_ip(const char *p, size_t pl, int family, const uint8_t a[16]) {
    int pf = 0;
    uint8_t pa[16];
    if (!dial_ip_literal(p, pl, &pf, pa)) return 0;
    if (pf == family && !memcmp(pa, a, 16)) return 1;
    uint8_t v4[16] = {0};
    return family == 6 && pf == 4 && dial_embedded_v4(a, v4) && !memcmp(pa, v4, 4);
}

/* The pending dial scope of this thread (kt_caps_check_dial). */
static _Thread_local char *tl_dial_host;
static _Thread_local size_t tl_dial_host_len;
static _Thread_local char *tl_dial_spec;
static _Thread_local size_t tl_dial_spec_len;

static void dial_ticket_clear(void) {
    free(tl_dial_host); tl_dial_host = NULL; tl_dial_host_len = 0;
    free(tl_dial_spec); tl_dial_spec = NULL; tl_dial_spec_len = 0;
}

/* Each chain entry ("pkg\1pat\2pat", entries joined by \3) through `f`;
 * stops at the first entry `f` refuses and returns it (0 when all pass). */
typedef int (*DialEntryFn)(const char *pkg, size_t pl, const char *pats, size_t tl, void *arg);
static const char *dial_chain_each(const char *spec, size_t n, DialEntryFn f, void *arg, size_t *pkg_len) {
    const char *s = spec, *end = spec + n;
    while (s < end) {
        const char *e = memchr(s, '\003', (size_t)(end - s));
        if (!e) e = end;
        if (e > s) {
            const char *sep = memchr(s, '\001', (size_t)(e - s));
            size_t pl = sep ? (size_t)(sep - s) : (size_t)(e - s);
            const char *pats = sep ? sep + 1 : e;
            if (!f(s, pl, pats, (size_t)(e - pats), arg)) { *pkg_len = pl; return s; }
        }
        s = e + 1;
    }
    return NULL;
}

typedef struct { const char *h; size_t hl; int family; const uint8_t *addr; } DialArg;

static int dial_entry_host(const char *pkg, size_t pl, const char *pats, size_t tl, void *arg) {
    (void)pkg; (void)pl;
    const DialArg *a = arg;
    const char *d = pats, *end = pats + tl;
    while (d < end) {
        const char *e = memchr(d, '\002', (size_t)(end - d));
        if (!e) e = end;
        if (e > d && dial_pattern_matches(d, (size_t)(e - d), a->h, a->hl)) return 1;
        d = e + 1;
    }
    return 0;
}

static int dial_entry_ip(const char *pkg, size_t pl, const char *pats, size_t tl, void *arg) {
    (void)pkg; (void)pl;
    const DialArg *a = arg;
    const char *d = pats, *end = pats + tl;
    while (d < end) {
        const char *e = memchr(d, '\002', (size_t)(end - d));
        if (!e) e = end;
        if (e > d && dial_pattern_names_ip(d, (size_t)(e - d), a->family, a->addr)) return 1;
        d = e + 1;
    }
    return 0;
}

KtStorage *kt_caps_check_dial(KtCtx *c, const KtStorage *spec, const KtStorage *host) {
    const char *h = (const char *)host->data;
    size_t hl = (size_t)host->bytes;
    dial_ticket_clear();
    if (hl >= KT_DIAL_DENIED_LEN && !memcmp(h, kt_dial_denied, KT_DIAL_DENIED_LEN)) return kt_str_new(c, h, hl);
    const char *sp = (const char *)spec->data, *sp_end = sp + spec->bytes;
    while (sp < sp_end && *sp == '\003') sp++;
    if (sp >= sp_end) return kt_str_new(c, h, hl);
    DialArg a = { h, hl, 0, NULL };
    size_t pl = 0;
    int bad = hl == 0 || memchr(h, '\0', hl) || memchr(h, '\001', hl) || memchr(h, '\002', hl) || memchr(h, '\003', hl);
    const char *pkg = NULL;
    if (bad) {
        /* the first package of the chain refuses it */
        const char *s = sp;
        size_t n = (size_t)(sp_end - sp);
        const char *sep = memchr(s, '\001', n);
        const char *e = memchr(s, '\003', n);
        pkg = s;
        pl = sep && (!e || sep < e) ? (size_t)(sep - s) : (e ? (size_t)(e - s) : n);
    } else {
        pkg = dial_chain_each(sp, (size_t)(sp_end - sp), dial_entry_host, &a, &pl);
    }
    if (pkg) {
        /* "dependency `P` may dial only `A`, `B` (not `HOST`)" */
        const char *s = (const char *)spec->data, *end = s + spec->bytes;
        const char *pats = pkg + pl < end && pkg[pl] == '\001' ? pkg + pl + 1 : pkg + pl;
        const char *pe = memchr(pats, '\003', (size_t)(end - pats));
        if (!pe) pe = end;
        size_t cap = KT_DIAL_DENIED_LEN + 64 + pl + 4 * (size_t)(pe - pats) + 2 * hl;
        char *m = malloc(cap);
        if (!m) return kt_str_new(c, kt_dial_denied, KT_DIAL_DENIED_LEN);
        size_t o = 0;
        memcpy(m, kt_dial_denied, KT_DIAL_DENIED_LEN); o = KT_DIAL_DENIED_LEN;
        memcpy(m + o, "dependency `", 12); o += 12;
        memcpy(m + o, pkg, pl); o += pl;
        memcpy(m + o, "` may dial ", 11); o += 11;
        int any = 0;
        const char *d = pats;
        while (d < pe) {
            const char *e = memchr(d, '\002', (size_t)(pe - d));
            if (!e) e = pe;
            if (e > d) {
                if (any) { memcpy(m + o, ", `", 3); o += 3; } else { memcpy(m + o, "only `", 6); o += 6; }
                memcpy(m + o, d, (size_t)(e - d)); o += (size_t)(e - d);
                m[o++] = '`';
                any = 1;
            }
            d = e + 1;
        }
        if (!any) { memcpy(m + o, "no host", 7); o += 7; }
        memcpy(m + o, " (not `", 7); o += 7;
        for (size_t i = 0; i < hl; i++) {
            if (h[i] == '\0') { m[o++] = '\\'; m[o++] = '0'; }
            else m[o++] = h[i];
        }
        memcpy(m + o, "`)", 2); o += 2;
        fprintf(stderr, "ker.caps: denied: %.*s\n", (int)(o - KT_DIAL_DENIED_LEN), m + KT_DIAL_DENIED_LEN);
        KtStorage *out = kt_str_new(c, m, o);
        free(m);
        return out;
    }
    tl_dial_host = malloc(hl + 1);
    tl_dial_spec = malloc((size_t)spec->bytes + 1);
    if (!tl_dial_host || !tl_dial_spec) {
        /* Fail closed: a dial with no recorded chain is refused below. */
        dial_ticket_clear();
        tl_dial_host = malloc(1);
        if (tl_dial_host) tl_dial_host[0] = '\0';
        return kt_str_new(c, kt_dial_denied, KT_DIAL_DENIED_LEN);
    }
    memcpy(tl_dial_host, h, hl); tl_dial_host[hl] = '\0'; tl_dial_host_len = hl;
    memcpy(tl_dial_spec, spec->data, (size_t)spec->bytes); tl_dial_spec[spec->bytes] = '\0'; tl_dial_spec_len = (size_t)spec->bytes;
    return kt_str_new(c, h, hl);
}

#ifdef KER_TEST_NET_HOOKS
/* Test-only resolver hook (never compiled into libkerrt.a or user binaries):
 * KER_TEST_RESOLVE: "name=ip|ip;name=ip" (names it does not list fail). */
static int dial_test_resolve(const char *map, const char *name, size_t nl, uint16_t port, struct sockaddr_storage *out, socklen_t *lens, size_t max, size_t *count) {
    const char *s = map;
    while (*s) {
        const char *semi = strchr(s, ';');
        size_t el = semi ? (size_t)(semi - s) : strlen(s);
        const char *eq = memchr(s, '=', el);
        if (eq && (size_t)(eq - s) == nl && !memcmp(s, name, nl)) {
            const char *ip = eq + 1, *iend = s + el;
            while (ip < iend && *count < max) {
                const char *bar = memchr(ip, '|', (size_t)(iend - ip));
                if (!bar) bar = iend;
                int fam = 0;
                uint8_t a[16];
                if (dial_ip_literal(ip, (size_t)(bar - ip), &fam, a)) {
                    lens[*count] = make_addr(&out[*count], (uint8_t)fam, a, port);
                    (*count)++;
                }
                ip = bar + 1;
            }
            return *count > 0;
        }
        if (!semi) break;
        s = semi + 1;
    }
    return 0;
}
#endif

static void dial_ntop(const struct sockaddr_storage *ss, char *buf, size_t n) {
    if (ss->ss_family == AF_INET) {
        inet_ntop(AF_INET, &((const struct sockaddr_in *)(const void *)ss)->sin_addr, buf, (socklen_t)n);
    } else {
        const uint8_t *a = (const uint8_t *)&((const struct sockaddr_in6 *)(const void *)ss)->sin6_addr;
        /* RFC 5952 §5: only IPv4-mapped ::ffff:0:0/96 uses dotted-quad notation.
         * BSD/macOS inet_ntop renders deprecated IPv4-compatible ::/96 as ::a.b.c.d,
         * whereas Rust IpAddr::Display follows RFC 5952 hex form (::x:y). */
        int zero12 = 1;
        for (int i = 0; i < 12; i++) if (a[i] != 0) zero12 = 0;
        if (zero12 && !(a[12] == 0 && a[13] == 0 && a[14] == 0 && a[15] <= 1)) {
            uint16_t hi = (uint16_t)(((unsigned)a[12] << 8) | a[13]);
            uint16_t lo = (uint16_t)(((unsigned)a[14] << 8) | a[15]);
            if (hi == 0) snprintf(buf, n, "::%x", (unsigned)lo);
            else snprintf(buf, n, "::%x:%x", (unsigned)hi, (unsigned)lo);
            return;
        }
        inet_ntop(AF_INET6, a, buf, (socklen_t)n);
    }
}

#define KT_DIAL_MAX_ADDRS 32

int32_t kt_net_dial_connect(const KtStorage *host, int64_t port, int public_only, int *out_fd, char *msg, size_t msgcap) {
    *out_fd = -1;
    msg[0] = '\0';
    const char *h = (const char *)host->data;
    size_t hl = (size_t)host->bytes;
    /* The scope of this dial: only the chain checked for this very host. */
    char *spec = NULL;
    size_t spec_len = 0;
    int scoped = tl_dial_host != NULL;
    if (scoped && tl_dial_host_len == hl && !memcmp(tl_dial_host, h, hl) && tl_dial_spec) {
        spec = tl_dial_spec; spec_len = tl_dial_spec_len; tl_dial_spec = NULL;
    } else {
        scoped = 0;
    }
    dial_ticket_clear();
    int32_t rc = KT_IO_OK;
    if (hl >= KT_DIAL_DENIED_LEN && !memcmp(h, kt_dial_denied, KT_DIAL_DENIED_LEN)) {
        snprintf(msg, msgcap, "E_NET_DENIED: ker.caps: %.*s", (int)(hl - KT_DIAL_DENIED_LEN > 400 ? 400 : hl - KT_DIAL_DENIED_LEN), h + KT_DIAL_DENIED_LEN);
        rc = KT_IO_PERMISSION_DENIED;
        goto out;
    }
    if (port < 1 || port > 65535) {
        snprintf(msg, msgcap, "E_NET_INVALID: port %lld is out of range", (long long)port);
        rc = KT_IO_INVALID_INPUT;
        goto out;
    }
    int fam = 0;
    uint8_t lit[16];
    int is_ip = dial_ip_literal(h, hl, &fam, lit);
    if (!is_ip && (memchr(h, '\0', hl) || !dial_ldh(h, hl))) {
        snprintf(msg, msgcap, "E_NET_INVALID: `%.*s` is not an IP literal or a lowercase DNS name", (int)(hl > 300 ? 300 : hl), h);
        rc = KT_IO_INVALID_INPUT;
        goto out;
    }
    if (scoped) {
        DialArg a = { h, hl, 0, NULL };
        size_t pl = 0;
        const char *pkg = dial_chain_each(spec, spec_len, dial_entry_host, &a, &pl);
        if (pkg) {
            snprintf(msg, msgcap, "E_NET_DENIED: ker.caps: dependency `%.*s` may not dial `%.*s`", (int)pl, pkg, (int)(hl > 300 ? 300 : hl), h);
            rc = KT_IO_PERMISSION_DENIED;
            goto out;
        }
    }
    struct sockaddr_storage addrs[KT_DIAL_MAX_ADDRS];
    socklen_t lens[KT_DIAL_MAX_ADDRS];
    size_t count = 0;
    if (is_ip) {
        lens[0] = make_addr(&addrs[0], (uint8_t)fam, lit, (uint16_t)port);
        count = 1;
    } else {
        char name[256];
        memcpy(name, h, hl);
        name[hl] = '\0';
        int ok = 0;
#ifdef KER_TEST_NET_HOOKS
        const char *log = getenv("KER_TEST_RESOLVE_LOG");
        if (log && *log) {
            FILE *lf = fopen(log, "a");
            if (lf) { fprintf(lf, "%s\n", name); fclose(lf); }
        }
        const char *map = getenv("KER_TEST_RESOLVE");
        if (map) {
            ok = dial_test_resolve(map, name, hl, (uint16_t)port, addrs, lens, KT_DIAL_MAX_ADDRS, &count);
        } else
#endif
        {
            struct addrinfo hints, *res = NULL;
            memset(&hints, 0, sizeof hints);
            hints.ai_family = AF_UNSPEC;
            hints.ai_socktype = SOCK_STREAM;
            if (getaddrinfo(name, NULL, &hints, &res) == 0) {
                for (struct addrinfo *ai = res; ai && count < KT_DIAL_MAX_ADDRS; ai = ai->ai_next) {
                    uint8_t a[16] = {0};
                    if (ai->ai_family == AF_INET) {
                        memcpy(a, &((const struct sockaddr_in *)(const void *)ai->ai_addr)->sin_addr, 4);
                        lens[count] = make_addr(&addrs[count], 4, a, (uint16_t)port);
                        count++;
                    } else if (ai->ai_family == AF_INET6) {
                        memcpy(a, &((const struct sockaddr_in6 *)(const void *)ai->ai_addr)->sin6_addr, 16);
                        lens[count] = make_addr(&addrs[count], 6, a, (uint16_t)port);
                        count++;
                    }
                }
                freeaddrinfo(res);
            }
            ok = count > 0;
        }
        if (!ok) {
            snprintf(msg, msgcap, "E_NET_RESOLVE: `%s` does not resolve", name);
            rc = KT_IO_NOT_FOUND;
            goto out;
        }
    }
    for (size_t i = 0; i < count; i++) {
        uint8_t a[16] = {0};
        int f = addrs[i].ss_family == AF_INET ? 4 : 6;
        if (f == 4) memcpy(a, &((const struct sockaddr_in *)(const void *)&addrs[i])->sin_addr, 4);
        else memcpy(a, &((const struct sockaddr_in6 *)(const void *)&addrs[i])->sin6_addr, 16);
        if (dial_public(f, a)) continue;
        char shown[INET6_ADDRSTRLEN + 1];
        dial_ntop(&addrs[i], shown, sizeof shown);
        if (public_only) {
            snprintf(msg, msgcap, "E_NET_DENIED: `%.*s` resolves to the non-public address %s", (int)(hl > 300 ? 300 : hl), h, shown);
            rc = KT_IO_PERMISSION_DENIED;
            goto out;
        }
        if (scoped) {
            DialArg ia = { h, hl, f, a };
            size_t pl = 0;
            const char *pkg = dial_chain_each(spec, spec_len, dial_entry_ip, &ia, &pl);
            if (pkg) {
                snprintf(msg, msgcap, "E_NET_DENIED: ker.caps: dependency `%.*s` may not dial `%.*s`: it resolves to the non-public address %s, which its grant does not list", (int)pl, pkg, (int)(hl > 200 ? 200 : hl), h, shown);
                rc = KT_IO_PERMISSION_DENIED;
                goto out;
            }
        }
    }
    int last = ECONNREFUSED;
    for (size_t i = 0; i < count; i++) {
        int fd = socket(addrs[i].ss_family, SOCK_STREAM, 0);
        if (fd < 0) { last = errno; continue; }
        (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
        int r;
        r = connect(fd, (struct sockaddr *)(void *)&addrs[i], lens[i]);
        if (r != 0 && errno == EINTR) {
            struct pollfd p = { fd, POLLOUT, 0 };
            int pr, se = 0;
            socklen_t sl = (socklen_t)sizeof se;
            do { pr = poll(&p, 1, -1); } while (pr < 0 && errno == EINTR);
            if (pr >= 0 && getsockopt(fd, SOL_SOCKET, SO_ERROR, &se, &sl) == 0 && se == 0) r = 0;
            else errno = se ? se : errno;
        }
        if (r == 0) { *out_fd = fd; rc = KT_IO_OK; goto out; }
        last = errno;
        close(fd);
    }
    errno = last;
    rc = -1; /* an OS error: errno holds it */
out:
    free(spec);
    return rc;
}
