#ifndef KER_RT_NET_H
#define KER_RT_NET_H
/* v0.6 platform event reactor (kqueue on macOS/BSD, epoll on Linux) and the
 * attenuable `Net` capability with nonblocking TCP `Conn@s` handles.
 *
 * Reactor: level-triggered readiness for a set of file descriptors, plus a
 * thread-safe wake (a self-pipe) so another thread can interrupt a blocked
 * wait, e.g. to deliver a cancellation.
 *
 * Net policy: deny by default. A root policy lists allow rules (an address
 * prefix such as "127.0.0.1", "10.0.0.0/8", "::1" or "localhost", a port
 * range and the operations it permits). A child policy is always the
 * intersection of its parent and the rules it asks for, so attenuation can
 * only narrow what the parent allows, never widen it, and a policy is
 * immutable once made. Every connect and listen is checked against the
 * policy before any socket is created: a denied host or port fails with
 * KT_NET_E_DENIED ("E_NET_DENIED") and makes no system call. Hosts are IP
 * literals or "localhost"; there is no name resolution (deny by default).
 *
 * Conn@s: a KtConn or KtListener owns its socket. It is armed on the owning
 * context as a native resource, so a trap closes the socket and frees the
 * handle (the fatal-trap rule); otherwise kt_conn_close/kt_listener_close
 * closes it exactly once. The *_async forms run inside an rt_async task step:
 * when the socket would block they register the wait (with an absolute
 * monotonic deadline in ms, or -1 for none) with the task's scheduler and
 * return KT_NET_E_PENDING, and the step returns K_YIELD; polled again, they
 * report KT_NET_E_TIMEOUT if the deadline passed first. A cancelled task is
 * never polled again: its finally runs instead (and should close the conn). */
#include "runtime_v2.h"

typedef struct KtReactor KtReactor;
typedef struct KtAsyncTask KtAsyncTask;

enum { KT_EV_READ = 1u, KT_EV_WRITE = 2u, KT_EV_ERROR = 4u, KT_EV_HUP = 8u };
typedef struct { int fd; uint32_t events; void *udata; } KtReactorEvent;

/* NULL on failure (errno set). */
KtReactor *kt_reactor_new(void);
void kt_reactor_free(KtReactor *);
/* Sets fd's interest to events (KT_EV_READ | KT_EV_WRITE; 0 removes it) with
 * udata reported back on its events. Returns 0 or an errno value. */
int kt_reactor_set(KtReactor *, int fd, uint32_t events, void *udata);
/* Waits up to timeout_ms (-1 = no limit, 0 = poll) for ready descriptors and
 * writes at most max events. Returns their count: 0 on timeout or wake, -1
 * on error (errno set). EINTR returns 0. */
int kt_reactor_wait(KtReactor *, KtReactorEvent *out, int max, int timeout_ms);
/* Thread-safe and async-signal-safe: the current or next wait returns. */
void kt_reactor_wake(KtReactor *);
/* "kqueue" or "epoll". */
const char *kt_reactor_backend(void);
/* Monotonic clock in milliseconds (deadlines use it). */
int64_t kt_monotonic_ms(void);

enum {
    KT_NET_OK = 0, KT_NET_E_DENIED = 1, KT_NET_E_INVALID = 2, KT_NET_E_IO = 3,
    KT_NET_E_TIMEOUT = 4, KT_NET_E_CANCELLED = 5, KT_NET_E_CLOSED = 6,
    KT_NET_E_PENDING = 7, KT_NET_E_NOMEM = 8
};
/* The language-level error name: "E_NET_DENIED", "E_NET_TIMEOUT", ... */
const char *kt_net_error_name(int code);

enum { KT_NET_CONNECT = 1u, KT_NET_LISTEN = 2u };
typedef struct {
    const char *host;           /* IP literal, "a.b.c.d/len", "x::y/len" or "localhost" */
    uint16_t port_lo, port_hi;  /* inclusive; port 0 (an ephemeral listen) must be listed */
    uint32_t ops;               /* KT_NET_CONNECT | KT_NET_LISTEN */
} KtNetRule;
typedef struct KtNetPolicy KtNetPolicy;
/* A root policy allowing exactly rules[0..n) (n == 0: deny everything).
 * NULL with *err = KT_NET_E_INVALID or KT_NET_E_NOMEM on failure. */
KtNetPolicy *kt_net_policy_new(const KtNetRule *rules, size_t n, int *err);
/* parent ∩ rules: each requested rule is clipped to every parent rule it
 * overlaps (address prefix, port range, operations); what the parent does not
 * allow is dropped. The child never allows anything its parent denies. */
KtNetPolicy *kt_net_policy_attenuate(const KtNetPolicy *parent, const KtNetRule *rules, size_t n, int *err);
void kt_net_policy_free(KtNetPolicy *);
size_t kt_net_policy_rule_count(const KtNetPolicy *);
/* KT_NET_OK, KT_NET_E_DENIED, or KT_NET_E_INVALID for a host that is not an
 * IP literal or "localhost". Makes no system call. */
int kt_net_policy_check(const KtNetPolicy *, const char *host, uint16_t port, uint32_t op);

typedef struct KtConn KtConn;
typedef struct KtListener KtListener;
/* Binds and listens (nonblocking) after the policy allows (host, port,
 * KT_NET_LISTEN). */
int kt_net_listen(KtCtx *, const KtNetPolicy *, const char *host, uint16_t port, int backlog, KtListener **out);
uint16_t kt_listener_port(const KtListener *);
int kt_listener_fd(const KtListener *);
/* KT_NET_OK with a new conn, KT_NET_E_PENDING when none is waiting. */
int kt_listener_accept(KtCtx *, KtListener *, KtConn **out);
void kt_listener_close(KtCtx *, KtListener *);
/* Starts a nonblocking connect after the policy allows (host, port,
 * KT_NET_CONNECT); the conn is connected once kt_conn_connected says so. */
int kt_net_connect(KtCtx *, const KtNetPolicy *, const char *host, uint16_t port, KtConn **out);
/* KT_NET_OK when connected, KT_NET_E_PENDING while in progress, KT_NET_E_IO
 * when it failed. */
int kt_conn_connected(KtConn *);
int kt_conn_fd(const KtConn *);
/* KT_NET_OK with *got > 0, KT_NET_E_CLOSED at end of stream, KT_NET_E_PENDING
 * when it would block, KT_NET_E_IO on error. */
int kt_conn_read(KtConn *, void *buf, size_t n, size_t *got);
int kt_conn_write(KtConn *, const void *buf, size_t n, size_t *put);
void kt_conn_close(KtCtx *, KtConn *);

int kt_listener_accept_async(KtAsyncTask *, KtListener *, KtConn **out, int64_t deadline_ms);
int kt_conn_connected_async(KtAsyncTask *, KtConn *, int64_t deadline_ms);
int kt_conn_read_async(KtAsyncTask *, KtConn *, void *buf, size_t n, size_t *got, int64_t deadline_ms);
int kt_conn_write_async(KtAsyncTask *, KtConn *, const void *buf, size_t n, size_t *put, int64_t deadline_ms);
#endif
