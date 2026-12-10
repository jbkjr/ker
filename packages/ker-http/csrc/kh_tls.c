#include "kh_tls.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <openssl/bio.h>
#include <openssl/err.h>
#include <openssl/pem.h>
#include <openssl/ssl.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

typedef struct KhTls {
    SSL_CTX *ctx;
    SSL *ssl;
    BIO *rbio; /* owned by ssl after SSL_set_bio */
    BIO *wbio; /* owned by ssl after SSL_set_bio */
    char last_err[512];
} KhTls;

static void kh_set_err(KhTls *s, const char *msg) {
    if (!s) {
        return;
    }
    if (!msg) {
        s->last_err[0] = '\0';
        return;
    }
    (void)snprintf(s->last_err, sizeof(s->last_err), "%s", msg);
}

static void kh_record_ssl_error(KhTls *s, int ssl_err) {
    if (!s) {
        return;
    }
    long vr = SSL_get_verify_result(s->ssl);
    if (vr != X509_V_OK) {
        const char *reason = X509_verify_cert_error_string(vr);
        (void)snprintf(
            s->last_err,
            sizeof(s->last_err),
            "certificate verify failed: %s",
            reason ? reason : "unknown verify error"
        );
        ERR_clear_error();
        return;
    }
    unsigned long e = ERR_get_error();
    if (e != 0ul) {
        char buf[256];
        ERR_error_string_n(e, buf, sizeof(buf));
        (void)snprintf(s->last_err, sizeof(s->last_err), "tls error: %s", buf);
        ERR_clear_error();
        return;
    }
    if (ssl_err == SSL_ERROR_SYSCALL) {
        kh_set_err(s, "tls error: unexpected EOF or I/O failure");
    } else if (ssl_err == SSL_ERROR_ZERO_RETURN) {
        kh_set_err(s, "tls connection closed");
    } else {
        (void)snprintf(s->last_err, sizeof(s->last_err), "tls error (code %d)", ssl_err);
    }
}

static int kh_load_ca_pem_mem(SSL_CTX *ctx, const uint8_t *pem, size_t pem_len) {
    if (!pem || pem_len == 0u || pem_len > (size_t)INT_MAX) {
        return 0;
    }
    X509_STORE *store = SSL_CTX_get_cert_store(ctx);
    if (!store) {
        return 0;
    }
    BIO *cbio = BIO_new_mem_buf(pem, (int)pem_len);
    if (!cbio) {
        return 0;
    }
    ERR_clear_error();
    size_t loaded = 0u;
    int ok = 1;
    for (;;) {
        X509 *cert = PEM_read_bio_X509(cbio, NULL, NULL, NULL);
        if (!cert) {
            unsigned long e = ERR_peek_last_error();
            if (loaded > 0u && ERR_GET_LIB(e) == ERR_LIB_PEM && ERR_GET_REASON(e) == PEM_R_NO_START_LINE) {
                ERR_clear_error();
            } else {
                ok = 0;
            }
            break;
        }
        int added = X509_STORE_add_cert(store, cert);
        X509_free(cert);
        if (added != 1) {
            unsigned long e = ERR_peek_last_error();
            if (ERR_GET_LIB(e) == ERR_LIB_X509 && ERR_GET_REASON(e) == X509_R_CERT_ALREADY_IN_HASH_TABLE) {
                ERR_clear_error();
            } else {
                ok = 0;
                break;
            }
        }
        loaded++;
    }
    BIO_free(cbio);
    if (!ok || loaded == 0u) {
        ERR_clear_error();
        return 0;
    }
    return 1;
}

static int kh_load_system_roots(SSL_CTX *ctx) {
    /*
     * Never call SSL_CTX_set_default_verify_paths(): it reads SSL_CERT_FILE
     * and SSL_CERT_DIR from the process environment. Use compiled-in default
     * locations directly.
     */
    const char *def_file = X509_get_default_cert_file();
    const char *def_dir = X509_get_default_cert_dir();
    ERR_clear_error();
    if (def_file && def_dir) {
        if (SSL_CTX_load_verify_locations(ctx, def_file, def_dir) == 1) {
            return 1;
        }
        ERR_clear_error();
    }
    if (def_dir) {
        if (SSL_CTX_load_verify_locations(ctx, NULL, def_dir) == 1) {
            return 1;
        }
        ERR_clear_error();
    }
    if (def_file) {
        if (SSL_CTX_load_verify_locations(ctx, def_file, NULL) == 1) {
            return 1;
        }
        ERR_clear_error();
    }
    return 0;
}

void *kh_tls_new(const uint8_t *host_ptr, size_t host_len, const uint8_t *ca_pem_ptr, size_t ca_pem_len) {
    /* Reject empty, overlong, or NUL/control-containing hostnames. */
    if (!host_ptr || host_len == 0u || host_len > 255u) {
        return NULL;
    }
    for (size_t i = 0u; i < host_len; i++) {
        if (host_ptr[i] < 0x21u || host_ptr[i] >= 0x7fu) {
            return NULL;
        }
    }

    /* Disable openssl.cnf loading so OPENSSL_CONF cannot inject providers. */
    if (OPENSSL_init_ssl(OPENSSL_INIT_NO_LOAD_CONFIG, NULL) != 1) {
        return NULL;
    }

    char host_z[256];
    int bracketed = 0;
    if (host_len >= 2u && host_ptr[0] == '[' && host_ptr[host_len - 1u] == ']') {
        size_t inner_len = host_len - 2u;
        if (inner_len == 0u) {
            return NULL;
        }
        memcpy(host_z, host_ptr + 1u, inner_len);
        host_z[inner_len] = '\0';
        bracketed = 1;
    } else {
        memcpy(host_z, host_ptr, host_len);
        host_z[host_len] = '\0';
    }

    SSL_CTX *ctx = SSL_CTX_new(TLS_client_method());
    if (!ctx) {
        return NULL;
    }

    if (SSL_CTX_set_min_proto_version(ctx, TLS1_2_VERSION) != 1) {
        SSL_CTX_free(ctx);
        return NULL;
    }

    SSL_CTX_set_verify(ctx, SSL_VERIFY_PEER, NULL);
    SSL_CTX_set_verify_depth(ctx, 10);
    (void)SSL_CTX_set_options(ctx, SSL_OP_NO_RENEGOTIATION | SSL_OP_NO_TICKET);
    (void)SSL_CTX_clear_options(ctx, SSL_OP_IGNORE_UNEXPECTED_EOF);
    (void)SSL_CTX_set_mode(ctx, SSL_MODE_ENABLE_PARTIAL_WRITE | SSL_MODE_ACCEPT_MOVING_WRITE_BUFFER);

    static const unsigned char kh_alpn_http11[] = {
        8u, 'h', 't', 't', 'p', '/', '1', '.', '1'
    };
    if (SSL_CTX_set_alpn_protos(ctx, kh_alpn_http11, (unsigned int)sizeof(kh_alpn_http11)) != 0) {
        SSL_CTX_free(ctx);
        return NULL;
    }

    if (ca_pem_len > 0u) {
        if (!kh_load_ca_pem_mem(ctx, ca_pem_ptr, ca_pem_len)) {
            SSL_CTX_free(ctx);
            return NULL;
        }
    } else {
        if (!kh_load_system_roots(ctx)) {
            SSL_CTX_free(ctx);
            return NULL;
        }
    }

    SSL *ssl = SSL_new(ctx);
    if (!ssl) {
        SSL_CTX_free(ctx);
        return NULL;
    }

    X509_VERIFY_PARAM *param = SSL_get0_param(ssl);
    if (!param) {
        SSL_free(ssl);
        SSL_CTX_free(ctx);
        return NULL;
    }

    ERR_clear_error();
    if (X509_VERIFY_PARAM_set1_ip_asc(param, host_z) == 1) {
        /* IP literal: strict IP SAN verification armed; RFC 6066 forbids IP SNI. */
    } else {
        ERR_clear_error();
        if (bracketed) {
            /* Bracketed authority must be a valid IP literal. */
            SSL_free(ssl);
            SSL_CTX_free(ctx);
            return NULL;
        }
        X509_VERIFY_PARAM_set_hostflags(param, X509_CHECK_FLAG_NO_PARTIAL_WILDCARDS);
        if (SSL_set1_host(ssl, host_z) != 1 || SSL_set_tlsext_host_name(ssl, host_z) != 1) {
            SSL_free(ssl);
            SSL_CTX_free(ctx);
            return NULL;
        }
    }

    BIO *rbio = BIO_new(BIO_s_mem());
    BIO *wbio = BIO_new(BIO_s_mem());
    if (!rbio || !wbio) {
        BIO_free(rbio);
        BIO_free(wbio);
        SSL_free(ssl);
        SSL_CTX_free(ctx);
        return NULL;
    }
    (void)BIO_set_mem_eof_return(rbio, -1);
    (void)BIO_set_mem_eof_return(wbio, -1);
    SSL_set_bio(ssl, rbio, wbio);
    SSL_set_connect_state(ssl);

    KhTls *s = (KhTls *)calloc(1u, sizeof(*s));
    if (!s) {
        SSL_free(ssl);
        SSL_CTX_free(ctx);
        return NULL;
    }
    s->ctx = ctx;
    s->ssl = ssl;
    s->rbio = rbio;
    s->wbio = wbio;
    return s;
}

void kh_tls_free(void *ptr) {
    if (!ptr) {
        return;
    }
    KhTls *s = (KhTls *)ptr;
    if (s->ssl) {
        SSL_free(s->ssl); /* frees rbio and wbio */
    }
    if (s->ctx) {
        SSL_CTX_free(s->ctx);
    }
    free(s);
}

int32_t kh_tls_feed_in(void *tls, const uint8_t *wire_ptr, size_t wire_len) {
    if (!tls) {
        return -1;
    }
    if (wire_len == 0u) {
        return 0;
    }
    if (!wire_ptr) {
        return -1;
    }
    KhTls *s = (KhTls *)tls;
    size_t off = 0u;
    while (off < wire_len) {
        size_t rem = wire_len - off;
        int chunk = rem > (size_t)INT_MAX ? INT_MAX : (int)rem;
        int n = BIO_write(s->rbio, wire_ptr + off, chunk);
        if (n <= 0) {
            kh_set_err(s, "tls error: failed to write to memory BIO");
            return -1;
        }
        off += (size_t)n;
    }
    return 1;
}

int32_t kh_tls_take_out(void *tls, uint8_t *out_buf, size_t cap, size_t *out_len) {
    if (out_len) {
        *out_len = 0u;
    }
    if (!tls || !out_len) {
        return -1;
    }
    KhTls *s = (KhTls *)tls;
    size_t pending = BIO_ctrl_pending(s->wbio);
    if (pending == 0u || cap == 0u || !out_buf) {
        return 0;
    }
    size_t want = pending < cap ? pending : cap;
    if (want > (size_t)INT_MAX) {
        want = (size_t)INT_MAX;
    }
    int n = BIO_read(s->wbio, out_buf, (int)want);
    if (n > 0) {
        *out_len = (size_t)n;
        return 1;
    }
    if (n == 0 || BIO_should_retry(s->wbio)) {
        return 0;
    }
    kh_set_err(s, "tls error: failed to read from memory BIO");
    return -1;
}

int32_t kh_tls_handshake(void *tls) {
    if (!tls) {
        return -1;
    }
    KhTls *s = (KhTls *)tls;
    ERR_clear_error();
    int r = SSL_do_handshake(s->ssl);
    if (r == 1) {
        long vr = SSL_get_verify_result(s->ssl);
        if (vr != X509_V_OK) {
            kh_record_ssl_error(s, SSL_ERROR_SSL);
            return -2;
        }
        X509 *peer = SSL_get1_peer_certificate(s->ssl);
        if (!peer) {
            kh_set_err(s, "certificate verify failed: peer presented no certificate");
            return -2;
        }
        X509_free(peer);
        return 1;
    }
    int err = SSL_get_error(s->ssl, r);
    if (err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) {
        return 0;
    }
    kh_record_ssl_error(s, err);
    return -1;
}

int64_t kh_tls_write_plain(void *tls, const uint8_t *data_ptr, size_t data_len) {
    if (!tls) {
        return -1;
    }
    if (data_len == 0u) {
        return 0;
    }
    if (!data_ptr) {
        return -1;
    }
    KhTls *s = (KhTls *)tls;
    int chunk = data_len > (size_t)INT_MAX ? INT_MAX : (int)data_len;
    ERR_clear_error();
    int r = SSL_write(s->ssl, data_ptr, chunk);
    if (r > 0) {
        return (int64_t)r;
    }
    int err = SSL_get_error(s->ssl, r);
    if (err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) {
        return 0;
    }
    kh_record_ssl_error(s, err);
    return -1;
}

int32_t kh_tls_read_plain(void *tls, uint8_t *out_buf, size_t cap, size_t *out_len) {
    if (out_len) {
        *out_len = 0u;
    }
    if (!tls || !out_len) {
        return -1;
    }
    if (cap == 0u || !out_buf) {
        return 0;
    }
    KhTls *s = (KhTls *)tls;
    int want = cap > (size_t)INT_MAX ? INT_MAX : (int)cap;
    ERR_clear_error();
    int r = SSL_read(s->ssl, out_buf, want);
    if (r > 0) {
        *out_len = (size_t)r;
        return 1;
    }
    int err = SSL_get_error(s->ssl, r);
    if (err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) {
        return 0;
    }
    if (err == SSL_ERROR_ZERO_RETURN) {
        return 2;
    }
    kh_record_ssl_error(s, err);
    return -1;
}

int32_t kh_tls_shutdown(void *tls) {
    if (!tls) {
        return -1;
    }
    KhTls *s = (KhTls *)tls;
    ERR_clear_error();
    int r = SSL_shutdown(s->ssl);
    if (r == 1) {
        return 1;
    }
    if (r == 0) {
        return 0;
    }
    int err = SSL_get_error(s->ssl, r);
    if (err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) {
        return 0;
    }
    kh_record_ssl_error(s, err);
    return -1;
}

int32_t kh_tls_last_error(void *tls, uint8_t *out_buf, size_t cap, size_t *out_len) {
    if (out_len) {
        *out_len = 0u;
    }
    if (!tls || !out_len) {
        return -1;
    }
    KhTls *s = (KhTls *)tls;
    size_t n = strlen(s->last_err);
    if (n > cap) {
        n = cap;
    }
    if (n > 0u && out_buf) {
        memcpy(out_buf, s->last_err, n);
    }
    *out_len = n;
    return (int32_t)n;
}
