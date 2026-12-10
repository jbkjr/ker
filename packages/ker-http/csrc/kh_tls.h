#ifndef KER_HTTP_KH_TLS_H
#define KER_HTTP_KH_TLS_H

#include <stddef.h>
#include <stdint.h>

/*
 * Sans-I/O OpenSSL 3 memory-BIO TLS client shim for ker_http.
 *
 * All network I/O stays in Ker's capability-checked Net layer. This shim
 * touches only OpenSSL memory BIOs and never opens sockets, resolves DNS,
 * reads environment variables, or opens caller-chosen files.
 */

void *kh_tls_new(const uint8_t *host_ptr, size_t host_len, const uint8_t *ca_pem_ptr, size_t ca_pem_len);
void kh_tls_free(void *ptr);

/* Feed encrypted wire bytes received from Net into OpenSSL's read BIO.
 * Returns: 1 = fed, 0 = empty input, -1 = error. */
int32_t kh_tls_feed_in(void *tls, const uint8_t *wire_ptr, size_t wire_len);

/* Drain pending encrypted wire bytes from OpenSSL's write BIO into out_buf.
 * Returns: 1 = bytes written (*out_len > 0), 0 = none pending, -1 = error. */
int32_t kh_tls_take_out(void *tls, uint8_t *out_buf, size_t cap, size_t *out_len);

/* Advance the TLS client handshake.
 * Returns: 1 = complete & peer certificate verified (X509_V_OK),
 *          0 = want read/write (flush wbio and/or feed rbio),
 *         <0 = fatal TLS or certificate verification error. */
int32_t kh_tls_handshake(void *tls);

/* Encrypt plaintext bytes into OpenSSL's write BIO.
 * Returns: >0 = plaintext bytes consumed,
 *           0 = want read/write (or empty input),
 *          <0 = fatal TLS error. */
int64_t kh_tls_write_plain(void *tls, const uint8_t *data_ptr, size_t data_len);

/* Decrypt plaintext bytes from OpenSSL's read BIO into out_buf.
 * Returns: 1 = plaintext produced (*out_len > 0),
 *          2 = clean TLS EOF (close_notify received),
 *          0 = want read/write (feed more wire bytes / flush wbio),
 *         <0 = fatal TLS error (including unexpected EOF). */
int32_t kh_tls_read_plain(void *tls, uint8_t *out_buf, size_t cap, size_t *out_len);

/* Queue a TLS close_notify alert into the write BIO.
 * Returns: 1 = bidirectional shutdown complete,
 *          0 = close_notify queued (flush wbio),
 *         <0 = error. */
int32_t kh_tls_shutdown(void *tls);

/* Copy the last human-readable OpenSSL / X509 verify error into out_buf.
 * Returns the byte length written (*out_len). */
int32_t kh_tls_last_error(void *tls, uint8_t *out_buf, size_t cap, size_t *out_len);

#endif
