#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

/* Test fixture for the 120-round loader TOCTOU swap race test.
 * If a verified loader ever dlopen()s this untrusted image by mistake,
 * its constructor immediately records evidence and aborts the process. */
__attribute__((constructor))
static void ker_hostile_test_ctor(void) {
    const char *marker = getenv("KER_TOCTOU_MARKER_FILE");
    if (marker && marker[0]) {
        int fd = open(marker, O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (fd >= 0) {
            ssize_t ignored = write(fd, "PWNED\n", 6u);
            (void)ignored;
            close(fd);
        }
    }
    fprintf(stderr, "FATAL: ker_hostile_test_ctor executed (TOCTOU bypass!)\n");
    abort();
}

__attribute__((visibility("default")))
int ker_hostile_dummy_sym(void) {
    return -1;
}
