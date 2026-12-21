#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MLD_CONFIG_PARAMETER_SET 44
#include "mldsa_native.h"
#undef MLD_H
#undef MLD_CONFIG_PARAMETER_SET
#define MLD_CONFIG_PARAMETER_SET 65
#include "mldsa_native.h"
#undef MLD_H
#undef MLD_CONFIG_PARAMETER_SET
#define MLD_CONFIG_PARAMETER_SET 87
#include "mldsa_native.h"

typedef uint8_t byte;
typedef struct {
    unsigned id;
    size_t pk, sig;
    int (*verify)(const byte *, const byte *, size_t, const byte *, size_t, const byte *);
} Scheme;

static const Scheme schemes[] = {
    {44, MLDSA44_PUBLICKEYBYTES, MLDSA44_BYTES, mldsa44_verify},
    {65, MLDSA65_PUBLICKEYBYTES, MLDSA65_BYTES, mldsa65_verify},
    {87, MLDSA87_PUBLICKEYBYTES, MLDSA87_BYTES, mldsa87_verify},
};

enum { MAX_ROWS = 65536, MAX_MESSAGE = 1 << 20, MAX_TOTAL = 1 << 24,
       MAX_FILE = 60 + MAX_ROWS * (MLDSA87_PUBLICKEYBYTES + 4 + MLDSA87_BYTES) + MAX_TOTAL };

static const Scheme *scheme;
static size_t count;
static const byte *keys[MAX_ROWS];
static struct {
    const byte *pk, *msg, *sig;
    size_t len;
} rows[MAX_ROWS];

static int compare_keys(const void *a, const void *b) {
    return memcmp(*(const byte *const *)a, *(const byte *const *)b, scheme->pk);
}

static uint32_t le32(const byte *p) {
    return p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static int decode(const byte *buf, size_t size) {
    if (size < 60 || memcmp(buf, "DOVETAIL-SIGNED\0\1\0\0\0", 20)) return 0;
    size_t public_len = le32(buf + 20);
    // Every admitted statement fits in the low half of the u64 length.
    if (le32(buf + 24) || public_len < 28 || public_len > size - 32) return 0;
    const byte *p = buf + 28, *end = p + public_len;
    if (memcmp(p, "DOVETAIL-PUBLIC\0\1\0\1\0", 20)) return 0;
    for (size_t i = 0; i < sizeof schemes / sizeof *schemes; i++)
        if (le32(p + 20) == schemes[i].id) scheme = &schemes[i];
    if (!scheme) return 0;
    count = le32(p + 24);
    if (count < 256 || count > MAX_ROWS || (count & (count - 1)) != 0) return 0;
    if (le32(end) != count || size - 32 - public_len != count * scheme->sig) return 0;

    p += 28;
    size_t budget = MAX_TOTAL;
    for (size_t i = 0; i < count; i++) {
        if ((size_t)(end - p) < scheme->pk + 4) return 0;
        keys[i] = rows[i].pk = p;
        size_t len = le32(p + scheme->pk);
        p += scheme->pk + 4;
        if (len > MAX_MESSAGE || len > budget || len > (size_t)(end - p)) return 0;
        budget -= len;
        rows[i].msg = p;
        rows[i].len = len;
        rows[i].sig = end + 4 + i * scheme->sig;
        p += len;
    }
    if (p != end) return 0;
    // Sort only the key index so verification follows statement order.
    qsort(keys, count, sizeof *keys, compare_keys);
    for (size_t i = 1; i < count; i++)
        if (!compare_keys(&keys[i - 1], &keys[i])) return 0;
    return 1;
}

static int run(FILE *file) {
    if (fseek(file, 0, SEEK_END)) return 1;
    long size = ftell(file);
    if (size < 60 || size > MAX_FILE || fseek(file, 0, SEEK_SET)) return 1;
    byte *buf = malloc(size);
    if (!buf) return 1;
    int ok = fread(buf, 1, size, file) == (size_t)size && fgetc(file) == EOF &&
             !ferror(file) && decode(buf, size);
    struct timespec start, stop;
    if (!ok || clock_gettime(CLOCK_MONOTONIC, &start)) {
        free(buf);
        return 1;
    }
    int failed = 0;
    for (size_t i = 0; i < count; i++)
        failed |= scheme->verify(rows[i].sig, rows[i].msg, rows[i].len, NULL, 0, rows[i].pk);
    int err = clock_gettime(CLOCK_MONOTONIC, &stop);
    free(buf);
    if (err || failed) return 1;
    int64_t ns = (stop.tv_sec - start.tv_sec) * INT64_C(1000000000) + stop.tv_nsec - start.tv_nsec;
    return printf("{\"records\":%zu,\"parameter_set\":\"ML-DSA-%u\",\"verified\":true,"
                  "\"verify_ns\":%" PRId64 "}\n", count, scheme->id, ns) < 0 || fflush(stdout);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fputs("usage: native SIGNED_INPUT\n", stderr);
        return 2;
    }
    FILE *file = fopen(argv[1], "rb");
    if (!file) {
        perror(argv[1]);
        return 1;
    }
    int status = run(file);
    fclose(file);
    if (status) fputs("Cannot read or verify a distinct-key signed batch\n", stderr);
    return status;
}
