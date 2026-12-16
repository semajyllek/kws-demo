#ifndef KWSPOT_SHA256_H
#define KWSPOT_SHA256_H

/* SHA-256 of a file as 64 lowercase hex chars + NUL. Returns 0, or -1 if the file can't be read. */
int sha256_file_hex(const char *path, char out[65]);

#endif
