/* wav: read a 16 kHz mono wav file. */
#ifndef WAV_H
#define WAV_H
#include <stddef.h>

/* Read a 16 kHz mono wav (16-bit PCM or 32-bit float) into a malloc'd buffer of *n samples; NULL on error. */
float *read_wav(const char *path, size_t *n);
#endif
