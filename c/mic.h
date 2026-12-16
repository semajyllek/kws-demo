/* mic: 16 kHz mono float capture from an input device (miniaudio), read in blocking chunks. */
#ifndef MIC_H
#define MIC_H
#include <stddef.h>

typedef struct mic mic;

/* Print the input devices, one per line: index TAB name. Returns 0, or -1 if audio can't be opened. */
int mic_list(void);
/* Open input device `device` (index from mic_list, or -1 for the default) and start capturing; NULL on failure. */
mic *mic_open(int device);
/* Block until n samples have arrived, then copy them into out. Returns 0, or -1 if capture stopped. */
int mic_read(mic *m, float *out, size_t n);
void mic_close(mic *m);
#endif
