/* wav: see wav.h. */
#include "wav.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

float *read_wav(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    unsigned char h[12], c[8];
    uint16_t fmt = 0, ch = 0, bits = 0;
    uint32_t rate = 0;
    float *out = NULL;
    if (!f) return NULL;
    if (fread(h, 1, 12, f) != 12 || memcmp(h, "RIFF", 4) || memcmp(h + 8, "WAVE", 4)) goto done;
    while (fread(c, 1, 8, f) == 8) {
        uint32_t size = c[4] | c[5] << 8 | c[6] << 16 | (uint32_t)c[7] << 24;
        if (!memcmp(c, "fmt ", 4)) {
            unsigned char b[16];
            if (size < 16 || fread(b, 1, 16, f) != 16) goto done;
            fmt = b[0] | b[1] << 8, ch = b[2] | b[3] << 8, rate = b[4] | b[5] << 8 | b[6] << 16 | (uint32_t)b[7] << 24;
            bits = b[14] | b[15] << 8;
            fseek(f, size - 16 + (size & 1), SEEK_CUR);
        } else if (!memcmp(c, "data", 4)) {
            int pcm16 = fmt == 1 && bits == 16, f32 = fmt == 3 && bits == 32;
            if (ch != 1 || rate != 16000 || !(pcm16 || f32)) goto done;
            *n = size / (bits / 8);
            out = malloc(*n * sizeof(float) + 1);
            unsigned char *raw = malloc(size + 1);
            if (!out || !raw || fread(raw, 1, size, f) != size) { free(raw); free(out); out = NULL; goto done; }
            for (size_t i = 0; i < *n; i++) {
                if (pcm16) out[i] = (int16_t)(raw[2 * i] | raw[2 * i + 1] << 8) / 32768.0f;
                else memcpy(&out[i], raw + 4 * i, 4);
            }
            free(raw);
            goto done;
        } else {
            fseek(f, size + (size & 1), SEEK_CUR);
        }
    }
done:
    fclose(f);
    return out;
}
