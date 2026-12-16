/* mic: see mic.h. miniaudio converts the device's format and rate to 16 kHz mono float; its callback writes a lock-free
 * ring buffer, and mic_read waits on an event the callback signals. */
#include "mic.h"

#include <stdio.h>
#include <stdlib.h>

#include "miniaudio.h"

#define MIC_RATE 16000
#define MIC_RING (MIC_RATE * 4) /* 4 s of audio between callback and reader */

struct mic {
    ma_context ctx;
    ma_device dev;
    ma_pcm_rb ring;
    ma_event ready;
    volatile int overruns;
};

static void on_audio(ma_device *dev, void *out, const void *in, ma_uint32 frames)
{
    (void)out;
    mic *m = dev->pUserData;
    const float *src = in;
    while (frames > 0) {
        ma_uint32 n = frames;
        void *dst;
        if (ma_pcm_rb_acquire_write(&m->ring, &n, &dst) != MA_SUCCESS || n == 0) {
            m->overruns++; /* the reader fell 4 s behind: drop the rest */
            break;
        }
        ma_copy_pcm_frames(dst, src, n, ma_format_f32, 1);
        ma_pcm_rb_commit_write(&m->ring, n);
        src += n;
        frames -= n;
    }
    ma_event_signal(&m->ready);
}

int mic_list(void)
{
    ma_context ctx;
    ma_device_info *devs;
    ma_uint32 n;
    if (ma_context_init(NULL, 0, NULL, &ctx) != MA_SUCCESS) return -1;
    if (ma_context_get_devices(&ctx, NULL, NULL, &devs, &n) != MA_SUCCESS) {
        ma_context_uninit(&ctx);
        return -1;
    }
    for (ma_uint32 i = 0; i < n; i++) printf("%u\t%s%s\n", i, devs[i].name, devs[i].isDefault ? "  (default)" : "");
    ma_context_uninit(&ctx);
    return 0;
}

mic *mic_open(int device)
{
    mic *m = calloc(1, sizeof *m);
    if (!m || ma_context_init(NULL, 0, NULL, &m->ctx) != MA_SUCCESS) goto fail;
    ma_device_config cfg = ma_device_config_init(ma_device_type_capture);
    cfg.capture.format = ma_format_f32;
    cfg.capture.channels = 1;
    cfg.sampleRate = MIC_RATE;
    cfg.dataCallback = on_audio;
    cfg.pUserData = m;
    if (device >= 0) {
        ma_device_info *devs;
        ma_uint32 n;
        if (ma_context_get_devices(&m->ctx, NULL, NULL, &devs, &n) != MA_SUCCESS || (ma_uint32)device >= n) {
            fprintf(stderr, "mic: no input device %d (see: kws devices)\n", device);
            goto fail_ctx;
        }
        cfg.capture.pDeviceID = &devs[device].id;
    }
    if (ma_pcm_rb_init(ma_format_f32, 1, MIC_RING, NULL, NULL, &m->ring) != MA_SUCCESS) goto fail_ctx;
    if (ma_event_init(&m->ready) != MA_SUCCESS) goto fail_rb;
    if (ma_device_init(&m->ctx, &cfg, &m->dev) != MA_SUCCESS) goto fail_ev;
    if (ma_device_start(&m->dev) != MA_SUCCESS) goto fail_dev;
    return m;
fail_dev:
    ma_device_uninit(&m->dev);
fail_ev:
    ma_event_uninit(&m->ready);
fail_rb:
    ma_pcm_rb_uninit(&m->ring);
fail_ctx:
    ma_context_uninit(&m->ctx);
fail:
    free(m);
    fprintf(stderr, "mic: could not open the input device (on macOS, allow microphone access for the terminal)\n");
    return NULL;
}

int mic_read(mic *m, float *out, size_t n)
{
    while (n > 0) {
        ma_uint32 k = (ma_uint32)n;
        void *src;
        if (ma_pcm_rb_acquire_read(&m->ring, &k, &src) != MA_SUCCESS) return -1;
        if (k == 0) {
            if (ma_device_get_state(&m->dev) != ma_device_state_started) return -1;
            ma_event_wait(&m->ready);
            continue;
        }
        ma_copy_pcm_frames(out, src, k, ma_format_f32, 1);
        ma_pcm_rb_commit_read(&m->ring, k);
        out += k;
        n -= k;
    }
    return 0;
}

void mic_close(mic *m)
{
    if (!m) return;
    ma_device_uninit(&m->dev);
    ma_event_uninit(&m->ready);
    ma_pcm_rb_uninit(&m->ring);
    ma_context_uninit(&m->ctx);
    free(m);
}
