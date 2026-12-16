/* kws: listen to the microphone (miniaudio) and print a line, and optionally run a command, every time a keyword
 * phrase is heard.
 *
 *   kws devices                              list input devices
 *   kws listen DETECTOR.kwd [...] [--on [PHRASE=]COMMAND ...] [--device N] [--threshold X] [--threads N]
 *              [--encoder FILE] [--wav FILE]
 *       one line per detection on stdout (seconds TAB phrase TAB probability), and the command run in the background
 *       with KWS_PHRASE and KWS_PROBABILITY set; "PHRASE=COMMAND" binds one phrase, a bare COMMAND all. --wav reads a
 *       16 kHz mono recording instead of the microphone.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kwspot.h"
#include "mic.h"
#include "run.h"
#include "wav.h"

#define MAX_ITEMS 64

static int usage(void)
{
    fprintf(stderr, "usage: kws devices\n"
                    "       kws listen DETECTOR.kwd [...] [--on [PHRASE=]COMMAND ...] [--device N] "
                    "[--threshold X] [--threads N] [--encoder FILE] [--wav FILE]\n");
    return 2;
}

typedef struct {
    const char *phrase; /* NULL: every phrase */
    const char *command;
} action;

/* "PHRASE=COMMAND" or "COMMAND" (the first '=' splits) into a; the spec is modified. */
static void parse_action(char *spec, action *a)
{
    char *eq = strchr(spec, '=');
    if (!eq) {
        a->phrase = NULL, a->command = spec;
        return;
    }
    *eq = 0;
    char *p = spec, *end = eq;
    while (*p == ' ') p++;
    while (end > p && end[-1] == ' ') *--end = 0;
    a->phrase = p, a->command = eq + 1;
}

/* The command for phrase: its own binding, else the all-phrases one, else NULL. */
static const char *action_for(const action *acts, int n, const char *phrase)
{
    const char *all = NULL;
    for (int i = 0; i < n; i++) {
        if (acts[i].phrase && !strcmp(acts[i].phrase, phrase)) return acts[i].command;
        if (!acts[i].phrase) all = acts[i].command;
    }
    return all;
}

/* The next chunk from the microphone or the recording; 0, or -1 when the audio ends. */
static int next_chunk(mic *m, const float *audio, size_t n, size_t *pos, float *chunk)
{
    if (m) return mic_read(m, chunk, KWS_CHUNK);
    if (*pos + KWS_CHUNK > n) return -1;
    memcpy(chunk, audio + *pos, KWS_CHUNK * sizeof *chunk);
    *pos += KWS_CHUNK;
    return 0;
}

static int cmd_listen(int argc, char **argv)
{
    const char *paths[MAX_ITEMS], *encoder = NULL, *wav = NULL;
    action acts[MAX_ITEMS];
    int n_paths = 0, n_acts = 0, device = -1, threads = 1;
    double threshold = -1;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--on") && i + 1 < argc && n_acts < MAX_ITEMS) parse_action(argv[++i], &acts[n_acts++]);
        else if (!strcmp(argv[i], "--device") && i + 1 < argc) device = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threshold") && i + 1 < argc) threshold = atof(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--encoder") && i + 1 < argc) encoder = argv[++i];
        else if (!strcmp(argv[i], "--wav") && i + 1 < argc) wav = argv[++i];
        else if (argv[i][0] == '-' || n_paths == MAX_ITEMS) return usage();
        else paths[n_paths++] = argv[i];
    }
    if (!n_paths) return usage();
    char err[4600];
    kws_spotter *sp = kws_open(encoder, paths, n_paths, threads, err, sizeof err);
    if (!sp) return fprintf(stderr, "kws: %s\n", err), 1;
    int np = kws_num_phrases(sp);
    for (int i = 0; i < np && threshold >= 0; i++) kws_set_threshold(sp, i, threshold);
    size_t n = 0, pos = 0;
    float *audio = wav ? read_wav(wav, &n) : NULL;
    mic *m = wav ? NULL : mic_open(device);
    if (wav ? !audio : !m) {
        if (wav) fprintf(stderr, "kws: %s is not a 16 kHz mono wav\n", wav);
        return kws_close(sp), 1;
    }
    if (m) {
        fprintf(stderr, "listening for");
        for (int i = 0; i < np; i++) fprintf(stderr, "%s \"%s\"", i ? "," : "", kws_phrase(sp, i));
        fprintf(stderr, " (Ctrl-C to stop)\n");
    }
    kws_result res[MAX_ITEMS];
    float chunk[KWS_CHUNK];
    long steps = 0;
    int rc = 0;
    while (next_chunk(m, audio, n, &pos, chunk) == 0) {
        if (kws_process(sp, chunk, res)) {
            fprintf(stderr, "kws: onnxruntime error\n");
            rc = 1;
            break;
        }
        steps++;
        for (int i = 0; i < np; i++) {
            if (!res[i].fired) continue;
            printf("%.2f\t%s\t%.3f\n", steps * 0.08, res[i].phrase, res[i].probability);
            fflush(stdout);
            const char *cmd = action_for(acts, n_acts, res[i].phrase);
            if (cmd && run_detached(cmd, res[i].phrase, res[i].probability))
                fprintf(stderr, "kws: couldn't run: %s\n", cmd);
        }
    }
    mic_close(m);
    free(audio);
    kws_close(sp);
    return rc;
}

int main(int argc, char **argv)
{
    if (argc < 2) return usage();
    if (!strcmp(argv[1], "devices")) return mic_list() ? 1 : 0;
    if (!strcmp(argv[1], "listen")) return cmd_listen(argc - 2, argv + 2);
    return usage();
}
