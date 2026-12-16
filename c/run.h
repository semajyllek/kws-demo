/* run: start a shell command without waiting for it (the action on a detection). */
#ifndef RUN_H
#define RUN_H
/* Run cmd through the system shell in the background, with KWS_PHRASE and KWS_PROBABILITY set. Returns 0 if it started. */
int run_detached(const char *cmd, const char *phrase, double probability);
#endif
