/* run: see run.h. POSIX: fork + /bin/sh -c, children reaped automatically; Windows: cmd /c via CreateProcess. */
#include "run.h"

#include <stdio.h>
#include <stdlib.h>

#ifdef _WIN32
#include <windows.h>

int run_detached(const char *cmd, const char *phrase, double probability)
{
    char line[8192];
    STARTUPINFOA si = {sizeof si};
    PROCESS_INFORMATION pi;
    snprintf(line, sizeof line, "cmd /c %s", cmd);
    char prob[32];
    snprintf(prob, sizeof prob, "%.3f", probability);
    SetEnvironmentVariableA("KWS_PHRASE", phrase);
    SetEnvironmentVariableA("KWS_PROBABILITY", prob);
    if (!CreateProcessA(NULL, line, NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi)) return -1;
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
}
#else
#include <signal.h>
#include <unistd.h>

int run_detached(const char *cmd, const char *phrase, double probability)
{
    static int reaping;
    if (!reaping) {  /* finished actions are reaped by the system, never left as zombies */
        signal(SIGCHLD, SIG_IGN);
        reaping = 1;
    }
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        char prob[32];
        snprintf(prob, sizeof prob, "%.3f", probability);
        setenv("KWS_PHRASE", phrase, 1);
        setenv("KWS_PROBABILITY", prob, 1);
        execl("/bin/sh", "sh", "-c", cmd, (char *)NULL);
        _exit(127);
    }
    return 0;
}
#endif
