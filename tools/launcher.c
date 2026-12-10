/*
 * Tiny native launcher for Nightscape Studio.
 *
 * macOS LaunchServices refuses to launch a bundle whose executable is an
 * unsigned shell script, so this Mach-O binary is the bundle's real entry
 * point.  It then hands control to a symlink that lives beside it in
 * Contents/MacOS and points at the project's virtual-environment Python.
 *
 * Using a symlink inside the bundle (instead of exec'ing the Python outside
 * it) keeps the process associated with the .app, so the Dock and menu bar
 * show "Nightscape Studio".  `__PYVENV_LAUNCHER__` tells CPython where the
 * real interpreter lives so the venv is still activated.
 */

#include <limits.h>
#include <mach-o/dyld.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void show_setup_alert(void) {
    const char *script =
        "osascript -e 'display alert \"Nightscape Studio needs setup\" "
        "message \"The Python environment is missing. Double-click setup.sh "
        "in the Nightscape Studio folder, then reopen this app.\"'";
    (void)system(script);
}

int main(int argc, char **argv) {
    char exe[PATH_MAX];
    uint32_t size = (uint32_t)sizeof(exe);
    if (_NSGetExecutablePath(exe, &size) != 0) {
        return 1;
    }

    char *slash = strrchr(exe, '/');
    if (slash == NULL) {
        return 1;
    }
    *slash = '\0';  /* .../Nightscape Studio.app/Contents/MacOS */

    char candidate[PATH_MAX];
    snprintf(candidate, sizeof(candidate), "%s/../../..", exe);

    char root[PATH_MAX];
    if (realpath(candidate, root) == NULL) {
        snprintf(root, sizeof(root), "%s", candidate);
    }

    char python[PATH_MAX];
    snprintf(python, sizeof(python), "%s/.venv/bin/python", root);
    if (access(python, X_OK) != 0) {
        show_setup_alert();
        return 1;
    }

    char link[PATH_MAX];
    snprintf(link, sizeof(link), "%s/Nightscape Studio", exe);

    /* The symlink makes macOS treat this as a bundled app, but fall back to
     * the interpreter directly if the bundle was copied without it. */
    const char *program = access(link, X_OK) == 0 ? link : python;

    /* Keep the venv active when argv[0] is no longer the interpreter path. */
    if (getenv("__PYVENV_LAUNCHER__") == NULL) {
        setenv("__PYVENV_LAUNCHER__", python, 1);
    }

    char **args = calloc((size_t)argc + 4, sizeof(char *));
    if (args == NULL) {
        return 1;
    }

    int n = 0;
    args[n++] = (char *)"Nightscape Studio";
    args[n++] = "-m";
    args[n++] = "milkyway_stacker";
    for (int i = 1; i < argc; i++) {
        args[n++] = argv[i];
    }
    args[n] = NULL;

    if (chdir(root) != 0) {
        /* Keep going: Python can still import from the absolute project path. */
    }
    execv(program, args);

    perror("Nightscape Studio");
    free(args);
    return 1;
}
