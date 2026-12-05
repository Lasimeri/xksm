/* termshim.c: portable C17 POSIX shim for xksm-tui.
 * Keeps OS-specific struct layouts (termios, winsize, pollfd, tm, sigaction) out of Rust FFI
 * so xksm-tui builds cleanly on Linux x86_64 (glibc/musl) and BSD/macOS with
 * zero third-party Rust crates. */
#define _POSIX_C_SOURCE 200809L
#define _XOPEN_SOURCE 700
#define _DEFAULT_SOURCE

#include <errno.h>
#include <locale.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#include <wchar.h>

typedef struct xksm_tm_fields {
    int32_t year;
    int32_t mon;
    int32_t mday;
    int32_t hour;
    int32_t min;
    int32_t sec;
    int32_t gmtoff_min;
} xksm_tm_fields;

static struct termios g_saved_termios;
static volatile sig_atomic_t g_raw_active = 0;

static void write_all_signal_safe(int fd, const char *s, size_t n)
{
    size_t off = 0;
    while (off < n) {
        ssize_t w = write(fd, s + off, n - off);
        if (w <= 0) {
            if (w < 0 && errno == EINTR)
                continue;
            break;
        }
        off += (size_t)w;
    }
}

void xksm_term_leave_raw(void)
{
    if (!g_raw_active)
        return;
    g_raw_active = 0;
    static const char seq[] = "\x1b[0m\x1b[?25h\x1b[?1049l";
    write_all_signal_safe(STDOUT_FILENO, seq, sizeof(seq) - 1);
    (void)tcsetattr(STDIN_FILENO, TCSANOW, &g_saved_termios);
}

static void term_signal_handler(int sig)
{
    xksm_term_leave_raw();
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = SIG_DFL;
    sigemptyset(&sa.sa_mask);
    (void)sigaction(sig, &sa, NULL);
    (void)raise(sig);
    _exit(128 + sig);
}

void xksm_term_init_locale(void)
{
    (void)setlocale(LC_ALL, "");
}

int xksm_term_wcwidth(uint32_t cp)
{
    if (cp > 0x10FFFFu)
        return -1;
    return wcwidth((wchar_t)cp);
}

int xksm_term_isatty_stdio(void)
{
    return (isatty(STDIN_FILENO) == 1 && isatty(STDOUT_FILENO) == 1) ? 1 : 0;
}

int xksm_term_enter_raw(void)
{
    struct termios orig;
    if (tcgetattr(STDIN_FILENO, &orig) != 0)
        return -1;
    g_saved_termios = orig;

    struct termios raw = orig;
    raw.c_iflag &= (tcflag_t)~(IGNBRK | BRKINT | PARMRK | ISTRIP | INLCR | IGNCR | ICRNL | IXON);
    raw.c_oflag |= (tcflag_t)(OPOST | ONLCR);
    raw.c_cflag &= (tcflag_t)~(CSIZE | PARENB);
    raw.c_cflag |= (tcflag_t)CS8;
    raw.c_lflag &= (tcflag_t)~(ECHO | ECHONL | ICANON | ISIG | IEXTEN);
    raw.c_cc[VMIN] = 1;
    raw.c_cc[VTIME] = 0;

    if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) != 0)
        return -1;
    g_raw_active = 1;

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = term_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    (void)sigaction(SIGTERM, &sa, NULL);
    (void)sigaction(SIGHUP, &sa, NULL);
    (void)sigaction(SIGQUIT, &sa, NULL);
    return 0;
}

int xksm_term_winsize(uint16_t *cols, uint16_t *rows)
{
    struct winsize ws;
    memset(&ws, 0, sizeof(ws));
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) != 0)
        return -1;
    if (cols)
        *cols = ws.ws_col;
    if (rows)
        *rows = ws.ws_row;
    return 0;
}

/* Returns: 1 = POLLIN ready, 0 = timeout/EINTR, -1 = POLLHUP/POLLERR/POLLNVAL (EOF/hangup). */
int xksm_term_poll_stdin(int timeout_ms)
{
    struct pollfd pfd;
    pfd.fd = STDIN_FILENO;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int rc = poll(&pfd, 1, timeout_ms);
    if (rc < 0)
        return (errno == EINTR) ? 0 : -1;
    if (rc == 0)
        return 0;
    if (pfd.revents & POLLIN)
        return 1;
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL))
        return -1;
    return 0;
}

/* Returns: >0 bytes read, 0 on EOF, -2 on EINTR/EAGAIN, -1 on hard error. */
int64_t xksm_term_read_stdin(uint8_t *buf, size_t cap)
{
    if (!buf || cap == 0)
        return 0;
    ssize_t r = read(STDIN_FILENO, buf, cap);
    if (r < 0) {
        if (errno == EINTR || errno == EAGAIN)
            return -2;
        return -1;
    }
    return (int64_t)r;
}

/* Portable localtime_r wrapper; returns 0 on success, -1 on out-of-range or error. */
int xksm_term_localtime(int64_t epoch_sec, xksm_tm_fields *out)
{
    if (!out)
        return -1;
    /* Guard extreme timestamps that overflow 32-bit tm_year or localtime_r. */
    if (epoch_sec < -62167219200LL || epoch_sec > 253402300799LL)
        return -1;
    time_t t = (time_t)epoch_sec;
    struct tm tm_buf;
    if (!localtime_r(&t, &tm_buf))
        return -1;
    out->year = (int32_t)(tm_buf.tm_year + 1900);
    out->mon = (int32_t)(tm_buf.tm_mon + 1);
    out->mday = (int32_t)tm_buf.tm_mday;
    out->hour = (int32_t)tm_buf.tm_hour;
    out->min = (int32_t)tm_buf.tm_min;
    out->sec = (int32_t)tm_buf.tm_sec;
    out->gmtoff_min = (int32_t)(tm_buf.tm_gmtoff / 60);
    return 0;
}

int xksm_term_chmod(const char *path, uint32_t mode)
{
    if (!path)
        return -1;
    return chmod(path, (mode_t)mode) == 0 ? 0 : -1;
}
