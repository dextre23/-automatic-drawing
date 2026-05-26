#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cmath>
#include <cstdint>

extern "C" {

// ── Mouse Control ─────────────────────────────────────────

__declspec(dllexport) void mouse_move(int x, int y)
{
    INPUT inp = {};
    inp.type = INPUT_MOUSE;
    inp.mi.dwFlags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK;
    int vw = GetSystemMetrics(SM_CXVIRTUALSCREEN);
    int vh = GetSystemMetrics(SM_CYVIRTUALSCREEN);
    int vl = GetSystemMetrics(SM_XVIRTUALSCREEN);
    int vt = GetSystemMetrics(SM_YVIRTUALSCREEN);
    if (vw == 0 || vh == 0) {
        vw = GetSystemMetrics(SM_CXSCREEN);
        vh = GetSystemMetrics(SM_CYSCREEN);
        vl = 0; vt = 0;
    }
    inp.mi.dx = (int)((x - vl) * 65535LL / vw);
    inp.mi.dy = (int)((y - vt) * 65535LL / vh);
    SendInput(1, &inp, sizeof(INPUT));
}

__declspec(dllexport) void mouse_down()
{
    INPUT inp = {};
    inp.type = INPUT_MOUSE;
    inp.mi.dwFlags = MOUSEEVENTF_LEFTDOWN;
    SendInput(1, &inp, sizeof(INPUT));
}

__declspec(dllexport) void mouse_up()
{
    INPUT inp = {};
    inp.type = INPUT_MOUSE;
    inp.mi.dwFlags = MOUSEEVENTF_LEFTUP;
    SendInput(1, &inp, sizeof(INPUT));
}

// ── High-Precision Sleep ──────────────────────────────────

static double g_freq = 0.0;

static void ensure_freq()
{
    if (g_freq == 0.0) {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        g_freq = (double)f.QuadPart;
    }
}

__declspec(dllexport) void precise_sleep(double seconds)
{
    if (seconds <= 0.0) return;
    ensure_freq();
    LARGE_INTEGER start;
    QueryPerformanceCounter(&start);
    double target_count = seconds * g_freq;
    while (true) {
        LARGE_INTEGER now;
        QueryPerformanceCounter(&now);
        double elapsed = (double)(now.QuadPart - start.QuadPart);
        double remaining = target_count - elapsed;
        if (remaining <= 0.0) break;
        if (remaining > g_freq * 0.002) {
            Sleep(1);
        }
    }
}

// ── Drawing State ─────────────────────────────────────────

static volatile bool g_stop = false;
static volatile bool g_paused = false;

__declspec(dllexport) void set_stop(int val) { g_stop = val != 0; }
__declspec(dllexport) int  get_stop()        { return g_stop ? 1 : 0; }
__declspec(dllexport) void toggle_pause()    { g_paused = !g_paused; }
__declspec(dllexport) int  is_paused()       { return g_paused ? 1 : 0; }

// ── Point data layout (flat arrays) ───────────────────────
// paths: [x0,y0, x1,y1, ...] for all paths concatenated
// delays & skip_factors: one per point, same index as paths
// path_starts: start index in paths array for each path
// path_lengths: number of points in each path

__declspec(dllexport) int draw_all(
    const int* paths,
    const float* delays,
    const int* skip_factors,
    const int* path_starts,
    const int* path_lengths,
    int num_paths,
    int total_points,
    int min_move,
    int inter_path_delay_ms,
    int pre_down_delay_ms
)
{
    g_stop = false;
    g_paused = false;
    ensure_freq();

    int last_x = -1, last_y = -1;

    for (int p = 0; p < num_paths; p++) {
        if (g_stop) break;
        int start = path_starts[p];
        int len   = path_lengths[p];
        if (len < 2) continue;

        // Move to first point
        int fx = paths[start * 2 + 0];
        int fy = paths[start * 2 + 1];
        if (abs(fx - last_x) >= min_move || abs(fy - last_y) >= min_move) {
            mouse_move(fx, fy);
            last_x = fx; last_y = fy;
        }
        precise_sleep(pre_down_delay_ms / 1000.0);
        if (g_stop) break;
        mouse_down();
        precise_sleep(0.025);

        for (int i = 1; i < len; i++) {
            if (g_stop) break;
            while (g_paused && !g_stop) {
                Sleep(50);
            }
            if (g_stop) break;

            int idx = start + i;
            int x = paths[idx * 2 + 0];
            int y = paths[idx * 2 + 1];

            if (abs(x - last_x) >= min_move || abs(y - last_y) >= min_move) {
                mouse_move(x, y);
                last_x = x; last_y = y;
            }

            float d = delays[idx];
            if (d < 0.001f) d = 0.004f;
            precise_sleep(d);

            // Skip ahead
            i += skip_factors[idx] - 1;

            // Fail-safe check
            if (i % 64 == 0) {
                POINT pt;
                GetCursorPos(&pt);
                if (pt.x == 0 && pt.y == 0) {
                    mouse_up();
                    return -1;
                }
            }
        }

        mouse_up();
        precise_sleep(inter_path_delay_ms / 1000.0);
    }

    mouse_up();
    return g_stop ? 1 : 0;
}

} // extern "C"
