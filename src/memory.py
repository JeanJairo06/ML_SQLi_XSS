
import sys


def _windows_peak_rss_bytes() -> int:

    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):

        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL(
        "kernel32", use_last_error=True
    )

    psapi = ctypes.WinDLL(
        "psapi", use_last_error=True
    )

    get_process = kernel32.GetCurrentProcess
    get_process.argtypes = []
    get_process.restype = wintypes.HANDLE

    get_memory = psapi.GetProcessMemoryInfo

    get_memory.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD,
    ]

    get_memory.restype = wintypes.BOOL

    counters = ProcessMemoryCounters()

    counters.cb = ctypes.sizeof(counters)

    success = get_memory(
        get_process(),
        ctypes.byref(counters),
        counters.cb,
    )

    if not success:
        raise ctypes.WinError(
            ctypes.get_last_error()
        )

    return int(counters.PeakWorkingSetSize)


def _linux_peak_rss_bytes() -> int:

    import resource

    usage = resource.getrusage(
        resource.RUSAGE_SELF
    )

    # Linux devuelve ru_maxrss en KiB.
    return int(usage.ru_maxrss) * 1024


def peak_rss_bytes() -> int:

    if sys.platform == "win32":
        value = _windows_peak_rss_bytes()

    elif sys.platform.startswith("linux"):
        value = _linux_peak_rss_bytes()

    else:
        raise NotImplementedError(
            "Unsupported memory measurement platform"
        )

    if type(value) is not int or value <= 0:
        raise RuntimeError("Invalid peak RSS")

    return value


def memory_statistics() -> dict:

    peak = peak_rss_bytes()

    return {
        "platform": sys.platform,
        "measurement": (
            "process_lifetime_peak_resident_memory"
        ),
        "peak_rss_bytes": peak,
        "peak_rss_mib": peak / (1024 ** 2),
    }
