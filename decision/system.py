import sys


def disable_efficiency_mode():
    """Stop Windows 11 from parking this windowless process on efficiency cores.

    Without this, background fit workers ran at ~40% of a core on a hybrid Intel CPU.
    """
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]

    process_power_throttling, execution_speed = 4, 0x1
    state = PowerThrottling(1, execution_speed, 0)
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                               wintypes.DWORD]
    kernel32.SetProcessInformation.restype = wintypes.BOOL
    kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), process_power_throttling,
                                   ctypes.byref(state), ctypes.sizeof(state))
