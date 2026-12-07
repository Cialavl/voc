#include "internal.h"

// Window properties belong to the process that set them. An attached input queue
// can make GetActiveWindow return another GLFW process's window.
static HANDLE owned_window_property(HWND window, LPCWSTR property)
{
    DWORD owner = 0;
    if (!GetWindowThreadProcessId(window, &owner) || owner != GetCurrentProcessId())
        return NULL;
    return GetPropW(window, property);
}

#define GetPropW owned_window_property
#include "win32_window.c"
