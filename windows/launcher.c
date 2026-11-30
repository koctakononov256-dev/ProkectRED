#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>

static wchar_t directory[32768];
static wchar_t interpreter[32768];
static wchar_t entry[32768];
static wchar_t command[65536];

static int show_error(const wchar_t *message)
{
    MessageBoxW(NULL, message, L"WorkerEXP", MB_OK | MB_ICONERROR);
    return 1;
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, LPWSTR arguments, int show)
{
    DWORD length = GetModuleFileNameW(NULL, directory, ARRAYSIZE(directory));
    if (!length || length >= ARRAYSIZE(directory))
        return show_error(L"Cannot locate the WorkerEXP folder.");

    wchar_t *separator = wcsrchr(directory, L'\\');
    if (!separator)
        return show_error(L"Cannot locate the WorkerEXP folder.");
    *separator = L'\0';

    if (swprintf(interpreter, ARRAYSIZE(interpreter), L"%ls\\runtime\\pythonw.exe", directory) < 0 ||
        swprintf(entry, ARRAYSIZE(entry), L"%ls\\windows_entry.py", directory) < 0 ||
        swprintf(command, ARRAYSIZE(command), L"\"%ls\" -B \"%ls\"", interpreter, entry) < 0)
        return show_error(L"The path is too long. Extract WorkerEXP into a shorter path.");

    if (GetFileAttributesW(interpreter) == INVALID_FILE_ATTRIBUTES ||
        GetFileAttributesW(entry) == INVALID_FILE_ATTRIBUTES)
        return show_error(L"Extract the full WorkerEXP ZIP and keep its files together.");

    STARTUPINFOW startup = { .cb = sizeof(startup) };
    PROCESS_INFORMATION process;
    if (!CreateProcessW(interpreter, command, NULL, NULL, FALSE, 0, NULL,
                        directory, &startup, &process))
        return show_error(L"WorkerEXP could not start. See the instructions in START.txt.");

    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return 0;
}
