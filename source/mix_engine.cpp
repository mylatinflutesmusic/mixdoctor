#include "mix_engine.h"

#include "mix_paths.h"

#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <cerrno>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;
#endif

namespace mixdoc {

namespace {

size_t valuePos (const std::string& line, const char* key)
{
	const std::string k = std::string ("\"") + key + "\"";
	size_t pos = line.find (k);
	if (pos == std::string::npos)
		return pos;
	pos = line.find (':', pos + k.size ());
	if (pos == std::string::npos)
		return pos;
	++pos;
	while (pos < line.size () && (line[pos] == ' ' || line[pos] == '\t'))
		++pos;
	return pos;
}

bool jsonNumber (const std::string& line, const char* key, double& out)
{
	const size_t pos = valuePos (line, key);
	if (pos == std::string::npos || pos >= line.size ())
		return false;
	out = std::atof (line.c_str () + pos);
	return true;
}

bool jsonString (const std::string& line, const char* key, std::string& out)
{
	size_t pos = valuePos (line, key);
	if (pos == std::string::npos || pos >= line.size ())
		return false;
	if (line[pos] == '"')
		++pos;
	std::string s;
	while (pos < line.size () && line[pos] != '"')
	{
		const char c = line[pos];
		if (c == '\\' && pos + 1 < line.size ())
		{
			const char e = line[pos + 1];
			switch (e)
			{
				case 'n': s.push_back ('\n'); break;
				case 't': s.push_back ('\t'); break;
				case '"': s.push_back ('"'); break;
				case '\\': s.push_back ('\\'); break;
				case '/': s.push_back ('/'); break;
				default: s.push_back (e); break;
			}
			pos += 2;
		}
		else
		{
			s.push_back (c);
			++pos;
		}
	}
	out = s;
	return true;
}

std::string envValue (const char* name)
{
	const char* v = std::getenv (name);
	return v ? std::string (v) : std::string ();
}

#if ! defined(_WIN32)
// Resolves to the file that holds this code: Contents/MacOS/<plugin>.
void addressAnchor ()
{
}
#endif

} // namespace

std::string Engine::moduleDirectory ()
{
#if defined(_WIN32)
	static const std::string cached = [] {
		HMODULE module = nullptr;
		if (! GetModuleHandleExW (GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
		                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		                          reinterpret_cast<LPCWSTR> (&moduleDirectory), &module))
			return std::string ();
		wchar_t path[4096] = {0};
		const DWORD n = GetModuleFileNameW (module, path, 4096);
		if (n == 0)
			return std::string ();
		return std::filesystem::path (std::wstring (path, n)).parent_path ().string ();
	}();
	return cached;
#else
	static const std::string cached = [] {
		Dl_info info{};
		if (dladdr (reinterpret_cast<const void*> (&addressAnchor), &info) == 0 ||
		    info.dli_fname == nullptr)
			return std::string ();
		char resolved[PATH_MAX] = {0};
		if (::realpath (info.dli_fname, resolved) == nullptr)
			return std::string ();
		return paths::parent (std::string (resolved));
	}();
	return cached;
#endif
}

std::string Engine::findScript ()
{
	const std::string fromEnv = envValue ("MIXDOC_ENGINE");
	if (paths::isFile (fromEnv))
		return fromEnv;

	const std::string moduleDir = moduleDirectory ();
	std::vector<std::string> candidates;
	if (! moduleDir.empty ())
	{
		// macOS:   Contents/MacOS        -> ../Resources/engine
		// Windows: Contents/x86_64-win   -> ../Resources/engine
		candidates.push_back (paths::join (moduleDir, "../Resources/engine/mix_report.py"));
		// Development builds keep the engine next to the binary.
		candidates.push_back (paths::join (moduleDir, "engine/mix_report.py"));
		// Older Windows bundles put Resources outside Contents.
		candidates.push_back (paths::join (moduleDir,
		                                   "../../Resources/engine/mix_report.py"));
	}
	const std::string home = paths::homeDirectory ();
	if (! home.empty ())
		candidates.push_back (paths::join (home, "Documents/AndeanMixDoctor/engine/mix_report.py"));

	for (const auto& c : candidates)
		if (paths::isFile (c))
			return c;
	return std::string ();
}

std::string Engine::findPython ()
{
	const std::string fromEnv = envValue ("MIXDOC_PYTHON");
	if (paths::isFile (fromEnv))
		return fromEnv;
#if defined(_WIN32)
	return "python";
#else
	// PATH is searched; these are only the usual places worth naming first.
	for (const char* p : { "/usr/bin/python3", "/usr/local/bin/python3",
	                       "/opt/homebrew/bin/python3" })
		if (paths::isFile (p))
			return p;
	return "python3";
#endif
}

Engine::~Engine ()
{
	cancel ();
	join ();
}

void Engine::join ()
{
	if (worker_.joinable ())
		worker_.join ();
}

void Engine::cancel ()
{
	cancelRequested_.store (true);
#if defined(_WIN32)
	if (HANDLE h = reinterpret_cast<HANDLE> (process_.load ()))
		TerminateProcess (h, 2);
#else
	if (void* p = process_.load ())
		::kill (static_cast<pid_t> (reinterpret_cast<intptr_t> (p)), SIGTERM);
#endif
}

void Engine::start (const std::string& script, const std::string& inputPath,
                    const std::string& outputDir, const std::string& python,
                    ProgressFn progress, DoneFn done)
{
	if (running_.exchange (true))
		return;
	cancelRequested_.store (false);
	join ();
	worker_ = std::thread (&Engine::run, this, script, inputPath, outputDir, python,
	                       std::move (progress), std::move (done));
}

void Engine::run (std::string script, std::string inputPath, std::string outputDir,
                  std::string python, ProgressFn progress, DoneFn done)
{
	const std::string missingPython =
	    "could not start the analysis engine (\"" + python +
	    "\" not found). Install Python 3 with numpy and scipy, or set MIXDOC_PYTHON.";

	std::string message = "the engine exited without a result";
	std::string resultDir = outputDir;
	bool ok = false;

#if defined(_WIN32)
	auto toWide = [] (const std::string& s) {
		if (s.empty ())
			return std::wstring ();
		const int n = MultiByteToWideChar (CP_UTF8, 0, s.c_str (), int (s.size ()), nullptr, 0);
		std::wstring w (size_t (n), L'\0');
		MultiByteToWideChar (CP_UTF8, 0, s.c_str (), int (s.size ()), w.data (), n);
		return w;
	};

	SECURITY_ATTRIBUTES sa{sizeof (SECURITY_ATTRIBUTES), nullptr, TRUE};
	HANDLE readPipe = nullptr, writePipe = nullptr;
	if (! CreatePipe (&readPipe, &writePipe, &sa, 0))
	{
		running_.store (false);
		if (done)
			done (false, outputDir, "could not create the engine pipe");
		return;
	}
	SetHandleInformation (readPipe, HANDLE_FLAG_INHERIT, 0);

	HANDLE nul = CreateFileW (L"NUL", GENERIC_WRITE, FILE_SHARE_WRITE, &sa,
	                          OPEN_EXISTING, 0, nullptr);

	STARTUPINFOW si{};
	si.cb = sizeof (si);
	si.dwFlags = STARTF_USESTDHANDLES;
	si.hStdOutput = writePipe;
	si.hStdError = nul;
	si.hStdInput = nullptr;

	std::wstring cmd = L"\"" + toWide (python) + L"\" \"" + toWide (script) +
	                   L"\" --input \"" + toWide (inputPath) + L"\" --output \"" +
	                   toWide (outputDir) + L"\" --json";

	PROCESS_INFORMATION pi{};
	const BOOL started = CreateProcessW (nullptr, cmd.data (), nullptr, nullptr, TRUE,
	                                     CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
	CloseHandle (writePipe);
	if (nul != INVALID_HANDLE_VALUE)
		CloseHandle (nul);

	if (! started)
	{
		CloseHandle (readPipe);
		running_.store (false);
		if (done)
			done (false, outputDir, missingPython);
		return;
	}

	process_.store (pi.hProcess);
#else
	int fds[2] = {-1, -1};
	if (::pipe (fds) != 0)
	{
		running_.store (false);
		if (done)
			done (false, outputDir, "could not create the engine pipe");
		return;
	}

	posix_spawn_file_actions_t actions;
	posix_spawn_file_actions_init (&actions);
	posix_spawn_file_actions_adddup2 (&actions, fds[1], STDOUT_FILENO);
	posix_spawn_file_actions_addopen (&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
	posix_spawn_file_actions_addclose (&actions, fds[0]);
	posix_spawn_file_actions_addclose (&actions, fds[1]);

	std::vector<std::string> args{python, script, "--input", inputPath,
	                              "--output", outputDir, "--json"};
	std::vector<char*> argv;
	for (auto& a : args)
		argv.push_back (const_cast<char*> (a.c_str ()));
	argv.push_back (nullptr);

	pid_t pid = 0;
	const int spawnResult = ::posix_spawnp (&pid, python.c_str (), &actions, nullptr,
	                                        argv.data (), environ);
	posix_spawn_file_actions_destroy (&actions);
	::close (fds[1]);
	if (spawnResult != 0)
	{
		::close (fds[0]);
		running_.store (false);
		if (done)
			done (false, outputDir, missingPython);
		return;
	}

	process_.store (reinterpret_cast<void*> (static_cast<intptr_t> (pid)));
#endif

	std::string acc;

	// Read the JSON lines the engine prints.  Only the handle differs between
	// the two platforms, so the parsing lives in one lambda.
	auto consume = [&] (const char* data, size_t size) {
		acc.append (data, size);
		size_t nl = 0;
		while ((nl = acc.find ('\n')) != std::string::npos)
		{
			const std::string line = acc.substr (0, nl);
			acc.erase (0, nl + 1);
			if (line.empty ())
				continue;
			std::string event, stage, text;
			jsonString (line, "event", event);
			if (event == "progress")
			{
				double pct = 0.0;
				const bool havePct = jsonNumber (line, "pct", pct);
				const bool haveStage = jsonString (line, "stage", stage);
				if (progress && (havePct || haveStage))
					progress (havePct ? float (pct) : -1.0f, haveStage ? stage : std::string ());
			}
			else if (event == "stage")
			{
				if (jsonString (line, "stage", stage) && progress)
					progress (-1.0f, stage);
			}
			else if (event == "done")
			{
				ok = true;
				if (jsonString (line, "dir", text))
					resultDir = text;
			}
			else if (event == "error")
			{
				ok = false;
				if (jsonString (line, "message", text))
					message = text;
			}
		}
	};

#if defined(_WIN32)
	char buffer[4096];
	DWORD got = 0;
	while (ReadFile (readPipe, buffer, sizeof (buffer), &got, nullptr) && got > 0)
	{
		consume (buffer, got);
		if (cancelRequested_.load ())
			break;
	}
	CloseHandle (readPipe);
	CloseHandle (pi.hThread);
#else
	char buffer[4096];
	ssize_t got = 0;
	while ((got = ::read (fds[0], buffer, sizeof (buffer))) > 0)
	{
		consume (buffer, size_t (got));
		if (cancelRequested_.load ())
			break;
	}
	::close (fds[0]);
#endif

	int exitCode = 0;
#if defined(_WIN32)
	WaitForSingleObject (pi.hProcess, INFINITE);
	DWORD code = 0;
	GetExitCodeProcess (pi.hProcess, &code);
	exitCode = int (code);
	CloseHandle (pi.hProcess);
	process_.store (nullptr);
#else
	int status = 0;
	::waitpid (pid, &status, 0);
	exitCode = WIFEXITED (status) ? WEXITSTATUS (status) : -1;
	process_.store (nullptr);
#endif

	if (cancelRequested_.load ())
	{
		ok = false;
		message = "cancelled";
	}
	else if (! ok && message == "the engine exited without a result")
	{
		message += " (exit code " + std::to_string (exitCode) + ")";
	}

	running_.store (false);
	if (done)
		done (ok, resultDir, message);
}

} // namespace mixdoc
