// Small path helpers.  The plug-in runs on macOS 10.13, whose C++ library has
// no <filesystem>, so the POSIX side uses stat/mkdir directly.  Windows keeps
// <filesystem> because it handles the wide (UTF-16) file names there.
#pragma once

#include <cstdlib>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <filesystem>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

namespace mixdoc {
namespace paths {

inline bool isFile (const std::string& p)
{
	if (p.empty ())
		return false;
#if defined(_WIN32)
	std::error_code ec;
	return std::filesystem::is_regular_file (std::filesystem::u8path (p), ec);
#else
	struct stat st{};
	return ::stat (p.c_str (), &st) == 0 && S_ISREG (st.st_mode);
#endif
}

inline bool exists (const std::string& p)
{
	if (p.empty ())
		return false;
#if defined(_WIN32)
	std::error_code ec;
	return std::filesystem::exists (std::filesystem::u8path (p), ec);
#else
	struct stat st{};
	return ::stat (p.c_str (), &st) == 0;
#endif
}

inline std::string join (const std::string& a, const std::string& b)
{
	if (a.empty ())
		return b;
	if (b.empty ())
		return a;
	const char last = a[a.size () - 1];
	if (last == '/' || last == '\\')
		return a + b;
	return a + "/" + b;
}

inline std::string parent (const std::string& p)
{
	const size_t slash = p.find_last_of ("/\\");
	if (slash == std::string::npos)
		return std::string ();
	if (slash == 0)
		return p.substr (0, 1);
	return p.substr (0, slash);
}

inline std::string fileName (const std::string& p)
{
	const size_t slash = p.find_last_of ("/\\");
	return slash == std::string::npos ? p : p.substr (slash + 1);
}

// Create the folder and every missing parent, like mkdir -p.
inline bool makeDirs (const std::string& p)
{
	if (p.empty ())
		return false;
	if (exists (p))
		return true;
	const std::string up = parent (p);
	if (! up.empty () && up != p)
		makeDirs (up);
#if defined(_WIN32)
	std::error_code ec;
	std::filesystem::create_directory (std::filesystem::u8path (p), ec);
	return ! ec;
#else
	return ::mkdir (p.c_str (), 0777) == 0 || exists (p);
#endif
}

inline std::string tempDirectory ()
{
#if defined(_WIN32)
	const char* t = std::getenv ("TEMP");
	return t ? std::string (t) : std::string (".");
#else
	const char* t = std::getenv ("TMPDIR");
	return t ? std::string (t) : std::string ("/tmp");
#endif
}

inline std::string homeDirectory ()
{
#if defined(_WIN32)
	const char* h = std::getenv ("USERPROFILE");
#else
	const char* h = std::getenv ("HOME");
#endif
	return h ? std::string (h) : std::string ();
}

} // namespace paths
} // namespace mixdoc
