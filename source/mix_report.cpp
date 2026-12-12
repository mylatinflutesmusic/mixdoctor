#include "mix_report.h"

#include "mix_paths.h"

#include <chrono>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <sstream>

namespace mixdoc {

namespace {

void parseList (const std::string& text, std::vector<double>& out)
{
	out.clear ();
	std::stringstream stream (text);
	std::string item;
	while (std::getline (stream, item, ','))
	{
		if (item.empty ())
			continue;
		try
		{
			out.push_back (std::stod (item));
		}
		catch (...)
		{
			// A malformed metrics file simply leaves the graph empty.
		}
	}
}

} // namespace

bool loadReport (const std::string& directory, Report& out)
{
	if (directory.empty ())
		return false;

	const std::string textPath = paths::join (directory, "report.txt");
	if (! paths::isFile (textPath))
		return false;

	std::ifstream text (textPath);
	if (! text)
		return false;

	Report report;
	report.directory = directory;
	std::string line;
	while (std::getline (text, line))
	{
		if (! line.empty () && line.back () == '\r')
			line.pop_back ();
		report.lines.push_back (line);
	}
	if (report.lines.size () < 4)
		return false;

	std::ifstream metrics (paths::join (directory, "metrics.txt"));
	while (metrics && std::getline (metrics, line))
	{
		if (! line.empty () && line.back () == '\r')
			line.pop_back ();
		const size_t eq = line.find ('=');
		if (eq == std::string::npos)
			continue;
		const std::string key = line.substr (0, eq);
		const std::string value = line.substr (eq + 1);
		if (key == "bands_hz")
			parseList (value, report.bandHz);
		else if (key == "bands_db")
			parseList (value, report.eqDb);
		else if (key == "bands_width_db")
			parseList (value, report.widthDb);
		else if (key == "duration_s")
			report.duration = std::atof (value.c_str ());
		else if (key == "lufs")
			report.lufs = std::atof (value.c_str ());
	}

	// The graphs need the three curves to line up; otherwise show text only.
	if (report.bandHz.size () != report.eqDb.size () ||
	    report.bandHz.size () != report.widthDb.size ())
	{
		report.bandHz.clear ();
		report.eqDb.clear ();
		report.widthDb.clear ();
	}

	static int revisionCounter = 0;
	report.revision = ++revisionCounter;
	out = std::move (report);
	return true;
}

std::string reportFolderFor (const std::string& root)
{
	const auto now = std::chrono::system_clock::now ();
	const std::time_t tt = std::chrono::system_clock::to_time_t (now);
	std::tm tm{};
#if defined(_WIN32)
	localtime_s (&tm, &tt);
#else
	localtime_r (&tt, &tm);
#endif
	char buffer[32] = {0};
	std::strftime (buffer, sizeof (buffer), "%Y%m%d-%H%M%S", &tm);
	return paths::join (root, buffer);
}

} // namespace mixdoc
