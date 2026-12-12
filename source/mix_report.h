// The mix report: the panel's text, plus the curves it draws.
//
// The Python engine writes report.txt and metrics.txt into a report folder.
// Reopening a project only needs to read those small files back, so the plug-in
// never re-analyses a song it has already measured.
#pragma once

#include <string>
#include <vector>

namespace mixdoc {

struct Report
{
	std::string directory;
	std::vector<std::string> lines;      // report.txt, already wrapped by the engine
	std::vector<double> bandHz;          // 1/3-octave centres
	std::vector<double> eqDb;            // deviation from the fitted tilt
	std::vector<double> widthDb;         // side-vs-mid per band
	double duration = 0.0;
	double lufs = 0.0;
	int revision = 0;
};

// Reads <directory>/report.txt and metrics.txt.  False when the folder holds no
// usable report (it was moved, deleted, or never written).
bool loadReport (const std::string& directory, Report& out);

// Folder for one run: <root>/<YYYYMMDD-HHMMSS>.
std::string reportFolderFor (const std::string& root);

} // namespace mixdoc
