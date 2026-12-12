// Runs engine/mix_report.py as a child process and follows its JSON-lines
// progress protocol.
#pragma once

#include <atomic>
#include <functional>
#include <string>
#include <thread>

namespace mixdoc {

class Engine
{
public:
	using ProgressFn = std::function<void (float pct, const std::string& stage)>;
	using DoneFn = std::function<void (bool ok, const std::string& directory,
	                                   const std::string& message)>;

	Engine () = default;
	~Engine ();

	Engine (const Engine&) = delete;
	Engine& operator= (const Engine&) = delete;

	void start (const std::string& script, const std::string& inputPath,
	            const std::string& outputDir, const std::string& python,
	            ProgressFn progress, DoneFn done);

	bool running () const { return running_.load (); }
	void cancel ();
	void join ();

	static std::string moduleDirectory ();
	static std::string findScript ();
	static std::string findPython ();

private:
	void run (std::string script, std::string inputPath, std::string outputDir,
	          std::string python, ProgressFn progress, DoneFn done);

	std::thread worker_;
	std::atomic<bool> running_{false};
	std::atomic<bool> cancelRequested_{false};
	std::atomic<void*> process_{nullptr};
};

} // namespace mixdoc
