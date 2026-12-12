// Shared state between the audio thread, the analysis worker and the editor.
#pragma once

#include "mix_report.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace mixdoc {

enum class Stage
{
	kIdle = 0,
	kCapturing,
	kAnalyzing,
	kReady,
	kFailed,
	// The project pointed at a report folder that is gone.
	kReportMissing
};

class Session
{
public:
	static constexpr size_t kBlockFrames = 1u << 16;

	//--- capture (audio thread) -------------------------------------------
	void beginCapture (uint32_t sampleRate);
	void appendCapture (const float* left, const float* right, size_t numFrames);
	void endCapture ();
	bool isCapturing () const { return capturing_.load (std::memory_order_relaxed); }
	// Transport state, written by the audio thread each block.
	void setTransportPlaying (bool playing)
	{
		transportPlaying_.store (playing, std::memory_order_relaxed);
	}
	bool transportPlaying () const
	{
		return transportPlaying_.load (std::memory_order_relaxed);
	}
	bool hasCapture () const;
	void clearCapture ();
	double capturedSeconds () const;

	// Moves the captured audio out (cheap: swaps block vectors).
	bool takeCapture (std::vector<float>& left, std::vector<float>& right,
	                  uint32_t& sampleRate);

	//--- stage / progress (any thread) ------------------------------------
	Stage stage () const { return stage_.load (std::memory_order_relaxed); }
	void setStage (Stage s) { stage_.store (s, std::memory_order_relaxed); }
	float progress () const { return progress_.load (std::memory_order_relaxed); }
	void setProgress (float p) { progress_.store (p, std::memory_order_relaxed); }
	std::string status () const;
	void setStatus (const std::string& text);

	//--- report (worker publishes, editor reads) --------------------------
	std::shared_ptr<const Report> report () const;
	void publish (std::shared_ptr<Report> report);
	void clearReport ();

	// Transport position of the first captured block (kept for the report header).
	std::atomic<int64_t> firstTransportSample{-1};

private:
	mutable std::mutex captureMutex_;
	std::vector<std::vector<float>> blocksLeft_;
	std::vector<std::vector<float>> blocksRight_;
	size_t blockFill_ = 0;
	size_t capturedFrames_ = 0;
	std::atomic<bool> capturing_{false};
	std::atomic<bool> transportPlaying_{false};
	std::atomic<uint32_t> captureSampleRate_{44100};

	std::atomic<Stage> stage_{Stage::kIdle};
	std::atomic<float> progress_{0.0f};
	mutable std::mutex textMutex_;
	std::string status_;

	std::atomic<const Report*> report_{nullptr};
	mutable std::mutex ownedMutex_;
	std::vector<std::shared_ptr<Report>> owned_;
};

} // namespace mixdoc
