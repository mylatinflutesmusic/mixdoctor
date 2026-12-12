#include "mix_session.h"

#include <algorithm>

namespace mixdoc {

void Session::beginCapture (uint32_t sampleRate)
{
	{
		std::lock_guard<std::mutex> lock (captureMutex_);
		blocksLeft_.clear ();
		blocksRight_.clear ();
		blockFill_ = 0;
		capturedFrames_ = 0;
		captureSampleRate_ = sampleRate;
	}
	firstTransportSample.store (-1);
	progress_.store (0.0f);
	setStatus ("capturing - play the song once, from the start");
	stage_.store (Stage::kCapturing);
	capturing_.store (true);
}

void Session::appendCapture (const float* left, const float* right, size_t numFrames)
{
	if (! left || numFrames == 0)
		return;
	const float* rightPtr = right ? right : left;

	std::lock_guard<std::mutex> lock (captureMutex_);
	size_t remaining = numFrames;
	size_t offset = 0;
	while (remaining > 0)
	{
		if (blocksLeft_.empty () || blockFill_ >= kBlockFrames)
		{
			blocksLeft_.emplace_back (kBlockFrames, 0.0f);
			blocksRight_.emplace_back (kBlockFrames, 0.0f);
			blockFill_ = 0;
		}
		const size_t room = kBlockFrames - blockFill_;
		const size_t n = std::min (room, remaining);
		std::copy (left + offset, left + offset + n, blocksLeft_.back ().begin () + blockFill_);
		std::copy (rightPtr + offset, rightPtr + offset + n,
		           blocksRight_.back ().begin () + blockFill_);
		blockFill_ += n;
		capturedFrames_ += n;
		offset += n;
		remaining -= n;
	}
}

void Session::endCapture ()
{
	capturing_.store (false);
}

bool Session::hasCapture () const
{
	std::lock_guard<std::mutex> lock (captureMutex_);
	return capturedFrames_ > 0;
}

double Session::capturedSeconds () const
{
	std::lock_guard<std::mutex> lock (captureMutex_);
	const uint32_t sr = std::max (1u, captureSampleRate_.load ());
	return double (capturedFrames_) / double (sr);
}

void Session::clearCapture ()
{
	std::lock_guard<std::mutex> lock (captureMutex_);
	blocksLeft_.clear ();
	blocksRight_.clear ();
	blockFill_ = 0;
	capturedFrames_ = 0;
}

bool Session::takeCapture (std::vector<float>& left, std::vector<float>& right,
                           uint32_t& sampleRate)
{
	left.clear ();
	right.clear ();
	{
		std::lock_guard<std::mutex> lock (captureMutex_);
		if (capturedFrames_ == 0)
			return false;
		left.reserve (capturedFrames_);
		right.reserve (capturedFrames_);
		size_t remaining = capturedFrames_;
		for (size_t b = 0; b < blocksLeft_.size () && remaining > 0; ++b)
		{
			const size_t n = std::min (kBlockFrames, remaining);
			left.insert (left.end (), blocksLeft_[b].begin (), blocksLeft_[b].begin () + n);
			right.insert (right.end (), blocksRight_[b].begin (),
			              blocksRight_[b].begin () + n);
			remaining -= n;
		}
		sampleRate = captureSampleRate_.load ();
		blocksLeft_.clear ();
		blocksRight_.clear ();
		blockFill_ = 0;
		capturedFrames_ = 0;
	}
	return true;
}

std::string Session::status () const
{
	std::lock_guard<std::mutex> lock (textMutex_);
	return status_;
}

void Session::setStatus (const std::string& text)
{
	std::lock_guard<std::mutex> lock (textMutex_);
	status_ = text;
}

std::shared_ptr<const Report> Session::report () const
{
	std::lock_guard<std::mutex> lock (ownedMutex_);
	if (owned_.empty ())
		return nullptr;
	return owned_.back ();
}

void Session::publish (std::shared_ptr<Report> report)
{
	report_.store (report.get (), std::memory_order_release);
	std::lock_guard<std::mutex> lock (ownedMutex_);
	owned_.push_back (std::move (report));
	// Keep the previous one alive so a panel repaint mid-swap never reads freed data.
	while (owned_.size () > 3)
		owned_.erase (owned_.begin ());
}

void Session::clearReport ()
{
	report_.store (nullptr, std::memory_order_release);
	std::lock_guard<std::mutex> lock (ownedMutex_);
	owned_.clear ();
}

} // namespace mixdoc
