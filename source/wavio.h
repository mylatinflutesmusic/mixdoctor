// Minimal 32-bit float WAV reader/writer for the stem exchange with the engine.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace andean {
namespace wavio {

struct Audio {
	std::vector<float> left;
	std::vector<float> right;
	uint32_t sampleRate = 44100;
	size_t frames () const { return left.size (); }
};

// Writes an interleaved 2-channel IEEE-float WAV. Interleaving is done in
// chunks so a full song does not need a second full-size buffer.
bool writeStereoFloat32 (const std::string& path, const float* left, const float* right,
                         size_t frames, uint32_t sampleRate);

// Reads PCM (8/16/24/32) and IEEE float (32/64) WAV files. Mono is duplicated
// to stereo so the plug-in can always assume two channels.
bool read (const std::string& path, Audio& out);

// Name without directory and without extension.
std::string baseName (const std::string& path);

} // namespace wavio
} // namespace andean
