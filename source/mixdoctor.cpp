#include "mixdoctor.h"
#include "mixdoctor_editor.h"
#include "wavio.h"
#include "mix_paths.h"

#include "pluginterfaces/base/ibstream.h"
#include "pluginterfaces/base/ustring.h"
#include "pluginterfaces/vst/ivstprocesscontext.h"
#include "pluginterfaces/vst/vstspeaker.h"

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>

using namespace Steinberg;
using namespace Steinberg::Vst;

namespace mixdoc {

namespace {

std::string defaultOutputRoot ()
{
	const std::string home = paths::homeDirectory ();
	const std::string base = home.empty () ? paths::tempDirectory () : home;
	return paths::join (paths::join (base, "Documents"), "AndeanMixDoctor/reports");
}

constexpr int32 kStateVersion = 1;

} // namespace

MixDoctorProcessor::MixDoctorProcessor ()
{
	outputRoot_ = defaultOutputRoot ();
	processContextRequirements.needContinousTimeSamples ();
}

MixDoctorProcessor::~MixDoctorProcessor ()
{
	engine_.cancel ();
	engine_.join ();
}

FUnknown* PLUGIN_API MixDoctorProcessor::createInstance (void*)
{
	return static_cast<IAudioProcessor*> (new MixDoctorProcessor ());
}

tresult PLUGIN_API MixDoctorProcessor::initialize (FUnknown* context)
{
	const tresult result = SingleComponentEffect::initialize (context);
	if (result != kResultOk)
		return result;
	addAudioInput (USTRING ("Stereo In"), Vst::SpeakerArr::kStereo);
	addAudioOutput (USTRING ("Stereo Out"), Vst::SpeakerArr::kStereo);
	return kResultOk;
}

tresult PLUGIN_API MixDoctorProcessor::terminate ()
{
	engine_.cancel ();
	engine_.join ();
	session_.clearReport ();
	return SingleComponentEffect::terminate ();
}

tresult PLUGIN_API MixDoctorProcessor::setActive (TBool state)
{
	if (! state)
		session_.endCapture ();
	return kResultOk;
}

tresult PLUGIN_API MixDoctorProcessor::setupProcessing (Vst::ProcessSetup& setup)
{
	processSetup = setup;
	sampleRate_ = setup.sampleRate;
	return kResultOk;
}

tresult PLUGIN_API MixDoctorProcessor::setProcessing (TBool)
{
	return kResultOk;
}

tresult PLUGIN_API MixDoctorProcessor::canProcessSampleSize (int32 symbolicSampleSize)
{
	return symbolicSampleSize == kSample32 ? kResultOk : kResultFalse;
}

tresult PLUGIN_API MixDoctorProcessor::process (Vst::ProcessData& data)
{
	if (data.symbolicSampleSize != kSample32 || data.numOutputs < 1)
		return kResultOk;

	const float* inL = nullptr;
	const float* inR = nullptr;
	if (data.numInputs > 0)
	{
		const auto& bus = data.inputs[0];
		if (bus.channelBuffers32 && bus.numChannels > 0)
		{
			inL = bus.channelBuffers32[0];
			inR = bus.numChannels > 1 ? bus.channelBuffers32[1] : inL;
		}
	}

	auto& outBus = data.outputs[0];
	if (! outBus.channelBuffers32 || outBus.numChannels < 1)
		return kResultOk;
	float* outL = outBus.channelBuffers32[0];
	float* outR = outBus.numChannels > 1 ? outBus.channelBuffers32[1] : nullptr;
	outBus.silenceFlags = 0;

	const int32 numSamples = data.numSamples;

	// Capture follows the transport.  Without a process context (a host that does
	// not report transport state) keep capturing, as before.
	const bool playing = ! data.processContext ||
	                     (data.processContext->state & ProcessContext::kPlaying) != 0;
	session_.setTransportPlaying (playing);

	if (session_.isCapturing () && inL && playing)
	{
		if (data.processContext && session_.firstTransportSample.load () < 0)
			session_.firstTransportSample.store (
			    static_cast<int64_t> (data.processContext->projectTimeSamples));
		session_.appendCapture (inL, inR, size_t (numSamples));
	}

	// This plug-in only listens: the audio passes through untouched.
	for (int32 i = 0; i < numSamples; ++i)
	{
		const float l = inL ? inL[i] : 0.0f;
		const float r = inR ? inR[i] : l;
		outL[i] = l;
		if (outR)
			outR[i] = r;
	}
	return kResultOk;
}

tresult PLUGIN_API MixDoctorProcessor::getState (IBStream* state)
{
	if (! state)
		return kResultFalse;

	auto putI32 = [state] (int32 value) {
		int32 written = 0;
		state->write (&value, sizeof (value), &written);
	};
	auto putStr = [state] (const std::string& s) {
		int32 length = int32 (s.size ());
		int32 written = 0;
		state->write (&length, sizeof (length), &written);
		if (length > 0)
			state->write (const_cast<char*> (s.data ()), length, &written);
	};

	putI32 (kStateVersion);
	putStr (outputRoot_);
	putStr (reportDirectory ());
	return kResultOk;
}

tresult PLUGIN_API MixDoctorProcessor::setState (IBStream* state)
{
	if (! state)
		return kResultFalse;

	auto getI32 = [state] (int32& value) {
		int32 read = 0;
		return state->read (&value, sizeof (value), &read) == kResultOk &&
		       read == sizeof (value);
	};
	auto getStr = [state] (std::string& s) {
		int32 length = 0;
		int32 read = 0;
		if (state->read (&length, sizeof (length), &read) != kResultOk)
			return false;
		if (length < 0 || length > 8192)
			return false;
		s.assign (size_t (length), '\0');
		if (length > 0 && state->read (s.data (), length, &read) != kResultOk)
			return false;
		return true;
	};

	int32 version = 0;
	if (! getI32 (version))
		return kResultFalse;

	std::string root;
	std::string reportDir;
	if (version >= kStateVersion)
	{
		if (! getStr (root) || ! getStr (reportDir))
			return kResultFalse;
	}
	else
	{
		// Unknown/older layout: nothing to restore.
		return kResultOk;
	}

	if (! root.empty ())
		outputRoot_ = root;
	setReportDirectory (reportDir);

	if (reportDir.empty ())
	{
		session_.setStage (Stage::kIdle);
		return kResultOk;
	}

	if (! loadReportNow (reportDir))
	{
		// Say it plainly instead of showing an empty panel.
		session_.setStage (Stage::kReportMissing);
		session_.setStatus ("the saved report folder is gone: " + reportDir);
	}
	return kResultOk;
}

IPlugView* PLUGIN_API MixDoctorProcessor::createView (FIDString name)
{
	if (name && std::strcmp (name, Vst::ViewType::kEditor) == 0)
		return new EditorView (this);
	return nullptr;
}

std::string MixDoctorProcessor::outputRoot () const
{
	return outputRoot_;
}

std::string MixDoctorProcessor::reportDirectory () const
{
	std::lock_guard<std::mutex> lock (dirMutex_);
	return reportDir_;
}

void MixDoctorProcessor::setReportDirectory (const std::string& directory)
{
	std::lock_guard<std::mutex> lock (dirMutex_);
	reportDir_ = directory;
}

bool MixDoctorProcessor::loadReportNow (const std::string& directory)
{
	auto report = std::make_shared<Report> ();
	if (! loadReport (directory, *report))
		return false;
	session_.publish (report);
	session_.setStage (Stage::kReady);
	session_.setProgress (1.0f);
	session_.setStatus ("report ready - " + std::to_string (int (report->duration + 0.5)) +
	                    " s of audio measured");
	return true;
}

void MixDoctorProcessor::startCapture ()
{
	if (engine_.running ())
		return;
	session_.clearReport ();
	session_.beginCapture (uint32_t (sampleRate_));
}

void MixDoctorProcessor::stopCapture ()
{
	if (! session_.isCapturing ())
		return;
	session_.endCapture ();
	session_.setStage (Stage::kIdle);
	char text[128] = {0};
	std::snprintf (text, sizeof (text), "captured %.1f s of audio - press Analyze",
	               session_.capturedSeconds ());
	session_.setStatus (text);
}

void MixDoctorProcessor::pollCapture ()
{
	// The transport stopped with audio in the buffer: end the take here, so the
	// length in the panel is exactly what Analyze will measure.
	if (! session_.isCapturing () || session_.transportPlaying () || ! session_.hasCapture ())
		return;
	stopCapture ();
}

void MixDoctorProcessor::clearAll ()
{
	session_.clearCapture ();
	session_.clearReport ();
	setReportDirectory (std::string ());
	session_.setStage (Stage::kIdle);
	session_.setProgress (0.0f);
	session_.setStatus ("cleared");
}

void MixDoctorProcessor::cancelAnalysis ()
{
	if (engine_.running ())
	{
		engine_.cancel ();
		session_.setStatus ("cancelled by user");
	}
}

void MixDoctorProcessor::analyze ()
{
	if (engine_.running ())
		return;
	if (session_.isCapturing ())
		session_.endCapture ();

	if (Engine::findScript ().empty ())
	{
		session_.setStage (Stage::kFailed);
		session_.setStatus ("engine not found - set MIXDOC_ENGINE to mix_report.py");
		return;
	}

	std::vector<float> left, right;
	uint32_t sampleRate = uint32_t (sampleRate_);
	if (! session_.takeCapture (left, right, sampleRate))
	{
		session_.setStage (Stage::kFailed);
		session_.setStatus ("nothing captured - press Capture and play the song");
		return;
	}

	const double seconds = double (left.size ()) / std::max (1u, sampleRate);
	if (seconds < 1.5)
	{
		session_.setStage (Stage::kFailed);
		session_.setStatus ("the capture is too short to analyse - try again");
		return;
	}

	const std::string folder = reportFolderFor (outputRoot_);
	paths::makeDirs (folder);
	const std::string inputPath = paths::join (folder, "input.wav");

	if (! andean::wavio::writeStereoFloat32 (inputPath, left.data (), right.data (),
	                                         left.size (), sampleRate))
	{
		session_.setStage (Stage::kFailed);
		session_.setStatus ("could not write " + inputPath);
		return;
	}
	std::vector<float> ().swap (left);
	std::vector<float> ().swap (right);

	setReportDirectory (folder);
	session_.setStage (Stage::kAnalyzing);
	session_.setProgress (0.02f);
	session_.setStatus ("starting the analysis engine");

	engine_.start (
	    Engine::findScript (), inputPath, folder, Engine::findPython (),
	    [this] (float pct, const std::string& stage) {
		    if (pct >= 0.0f)
			    session_.setProgress (pct);
		    if (! stage.empty ())
			    session_.setStatus (stage);
	    },
	    [this] (bool ok, const std::string& directory, const std::string& message) {
		    onEngineDone (ok, directory, message);
	    });
}

void MixDoctorProcessor::onEngineDone (bool ok, const std::string& directory,
                                       const std::string& message)
{
	if (! ok)
	{
		session_.setStage (Stage::kFailed);
		session_.setStatus (message.empty () ? "analysis failed" : message);
		return;
	}
	if (! loadReportNow (directory))
	{
		session_.setStage (Stage::kFailed);
		session_.setStatus ("analysis finished but the report could not be read");
	}
}

} // namespace mixdoc
