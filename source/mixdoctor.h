// Andean Mix Doctor - VST 3 plug-in.
//
// Insert on the master, press Capture, play the song once, then Analyze.  The
// plug-in writes the song to disk, runs the local analysis engine and shows a
// report of how the record was mixed and mastered.
#pragma once

#include "mix_engine.h"
#include "mix_session.h"
#include "public.sdk/source/vst/vstsinglecomponenteffect.h"

#include <mutex>
#include <string>

namespace mixdoc {

class MixDoctorProcessor : public Steinberg::Vst::SingleComponentEffect
{
public:
	MixDoctorProcessor ();
	~MixDoctorProcessor () override;

	static Steinberg::FUnknown* PLUGIN_API createInstance (void* context);

	//--- IPluginBase ------------------------------------------------------
	Steinberg::tresult PLUGIN_API initialize (Steinberg::FUnknown* context) override;
	Steinberg::tresult PLUGIN_API terminate () override;

	//--- IComponent -------------------------------------------------------
	Steinberg::tresult PLUGIN_API setActive (Steinberg::TBool state) override;
	Steinberg::tresult PLUGIN_API getState (Steinberg::IBStream* state) override;
	Steinberg::tresult PLUGIN_API setState (Steinberg::IBStream* state) override;

	//--- IAudioProcessor --------------------------------------------------
	Steinberg::tresult PLUGIN_API setupProcessing (Steinberg::Vst::ProcessSetup& setup) override;
	Steinberg::tresult PLUGIN_API setProcessing (Steinberg::TBool state) override;
	Steinberg::tresult PLUGIN_API canProcessSampleSize (Steinberg::int32 symbolicSampleSize) override;
	Steinberg::tresult PLUGIN_API process (Steinberg::Vst::ProcessData& data) override;

	//--- IEditController --------------------------------------------------
	Steinberg::IPlugView* PLUGIN_API createView (Steinberg::FIDString name) override;

	//--- UI commands ------------------------------------------------------
	Session& session () { return session_; }

	void startCapture ();
	void stopCapture ();
	// Ends the take when the host transport has stopped (called from the UI timer).
	void pollCapture ();
	void clearAll ();
	void analyze ();
	void cancelAnalysis ();

	bool analysisRunning () const { return engine_.running (); }
	std::string outputRoot () const;
	std::string engineScript () const { return Engine::findScript (); }
	std::string reportDirectory () const;

private:
	void onEngineDone (bool ok, const std::string& directory,
	                   const std::string& message);
	bool loadReportNow (const std::string& directory);
	void setReportDirectory (const std::string& directory);

	Session session_;
	Engine engine_;
	std::string outputRoot_;
	std::string reportDir_;            // guarded by dirMutex_
	mutable std::mutex dirMutex_;
	double sampleRate_ = 44100.0;
};

} // namespace mixdoc
