#include "mixdoctor.h"
#include "version_mixdoctor.h"

#include "public.sdk/source/main/pluginfactory.h"

using namespace Steinberg::Vst;

#define stringPluginName "Andean Mix Doctor"

namespace {
const Steinberg::FUID kMixDoctorProcessorUID (0x5B71C9A4, 0x2E6D4E11, 0xA83F0C72, 0x1D64B9E2);
}

BEGIN_FACTORY_DEF (stringCompanyName, stringCompanyWeb, stringCompanyEmail)

DEF_CLASS2 (INLINE_UID_FROM_FUID (kMixDoctorProcessorUID), PClassInfo::kManyInstances,
            kVstAudioEffectClass, stringPluginName, Vst::kSimpleModeSupported,
            Vst::PlugType::kFx, FULL_VERSION_STR, kVstVersionString,
            mixdoc::MixDoctorProcessor::createInstance)

END_FACTORY
