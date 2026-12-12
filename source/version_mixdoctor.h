#pragma once

#define stringCompanyName "Andes Audio Labs\0"
#define stringCompanyWeb "https://andesaudio.example\0"
#define stringCompanyEmail "hello@andesaudio.example\0"

#define MAJOR_VERSION_STR "1"
#define MAJOR_VERSION_INT 1

#define SUB_VERSION_STR "0"
#define SUB_VERSION_INT 0

#define RELEASE_NUMBER_STR "0"
#define RELEASE_NUMBER_INT 0

#define BUILD_NUMBER_STR "1"
#define BUILD_NUMBER_INT 1

#define FULL_VERSION_STR \
	MAJOR_VERSION_STR "." SUB_VERSION_STR "." RELEASE_NUMBER_STR "." BUILD_NUMBER_STR

#define VERSION_STR MAJOR_VERSION_STR "." SUB_VERSION_STR "." RELEASE_NUMBER_STR

#define stringOriginalFilename "AndeanMixDoctor.vst3"
#if SMTG_PLATFORM_64
#define stringFileDescription "Andean Mix Doctor VST3 (64Bit)"
#else
#define stringFileDescription "Andean Mix Doctor VST3"
#endif
#define stringBetaVersion "1"
