#include "mixdoctor_editor.h"
#include "mix_report.h"
#include "mixdoctor.h"

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#include <shellapi.h>
#pragma comment(lib, "shell32.lib")
#endif

using namespace VSTGUI;

namespace mixdoc {

namespace {

const CColor kBackground (15, 18, 22);
const CColor kPanel (25, 30, 36);
const CColor kPanelLight (36, 43, 51);
const CColor kAccent (72, 182, 168);       // deep lake teal
const CColor kAccentSoft (38, 92, 88);
const CColor kGreen (116, 186, 132);
const CColor kRed (206, 96, 84);
const CColor kText (230, 232, 230);
const CColor kDim (138, 148, 156);
const CColor kFaint (104, 114, 122);

const CCoord kWidth = 780;
const CCoord kHeight = 640;

void fill (CDrawContext* ctx, const CRect& r, const CColor& c)
{
	ctx->setFillColor (c);
	ctx->drawRect (r, kDrawFilled);
}

void outline (CDrawContext* ctx, const CRect& r, const CColor& c)
{
	ctx->setFrameColor (c);
	ctx->drawRect (r, kDrawStroked);
}

void text (CDrawContext* ctx, const CRect& r, const char* s, CCoord size,
           const CColor& color, CHoriTxtAlign align = kLeftText, bool bold = false)
{
	ctx->setFont (kNormalFont, size, bold ? kBoldFace : kNormalFace);
	ctx->setFontColor (color);
	ctx->drawString (s, r, align);
}

void openInExplorer (const std::string& path)
{
#if defined(_WIN32)
	if (path.empty ())
		return;
	const int n = MultiByteToWideChar (CP_UTF8, 0, path.c_str (), int (path.size ()),
	                                   nullptr, 0);
	std::wstring wide (size_t (n), L'\0');
	MultiByteToWideChar (CP_UTF8, 0, path.c_str (), int (path.size ()), wide.data (), n);
	ShellExecuteW (nullptr, L"open", wide.c_str (), nullptr, nullptr, SW_SHOWNORMAL);
#elif defined(__APPLE__)
	if (path.empty ())
		return;
	const std::string cmd = "open \"" + path + "\" >/dev/null 2>&1 &";
	std::system (cmd.c_str ());
#else
	(void) path;
#endif
}

double clampd (double v, double lo, double hi)
{
	return v < lo ? lo : (v > hi ? hi : v);
}

} // namespace

//-----------------------------------------------------------------------------
// ReportPanelView
//-----------------------------------------------------------------------------

void ReportPanelView::layout ()
{
	capture_ = {24, 140, 152, 172};
	stop_ = {160, 140, 250, 172};
	analyze_ = {258, 140, 386, 172};
	cancel_ = {394, 140, 474, 172};
	openFolder_ = {482, 140, 700, 172};
}

int ReportPanelView::visibleLines () const
{
	return 22;
}

void ReportPanelView::drawButton (CDrawContext* ctx, const Rect& r, const char* label,
                                  bool highlighted, bool enabled, CCoord fontSize)
{
	const CColor body = ! enabled ? CColor (30, 35, 41)
	                     : highlighted ? kAccent
	                                   : kPanelLight;
	const CColor textColor = ! enabled ? CColor (90, 96, 104)
	                        : highlighted ? CColor (12, 22, 20)
	                                      : kText;
	const CRect box = r.toCRect ();
	fill (ctx, box, body);
	if (hover_.x >= r.x1 && hover_.x <= r.x2 && hover_.y >= r.y1 && hover_.y <= r.y2 &&
	    enabled)
		outline (ctx, box, kAccent);
	text (ctx, CRect (r.x1, r.y1 + 8, r.x2, r.y2), label, fontSize, textColor,
	      kCenterText);
}

void ReportPanelView::drawEqGraph (CDrawContext* ctx, const CRect& box, const Report& r)
{
	if (r.bandHz.empty ())
		return;
	const CCoord left = box.left + 10, right = box.right - 10;
	const CCoord top = box.top + 24, bottom = box.bottom - 10;
	const double fmin = 25.0, fmax = 16000.0;
	const double span = std::log (fmax / fmin);

	auto xFor = [&] (double f) {
		const double t = std::log (clampd (f, fmin, fmax) / fmin) / span;
		return left + CCoord (t * double (right - left));
	};
	auto yFor = [&] (double dbValue) {
		const double t = clampd (dbValue, -12.0, 12.0) / 12.0;   // -1..1
		return double (top + bottom) * 0.5 - t * double (bottom - top) * 0.45;
	};

	// zero line + frequency grid
	ctx->setFrameColor (CColor (58, 66, 74));
	ctx->drawLine (CPoint (left, CCoord (yFor (0.0))), CPoint (right, CCoord (yFor (0.0))));
	for (double f : {100.0, 1000.0, 10000.0})
	{
		const CCoord x = xFor (f);
		ctx->drawLine (CPoint (x, top), CPoint (x, bottom));
		char label[16];
		std::snprintf (label, sizeof (label), f < 1000 ? "%.0f" : "%.0fk", f < 1000 ? f : f / 1000.0);
		text (ctx, CRect (x - 16, bottom - 1, x + 16, bottom + 11), label, 9, kFaint,
		      kCenterText);
	}

	ctx->setLineWidth (1.6);
	ctx->setFrameColor (kAccent);
	CPoint previous (xFor (r.bandHz.front ()), CCoord (yFor (r.eqDb.front ())));
	for (size_t i = 1; i < r.bandHz.size (); ++i)
	{
		const CPoint point (xFor (r.bandHz[i]), CCoord (yFor (r.eqDb[i])));
		ctx->drawLine (previous, point);
		previous = point;
	}
	ctx->setLineWidth (1.0);
	outline (ctx, box, CColor (46, 54, 62));
}

void ReportPanelView::drawWidthGraph (CDrawContext* ctx, const CRect& box,
                                      const Report& r)
{
	if (r.bandHz.empty ())
		return;
	const CCoord left = box.left + 10, right = box.right - 10;
	const CCoord top = box.top + 24, bottom = box.bottom - 16;
	const size_t count = std::min (r.bandHz.size (), r.widthDb.size ());
	if (count == 0)
		return;

	const CCoord width = (right - left) / CCoord (count);
	const double lo = -24.0, hi = 6.0;

	// zero reference for a mono signal is far below the range: mark 0 dB
	const CCoord yZero = bottom - CCoord ((0.0 - lo) / (hi - lo)) * (bottom - top);
	ctx->setFrameColor (CColor (58, 66, 74));
	ctx->drawLine (CPoint (left, yZero), CPoint (right, yZero));
	text (ctx, CRect (left, top - 14, left + 120, top), "0 dB wide", 9, kFaint);

	for (size_t i = 0; i < count; ++i)
	{
		const double v = clampd (r.widthDb[i], lo, hi);
		const CCoord x = left + CCoord (i) * width + 1;
		const CCoord y = bottom - CCoord ((v - lo) / (hi - lo)) * (bottom - top);
		const CColor c = v > -3.0 ? kAccent : (v > -10.0 ? CColor (58, 140, 140)
		                                                 : CColor (52, 82, 92));
		fill (ctx, CRect (x, y, x + width - 2, bottom), c);
	}
	outline (ctx, box, CColor (46, 54, 62));
}

void ReportPanelView::draw (CDrawContext* ctx)
{
	if (! processor_)
		return;
	layout ();

	Session& session = processor_->session ();
	const CRect bounds (0, 0, kWidth, kHeight);
	fill (ctx, bounds, kBackground);

	text (ctx, CRect (24, 12, 500, 38), "ANDEAN MIX DOCTOR", 18, kText, kLeftText, true);
	text (ctx, CRect (24, 36, 756, 54),
	      "how this record was mixed and mastered - measured from the audio", 10, kDim);
	fill (ctx, CRect (24, 56, 756, 57), kAccentSoft);

	//--- status -----------------------------------------------------------
	fill (ctx, CRect (24, 64, 756, 132), kPanel);
	const Stage stage = session.stage ();
	const char* stageName = "IDLE";
	CColor stageColor = kDim;
	switch (stage)
	{
		case Stage::kCapturing: stageName = "CAPTURING"; stageColor = kAccent; break;
		case Stage::kAnalyzing: stageName = "ANALYSING"; stageColor = kAccent; break;
		case Stage::kReady: stageName = "REPORT READY"; stageColor = kGreen; break;
		case Stage::kFailed: stageName = "ERROR"; stageColor = kRed; break;
		case Stage::kReportMissing:
			stageName = "REPORT MISSING";
			stageColor = kRed;
			break;
		case Stage::kIdle:
			if (session.hasCapture ())
			{
				stageName = "CAPTURED";
				stageColor = kDim;
			}
			break;
		default: break;
	}
	text (ctx, CRect (36, 72, 240, 90), stageName, 12, stageColor, kLeftText, true);

	const std::shared_ptr<const Report> report = session.report ();
	char info[200] = {0};
	if (report)
		std::snprintf (info, sizeof (info), "%.1f s  .  %+.1f LUFS", report->duration,
		               report->lufs);
	else if (session.hasCapture ())
		std::snprintf (info, sizeof (info), "captured %.1f s", session.capturedSeconds ());
	else
		std::snprintf (info, sizeof (info), "nothing captured yet");
	text (ctx, CRect (400, 72, 744, 90), info, 11, kDim, kRightText);

	text (ctx, CRect (36, 90, 744, 108), session.status ().c_str (), 11, kText);

	const float progress = session.progress ();
	fill (ctx, CRect (36, 112, 744, 117), CColor (44, 50, 58));
	if (progress > 0.0f)
		fill (ctx, CRect (36, 112, 36 + (744 - 36) * std::min (1.0f, progress), 117),
		      kAccent);

	//--- buttons ----------------------------------------------------------
	const bool capturing = session.isCapturing ();
	const bool busy = processor_->analysisRunning ();
	drawButton (ctx, capture_, capturing ? "Stop capture" : "Capture song", capturing,
	            ! busy);
	drawButton (ctx, stop_, "Clear", false, ! busy && (session.hasCapture () || report));
	drawButton (ctx, analyze_, "Analyse mix", false,
	            ! busy && session.hasCapture ());
	drawButton (ctx, cancel_, "Cancel", false, busy);
	drawButton (ctx, openFolder_, "Open report folder", false, true, 11);

	//--- graphs -----------------------------------------------------------
	if (report && ! report->bandHz.empty ())
	{
		text (ctx, CRect (34, 180, 420, 196), "TONAL BALANCE (EQ curve)", 9, kDim,
		      kLeftText, true);
		text (ctx, CRect (452, 180, 744, 196), "STEREO WIDTH BY BAND", 9, kDim,
		      kLeftText, true);
		drawEqGraph (ctx, CRect (24, 198, 430, 316), *report);
		drawWidthGraph (ctx, CRect (442, 198, 756, 316), *report);
	}
	else
	{
		fill (ctx, CRect (24, 198, 756, 316), kPanel);
		if (session.stage () == Stage::kReportMissing)
		{
			text (ctx, CRect (36, 210, 744, 230),
			      "THE REPORT FOLDER SAVED WITH THIS PROJECT IS GONE", 12, kRed,
			      kLeftText, true);
			text (ctx, CRect (36, 232, 744, 250), processor_->reportDirectory ().c_str (),
			      10, kDim);
			text (ctx, CRect (36, 254, 744, 272),
			      "Capture the song again and press Analyse to rebuild it.", 11, kText);
		}
		else
		{
			text (ctx, CRect (36, 210, 744, 232),
			      "No report yet. Press Capture, play the song through once, then",
			      11, kDim);
			text (ctx, CRect (36, 232, 744, 254),
			      "press Analyse mix. The audio is measured on this computer.", 11,
			      kDim);
			text (ctx, CRect (36, 262, 744, 280),
			      "You get loudness and limiting, EQ moves, reverb and its tail,", 10,
			      kFaint);
			text (ctx, CRect (36, 278, 744, 296),
			      "delays and their routing, compression, width and the tricks.", 10,
			      kFaint);
		}
	}

	//--- report text ------------------------------------------------------
	fill (ctx, CRect (24, 324, 756, 604), kPanel);
	if (report)
	{
		const int lines = int (report->lines.size ());
		const int visible = visibleLines ();
		const int maxScroll = std::max (0, lines - visible);
		if (scroll_ > maxScroll)
			scroll_ = maxScroll;
		if (scroll_ < 0)
			scroll_ = 0;

		CCoord y = 332;
		int drawn = 0;
		for (int i = scroll_; i < lines && drawn < visible; ++i, ++drawn)
		{
			std::string raw = report->lines[size_t (i)];
			const bool heading = raw.rfind ("## ", 0) == 0;
			if (heading)
				raw = raw.substr (3);
			text (ctx, CRect (34, y, 742, y + 12), raw.c_str (), heading ? 10 : 10,
			      heading ? kAccent : kText, kLeftText, heading);
			y += 12;
		}

		if (lines > visible)
		{
			const CCoord trackTop = 332, trackBottom = 596;
			const CCoord height = trackBottom - trackTop;
			const CCoord thumb =
			    std::max (24.0, height * CCoord (visible) / CCoord (lines));
			const CCoord offset =
			    (height - thumb) * CCoord (scroll_) / CCoord (std::max (1, maxScroll));
			fill (ctx, CRect (744, 330, 748, 598), CColor (36, 42, 49));
			fill (ctx, CRect (744, trackTop + offset, 748, trackTop + offset + thumb),
			      kAccentSoft);
		}
	}
	else
	{
		text (ctx, CRect (36, 336, 744, 356), "The report appears here.", 11, kDim);
	}

	//--- footer -----------------------------------------------------------
	const std::string engine = processor_->engineScript ();
	if (engine.empty ())
		text (ctx, CRect (24, 610, 756, 626),
		      "Engine not found. Set MIXDOC_ENGINE to mix_report.py (see README).", 10,
		      kRed);
	else
		text (ctx, CRect (24, 610, 756, 626),
		      "Readings are inferred from the stereo mix; reverb, delay and compressor "
		      "guesses are indications, not a recall sheet.",
		      10, kDim);
	text (ctx, CRect (24, 624, 756, 638),
	      "Mouse wheel scrolls the report. The audio always passes through untouched.",
	      10, kFaint);
}

CMouseEventResult ReportPanelView::onMouseDown (CPoint& where, const CButtonState& buttons)
{
	if (! processor_ || ! buttons.isLeftButton ())
		return kMouseEventNotHandled;
	layout ();

	Session& session = processor_->session ();
	if (capture_.contains (where))
	{
		if (session.isCapturing ())
			processor_->stopCapture ();
		else
			processor_->startCapture ();
	}
	else if (stop_.contains (where))
	{
		processor_->clearAll ();
		scroll_ = 0;
	}
	else if (analyze_.contains (where))
	{
		scroll_ = 0;
		processor_->analyze ();
	}
	else if (cancel_.contains (where))
	{
		processor_->cancelAnalysis ();
	}
	else if (openFolder_.contains (where))
	{
		const std::string dir = processor_->reportDirectory ();
		openInExplorer (dir.empty () ? processor_->outputRoot () : dir);
	}

	if (auto* f = getFrame ())
		f->invalid ();
	return kMouseEventHandled;
}

CMouseEventResult ReportPanelView::onMouseMoved (CPoint& where, const CButtonState&)
{
	hover_ = where;
	if (auto* f = getFrame ())
		f->invalid ();
	return kMouseEventHandled;
}

void ReportPanelView::onMouseWheelEvent (MouseWheelEvent& event)
{
	if (! processor_)
		return;
	const std::shared_ptr<const Report> report = processor_->session ().report ();
	if (! report)
		return;
	const int lines = int (report->lines.size ());
	const int maxScroll = std::max (0, lines - visibleLines ());
	int step = int (event.deltaY * 3.0);
	if (step == 0 && event.deltaY != 0.0)
		step = event.deltaY > 0.0 ? 3 : -3;
	if (step != 0)
	{
		scroll_ = std::max (0, std::min (maxScroll, scroll_ - step));
		event.consumed = true;
		if (auto* f = getFrame ())
			f->invalid ();
	}
}

//-----------------------------------------------------------------------------
// EditorView
//-----------------------------------------------------------------------------

EditorView::EditorView (MixDoctorProcessor* processor)
: VSTGUIEditor (processor), processor_ (processor)
{
}

EditorView::~EditorView ()
{
	close ();
}

bool PLUGIN_API EditorView::open (void* parent, const PlatformType& platformType)
{
	if (frame)
		return false;

	frame = new CFrame (CRect (0, 0, kWidth, kHeight), this);
	frame->setBackgroundColor (kBackground);

	auto* panel = new ReportPanelView (CRect (0, 0, kWidth, kHeight), processor_);
	frame->addView (panel);

	if (! frame->open (parent, platformType))
	{
		frame->forget ();
		frame = nullptr;
		return false;
	}

	timer_ = new CVSTGUITimer (
	    [this] (CVSTGUITimer*) {
		    if (processor_)
			    processor_->pollCapture ();
		    if (frame)
			    frame->invalid ();
	    },
	    150, true);
	return true;
}

void PLUGIN_API EditorView::close ()
{
	if (timer_)
	{
		timer_->stop ();
		timer_->forget ();
		timer_ = nullptr;
	}
	if (frame)
	{
		frame->close ();
		frame = nullptr;
	}
}

} // namespace mixdoc
