// VSTGUI editor for the Andean Mix Doctor.
#pragma once

#include "public.sdk/source/vst/vstguieditor.h"
#include "vstgui/vstgui.h"

namespace mixdoc {

class MixDoctorProcessor;
struct Report;

class ReportPanelView : public VSTGUI::CView
{
public:
	explicit ReportPanelView (const VSTGUI::CRect& size, MixDoctorProcessor* processor)
	: VSTGUI::CView (size), processor_ (processor)
	{
	}

	void draw (VSTGUI::CDrawContext* context) override;
	VSTGUI::CMouseEventResult onMouseDown (VSTGUI::CPoint& where,
	                                       const VSTGUI::CButtonState& buttons) override;
	VSTGUI::CMouseEventResult onMouseMoved (VSTGUI::CPoint& where,
	                                        const VSTGUI::CButtonState& buttons) override;
	void onMouseWheelEvent (VSTGUI::MouseWheelEvent& event) override;

private:
	struct Rect
	{
		VSTGUI::CCoord x1 = 0, y1 = 0, x2 = 0, y2 = 0;
		bool contains (const VSTGUI::CPoint& p) const
		{
			return p.x >= x1 && p.x <= x2 && p.y >= y1 && p.y <= y2;
		}
		VSTGUI::CRect toCRect () const { return VSTGUI::CRect (x1, y1, x2, y2); }
	};

	void layout ();
	void drawButton (VSTGUI::CDrawContext* context, const Rect& r, const char* label,
	                 bool highlighted, bool enabled, VSTGUI::CCoord fontSize = 12);
	void drawEqGraph (VSTGUI::CDrawContext* context, const VSTGUI::CRect& box,
	                  const Report& report);
	void drawWidthGraph (VSTGUI::CDrawContext* context, const VSTGUI::CRect& box,
	                     const Report& report);
	int visibleLines () const;

	MixDoctorProcessor* processor_ = nullptr;

	Rect capture_{}, stop_{}, analyze_{}, cancel_{}, openFolder_{};
	VSTGUI::CPoint hover_{-1.0, -1.0};
	int scroll_ = 0;
};

class EditorView : public Steinberg::Vst::VSTGUIEditor
{
public:
	explicit EditorView (MixDoctorProcessor* processor);
	~EditorView () override;

	bool PLUGIN_API open (void* parent,
	                      const VSTGUI::PlatformType& platformType) override;
	void PLUGIN_API close () override;

private:
	MixDoctorProcessor* processor_ = nullptr;
	VSTGUI::CVSTGUITimer* timer_ = nullptr;
};

} // namespace mixdoc
