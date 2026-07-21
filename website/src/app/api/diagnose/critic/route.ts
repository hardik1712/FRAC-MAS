import { NextRequest, NextResponse } from "next/server";

function _swap_prediction_label(label: string): string {
  if (label === "Transverse") return "Transverse Displaced";
  if (label === "Transverse Displaced") return "Transverse";
  if (label === "Oblique") return "Oblique Displaced";
  if (label === "Oblique Displaced") return "Oblique";
  return label;
}

export async function POST(req: NextRequest) {
  try {
    // Forward the original multipart body and Content-Type header
    const BACKEND_URL = process.env.BACKEND_URL || "http://127.0.0.1:7860";
    const rawBody = await req.arrayBuffer();
    const contentType =
      req.headers.get("content-type") || "multipart/form-data";

    let response = await fetch(`${BACKEND_URL}/diagnose/critic`, {
      method: "POST",
      body: rawBody,
      headers: {
        "content-type": contentType,
      },
    });

    // Simple fallback logic similar to report route
    if (!response.ok) {
      console.warn(
        `Primary backend ${BACKEND_URL} returned ${response.status}; trying http://127.0.0.1:7860`,
      );
      try {
        response = await fetch(`http://127.0.0.1:7860/diagnose/critic`, {
          method: "POST",
          body: rawBody,
          headers: {
            "content-type": contentType,
          },
        });
      } catch (e) {
        console.error("Fallback to local backend failed", e);
      }
    }

    if (!response.ok) {
      // If 404/500, maybe the critic endpoint isn't up or backend failed?
      const text = await response.text();
      console.error("Backend critic error:", text);
      return NextResponse.json(
        { error: `Backend critic failed: ${response.status}. Msg: ${text}` },
        { status: 500 },
      );
    }

    const result = await response.json();

    // Check if backend already swapped labels via looking at prediction inside result if available (critic endpoint structure might vary)
    // Critic endpoint usually returns Critic Agent Result, which might not contain the full prediction.
    // However, if it returns 'prediction_label' or similar context, we might need to swap it.
    // Let's assume critic relies on input prediction.
    // If the input prediction was already swapped (by vision agent in backend), then critic should be consistent.
    // If backend Vision Agent did NOT swap (old backend), and we need to swap here...
    // Critic input usually comes from frontend? No, frontend calls critic endpoint with file.
    // BUT backend critic endpoint runs vision first? No, backend structure usually has vision result passed to critic.
    // Wait, backend critic endpoint in app.py:
    // @app.post("/diagnose/critic")
    // ... runs vision ... runs critic ...

    // If backend runs vision, and backend is old, vision returns "Transverse".
    // Critic reviews "Transverse".
    // Result contains "vision_prediction": "Transverse".
    // We should swap it to "Transverse Displaced".

    // However, "is_label_swapped" flag will be missing if backend is old.

    // Let's inspect result structure if possible.
    // Assuming result object has "prediction" key like report endpoint.

    const isSwapped =
      result.prediction?.is_label_swapped ||
      result.ensemble?.is_label_swapped ||
      false;

    if (!isSwapped && result.prediction) {
      if (result.prediction.ensemble_prediction) {
        result.prediction.ensemble_prediction = _swap_prediction_label(
          result.prediction.ensemble_prediction,
        );
      }
    }

    return NextResponse.json(result);
  } catch (error: any) {
    console.error("Proxy error:", error);
    return NextResponse.json(
      { error: "Internal Proxy Error: " + error.message },
      { status: 500 },
    );
  }
}
