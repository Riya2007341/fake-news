import os
from dotenv import load_dotenv
import gradio as gr
import matplotlib.pyplot as plt
from pydantic import BaseModel
from google import genai
from google.genai import types
load_dotenv()
# ==========================
# 1. Setup Gemini API Key
# ==========================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")  # Yahan apni asli API Key dalein
client = genai.Client(api_key=GEMINI_API_KEY)


# Structured output format taaki result aur graph hamesha accurate rahein
class FactCheckResult(BaseModel):
    verdict: str  # "REAL" ya "FAKE"
    real_confidence: int  # 0 se 100 ke beech
    fake_confidence: int  # 0 se 100 ke beech
    reason: str  # 2-3 line mein explanation


# ==========================
# 2. Live Google Search + AI Verification Function
# ==========================
def verify_news_with_gemini(headline):
    if not headline or headline.strip() == "":
        return "⚠️ Please enter a news headline.", "", None

    if GEMINI_API_KEY == "YOUR_GEMINI_API_KEY":
        return "❌ Error: Code mein apni Gemini API Key paste karein.", "", None

    prompt = f"""
    You are an expert, strict Fact-Checker. Use Google Search to verify whether the following news headline or claim is factually TRUE (REAL) or FALSE/MISLEADING/UNVERIFIED (FAKE) as of today.

    News Headline/Claim: "{headline}"

    Rules:
    - If trusted news outlets confirm this event happened, set verdict to "REAL" and real_confidence between 80 and 99.
    - If it is a rumor, fabricated, clickbait, or contradicted by real news, set verdict to "FAKE" and fake_confidence between 80 and 99.
    - Ensure real_confidence + fake_confidence = 100.
    - Provide a clear 2-3 sentence explanation in simple English/Hinglish.
    """

    try:
        # Google Search Grounding ke saath Gemini call karna
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[{"google_search": {}}],
                response_mime_type="application/json",
                response_schema=FactCheckResult,
                temperature=0.1,
            ),
        )

        # Result parse karna
        data = FactCheckResult.model_validate_json(response.text)

        if data.verdict.upper() == "REAL":
            final_text = f"REAL NEWS ✅ (Confidence: {data.real_confidence}%)\n\nReason: {data.reason}"
        else:
            final_text = f"FAKE NEWS ❌ (Confidence: {data.fake_confidence}%)\n\nReason: {data.reason}"

        # Live Google Search ke Grounding Sources (Links) nikalna
        sources_md = "### 📰 Verified Live Google Sources:\n"
        candidate = response.candidates[0]
        if (
            candidate.grounding_metadata
            and candidate.grounding_metadata.grounding_chunks
        ):
            seen_urls = set()
            for chunk in candidate.grounding_metadata.grounding_chunks:
                if chunk.web and chunk.web.uri not in seen_urls:
                    seen_urls.add(chunk.web.uri)
                    title = chunk.web.title or "News Source"
                    sources_md += f"- [{title}]({chunk.web.uri})\n"
        else:
            sources_md += "- No direct supporting news articles found on Google."

        # Confidence Bar Chart banana
        plt.close("all")
        fig, ax = plt.subplots(figsize=(5, 3))
        bars = ax.bar(
            ["Fake News", "Real News"],
            [data.fake_confidence, data.real_confidence],
            color=["#ff4b4b", "#00cc66"],
        )
        ax.set_ylim(0, 110)
        ax.set_ylabel("Confidence (%)")
        ax.set_title("Live Google Search Verification")

        for bar in bars:
            yval = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                yval + 2,
                f"{yval}%",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        plt.tight_layout()

        return final_text, sources_md, fig

    except Exception as e:
        return f"❌ API Error: {str(e)}", "", None


# ==========================
# 3. Gradio UI
# ==========================
with gr.Blocks(theme=gr.themes.Soft(), title="Gemini Live Fact-Checker") as interface:
    gr.Markdown("# 🔍 AI Fake News Detection System (Powered by Live Google Search)")
    gr.Markdown(
        "Yeh system **Gemini 2.5 Flash** aur **Live Google Search Grounding** ka use karke Real news ko **REAL** aur Fake news ko **FAKE** verify karta hai."
    )

    with gr.Row():
        with gr.Column(scale=2):
            headline_input = gr.Textbox(
                label="Enter News Headline or Claim",
                placeholder="Koi bhi taza news ya viral claim yahan paste karein...",
                lines=3,
            )
            submit_btn = gr.Button("Verify with Google Search 🔍", variant="primary")

        with gr.Column(scale=1):
            chart_output = gr.Plot(label="Confidence Graph")

    with gr.Row():
        verdict_output = gr.Textbox(label="Final Fact-Check Result", lines=5)
        sources_output = gr.Markdown(label="Live Proof & News Sources")

    submit_btn.click(
        fn=verify_news_with_gemini,
        inputs=headline_input,
        outputs=[verdict_output, sources_output, chart_output],
    )

interface.launch(
    server_name="0.0.0.0",
    server_port=7861
)
