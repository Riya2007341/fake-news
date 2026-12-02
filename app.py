import os
import re
import gradio as gr
import matplotlib
matplotlib.use("Agg")  # Gradio ke saath thread crash rokne ke liye zaroori
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# ==========================
# 1. Setup Gemini API Key
# ==========================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


# ==========================
# 2. Live Google Search + AI Verification Function
# ==========================
def verify_news_with_gemini(headline):
    if not client:
        return "❌ Error: Render Dashboard ke Environment tab mein GEMINI_API_KEY set karein!", "", None

    if not headline or headline.strip() == "":
        return "⚠️ Please enter a news headline.", "", None

    prompt = f"""
    You are an expert, strict Fact-Checker. Use Google Search to verify whether the following news headline or claim is factually TRUE (REAL) or FALSE/MISLEADING/UNVERIFIED (FAKE) as of today.

    News Headline/Claim: "{headline}"

    Rules:
    - If trusted news outlets confirm this event happened, set VERDICT to REAL and REAL_CONFIDENCE between 80 and 99.
    - If it is a rumor, fabricated, clickbait, or contradicted by real news, set VERDICT to FAKE and FAKE_CONFIDENCE between 80 and 99.
    - Ensure REAL_CONFIDENCE + FAKE_CONFIDENCE = 100.
    - Provide a clear 2-3 sentence explanation in simple English/Hinglish.

    Reply STRICTLY in this exact format (do not add extra markdown):
    VERDICT: REAL or FAKE
    REAL_CONFIDENCE: <number>
    FAKE_CONFIDENCE: <number>
    REASON: <your 2-3 sentence explanation>
    """

    try:
        # Google Search Grounding ke saath Gemini 3.5 Flash lite call
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[{"google_search": {}}],
                temperature=0.1,
            ),
        )

        raw_text = response.text.strip()

        # Regex se values safely extract karna
        verdict_match = re.search(r"VERDICT:\s*(REAL|FAKE)", raw_text, re.IGNORECASE)
        real_match = re.search(r"REAL_CONFIDENCE:\s*(\d+)", raw_text)
        fake_match = re.search(r"FAKE_CONFIDENCE:\s*(\d+)", raw_text)
        reason_match = re.search(r"REASON:\s*(.+)", raw_text, re.DOTALL)

        verdict = verdict_match.group(1).upper() if verdict_match else "FAKE"
        real_conf = int(real_match.group(1)) if real_match else (85 if verdict == "REAL" else 15)
        fake_conf = int(fake_match.group(1)) if fake_match else (100 - real_conf)
        reason = reason_match.group(1).strip() if reason_match else raw_text

        if verdict == "REAL":
            final_text = f"REAL NEWS ✅ (Confidence: {real_conf}%)\n\nReason: {reason}"
        else:
            final_text = f"FAKE NEWS ❌ (Confidence: {fake_conf}%)\n\nReason: {reason}"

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
            [fake_conf, real_conf],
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
        "Yeh system **Gemini 3.5 Flash-Lite** aur **Live Google Search Grounding** ka use karke Real news ko **REAL** aur Fake news ko **FAKE** verify karta hai."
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

if __name__ == "__main__":
    # Render ke PORT env variable ko read karke 0.0.0.0 par bind karna
    port = int(os.environ.get("PORT", 10000))
    interface.launch(server_name="0.0.0.0", server_port=port)
