import os 
import gradio as gr
import joblib
import matplotlib.pyplot as plt


# ==========================
# Load Trained Model
# ==========================

model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


# ==========================
# Prediction Function
# ==========================

def predict_news(headline):

    if headline.strip() == "":
        return "Please enter a news headline.", None


    # Convert text into numbers
    data = vectorizer.transform([headline])


    # Prediction
    prediction = model.predict(data)[0]


    # Probability
    probability = model.predict_proba(data)[0]


    if prediction == 0:
        result = "Fake News ❌"
        confidence = probability[0] * 100

    else:
        result = "Real News ✅"
        confidence = probability[1] * 100


    # Create chart
    fig, ax = plt.subplots()

    ax.bar(
        ["Fake", "Real"],
        probability * 100
    )

    ax.set_ylabel("Confidence (%)")
    ax.set_title("Prediction Confidence")


    return (
        f"{result}\nConfidence: {confidence:.2f}%",
        fig
    )


# ==========================
# Gradio Interface
# ==========================

interface = gr.Interface(
    fn=predict_news,
    inputs=gr.Textbox(
        label="Enter News Headline",
        placeholder="Type a news headline..."
    ),

    outputs=[
        gr.Textbox(label="Result"),
        gr.Plot(label="Confidence")
    ],

    title="Fake News Detection System",
    description="AI + Naive Bayes based Fake News Detector"
)


interface.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)
