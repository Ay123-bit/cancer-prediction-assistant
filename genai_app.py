"""Cancer Prediction Assistant: streamlit run genai_app.py"""
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src.genai import tools
from src.genai.agent import run_agent
from src.genai.imagegen import generate_image
from src.genai.report_model import predict_from_report_image
from src.genai.vision import describe_image
from src.genai.voice import speech_to_text, text_to_speech


st.set_page_config(
    page_title="Cancer Prediction Assistant",
    page_icon="🩺",
    layout="wide",
)

PROJECT_DIR = Path(__file__).resolve().parent
PLOTS_DIR = PROJECT_DIR / "results" / "plots"
METRICS_DIR = PROJECT_DIR / "results" / "metrics"

ss = st.session_state
ss.setdefault("history", [])
ss.setdefault("chat", [])
ss.setdefault("image_results", None)
ss.setdefault("image_features", None)

MODEL_NAME = getattr(tools, "MODEL_NAME", "Best model")
THRESHOLD = float(getattr(tools, "THRESHOLD", 0.5))
N_PATIENTS = max(1, len(tools._test))


def show_model_pie(results):
    """Show the count of model outputs classified as cancer-like/healthy-like."""
    frame = pd.DataFrame(results)
    if "Prediction" not in frame.columns:
        st.info("Pie chart ke liye model predictions available nahi hain.")
        return

    counts = frame["Prediction"].value_counts()
    counts = counts[counts.index.isin(["Cancer-like", "Healthy-like"])]
    if counts.empty:
        st.info("Pie chart ke liye valid predictions available nahi hain.")
        return

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.0f%%",
        startangle=90,
        colors=["#e57373" if x == "Cancer-like" else "#81c784" for x in counts.index],
    )
    ax.set_title("Uploaded image: model output split")
    st.pyplot(fig)
    plt.close(fig)


def show_saved_graphs():
    plots = [
        ("adv_leaderboard.png", "All models leaderboard"),
        ("adv_best_model_analysis.png", "Best model analysis"),
        ("before_vs_after.png", "Before vs after tuning"),
        ("confusion_matrices.png", "Confusion matrices"),
        ("pca_analysis.png", "PCA analysis"),
        ("roc_curves.png", "ROC curves"),
        ("sigmoid_and_loss.png", "Sigmoid and loss"),
    ]

    found = False
    for filename, title in plots:
        path = PLOTS_DIR / filename
        if path.exists():
            found = True
            st.markdown(f"#### {title}")
            st.image(str(path), use_container_width=True)

    if not found:
        st.warning("Saved graphs nahi mile. `results/plots` folder check karein.")


# Sidebar
st.sidebar.header("⚙️ Settings")
language = st.sidebar.selectbox("Language", ["Hindi", "English"])
stt_language, tts_language = (
    ("hi-IN", "hi") if language == "Hindi" else ("en-IN", "en")
)
speak = st.sidebar.toggle("🔊 Jawab bolkar sunao", value=False)

st.sidebar.info(
    f"**Best model:** {MODEL_NAME}\n\n"
    f"**Threshold:** {THRESHOLD:.2f}"
)

if st.sidebar.button("🗑️ Chat saaf karo", use_container_width=True):
    st.session_state.clear()
    st.rerun()


# App header and tabs
st.title("🩺 Cancer Prediction Assistant")
st.caption("Educational project only—not a medical diagnosis tool.")

tab_chat, tab_report, tab_vision, tab_gen = st.tabs([
    "💬 Patient Chat",
    "📊 All Models & Graph Report",
    "🖼️ Image samjho",
    "🎨 Image banao",
])


# Patient dataset predictions and chat
with tab_chat:
    st.subheader("Dataset patient ke results")

    patient_number = st.number_input(
        "Test dataset patient number",
        min_value=0,
        max_value=N_PATIENTS - 1,
        value=min(3, N_PATIENTS - 1),
        key="patient_number",
    )

    try:
        patient_result = tools.predict_patient(int(patient_number))
        st.write(
            f"**Model:** {patient_result['model']}  |  "
            f"**Risk:** {patient_result['risk']}  |  "
            f"**Cancer probability:** {patient_result['p_cancer']:.1%}  |  "
            f"**Actual dataset label:** {patient_result['actual_label']}"
        )
    except Exception as exc:
        st.error(f"Patient result nahi mila: {exc}")

    st.divider()
    st.subheader("Assistant chat")

    for message in ss.chat:
        with st.chat_message(message["role"]):
            st.write(message["text"])
            for img in message["images"]:
                st.image(img)
            if message["audio"]:
                st.audio(message["audio"])

    uploaded_chat_image = st.file_uploader(
        "📎 Chat mein image attach karo",
        type=["png", "jpg", "jpeg"],
        key="chat_image",
    )

    with st.popover("🎤 Bolo"):
        st.caption("Record dabao, bolo, phir stop dabao.")
        audio_input = st.audio_input("Record", label_visibility="collapsed")

    voice_query = None
    if audio_input is not None and audio_input.file_id != ss.get("last_audio"):
        ss.last_audio = audio_input.file_id
        try:
            voice_query = speech_to_text(audio_input.getvalue(), stt_language)
        except Exception as exc:
            st.error(f"Awaaz samajh nahi aayi: {exc}")

    typed_query = st.chat_input("Apna sawal yahan likho...")
    query = typed_query or voice_query

    if query or uploaded_chat_image:
        user_text = query or "Uploaded image ko samjhao."
        ss.chat.append({
            "role": "user",
            "text": user_text,
            "images": [uploaded_chat_image] if uploaded_chat_image else [],
            "audio": None,
        })

        try:
            with st.spinner("Jawab taiyar ho raha hai..."):
                if uploaded_chat_image:
                    result = predict_from_report_image(uploaded_chat_image.getvalue())
                    if result["status"] == "ok":
                        ss.image_results = result["results"]
                        ss.image_features = result["features"]
                        answer = (
                            "Image se required features extract hue. Model outputs "
                            "Image samjho section mein dikh rahe hain."
                        )
                    elif result["status"] == "incomplete":
                        answer = (
                            f"{len(result['missing'])} required features image mein nahi mile. "
                            "Prediction nahi banayi gayi."
                        )
                    else:
                        answer = "Image values valid nahi hain; prediction nahi banayi gayi."
                else:
                    answer, generated_images = run_agent(user_text, ss.history)
                    for generated_image in generated_images:
                        pass
        except Exception as exc:
            answer = f"Error: {exc}"

        audio_reply = None
        if speak:
            try:
                audio_reply = text_to_speech(answer[:300], tts_language)
            except Exception:
                pass

        ss.chat.append({
            "role": "assistant",
            "text": answer,
            "images": [],
            "audio": audio_reply,
        })
        st.rerun()


# Metrics and saved graphs
with tab_report:
    st.header("Sabhi models ke metrics aur graphs")

    leaderboard_path = METRICS_DIR / "advanced_leaderboard.csv"
    if leaderboard_path.exists():
        scores = pd.read_csv(leaderboard_path, index_col=0)
        scores.index.name = "Model"
        st.dataframe(scores.style.format("{:.4f}"), use_container_width=True)
    else:
        st.warning("Leaderboard nahi mila. `python advanced_main.py` chalao.")

    show_saved_graphs()


# Uploaded image prediction, metrics, pie chart and graphs
with tab_vision:
    st.subheader("Report image upload karke models chalayein")
    st.warning(
        "Model ko 30 numerical measurements chahiye. Missing values par prediction "
        "nahi banegi. Yeh educational project hai, medical diagnosis nahi."
    )

    report_image = st.file_uploader(
        "Report image chuno (PNG/JPG)",
        type=["png", "jpg", "jpeg"],
        key="vision_image",
    )

    if report_image is None:
        ss.image_results = None
        ss.image_features = None

    if report_image:
        st.image(report_image, caption="Uploaded report", width=500)

        if st.button(
            "🧮 Image se features nikaal kar sab models chalao",
            type="primary",
            key="run_image_models",
        ):
            with st.spinner("Image read karke models chala raha hoon..."):
                try:
                    output = predict_from_report_image(report_image.getvalue())

                    if output["status"] == "incomplete":
                        ss.image_results = None
                        st.error(
                            f"{len(output['missing'])} required measurements image mein "
                            "nahi mile. Isliye prediction nahi banayi."
                        )
                        st.write("Missing features:")
                        st.code(", ".join(output["missing"]))
                        if output.get("extracted"):
                            st.write("Image se read ki gayi values:")
                            st.json(output["extracted"])

                    elif output["status"] == "invalid":
                        ss.image_results = None
                        st.error("Kuch extracted values valid numbers nahi hain.")
                        st.write(output.get("invalid", []))

                    else:
                        ss.image_results = output["results"]
                        ss.image_features = output["features"]
                        st.success("30 required values extract hue; models run ho gaye.")

                except Exception as exc:
                    ss.image_results = None
                    st.error(f"Image/model error: {exc}")

    if ss.image_results:
        st.subheader("Uploaded image — all model results")
        result_table = pd.DataFrame(ss.image_results)

        format_map = {}
        for column in result_table.columns:
            if column == "Cancer probability":
                format_map[column] = "{:.1%}"
            elif column == "Threshold":
                format_map[column] = "{:.2f}"
            elif column in {
                "CV Acc", "CV F1", "Test Acc", "Test F1", "Test Recall", "Test AUC"
            }:
                format_map[column] = "{:.4f}"

        st.dataframe(
            result_table.style.format(format_map),
            use_container_width=True,
        )

        with st.expander("Image se extracted 30 features dekhein"):
            st.json(ss.image_features)

        st.subheader("Uploaded image model-output pie chart")
        show_model_pie(ss.image_results)

        probability_rows = [
            row for row in ss.image_results
            if isinstance(row.get("Cancer probability"), (int, float))
        ]
        if probability_rows:
            st.subheader("Is uploaded image ke liye model-wise probability graph")
            probability_frame = pd.DataFrame(probability_rows).set_index("Model")
            st.bar_chart(probability_frame["Cancer probability"])
        st.divider()
        st.subheader("Model validation scores for this prediction")
        leaderboard_path = METRICS_DIR / "advanced_leaderboard.csv"
        if leaderboard_path.exists():
            metrics = pd.read_csv(leaderboard_path, index_col=0)
            metrics.index.name = "Model"
            wanted = [
                col for col in [
                    "CV Acc", "CV F1", "Test Acc", "Test F1", "Test Recall", "Test AUC"
                ]
                if col in metrics.columns
            ]
            st.dataframe(metrics[wanted].style.format("{:.4f}"), use_container_width=True)
        st.subheader("Model graphs")
        show_saved_graphs()


# Image understanding (description only)
with tab_gen:
    st.subheader("Educational image banao")
    prompt = st.text_area(
        "Image ka description English mein likho",
        placeholder="educational illustration of healthy and cancer cells",
    )

    if st.button("🎨 Image banao", type="primary") and prompt.strip():
        with st.spinner("Image ban rahi hai..."):
            result = generate_image(prompt.strip())

        if "image_path" in result:
            st.image(result["image_path"])
            st.caption("AI illustration hai, medical image nahi.")
        else:
            st.error(result.get("error", "Image nahi ban payi."))
