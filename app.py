from __future__ import annotations

import os
from typing import Dict, Any

import streamlit as st
from dotenv import load_dotenv

from agents import (
    get_llm,
    a1_everything,
    a2_cleaner,
    a3_adapter,
    a4_summarizer,
    a5_collector_videos,
    a6_relations_projects,
    a7_ai_companion_quiz,
    a8_examiner,
    a9_guide,
)

# Load environment variables from .env if present
load_dotenv()

ENGINE_OPTIONS: Dict[str, Dict[str, str]] = {
    "Chat GPT 5.1 (OpenAI)": {"code": "openai", "env_var": "OPENAI_API_KEY"},
    "Deepseek 3.1": {"code": "deepseek", "env_var": "DEEPSEEK_API_KEY"},
    "Gemini 3.1": {"code": "gemini", "env_var": "GOOGLE_API_KEY"},
    "Grok 4.1": {"code": "grok", "env_var": "XAI_API_KEY"},
}
DEFAULT_ENGINE_LABEL = "Chat GPT 5.1 (OpenAI)"


def check_api_key(env_var: str) -> bool:
    """
    Verify that a specific environment variable is set.
    """
    return bool(os.getenv(env_var))


def launch_antigravity():
    """
    Optional easter egg.
    """
    try:
        import antigravity  # type: ignore  # noqa: F401

        st.info("Antigravity module imported.")
    except Exception as exc:
        st.warning(f"Could not launch antigravity: {exc}")


def init_session_state():
    """
    Initialize keys in Streamlit session_state.
    """
    defaults = {
        "mas_output": None,
        "summary": "",
        "videos": "",
        "projects": "",
        "quizzes": "",
        "exams": "",
        "roadmap": "",
        "engine_code": ENGINE_OPTIONS[DEFAULT_ENGINE_LABEL]["code"],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def sanitize_text(value: Any) -> str:
    """
    Make any value safe to display in Streamlit text/write.
    Convert to string and replace invalid characters.
    """
    if value is None:
        return ""
    try:
        text = str(value)
        return text.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
    except Exception:
        return "Error while preparing text for display."


def run_pipeline(
    subject: str,
    chapter: str,
    help_types: list[str],
    guide_mode: bool,
    uploaded_file,
    engine_code: str,
) -> Dict[str, Any]:
    """
    Execute the multi-agent pipeline with a specific AI engine.
    """
    # Initialize the LLM for this run
    llm = get_llm(engine_code)

    context_text = ""
    a1_output = ""
    a2_output = ""
    a3_output = ""

    if uploaded_file is not None:
        a3_output = a3_adapter(uploaded_file)
        context_text = a3_output
    else:
        a1_output = a1_everything(subject, chapter)
        a2_output = a2_cleaner(llm, subject, a1_output)
        context_text = a2_output

    summary = a4_summarizer(llm, context_text, guide_mode=guide_mode)

    videos = ""
    projects = ""
    quizzes = ""
    exams = ""

    if "Videos" in help_types:
        videos = a5_collector_videos(subject, chapter)
    if "Related Projects" in help_types:
        projects = a6_relations_projects(subject, chapter)
    if "Quizzes/Exercises" in help_types:
        quizzes = a7_ai_companion_quiz(llm, summary)
    if "Exams" in help_types:
        exams = a8_examiner(subject, chapter)

    return {
        "a1_output": a1_output,
        "a2_output": a2_output,
        "a3_output": a3_output,
        "summary": summary,
        "videos": videos,
        "projects": projects,
        "quizzes": quizzes,
        "exams": exams,
    }


def main():
    st.set_page_config(
        page_title="MAS Study Assistant",
        page_icon=":books:",
        layout="wide",
    )
    init_session_state()

    st.title("MAS Study Assistant")
    st.caption(
        "Multi-Agent Study Assistant: web search, cleanup, summarization, videos, projects, quizzes, and guided roadmap."
    )

    # Sidebar configuration
    with st.sidebar:
        st.header("Configuration")

        st.subheader("AI Engine")
        engine_labels = list(ENGINE_OPTIONS.keys())
        default_index = engine_labels.index(DEFAULT_ENGINE_LABEL)
        engine_label = st.selectbox(
            "Choose your AI engine", engine_labels, index=default_index
        )
        engine_info = ENGINE_OPTIONS[engine_label]
        engine_code = engine_info["code"]
        engine_env_var = engine_info["env_var"]

        # persist in session
        st.session_state.engine_code = engine_code

        api_ok = check_api_key(engine_env_var)
        if api_ok:
            st.success(f"{engine_label} key found in {engine_env_var}.")
        else:
            st.error(
                f"{engine_label} key is missing. Set {engine_env_var} in your `.env` file."
            )

        st.markdown(
            """
Environment variables expected:

- Chat GPT 5.1 (OpenAI): `OPENAI_API_KEY`
- Deepseek 3.1: `DEEPSEEK_API_KEY`
- Gemini 3.1: `GOOGLE_API_KEY`
- Grok 4.1: `XAI_API_KEY`
"""
        )

        st.divider()

        st.subheader("Easter egg")
        st.markdown(
            "Click the button below to trigger the classic Python `antigravity` module."
        )
        if st.button("Launch antigravity"):
            launch_antigravity()

        st.divider()
        st.markdown("Made for education focused AI hackathons.")

    st.subheader("1. Choose your subject and chapter")

    col1, col2 = st.columns(2)
    with col1:
        subject = st.text_input("Matiere (Subject)", value="Mathematiques")
    with col2:
        chapter = st.text_input("Chapitre (Chapter)", value="Derivees et limites")

    st.subheader("2. Optional: upload your course file")
    uploaded_file = st.file_uploader(
        "Upload a PDF, DOCX or TXT file for this chapter. If provided, the system will use it instead of web search.",
        type=["pdf", "docx", "txt"],
    )

    st.subheader("3. What kind of help do you want?")
    help_types = st.multiselect(
        "Select one or more options:",
        options=[
            "Summarize (Default)",
            "Videos",
            "Related Projects",
            "Quizzes/Exercises",
            "Exams",
        ],
        default=["Summarize (Default)", "Quizzes/Exercises"],
    )

    guide_mode = st.checkbox(
        "Activate guide mode (add mini study plan to the summary)", value=True
    )

    st.divider()

    if st.button("Generate study pack"):
        if not subject.strip() or not chapter.strip():
            st.error("Please fill in both subject and chapter.")
        elif not check_api_key(engine_env_var):
            st.error(
                f"{engine_label} key is missing. Set {engine_env_var} in your `.env` file before running."
            )
        else:
            with st.spinner("Running multi-agent pipeline..."):
                try:
                    output = run_pipeline(
                        subject=subject,
                        chapter=chapter,
                        help_types=help_types,
                        guide_mode=guide_mode,
                        uploaded_file=uploaded_file,
                        engine_code=engine_code,
                    )
                    st.session_state.mas_output = output
                    st.session_state.summary = output["summary"]
                    st.session_state.videos = output["videos"]
                    st.session_state.projects = output["projects"]
                    st.session_state.quizzes = output["quizzes"]
                    st.session_state.exams = output["exams"]
                    st.session_state.roadmap = ""
                    st.success("Study pack generated.")
                except Exception as exc:
                    st.error(f"An unexpected error occurred: {exc}")

    if st.session_state.mas_output is None:
        st.info("Fill in the fields above and click Generate study pack.")
        return

    tabs = st.tabs(
        [
            "Summary",
            "Videos",
            "Projects",
            "Quizzes and Exercises",
            "Exams",
            "Roadmap",
            "Debug (raw agents)",
        ]
    )

    with tabs[0]:
        st.markdown("### Summary")
        st.write(sanitize_text(st.session_state.summary))

    with tabs[1]:
        st.markdown("### Recommended videos")
        if st.session_state.videos:
            st.text(sanitize_text(st.session_state.videos))
        else:
            st.info("No videos were generated. Make sure 'Videos' is checked above.")

    with tabs[2]:
        st.markdown("### Related projects (GitHub and DockerHub)")
        if st.session_state.projects:
            st.text(sanitize_text(st.session_state.projects))
        else:
            st.info(
                "No projects were generated. Make sure 'Related Projects' is checked above."
            )

    with tabs[3]:
        st.markdown("### Quizzes and exercises")
        if st.session_state.quizzes:
            st.text(sanitize_text(st.session_state.quizzes))
        else:
            st.info(
                "No quizzes were generated. Make sure 'Quizzes/Exercises' is checked above."
            )

        st.markdown("---")
        st.markdown(
            "If you answered the multiple choice questions, you can enter how many you got correct "
            "to personalize your roadmap."
        )
        score = st.number_input(
            "How many MCQ questions did you answer correctly? (0 to 3)",
            min_value=0,
            max_value=3,
            step=1,
            value=0,
        )

        if st.button("Update roadmap with my score"):
            with st.spinner("Generating personalized roadmap..."):
                try:
                    engine_code_for_roadmap = st.session_state.get(
                        "engine_code", ENGINE_OPTIONS[DEFAULT_ENGINE_LABEL]["code"]
                    )
                    llm_for_roadmap = get_llm(engine_code_for_roadmap)
                    roadmap = a9_guide(
                        llm=llm_for_roadmap,
                        summary=st.session_state.summary,
                        self_score=score,
                        total_questions=3,
                    )
                    st.session_state.roadmap = roadmap
                    st.success("Roadmap updated.")
                except Exception as exc:
                    st.error(f"Could not generate roadmap: {exc}")

    with tabs[4]:
        st.markdown("### Past exam PDFs")
        if st.session_state.exams:
            st.text(sanitize_text(st.session_state.exams))
        else:
            st.info("No exams were generated. Make sure 'Exams' is checked above.")

    with tabs[5]:
        st.markdown("### Study roadmap")
        if st.session_state.roadmap:
            st.write(sanitize_text(st.session_state.roadmap))
        else:
            st.info(
                "No roadmap yet. Go to the 'Quizzes and Exercises' tab, enter your score, and click 'Update roadmap'."
            )

    with tabs[6]:
        st.markdown("### Debug information (raw agent outputs)")
        output = st.session_state.mas_output

        st.markdown("**A1_Everything (web search raw)**")
        st.text(
            sanitize_text(output.get("a1_output") or "Skipped (file uploaded).")
        )

        st.markdown("**A2_Cleaner (filtered context)**")
        st.text(
            sanitize_text(output.get("a2_output") or "Skipped (file uploaded).")
        )

        st.markdown("**A3_Adapter (file text)**")
        st.text(
            sanitize_text(
                output.get("a3_output") or "No file uploaded or adapter error."
            )
        )

        st.markdown("**Summary (A4)**")
        st.text(sanitize_text(output.get("summary")))

        st.markdown("**Videos (A5)**")
        st.text(sanitize_text(output.get("videos") or "Not requested."))

        st.markdown("**Projects (A6)**")
        st.text(sanitize_text(output.get("projects") or "Not requested."))

        st.markdown("**Quizzes (A7)**")
        st.text(sanitize_text(output.get("quizzes") or "Not requested."))

        st.markdown("**Exams (A8)**")
        st.text(sanitize_text(output.get("exams") or "Not requested."))


if __name__ == "__main__":
    main()
