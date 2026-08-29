import streamlit as st
import re
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------------
# PDF TEXT EXTRACTION
# -----------------------------------

def extract_text(uploaded_file):
    reader = PdfReader(uploaded_file)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# -----------------------------------
# CLEAN TEXT
# -----------------------------------

def clean_text(text):

    text = text.lower()

    text = re.sub(r'\s+', ' ', text)

    return text


# -----------------------------------
# EXTRACT POSSIBLE TOPICS
# -----------------------------------

def extract_topics(syllabus_text):

    lines = syllabus_text.split("\n")

    topics = []

    for line in lines:

        line = line.strip()

        # Ignore very short lines
        if len(line) < 5:
            continue

        # Ignore lines containing only numbers
        if line.isdigit():
            continue

        # Remove numbering
        line = re.sub(r'^\s*\d+[\.\)]\s*', '', line)

        # Remove bullets
        line = re.sub(r'^[-•*]\s*', '', line)

        line = line.strip()

        if len(line) >= 5:
            topics.append(line)

    return topics


# -----------------------------------
# CALCULATE TOPIC SIMILARITY
# -----------------------------------

def topic_similarity(topic, notes):

    vectorizer = TfidfVectorizer()

    documents = [topic, notes]

    tfidf = vectorizer.fit_transform(documents)

    similarity = cosine_similarity(
        tfidf[0:1],
        tfidf[1:2]
    )[0][0]

    return similarity * 100


# -----------------------------------
# ANALYZE NOTES
# -----------------------------------

def analyze_notes(topics, notes):

    results = []

    for topic in topics:

        score = topic_similarity(topic, notes)

        if score >= 50:

            status = "Excellent"

        elif score >= 25:

            status = "Partial"

        else:

            status = "Missing"

        results.append({
            "topic": topic,
            "score": round(score, 2),
            "status": status
        })

    return results


# -----------------------------------
# CALCULATE OVERALL SCORE
# -----------------------------------

def calculate_usefulness(results):

    if len(results) == 0:
        return 0

    total = sum(result["score"] for result in results)

    average = total / len(results)

    return round(average, 2)


# -----------------------------------
# STREAMLIT UI
# -----------------------------------

st.set_page_config(
    page_title="SyllabusLens",
    page_icon="📚",
    layout="wide"
)


st.title("📚 SyllabusLens")

st.subheader(
    "AI-Powered Notes Coverage & Exam Readiness Analyzer"
)

st.write(
    "Upload your syllabus and AI-generated notes to check "
    "how well the notes cover your syllabus."
)


# -----------------------------------
# FILE UPLOAD
# -----------------------------------

col1, col2 = st.columns(2)

with col1:

    syllabus_file = st.file_uploader(
        "📘 Upload Syllabus PDF",
        type=["pdf"]
    )


with col2:

    notes_file = st.file_uploader(
        "📄 Upload AI Notes PDF",
        type=["pdf"]
    )


# -----------------------------------
# ANALYZE BUTTON
# -----------------------------------

if st.button("🔍 Analyze Notes"):

    if syllabus_file is None:

        st.warning("Please upload the syllabus PDF.")

    elif notes_file is None:

        st.warning("Please upload the notes PDF.")

    else:

        with st.spinner("Analyzing your notes..."):

            # Extract text
            syllabus_text = extract_text(syllabus_file)

            notes_text = extract_text(notes_file)

            # Clean text
            syllabus_clean = clean_text(syllabus_text)

            notes_clean = clean_text(notes_text)

            # Extract topics
            topics = extract_topics(syllabus_text)

            # Analyze
            results = analyze_notes(
                topics,
                notes_clean
            )

            # Overall score
            usefulness = calculate_usefulness(results)


        st.success("Analysis completed!")


        # -----------------------------------
        # SCORE
        # -----------------------------------

        st.header("📊 Overall Analysis")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Notes Usefulness",
                f"{usefulness}%"
            )

        with col2:

            covered = sum(
                1 for r in results
                if r["status"] == "Excellent"
            )

            st.metric(
                "Well Covered",
                covered
            )

        with col3:

            missing = sum(
                1 for r in results
                if r["status"] == "Missing"
            )

            st.metric(
                "Missing Topics",
                missing
            )


        # -----------------------------------
        # PROGRESS BAR
        # -----------------------------------

        st.subheader("📈 Syllabus Coverage")

        st.progress(
            min(usefulness / 100, 1.0)
        )


        # -----------------------------------
        # TOPIC ANALYSIS
        # -----------------------------------

        st.header("📚 Topic-by-Topic Analysis")

        for result in results:

            topic = result["topic"]

            score = result["score"]

            status = result["status"]


            if status == "Excellent":

                st.success(
                    f"🟢 {topic} — {score}% ({status})"
                )

            elif status == "Partial":

                st.warning(
                    f"🟡 {topic} — {score}% ({status})"
                )

            else:

                st.error(
                    f"🔴 {topic} — {score}% ({status})"
                )


        # -----------------------------------
        # RECOMMENDATION
        # -----------------------------------

        st.header("🎯 Recommendation")


        if usefulness >= 80:

            st.success(
                "These notes provide strong syllabus coverage "
                "and can be useful for exam preparation."
            )

        elif usefulness >= 60:

            st.warning(
                "These notes are useful for revision, "
                "but some syllabus topics need additional study."
            )

        else:

            st.error(
                "These notes do not sufficiently cover the syllabus. "
                "You should use additional study material."
            )


        # -----------------------------------
        # MISSING TOPICS
        # -----------------------------------

        missing_topics = [
            r["topic"]
            for r in results
            if r["status"] == "Missing"
        ]


        if missing_topics:

            st.header("🚨 Topics You Should Study")

            for topic in missing_topics:

                st.write(
                    f"🔴 {topic}"
                )