
import streamlit as st
import os
import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="String Quartet Arrangement Advisor",
    page_icon="🎻",
    layout="wide"
)

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

APP_FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(APP_FOLDER, "data")

EMBEDDING_FILE = os.path.join(
    DATA_FOLDER,
    "knowledge_base_minilm_embeddings.json"
)

EVIDENCE_FILE = os.path.join(
    DATA_FOLDER,
    "MASTER_EXPERIMENT_EVIDENCE_UPDATED.json"
)

# --------------------------------------------------
# EXPERIMENT CONFIGURATION
# --------------------------------------------------

EXPERIMENTS = {
    "Für Elise": {
        "key": "fur_elise",
        "excerpt": "fur_elise_excerpt.json",
        "baseline": "fur_elise_qwen_baseline.txt",
        "rag": "fur_elise_qwen_rag.txt",
        "manual": "fur_elise_qwen_manual_reference.txt"
    },
    "Minuet in G Major": {
        "key": "minuet",
        "excerpt": "minuet_excerpt.json",
        "baseline": "minuet_qwen_baseline.txt",
        "rag": "minuet_qwen_rag.txt",
        "manual": "minuet_qwen_manual_reference.txt"
    },
    "The Entertainer (8 measures)": {
        "key": "entertainer",
        "excerpt": None,
        "baseline": "entertainer_8measure_qwen_baseline.txt",
        "rag": "entertainer_8measure_qwen_rag.txt",
        "manual": "entertainer_qwen_manual_reference.txt"
    },
    "Calm Down": {
        "key": "calm_down",
        "excerpt": "calm_down_excerpt.json",
        "baseline": "calm_down_qwen_baseline.txt",
        "rag": "calm_down_qwen_rag.txt",
        "manual": "calm_down_qwen_manual_reference.txt"
    },
    "Sweet Caroline": {
        "key": "sweet_caroline",
        "excerpt": "sweet_caroline_excerpt.json",
        "baseline": "sweet_caroline_qwen_baseline.txt",
        "rag": None,
        "manual": "sweet_caroline_qwen_manual_reference.txt"
    }
}

# --------------------------------------------------
# FILE LOADING
# --------------------------------------------------

def load_text(filename):
    if not filename:
        return None

    path = os.path.join(DATA_FOLDER, filename)

    if not os.path.exists(path):
        return None

    with open(path, "r", encoding="utf-8") as file:
        return file.read()


def load_json(filename):
    if not filename:
        return None

    path = os.path.join(DATA_FOLDER, filename)

    if not os.path.exists(path):
        return None

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# LOAD ARCHIVED EXPERIMENT RESPONSES
# --------------------------------------------------

@st.cache_data
def load_evidence_archive():
    with open(EVIDENCE_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def load_archived_response(experiment_key, filename):
    archive = load_evidence_archive()

    outputs = archive["experiments"][experiment_key]["outputs"]
    response = outputs.get(filename)

    if response:
        return response.get("content")

    return None


# --------------------------------------------------
# LOAD THE KNOWLEDGE BASE
# --------------------------------------------------

@st.cache_data
def load_knowledge_base():
    with open(EMBEDDING_FILE, "r", encoding="utf-8") as file:
        records = json.load(file)

    # Exclude introductory chunks, as in the
    # retrieval experiments conducted in Colab.
    records = [
        record for record in records
        if record["chunk_id"] != 0
    ]

    embeddings = np.array(
        [record["embedding"] for record in records],
        dtype=np.float32
    )

    return records, embeddings


# --------------------------------------------------
# LOAD MINILM MODEL
# --------------------------------------------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu"
    )


# --------------------------------------------------
# LIVE RETRIEVAL FUNCTION
# --------------------------------------------------

def retrieve_knowledge(query, top_k=3):

    records, knowledge_embeddings = load_knowledge_base()
    model = load_embedding_model()

    query_embedding = model.encode(
        query,
        convert_to_numpy=True
    )

    query_vector = np.array(
        query_embedding,
        dtype=np.float32
    ).reshape(1, -1)

    similarities = cosine_similarity(
        query_vector,
        knowledge_embeddings
    )[0]

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:
        record = records[index]

        results.append({
            "source": record["source"],
            "chunk_id": record["chunk_id"],
            "text": record["text"],
            "similarity": float(similarities[index])
        })

    return results


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("String Quartet Arrangement Advisor")

st.write(
    "A research prototype exploring how retrieval-augmented "
    "generation can support string quartet arrangement recommendations."
)

st.caption(
    "The model responses shown are previously generated experimental "
    "outputs. Knowledge retrieval is performed live using MiniLM."
)

st.divider()

# --------------------------------------------------
# USER SELECTIONS
# --------------------------------------------------

piece_name = st.selectbox(
    "Select a musical excerpt",
    list(EXPERIMENTS.keys())
)

approach = st.radio(
    "Choose an approach",
    ["Baseline", "Manual Reference", "RAG", "Compare all three"],
    horizontal=True
)

experiment = EXPERIMENTS[piece_name]

st.divider()

# --------------------------------------------------
# DISPLAY SELECTED MUSICAL EXCERPT
# --------------------------------------------------

st.subheader("Selected excerpt")

excerpt_data = load_json(experiment["excerpt"])

if excerpt_data:
    metadata = excerpt_data.get("metadata", {})

    col1, col2 = st.columns(2)

    with col1:
        st.write(
            "**Title:**",
            metadata.get("title", piece_name)
        )
        st.write(
            "**Composer:**",
            metadata.get("composer", "Not specified")
        )

    with col2:
        st.write(
            "**Source instrument:**",
            metadata.get("source_instrument", "Not specified")
        )

    melody = excerpt_data.get("melody", [])
    accompaniment = excerpt_data.get("accompaniment", [])

    col1, col2 = st.columns(2)
    col1.metric("Melody events", len(melody))
    col2.metric("Accompaniment events", len(accompaniment))

elif piece_name == "The Entertainer (8 measures)":
    st.info(
        "This comparison uses the separate 8-measure Entertainer "
        "experiment. It is not the 32-measure excerpt."
    )

else:
    st.warning("The excerpt file is not available.")

st.divider()

# --------------------------------------------------
# LOAD MODEL RESPONSES
# --------------------------------------------------

baseline_response = load_text(experiment["baseline"])

rag_response = load_text(experiment["rag"])

manual_response = load_archived_response(
    experiment["key"],
    experiment["manual"]
)

# Sweet Caroline's RAG response is stored in the archive.
if not rag_response and piece_name == "Sweet Caroline":
    rag_response = load_archived_response(
        experiment["key"],
        "sweet_caroline_qwen_rag.txt"
    )


def display_response(title, response):
    st.subheader(title)

    if response:
        st.markdown(response)
    else:
        st.warning(
            "No saved response is available for this approach."
        )


# --------------------------------------------------
# DISPLAY SELECTED EXPERIMENTAL CONDITION
# --------------------------------------------------

if approach == "Baseline":

    display_response(
        "Baseline model response",
        baseline_response
    )

elif approach == "Manual Reference":

    display_response(
        "Manual reference passage response",
        manual_response
    )

elif approach == "RAG":

    display_response(
        "RAG model response",
        rag_response
    )

elif approach == "Compare all three":

    st.subheader("Experimental comparison")

    col1, col2, col3 = st.columns(3)

    with col1:
        display_response("Baseline", baseline_response)

    with col2:
        display_response("Manual Reference", manual_response)

    with col3:
        display_response("RAG", rag_response)


# --------------------------------------------------
# LIVE KNOWLEDGE RETRIEVAL
# --------------------------------------------------

if approach in ["RAG", "Compare all three"]:

    st.divider()
    st.subheader("Live knowledge retrieval")

    st.write(
        "Enter an orchestration question to retrieve relevant "
        "passages from the project's knowledge base."
    )

    with st.form("retrieval_form"):

        user_query = st.text_input(
            "Your orchestration question",
            placeholder=(
                "How should the cello support the bass line "
                "and harmonic foundation?"
            )
        )

        submitted = st.form_submit_button(
            "Retrieve knowledge"
        )

    if submitted:

        if not user_query.strip():

            st.warning(
                "Please enter a question before retrieving knowledge."
            )

        else:

            with st.spinner(
                "Searching the knowledge base..."
            ):

                try:
                    results = retrieve_knowledge(
                        user_query,
                        top_k=3
                    )

                    st.success(
                        f"Retrieved {len(results)} knowledge passages."
                    )

                    for index, result in enumerate(
                        results,
                        start=1
                    ):

                        with st.expander(
                            f"Passage {index} — {result['source']}"
                        ):

                            st.write(result["text"])

                            st.caption(
                                f"Chunk ID: {result['chunk_id']} "
                                f"| Cosine similarity: "
                                f"{result['similarity']:.4f}"
                            )

                except Exception as error:

                    st.error(
                        f"Retrieval could not be completed: {error}"
                    )


# --------------------------------------------------
# APPLICATION FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "MSc Applications of Artificial Intelligence — "
    "Research demonstration prototype"
)
