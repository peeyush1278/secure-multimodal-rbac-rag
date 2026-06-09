import os
import tempfile
import streamlit as st
from qdrant_client import QdrantClient
import rag_engine

# --- Page Setup & Premium Styling ---
st.set_page_config(
    page_title="Enterprise Secure RAG System",
    layout="wide"
)

# Custom premium styling using glassmorphism and modern colors
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Sleek gradient background for header */
    .header-container {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 2rem;
        border: 1px solid #312e81;
    }
    
    .header-title {
        color: #ffffff;
        font-weight: 800;
        font-size: 2.5rem;
        margin: 0;
        letter-spacing: -0.05rem;
    }
    
    .header-subtitle {
        color: #94a3b8;
        font-weight: 300;
        margin-top: 0.5rem;
    }
    
    /* Premium Cards for answers */
    .answer-card {
        background-color: #0f172a;
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 5px solid #6366f1;
        margin-bottom: 1.5rem;
        color: #f8fafc;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -2px rgba(0, 0, 0, 0.1);
    }
    
    /* Security Badge Styling */
    .badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        font-size: 0.8rem;
        font-weight: 600;
        border-radius: 20px;
        text-transform: uppercase;
        margin-right: 0.5rem;
    }
    .badge-guest { background-color: #475569; color: #f8fafc; }
    .badge-analyst { background-color: #2563eb; color: #f8fafc; }
    .badge-manager { background-color: #ea580c; color: #f8fafc; }
    .badge-admin { background-color: #dc2626; color: #f8fafc; }
</style>
""", unsafe_allow_html=True)

# --- Initialize Stateful In-Memory Qdrant Client ---
if "qdrant_client" not in st.session_state:
    # Creating an in-memory client that stays alive in the Streamlit session
    client = QdrantClient(":memory:")
    st.session_state.qdrant_client = client
    st.session_state.collection_initialized = False

q_client = st.session_state.qdrant_client

# Ensure the vector collection is created once
if not st.session_state.collection_initialized:
    rag_engine.init_collection(q_client)
    st.session_state.collection_initialized = True

# --- App Header ---
st.markdown("""
<div class="header-container">
    <div class="header-title">Enterprise Secure RAG System</div>
    <div class="header-subtitle">Stateful In-Memory Vector Store with Dynamic Role-Based Access Control (RBAC)</div>
</div>
""", unsafe_allow_html=True)

# --- Sidebar Configuration ---
st.sidebar.markdown("### User Authentication & Roles")
current_user_role = st.sidebar.selectbox(
    "Active User Role",
    options=["Guest", "Analyst", "Manager", "Admin"],
    index=0,
    help="Toggle your current user clearance to test access restrictions dynamically."
)

# Render a profile card showing visible scopes
visible_scopes = ", ".join(rag_engine.get_visible_roles(current_user_role))
st.sidebar.info(f"**Clearance Level:** {current_user_role}\n\n**Visible Scopes:** [{visible_scopes}]")

# API status indicator
if not os.getenv("GEMINI_API_KEY"):
    st.sidebar.error("GEMINI_API_KEY is not configured! Operating in offline test mode.")
else:
    st.sidebar.success("Gemini 2.5 API Key active.")

# --- Layout split ---
tab1, tab2 = st.tabs(["Query & Chat", "Document Management"])

# --- Tab 1: Chat and Query ---
with tab1:
    st.write("#### Ask the Knowledge Base")
    query = st.text_input("Enter your question:", placeholder="Search queries...")
    
    if st.button("Search & Answer", type="primary"):
        if not query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Executing search query..."):
                # Call search and synthesis with RBAC filter
                result = rag_engine.search_and_synthesize(q_client, query, current_user_role)
                
                st.markdown("##### Response:")
                st.markdown(f'<div class="answer-card">{result["answer"]}</div>', unsafe_allow_html=True)
                
                # Render sources
                st.markdown("##### Authorized Sources Utilized:")
                if not result["sources"]:
                    st.caption("No visible source documents were accessed to generate this response.")
                else:
                    for s in result["sources"]:
                        # Select correct badge class
                        role = s["min_role"]
                        badge_class = f"badge-{role.lower()}"
                        
                        expander_title = f"{s['doc_name']} (Page {s['page_num']}) | Match Quality: {s['score']:.4f}"
                        with st.expander(expander_title):
                            st.markdown(f'**Required Clearance:** <span class="badge {badge_class}">{role}</span>', unsafe_allow_html=True)
                            st.markdown(f"**Cosine Similarity Score:** `{s['score']:.4f}`")

# --- Tab 2: Document Management (Ingestion) ---
with tab2:
    st.write("#### Upload New Document")
    uploaded_file = st.file_uploader("Choose a PDF file to index:", type=["pdf"])
    classification_level = st.selectbox(
        "Security Access Clearance required to view this file:",
        options=["Guest", "Analyst", "Manager", "Admin"],
        index=0
    )
    
    if st.button("Ingest & Vectorize", type="primary"):
        if not uploaded_file:
            st.error("Please select a PDF file first.")
        else:
            with st.spinner(f"Ingesting '{uploaded_file.name}' with required clearance level: {classification_level}..."):
                # Write uploaded file to a temporary file locally
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name
                
                try:
                    # Ingest and parse PDF
                    chunks = rag_engine.parse_pdf_to_chunks(tmp_path, uploaded_file.name, classification_level)
                    if not chunks:
                        st.warning("No text extracted from the PDF. Ingestion skipped.")
                    else:
                        # Vectorize and index in Qdrant
                        rag_engine.index_chunks(q_client, chunks)
                        st.success(f"Successfully vectorized and indexed {len(chunks)} pages from '{uploaded_file.name}' under security clearance level: **{classification_level}**.")
                except Exception as e:
                    st.error(f"Failed to ingest document: {e}")
                finally:
                    # Cleanup temp file
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
