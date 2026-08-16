import streamlit as st
import requests

# 1. Page Configuration & Aesthetic Setup
st.set_page_config(
    page_title="Enterprise Multimodal RAG", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

# Custom dark theme overrides via Markdown
st.markdown("""
    <style>
    .block-container { padding-top: 2rem; }
    .stDeployButton { display:none; }
    footer { visibility: hidden; }
    </style>
""", unsafe_allow_html=True)

# 2. Local Backend Configuration Routing Paths
FASTAPI_URL = "http://127.0.0.1:8000"

# 3. Sidebar UI: Document Ingestion & Structure Inspector
with st.sidebar:
    st.title("⚙️ Ingestion & Source Engine")
    st.write("Preserving structural layout elements via a **Multi-Vector Retriever pattern**.")
    st.markdown("---")
    
    # Document Upload Target Form Input Link
    uploaded_file = st.file_uploader("Upload Complex PDF Document", type=["pdf"])
    
    if st.button("Upload & Parse PDF", type="primary", use_container_width=True):
        if uploaded_file is not None:
            with st.spinner("Executing layout-aware parsing pipeline..."):
                try:
                    # Convert file streaming memory buffers to standard payload objects
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                    response = requests.post(f"{FASTAPI_URL}/upload-pdf", files=files)
                    
                    if response.status_code == 200:
                        res_data = response.json()
                        st.success(f"Successfully processed & indexed {res_data.get('elements_count')} layout blocks!")
                    else:
                        st.error(f"Ingestion Engine Error: {response.json().get('detail')}")
                except Exception as e:
                    st.error(f"Could not connect to FastAPI server runtime nodes: {e}")
        else:
            st.warning("Please attach a valid PDF document asset first.")

    st.markdown("---")
    st.subheader("🔍 Grounded Source Assets")
    st.write("Inspects the high-fidelity parental layout components mapped to matched child summary vectors.")
    
    # Placeholder container for showing retrieved text chunk components safely
    if "latest_sources" in st.session_state and st.session_state.latest_sources:
        for index, src in enumerate(st.session_state.latest_sources):
            with st.expander(f"📦 Element: {src['id']} [{src['type'].upper()}]", expanded=True):
                st.markdown(f"**Index Vector Text Match:**\n*{src['summary']}*")
                st.markdown("**Raw High-Fidelity Asset Content:**")
                st.code(src['raw'], language="markdown")
    else:
        st.info("No query matches executed yet. Source inspection logs are empty.")

# 4. Main Panel UI: Conversational AI Engine Space
st.title("🤖 Enterprise Multimodal RAG Pipeline Dashboard")
st.caption("Architecture Component Stack: FastAPI + PostgreSQL (pgvector) + Unstructured Parser + OpenAI GPT-4o")

# Maintain historical array loops across thread session re-renders
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Pipeline online. Upload a structured layout PDF, then write multi-vector calculation queries below."}
    ]

# Render the conversation history stream layout
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Handle runtime query events
if user_query := st.chat_input("Query your parsed tables, textual references, or charts..."):
    # Append the text immediately to the interface log space
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.write(user_query)
        
    # Query your backend API endpoints
    with st.chat_message("assistant"):
        with st.spinner("Executing similarity search vector math routines..."):
            try:
                payload = {"query": user_query, "history": [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages if m["role"] in ["user", "assistant"]], "top_k": 3}
                response = requests.post(f"{FASTAPI_URL}/query", json=payload)
                
                if response.status_code == 200:
                    data = response.json()
                    answer = data.get("answer")
                    sources = data.get("sources", [])
                    
                    # Store source mappings in state for the sidebar log inspector to pick up
                    st.session_state.latest_sources = sources
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    
                    # Force a quick rerun to sync sidebar state components accurately
                    st.rerun()
                else:
                    error_msg = f"Inference execution fault: {response.json().get('detail')}"
                    st.error(error_msg)
            except Exception as e:
                st.error(f"Network node connection loss: {e}")
