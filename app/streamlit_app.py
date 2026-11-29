from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Lakehouse Knowledge Assistant", page_icon="📚", layout="wide")
st.title("Lakehouse Knowledge Assistant")
st.caption("Ask questions grounded in your indexed PDF documents.")

with st.sidebar:
    st.subheader("Search settings")
    top_k = st.slider("References to retrieve", 1, 10, 5)
    category = st.text_input("Category filter", placeholder="All categories")
    st.caption(f"API: {API_URL}")

if "history" not in st.session_state:
    st.session_state.history = []
if "messages" not in st.session_state:
    st.session_state.messages = []

chat_tab, search_tab, documents_tab = st.tabs(["Chat", "Search", "Documents"])

with chat_tab:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    prompt = st.chat_input("Ask about your documents")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        try:
            response = requests.post(f"{API_URL}/chat", json={
                "question": prompt, "top_k": top_k, "category": category or None,
            }, timeout=180)
            response.raise_for_status()
            payload = response.json()
            st.session_state.messages.append({"role": "assistant", "content": payload["answer"]})
            st.session_state.history.insert(0, prompt)
            with st.chat_message("assistant"):
                st.markdown(payload["answer"])
                for item in payload["references"]:
                    with st.expander(f"{item['source_name']} · {item.get('page_number') or 'page ?'} · {item['score']:.3f}"):
                        st.write(item["text"])
                        st.caption(item["source_path"])
        except requests.RequestException as exc:
            st.error(f"Could not reach the API: {exc}")

with search_tab:
    query = st.text_input("Search documents", key="search_query")
    if st.button("Search", type="primary", disabled=not query.strip()):
        try:
            response = requests.post(f"{API_URL}/search", json={
                "query": query, "top_k": top_k, "category": category or None,
            }, timeout=180)
            response.raise_for_status()
            results = response.json()["results"]
            st.session_state.history.insert(0, query)
            if not results:
                st.info("No matching indexed chunks found.")
            for item in results:
                with st.expander(f"{item['source_name']} · score {item['score']:.3f}"):
                    st.write(item["text"])
                    st.caption(f"{item['source_path']} · page {item.get('page_number') or '?'}")
        except requests.RequestException as exc:
            st.error(f"Could not reach the API: {exc}")

with documents_tab:
    if st.button("Load documents"):
        try:
            response = requests.get(f"{API_URL}/documents", timeout=30)
            response.raise_for_status()
            docs = response.json()["documents"]
            st.dataframe(docs, use_container_width=True)
        except requests.RequestException as exc:
            st.error(f"Could not reach the API: {exc}")

with st.sidebar.expander("Recent searches"):
    if st.session_state.history:
        for query in st.session_state.history[:10]:
            st.write(f"• {query}")
    else:
        st.caption("Your searches will appear here.")
