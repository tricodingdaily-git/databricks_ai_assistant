"""Streamlit UI with two backends.

- HTTP mode (default locally): thin client for the FastAPI service; needs
  only ``streamlit`` + ``requests`` (see ``app/requirements.txt``).
- In-process mode (``LAKEHOUSE_DEMO_MODE=inprocess``): embeds the service
  layer in the Streamlit process for single-process hosting such as
  Streamlit Community Cloud; needs ``requirements-demo.txt``. Storage is
  ephemeral there: the SQLite catalog, FAISS index and model cache vanish
  on restart, so the public demo must ship a pre-baked synthetic index or
  rebuild from synthetic documents at startup. Never use client documents.
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path

# In-process mode imports the service layer from src/ without installing the
# full project (which would pull pyspark/databricks/dev dependencies).
_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import requests

EPHEMERAL_WARNING = (
    "Demo storage is ephemeral: indexed documents and chat history are lost "
    "when the app restarts. Use synthetic/sample documents only — never "
    "upload private or client files to this demo."
)


def _secret(name: str) -> str | None:
    value = os.getenv(name)
    if value:
        return value
    try:  # Streamlit Community Cloud secrets, when running under Streamlit.
        import streamlit as st

        return st.secrets.get(name)  # type: ignore[return-value]
    except Exception:  # noqa: BLE001 - secrets are optional outside Streamlit
        return None


def demo_mode() -> str:
    mode = (os.getenv("LAKEHOUSE_DEMO_MODE") or "").strip().casefold()
    if mode in {"inprocess", "in-process", "embedded"}:
        return "inprocess"
    return "http"


class HttpBackend:
    """FastAPI client backend; sends the API key when configured."""

    def __init__(self, api_url: str | None = None, api_key: str | None = None, session=None) -> None:
        self.api_url = (api_url or os.getenv("API_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.api_key = api_key if api_key is not None else _secret("API_KEY")
        self.session = session or requests

    @property
    def label(self) -> str:
        return f"API: {self.api_url}"

    def _headers(self) -> dict:
        return {"X-API-Key": self.api_key} if self.api_key else {}

    def chat(self, question: str, *, top_k: int, category: str | None) -> dict:
        response = self.session.post(
            f"{self.api_url}/chat",
            json={"question": question, "top_k": top_k, "category": category},
            headers=self._headers(), timeout=180)
        response.raise_for_status()
        return response.json()

    def search(self, query: str, *, top_k: int, category: str | None) -> list[dict]:
        response = self.session.post(
            f"{self.api_url}/search",
            json={"query": query, "top_k": top_k, "category": category},
            headers=self._headers(), timeout=180)
        response.raise_for_status()
        return response.json()["results"]

    def documents(self) -> list[dict]:
        response = self.session.get(
            f"{self.api_url}/documents", headers=self._headers(), timeout=30)
        response.raise_for_status()
        return response.json()["documents"]


class InProcessBackend:
    """Single-process backend embedding the service layer (demo hosting)."""

    label = "In-process demo backend (ephemeral storage)"

    def __init__(self, search_service=None, chat_service=None, documents=None) -> None:
        if search_service is None or chat_service is None or documents is None:
            # Imported lazily so HTTP mode and tests never pull the heavy stack.
            from api.main import DefaultChatService, DefaultSearchService
            from config.settings import settings
            from retrieval.catalog import LocalDocumentStore

            search_service = search_service or DefaultSearchService()
            chat_service = chat_service or DefaultChatService(search_service)
            documents = documents or LocalDocumentStore(
                settings.generated_dir / "documents.sqlite3")
        self.search_service = search_service
        self.chat_service = chat_service
        self.documents_store = documents

    @staticmethod
    def _payload(item) -> dict:
        return asdict(item) if is_dataclass(item) else dict(item)

    def chat(self, question: str, *, top_k: int, category: str | None) -> dict:
        result = self.chat_service.answer(question, top_k=top_k, category=category)
        return {"answer": result.answer,
                "references": [self._payload(item) for item in result.references]}

    def search(self, query: str, *, top_k: int, category: str | None) -> list[dict]:
        return [self._payload(item) for item in
                self.search_service.search(query, top_k=top_k, category=category)]

    def documents(self) -> list[dict]:
        from retrieval.catalog import document_summary

        return [document_summary(doc) for doc in self.documents_store.list_documents()]


def make_backend():
    return InProcessBackend() if demo_mode() == "inprocess" else HttpBackend()


def main() -> None:
    import streamlit as st

    backend = make_backend()
    st.set_page_config(page_title="Lakehouse Knowledge Assistant", page_icon="📚", layout="wide")
    st.title("Lakehouse Knowledge Assistant")
    st.caption("Ask questions grounded in your indexed PDF documents.")
    if demo_mode() == "inprocess":
        st.warning(EPHEMERAL_WARNING)

    with st.sidebar:
        st.subheader("Search settings")
        top_k = st.slider("References to retrieve", 1, 10, 5)
        category = st.text_input("Category filter", placeholder="All categories")
        st.caption(backend.label)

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
                payload = backend.chat(prompt, top_k=top_k, category=category or None)
                st.session_state.messages.append({"role": "assistant", "content": payload["answer"]})
                st.session_state.history.insert(0, prompt)
                with st.chat_message("assistant"):
                    st.markdown(payload["answer"])
                    for item in payload["references"]:
                        with st.expander(f"{item['source_name']} · {item.get('page_number') or 'page ?'} · relevance {item['score']:.3f}"):
                            st.write(item["text"])
                            st.caption(item["source_path"])
            except Exception as exc:  # noqa: BLE001 - surface any backend failure in UI/report
                st.error(f"Chat failed: {exc}")

    with search_tab:
        query = st.text_input("Search documents", key="search_query")
        if st.button("Search", type="primary", disabled=not query.strip()):
            try:
                results = backend.search(query, top_k=top_k, category=category or None)
                st.session_state.history.insert(0, query)
                if not results:
                    st.info("No matching indexed chunks found.")
                for item in results:
                    with st.expander(f"{item['source_name']} · relevance {item['score']:.3f}"):
                        st.write(item["text"])
                        st.caption(f"{item['source_path']} · page {item.get('page_number') or '?'}")
            except Exception as exc:  # noqa: BLE001 - surface any backend failure in UI/report
                st.error(f"Search failed: {exc}")

    with documents_tab:
        if st.button("Load documents"):
            try:
                st.dataframe(backend.documents(), use_container_width=True)
            except Exception as exc:  # noqa: BLE001 - surface any backend failure in UI/report
                st.error(f"Could not load documents: {exc}")

    with st.sidebar.expander("Recent searches"):
        if st.session_state.history:
            for query in st.session_state.history[:10]:
                st.write(f"• {query}")
        else:
            st.caption("Your searches will appear here.")


if __name__ == "__main__":
    main()
