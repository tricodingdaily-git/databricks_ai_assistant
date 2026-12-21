"""Streamlit UI with two backends.

- HTTP mode (default locally): thin client for the FastAPI service; needs
  only ``streamlit`` + ``requests`` (see ``app/requirements.txt``).
- In-process mode (``LAKEHOUSE_DEMO_MODE=inprocess``): embeds the service
  layer in the Streamlit process; needs ``requirements-demo.txt``.
- Public demo mode (``LAKEHOUSE_DEMO_MODE=public``, entrypoint
  ``demo/streamlit_app.py``): preloaded synthetic PDFs only, extractive
  cited answers, no LLM key, no uploads, per-session question cap. This
  is the Streamlit Community Cloud shape; see docs/streamlit_demo.md.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path

# In-process mode imports the service layer from src/ without installing the
# full project (which would pull pyspark/databricks/dev dependencies).
_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import requests

PUBLIC_DEMO_BANNER = (
    "Public demo with synthetic documents only — Acme Widgets is fictional "
    "and every policy shown is invented. Uploads are disabled; never enter "
    "private or client information. Answers quote the synthetic PDFs with "
    "citations; no LLM key is used."
)
DEMO_MAX_QUESTIONS_PER_SESSION = 20
DEMO_MAX_QUESTION_CHARS = 500
DEMO_CONTACT_URL_DEFAULT = "https://github.com/tricodingdaily-git/databricks_ai_assistant"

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
    if mode in {"public", "public-demo", "demo"}:
        return "public"
    return "http"


def demo_request_allowed(timestamps, *, now=None,
                         limit=DEMO_MAX_QUESTIONS_PER_SESSION,
                         window_seconds=3600) -> bool:
    """Per-session sliding-window cap for the public demo."""
    now = time.time() if now is None else now
    recent = [t for t in timestamps if t > now - window_seconds]
    return len(recent) < limit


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


class PublicDemoBackend:
    """Synthetic-only demo backend; extractive answers, no LLM key."""

    label = "Public synthetic demo (no uploads, no LLM key)"

    def __init__(self, service=None) -> None:
        if service is None:
            from demo.service import DeterministicHashingEmbedder, build_demo_service

            # DEMO_EMBEDDER=hashing is an offline smoke/CI switch only; the
            # deployed demo uses Sentence Transformers MiniLM.
            embedder = (DeterministicHashingEmbedder()
                        if os.getenv("DEMO_EMBEDDER") == "hashing" else None)
            service = build_demo_service(embedder)
        self.service = service

    @staticmethod
    def _payload(item) -> dict:
        return asdict(item) if is_dataclass(item) else dict(item)

    def chat(self, question: str, *, top_k: int, category: str | None) -> dict:
        result = self.service.answer(question, top_k=top_k, category=category)
        return {"answer": result.answer,
                "references": [self._payload(item) for item in result.references]}

    def search(self, query: str, *, top_k: int, category: str | None) -> list[dict]:
        return [self._payload(item) for item in
                self.service.search(query, top_k=top_k, category=category)]

    def documents(self) -> list[dict]:
        return self.service.documents()


def make_backend():
    mode = demo_mode()
    if mode == "public":
        return PublicDemoBackend()
    return InProcessBackend() if mode == "inprocess" else HttpBackend()


def _cached_public_backend():
    import streamlit as st

    @st.cache_resource(show_spinner="Building synthetic demo index…")
    def _build():
        return PublicDemoBackend()

    return _build()


def main() -> None:
    import streamlit as st

    mode = demo_mode()
    backend = _cached_public_backend() if mode == "public" else make_backend()
    st.set_page_config(page_title="Lakehouse Knowledge Assistant", page_icon="📚", layout="wide")
    st.title("Lakehouse Knowledge Assistant")
    st.caption("Ask questions grounded in your indexed PDF documents.")
    if mode == "public":
        st.info(PUBLIC_DEMO_BANNER)
    elif mode == "inprocess":
        st.warning(EPHEMERAL_WARNING)

    with st.sidebar:
        st.subheader("Search settings")
        top_k = st.slider("References to retrieve", 1, 5 if mode == "public" else 10,
                          3 if mode == "public" else 5)
        if mode == "public":
            choice = st.selectbox("Category filter",
                                  ["All categories", "HR", "IT", "Finance"])
            category = None if choice == "All categories" else choice
        else:
            category = st.text_input("Category filter",
                                     placeholder="All categories") or None
        st.caption(backend.label)
        if mode == "public":
            contact_url = os.getenv("DEMO_CONTACT_URL", DEMO_CONTACT_URL_DEFAULT)
            st.link_button("Build this for your documents →", contact_url)
            st.caption("Databricks + PySpark + RAG by TricodingDaily. "
                       "Client version runs in your own Databricks workspace.")

    if "history" not in st.session_state:
        st.session_state.history = []
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "demo_timestamps" not in st.session_state:
        st.session_state.demo_timestamps = []

    def allow_request() -> bool:
        if mode != "public":
            return True
        if not demo_request_allowed(st.session_state.demo_timestamps):
            st.error("Demo session limit reached (20 questions/hour). "
                     "Please come back later or use the contact link.")
            return False
        st.session_state.demo_timestamps.append(time.time())
        return True

    chat_tab, search_tab, documents_tab = st.tabs(["Chat", "Search", "Documents"])

    with chat_tab:
        prompt = None
        if mode == "public":
            from demo.synthetic import SAMPLE_QUESTIONS

            st.caption("Try a sample question:")
            columns = st.columns(2)
            for index, question in enumerate(SAMPLE_QUESTIONS):
                if columns[index % 2].button(question, key=f"sample-{index}"):
                    prompt = question
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        typed = st.chat_input("Ask about your documents",
                              max_chars=DEMO_MAX_QUESTION_CHARS if mode == "public" else None)
        prompt = prompt or typed
        if prompt and allow_request():
            st.session_state.messages.append({"role": "user", "content": prompt})
            try:
                payload = backend.chat(prompt, top_k=top_k, category=category)
                st.session_state.messages.append(
                    {"role": "assistant", "content": payload["answer"]})
                st.session_state.history.insert(0, prompt)
                with st.chat_message("assistant"):
                    st.markdown(payload["answer"])
                    for item in payload["references"]:
                        with st.expander(
                                f"{item['source_name']} · page {item.get('page_number') or '?'}"
                                f" · relevance {item['score']:.3f}"):
                            st.write(item["text"])
                            st.caption(item["source_path"])
            except Exception as exc:  # noqa: BLE001 - surface backend failure in UI
                st.error(f"Chat failed: {exc}")

    with search_tab:
        query = st.text_input("Search documents", key="search_query",
                              max_chars=DEMO_MAX_QUESTION_CHARS if mode == "public" else None)
        search_clicked = st.button("Search", type="primary",
                                   disabled=not query.strip())
        if search_clicked and allow_request():
            try:
                results = backend.search(query, top_k=top_k, category=category)
                st.session_state.history.insert(0, query)
                if not results:
                    st.info("No matching indexed chunks found.")
                for item in results:
                    with st.expander(
                            f"{item['source_name']} · relevance {item['score']:.3f}"):
                        st.write(item["text"])
                        st.caption(f"{item['source_path']} · page "
                                   f"{item.get('page_number') or '?'}")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Search failed: {exc}")

    with documents_tab:
        if mode == "public":
            st.caption("Preloaded synthetic PDFs. Uploads are disabled in the public demo.")
            st.dataframe(backend.documents(), width="stretch")
        elif st.button("Load documents"):
            try:
                st.dataframe(backend.documents(), width="stretch")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not load documents: {exc}")

    with st.sidebar.expander("Recent searches"):
        if st.session_state.history:
            for query in st.session_state.history[:10]:
                st.write(f"• {query}")
        else:
            st.caption("Your searches will appear here.")


if __name__ == "__main__":
    main()
