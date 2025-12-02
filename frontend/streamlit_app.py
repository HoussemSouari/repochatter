"""Streamlit frontend for RepoChatter Pro."""

import os
import time
from typing import Any, Optional

import httpx
import streamlit as st

# Configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Page config
st.set_page_config(
    page_title="RepoChatter Pro",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# API client functions
def api_request(
    method: str,
    endpoint: str,
    data: Optional[dict] = None,
    params: Optional[dict] = None,
    timeout: float = 120.0,
) -> tuple[Optional[dict], Optional[str]]:
    """Make API request and return (response, error)."""
    try:
        with httpx.Client(timeout=timeout) as client:
            url = f"{API_URL}{endpoint}"
            if method == "GET":
                response = client.get(url, params=params)
            elif method == "POST":
                response = client.post(url, json=data)
            elif method == "DELETE":
                response = client.delete(url)
            else:
                return None, f"Unknown method: {method}"

            if response.status_code >= 400:
                error_detail = response.json().get("detail", response.text)
                return None, f"Error: {error_detail}"

            return response.json(), None

    except httpx.TimeoutException:
        return None, "Request timed out. Please try again."
    except httpx.ConnectError:
        return None, f"Could not connect to API at {API_URL}"
    except Exception as e:
        return None, f"Request failed: {str(e)}"


def get_repos() -> list[dict]:
    """Fetch list of repositories."""
    data, error = api_request("GET", "/repos")
    if error:
        st.error(error)
        return []
    return data.get("repos", [])


def ingest_repo(
    repo_url: str,
    ref: Optional[str] = None,
    include: Optional[list[str]] = None,
    exclude: Optional[list[str]] = None,
    max_files: Optional[int] = None,
    max_mb: Optional[int] = None,
) -> tuple[Optional[dict], Optional[str]]:
    """Ingest a repository."""
    payload = {"repo_url": repo_url}
    if ref:
        payload["ref"] = ref
    if include:
        payload["include"] = include
    if exclude:
        payload["exclude"] = exclude
    if max_files:
        payload["max_files"] = max_files
    if max_mb:
        payload["max_mb"] = max_mb

    return api_request("POST", "/repos/ingest", data=payload)


def delete_repo(repo_id: str) -> tuple[Optional[dict], Optional[str]]:
    """Delete a repository."""
    return api_request("DELETE", f"/repos/{repo_id}")


def chat_with_repo(
    repo_id: str,
    question: str,
    top_k: int = 8,
    use_mmr: bool = True,
) -> tuple[Optional[dict], Optional[str]]:
    """Chat with a repository."""
    return api_request(
        "POST",
        "/chat",
        data={
            "repo_id": repo_id,
            "question": question,
            "top_k": top_k,
            "use_mmr": use_mmr,
        },
    )


def get_repo_files(
    repo_id: str,
    path: str = "",
) -> tuple[Optional[dict], Optional[str]]:
    """Get repository files."""
    return api_request("GET", f"/repos/{repo_id}/files", params={"path": path})


def get_file_content(
    repo_id: str,
    path: str,
) -> tuple[Optional[dict], Optional[str]]:
    """Get file content."""
    return api_request("GET", f"/repos/{repo_id}/files/content", params={"path": path})


# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "selected_repo" not in st.session_state:
    st.session_state.selected_repo = None
if "current_path" not in st.session_state:
    st.session_state.current_path = ""


# Sidebar navigation
st.sidebar.title("💬 RepoChatter Pro")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "📚 Repositories", "💭 Chat", "📁 Files"],
    label_visibility="collapsed",
)

# API status check
try:
    data, error = api_request("GET", "/health", timeout=5.0)
    if error:
        st.sidebar.error(f"⚠️ API Offline")
    else:
        st.sidebar.success(f"✅ API Online (v{data.get('version', '?')})")
except Exception:
    st.sidebar.error("⚠️ API Offline")


# Page: Home / Ingest
if page == "🏠 Home":
    st.title("🏠 Ingest Repository")
    st.markdown(
        "Add a GitHub repository to chat with its code. "
        "The repository will be cloned, indexed, and prepared for semantic search."
    )

    with st.form("ingest_form"):
        col1, col2 = st.columns([3, 1])

        with col1:
            repo_url = st.text_input(
                "GitHub Repository URL",
                placeholder="https://github.com/owner/repo",
                help="Enter the full URL of a public GitHub repository",
            )

        with col2:
            ref = st.text_input(
                "Branch/Tag",
                placeholder="main",
                help="Leave empty for default branch",
            )

        # Advanced options
        with st.expander("⚙️ Advanced Options"):
            col1, col2 = st.columns(2)

            with col1:
                include_patterns = st.text_input(
                    "Include patterns (comma-separated)",
                    placeholder="*.py, *.md, *.js",
                    help="Only include files matching these patterns",
                )

                max_files = st.number_input(
                    "Max files",
                    min_value=10,
                    max_value=1000,
                    value=300,
                    help="Maximum number of files to process",
                )

            with col2:
                exclude_patterns = st.text_input(
                    "Exclude patterns (comma-separated)",
                    placeholder="tests/*, docs/*",
                    help="Exclude files matching these patterns",
                )

                max_mb = st.number_input(
                    "Max size (MB)",
                    min_value=1,
                    max_value=200,
                    value=50,
                    help="Maximum total size to process",
                )

        submitted = st.form_submit_button("🚀 Ingest Repository", use_container_width=True)

        if submitted and repo_url:
            with st.spinner("Ingesting repository... This may take a few minutes."):
                # Parse patterns
                include = None
                if include_patterns:
                    include = [p.strip() for p in include_patterns.split(",") if p.strip()]

                exclude = None
                if exclude_patterns:
                    exclude = [p.strip() for p in exclude_patterns.split(",") if p.strip()]

                result, error = ingest_repo(
                    repo_url=repo_url,
                    ref=ref if ref else None,
                    include=include,
                    exclude=exclude,
                    max_files=max_files,
                    max_mb=max_mb,
                )

            if error:
                st.error(error)
            elif result:
                if result.get("status") == "completed":
                    st.success(f"✅ Repository ingested successfully!")
                    stats = result.get("stats", {})
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Files Processed", stats.get("files_processed", 0))
                    col2.metric("Chunks Created", stats.get("chunks_created", 0))
                    col3.metric("Time", f"{stats.get('total_time_ms', 0) / 1000:.1f}s")

                    st.info(f"Repository ID: `{result.get('repo_id')}`")
                elif result.get("status") == "exists":
                    st.info("Repository already ingested!")
                    st.info(f"Repository ID: `{result.get('repo_id')}`")
                else:
                    st.warning(result.get("message", "Unknown status"))


# Page: Repositories
elif page == "📚 Repositories":
    st.title("📚 Ingested Repositories")

    repos = get_repos()

    if not repos:
        st.info("No repositories ingested yet. Go to Home to add one!")
    else:
        for repo in repos:
            with st.container():
                col1, col2, col3 = st.columns([3, 1, 1])

                with col1:
                    st.markdown(f"### 📦 {repo.get('repo_id', 'Unknown')}")
                    st.markdown(f"🔗 [{repo.get('repo_url', '')}]({repo.get('repo_url', '')})")
                    st.caption(f"Branch: `{repo.get('ref', 'default')}` | "
                               f"Files: {repo.get('files_processed', 0)} | "
                               f"Chunks: {repo.get('chunks_created', 0)}")

                with col2:
                    if st.button("💭 Chat", key=f"chat_{repo['repo_id']}"):
                        st.session_state.selected_repo = repo["repo_id"]
                        st.rerun()

                with col3:
                    if st.button("🗑️ Delete", key=f"del_{repo['repo_id']}"):
                        result, error = delete_repo(repo["repo_id"])
                        if error:
                            st.error(error)
                        else:
                            st.success("Deleted!")
                            st.rerun()

                st.divider()


# Page: Chat
elif page == "💭 Chat":
    st.title("💭 Chat with Code")

    repos = get_repos()
    repo_options = {r["repo_id"]: r["repo_id"] for r in repos}

    if not repos:
        st.info("No repositories available. Go to Home to ingest one!")
    else:
        # Repo selector
        col1, col2, col3 = st.columns([2, 1, 1])

        with col1:
            selected = st.selectbox(
                "Select Repository",
                options=list(repo_options.keys()),
                index=list(repo_options.keys()).index(st.session_state.selected_repo)
                if st.session_state.selected_repo in repo_options
                else 0,
            )
            st.session_state.selected_repo = selected

        with col2:
            top_k = st.slider("Results", min_value=1, max_value=15, value=8)

        with col3:
            use_mmr = st.checkbox("Use MMR", value=True, help="Maximal Marginal Relevance for diversity")

        st.divider()

        # Chat history display
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.chat_message("user").write(msg["content"])
            else:
                with st.chat_message("assistant"):
                    st.write(msg["content"])
                    if msg.get("sources"):
                        with st.expander(f"📚 Sources ({len(msg['sources'])})"):
                            for i, src in enumerate(msg["sources"], 1):
                                st.markdown(
                                    f"**[{i}]** `{src['path']}` "
                                    f"(lines {src.get('start_line', '?')}-{src.get('end_line', '?')}) "
                                    f"— {src.get('symbol', 'N/A')} "
                                    f"*score: {src.get('score', 0):.2f}*"
                                )
                    if msg.get("usage"):
                        usage = msg["usage"]
                        st.caption(
                            f"Provider: {usage.get('provider', '?')} | "
                            f"Latency: {usage.get('latency_ms', 0)}ms | "
                            f"Tokens: {usage.get('input_tokens', '?')} in / "
                            f"{usage.get('output_tokens', '?')} out"
                        )

        # Chat input
        if question := st.chat_input("Ask about the code...", key="chat_input"):
            # Add user message
            st.session_state.chat_history.append({"role": "user", "content": question})
            st.chat_message("user").write(question)

            # Get response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    result, error = chat_with_repo(
                        repo_id=selected,
                        question=question,
                        top_k=top_k,
                        use_mmr=use_mmr,
                    )

                if error:
                    st.error(error)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": f"Error: {error}",
                    })
                elif result:
                    answer = result.get("answer", "No answer generated.")
                    sources = result.get("sources", [])
                    usage = result.get("usage", {})

                    st.write(answer)

                    if sources:
                        with st.expander(f"📚 Sources ({len(sources)})"):
                            for i, src in enumerate(sources, 1):
                                st.markdown(
                                    f"**[{i}]** `{src['path']}` "
                                    f"(lines {src.get('start_line', '?')}-{src.get('end_line', '?')}) "
                                    f"— {src.get('symbol', 'N/A')} "
                                    f"*score: {src.get('score', 0):.2f}*"
                                )

                    st.caption(
                        f"Provider: {usage.get('provider', '?')} | "
                        f"Latency: {usage.get('latency_ms', 0)}ms | "
                        f"Tokens: {usage.get('input_tokens', '?')} in / "
                        f"{usage.get('output_tokens', '?')} out"
                    )

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "usage": usage,
                    })

        # Clear chat button
        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat"):
                st.session_state.chat_history = []
                st.rerun()


# Page: Files
elif page == "📁 Files":
    st.title("📁 File Browser")

    repos = get_repos()
    repo_options = {r["repo_id"]: r["repo_id"] for r in repos}

    if not repos:
        st.info("No repositories available. Go to Home to ingest one!")
    else:
        selected = st.selectbox(
            "Select Repository",
            options=list(repo_options.keys()),
            index=list(repo_options.keys()).index(st.session_state.selected_repo)
            if st.session_state.selected_repo in repo_options
            else 0,
        )

        st.divider()

        # Path navigation
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"**Path:** `/{st.session_state.current_path}`")
        with col2:
            if st.session_state.current_path and st.button("⬆️ Up"):
                parts = st.session_state.current_path.split("/")
                st.session_state.current_path = "/".join(parts[:-1])
                st.rerun()

        # Fetch files
        result, error = get_repo_files(selected, st.session_state.current_path)

        if error:
            st.error(error)
        elif result:
            files = result.get("files", [])

            if not files:
                st.info("No files in this directory.")
            else:
                # Display directories first, then files
                dirs = [f for f in files if f["type"] == "directory"]
                file_list = [f for f in files if f["type"] == "file"]

                for d in dirs:
                    col1, col2 = st.columns([4, 1])
                    with col1:
                        if st.button(f"📁 {d['name']}", key=f"dir_{d['path']}"):
                            st.session_state.current_path = d["path"]
                            st.rerun()

                for f in file_list:
                    col1, col2 = st.columns([4, 1])
                    with col1:
                        st.markdown(f"📄 {f['name']} ({f.get('size', 0)} bytes)")
                    with col2:
                        if st.button("View", key=f"view_{f['path']}"):
                            content_result, content_error = get_file_content(selected, f["path"])
                            if content_error:
                                st.error(content_error)
                            elif content_result:
                                st.code(content_result.get("content", ""), language=None)


# Footer
st.sidebar.markdown("---")
st.sidebar.caption("Built with ❤️ using FastAPI + Streamlit")
st.sidebar.caption("[View Docs](/docs)")
