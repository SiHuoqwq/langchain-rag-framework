"""Streamlit entry point for the local LangChain RAG knowledge base."""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.runtime import (
    AppRuntime,
    ask_runtime,
    get_app_runtime,
    ingest_uploaded_file,
)
from app.ui_helpers import (
    format_source_title,
    get_source_preview,
    safe_error_message,
)
from rag.chains import RagResult
from rag.services import IngestionResult, IngestionStatus


PAGE_TITLE = "LangChain RAG Knowledge Base"


def main() -> None:
    """Render the single-page ingestion and stateless RAG experience."""

    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _apply_theme()
    _initialize_session_state()
    _render_hero()

    try:
        runtime = get_app_runtime()
    except Exception as exc:
        st.session_state.runtime_status = "failed"
        st.error(safe_error_message(exc))
        st.info("请检查项目根目录的 .env 配置，然后重新加载页面。")
        return

    st.session_state.runtime_status = "ready"
    _render_sidebar(runtime)
    _render_pipeline_rail()

    ingestion_tab, query_tab = st.tabs(["导入知识", "知识问答"])
    with ingestion_tab:
        _render_ingestion_panel(runtime)
    with query_tab:
        _render_query_panel(runtime)


def _initialize_session_state() -> None:
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("last_ingestion_results", [])
    st.session_state.setdefault("runtime_status", "initializing")


def _render_hero() -> None:
    st.markdown(
        """
        <section class="rag-hero">
          <div class="rag-eyebrow">LOCAL KNOWLEDGE WORKBENCH</div>
          <h1>LangChain RAG Knowledge Base</h1>
          <p>基于 LangChain、DeepSeek、BGE 和 Chroma 的本地知识库。</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _render_pipeline_rail() -> None:
    st.markdown(
        """
        <div class="pipeline-rail" aria-label="RAG document pipeline">
          <span>加载</span><i></i><span>清洗</span><i></i><span>切分</span>
          <i></i><span>校验</span><i></i><span>入库</span><i></i><span>检索</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(runtime: AppRuntime) -> None:
    settings = runtime.settings
    with st.sidebar:
        st.subheader("运行配置")
        st.caption("当前资源已缓存，页面重跑不会重复加载模型。")
        _sidebar_value("DeepSeek", settings.deepseek_model)
        _sidebar_value("Embedding", settings.embedding_model_name)
        _sidebar_value("Collection", settings.chroma_collection_name)
        _sidebar_value("Chunk", str(settings.text_splitter_chunk_size))
        _sidebar_value("Overlap", str(settings.text_splitter_chunk_overlap))
        _sidebar_value("Search", settings.retriever_search_type)
        _sidebar_value("Top-K", str(settings.retriever_top_k))
        st.divider()
        st.caption(f"Runtime：{st.session_state.runtime_status}")
        if st.button("清空页面对话", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
        st.caption("该操作不会删除 Chroma 知识库。")


def _sidebar_value(label: str, value: str) -> None:
    left, right = st.columns([1, 1.6])
    left.caption(label)
    right.code(value, language=None)


def _render_ingestion_panel(runtime: AppRuntime) -> None:
    st.subheader("导入知识文档")
    st.write("选择文件后点击导入；选择文件本身不会启动 Embedding。")
    st.caption(
        "支持 PDF、TXT、Markdown。"
        f"单文件最大 {runtime.settings.max_upload_size_mb} MB。"
        "同名文件会被视为同一知识文档的新版本。"
    )
    uploaded_files = st.file_uploader(
        "选择知识文件",
        type=["pdf", "txt", "md", "markdown"],
        accept_multiple_files=True,
        help="文件将先以内部安全名称保存，再进入文档处理流水线。",
    )

    if st.button(
        "导入知识库",
        type="primary",
        use_container_width=False,
        disabled=not uploaded_files,
    ):
        outcomes: list[dict[str, Any]] = []
        for uploaded_file in uploaded_files or []:
            display_name = str(getattr(uploaded_file, "name", None) or "未命名文件")
            try:
                with st.spinner(f"正在处理 {display_name}…"):
                    outcome = ingest_uploaded_file(runtime, uploaded_file)
                outcomes.append(
                    {
                        "filename": outcome.upload.original_filename,
                        "result": outcome.result,
                        "error": None,
                    }
                )
            except Exception as exc:
                outcomes.append(
                    {
                        "filename": display_name,
                        "result": None,
                        "error": safe_error_message(exc),
                    }
                )
        st.session_state.last_ingestion_results = outcomes

    outcomes = st.session_state.last_ingestion_results
    if not outcomes:
        st.info("尚未导入文档。选择文件并点击“导入知识库”开始。")
        return
    st.markdown("#### 最近一次导入结果")
    for outcome in outcomes:
        _render_ingestion_outcome(outcome)


def _render_ingestion_outcome(outcome: dict[str, Any]) -> None:
    filename = str(outcome.get("filename") or "未命名文件")
    error = outcome.get("error")
    result = outcome.get("result")
    with st.container(border=True):
        st.write(filename)
        if error is not None:
            st.error(str(error))
            return
        if not isinstance(result, IngestionResult):
            st.error("导入结果格式无效。")
            return

        if result.status == IngestionStatus.SUCCESS.value:
            st.success(f"成功写入 {result.written_count} 个 Chunk。")
        elif result.status == IngestionStatus.PARTIAL_SUCCESS.value:
            st.warning(
                f"写入 {result.written_count} 个 Chunk，"
                f"拒绝 {len(result.rejected_documents)} 个页面或文档片段。"
            )
        elif result.status == IngestionStatus.REJECTED.value:
            st.warning("没有有效内容进入知识库，已有版本未被覆盖。")
        else:
            st.error("该文件导入失败，其他文件不受影响。")

        st.caption(f"status：{result.status}")
        st.caption(f"document_key：{result.document_key}")
        columns = st.columns(5)
        columns[0].metric("加载", result.loaded_document_count)
        columns[1].metric("接受", result.accepted_document_count)
        columns[2].metric("Chunk", result.chunk_count)
        columns[3].metric("写入", result.written_count)
        columns[4].metric("清理旧块", result.stale_deleted_count)
        if result.rejected_documents:
            with st.expander("查看拒绝原因", expanded=False):
                for index, rejected in enumerate(result.rejected_documents, start=1):
                    reasons = "；".join(rejected.reasons) or "未提供原因"
                    st.write(f"{index}. {reasons}")


def _render_query_panel(runtime: AppRuntime) -> None:
    st.subheader("向知识库提问")
    st.caption("页面记录仅用于展示，不会作为对话历史传入 RAG Chain。")
    for entry in st.session_state.chat_history:
        with st.chat_message(entry["role"]):
            if entry["role"] == "user":
                st.write(entry["content"])
            elif entry.get("result") is not None:
                _render_rag_result(entry["result"])
            else:
                st.error(entry.get("error") or "问答失败。")

    question = st.chat_input("输入一个需要知识库回答的问题")
    if question is None:
        if not st.session_state.chat_history:
            st.info("导入资料后，可以在这里提出一个可由资料回答的问题。")
        return
    if not question.strip():
        st.warning("问题不能为空。")
        return

    st.session_state.chat_history.append(
        {"role": "user", "content": question}
    )
    try:
        with st.spinner("正在检索并生成回答…"):
            result = ask_runtime(runtime, question)
        st.session_state.chat_history.append(
            {"role": "assistant", "result": result, "error": None}
        )
    except Exception as exc:
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "result": None,
                "error": safe_error_message(exc),
            }
        )
    st.rerun()


def _render_rag_result(result: RagResult) -> None:
    if result.refused_due_to_no_context:
        st.warning(result.answer)
    else:
        st.markdown(result.answer)
    if not result.sources:
        return

    st.markdown("##### 实际使用的来源")
    for source in result.sources:
        with st.expander(format_source_title(source), expanded=False):
            details = [f"来源编号：{source.source_id}"]
            if source.document_key:
                details.append(f"document_key：{source.document_key}")
            if source.page is not None:
                details.append(f"页码：{source.page + 1}")
            if source.chunk_index is not None:
                details.append(f"chunk_index：{source.chunk_index}")
            if source.start_index is not None:
                details.append(f"start_index：{source.start_index}")
            if source.score is not None:
                details.append(f"score：{source.score:.4f}")
            st.caption(" · ".join(details))
            preview = get_source_preview(result, source.source_id, max_chars=500)
            if preview:
                st.markdown("**来源内容预览（最多 500 字符）**")
                st.write(preview)


def _apply_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
          --rag-ink: #132238;
          --rag-paper: #F7F9FC;
          --rag-blue: #1F6FEB;
          --rag-green: #2A9D8F;
          --rag-amber: #E9A23B;
          --rag-slate: #64748B;
        }
        .stApp {
          background:
            linear-gradient(180deg, rgba(31,111,235,.055), transparent 17rem),
            var(--rag-paper);
          color: var(--rag-ink);
          font-family: "Segoe UI Variable Text", "Microsoft YaHei UI", sans-serif;
        }
        .block-container { max-width: 1120px; padding-top: 2rem; }
        .rag-hero { padding: 1.1rem 0 1.5rem; }
        .rag-eyebrow {
          color: var(--rag-blue); font: 650 .72rem/1.2 "Cascadia Mono", monospace;
          letter-spacing: .16em; margin-bottom: .55rem;
        }
        .rag-hero h1 {
          color: var(--rag-ink); font-family: "Segoe UI Variable Display", "Microsoft YaHei UI", sans-serif;
          font-size: clamp(2.2rem, 6vw, 4.4rem); line-height: .98;
          letter-spacing: -.055em; margin: 0; max-width: 900px;
        }
        .rag-hero p { color: var(--rag-slate); font-size: 1.02rem; margin: .8rem 0 0; }
        .pipeline-rail {
          display: flex; align-items: center; gap: .65rem; margin: .25rem 0 1.35rem;
          color: var(--rag-ink); font: 600 .76rem/1 "Cascadia Mono", monospace;
          overflow-x: auto; padding: .75rem 0;
        }
        .pipeline-rail span { white-space: nowrap; }
        .pipeline-rail i { min-width: 22px; height: 2px; flex: 1; background: var(--rag-green); opacity: .65; }
        div[data-testid="stMetric"] {
          background: white; border: 1px solid #DDE5EF; border-radius: .6rem; padding: .65rem .8rem;
        }
        div[data-testid="stExpander"] { border-color: #D8E2EE; background: rgba(255,255,255,.72); }
        .stButton > button:focus-visible, input:focus-visible, textarea:focus-visible {
          outline: 3px solid rgba(31,111,235,.32) !important; outline-offset: 2px;
        }
        @media (max-width: 720px) {
          .block-container { padding-top: 1rem; }
          .rag-hero h1 { letter-spacing: -.035em; }
          .pipeline-rail { gap: .45rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
