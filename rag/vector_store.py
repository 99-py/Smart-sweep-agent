import json
import os
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from model.factory import get_embedding_model
from utils.config_handler import chroma_conf
from utils.file_handler import txt_loader, pdf_loader, listdir_with_allowed_type, get_file_md5_hex
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


class VectorStoreService:
    def __init__(self):
        persist_dir = chroma_conf["persist_directory"]
        if not os.path.isabs(persist_dir):
            persist_dir = get_abs_path(persist_dir)

        self.persist_directory = persist_dir
        self._empty_warned = False
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            embedding_function=get_embedding_model(),
            persist_directory=persist_dir,
        )
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],
            chunk_overlap=chroma_conf["chunk_overlap"],
            separators=chroma_conf["separators"],
            length_function=len,
        )

    def get_retriever(self):
        retriever_k = chroma_conf.get("retriever_k", chroma_conf["k"])
        return self.vector_store.as_retriever(
            search_kwargs={"k": retriever_k}
        )

    def get_all_documents(self) -> list[Document]:
        """读取向量库中全部切片文档，用于构建本地 BM25 稀疏检索索引。"""
        try:
            raw = self.vector_store.get(include=["documents", "metadatas"])
        except Exception as e:
            logger.warning(f"[vector_store] 读取全部切片失败: {e}")
            return []

        raw_docs = (raw or {}).get("documents") or []
        raw_metadatas = (raw or {}).get("metadatas") or []

        documents: list[Document] = []
        for idx, content in enumerate(raw_docs):
            if not content:
                continue
            metadata = raw_metadatas[idx] if idx < len(raw_metadatas) and raw_metadatas[idx] else {}
            documents.append(Document(page_content=content, metadata=dict(metadata)))

        if not documents:
            if not self._empty_warned:
                logger.warning("[vector_store] 当前向量知识库为空，请先运行 python -m rag.vector_store 构建知识库")
                self._empty_warned = True
        else:
            self._empty_warned = False

        return documents

    def delete_file_documents(self, source_name: str, abs_path: str | None = None) -> int:
        """按 source 文件名（兼容旧版绝对路径）清理对应文档的全部历史切片。"""
        targets = [source_name]
        if abs_path and abs_path != source_name:
            targets.append(abs_path)

        ids_to_delete: list[str] = []
        seen: set[str] = set()
        for target in targets:
            try:
                existing = self.vector_store.get(where={"source": target})
            except Exception as e:
                logger.warning(f"[vector_store] 查询待删除切片失败 source={target}: {e}")
                continue
            for doc_id in (existing or {}).get("ids") or []:
                if doc_id not in seen:
                    seen.add(doc_id)
                    ids_to_delete.append(doc_id)

        if not ids_to_delete:
            return 0

        self.vector_store.delete(ids=ids_to_delete)
        logger.info(f"[vector_store] 已清理文件 {source_name} 的 {len(ids_to_delete)} 条旧切片")
        return len(ids_to_delete)

    def _load_manifest(self, manifest_path: str) -> tuple[dict[str, str], set[str]]:
        if not os.path.exists(manifest_path):
            return {}, set()

        with open(manifest_path, "r", encoding="utf-8") as f:
            content = f.read().strip()

        if not content:
            return {}, set()

        try:
            data = json.loads(content)
            if isinstance(data, dict) and isinstance(data.get("files"), dict):
                return {str(k): str(v) for k, v in data["files"].items()}, set()
        except json.JSONDecodeError:
            pass

        # 兼容旧版按行存储纯 MD5 的 md5.text 格式
        legacy_md5s = {line.strip() for line in content.splitlines() if line.strip()}
        return {}, legacy_md5s

    def _save_manifest(self, manifest_path: str, files_map: dict[str, str]):
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump({"files": dict(sorted(files_map.items()))}, f, ensure_ascii=False, indent=2)

    def load_documents(self):
        # 从数据文件夹读取文档并增量同步到向量库：支持新增、修改重入库、删除清理与旧版 MD5 兼容迁移
        manifest_path = get_abs_path(chroma_conf["md5_hex_store"])
        data_dir = get_abs_path(chroma_conf["data_path"])

        manifest, legacy_md5s = self._load_manifest(manifest_path)

        def get_file_documents(read_path: str):
            if read_path.endswith(".txt") or read_path.endswith("txt"):
                return txt_loader(read_path)
            if read_path.endswith(".pdf") or read_path.endswith("pdf"):
                return pdf_loader(read_path)
            return []

        allowed_files_path = listdir_with_allowed_type(
            data_dir,
            tuple(chroma_conf["allow_knowledge_file_type"]),
        )
        current_sources = {os.path.basename(path): path for path in allowed_files_path}

        added = 0
        updated = 0
        removed = 0
        migrated = 0
        manifest_dirty = False

        # 清理已从 data/ 目录删除的文件的残留切片
        for old_source in sorted(set(manifest.keys()) - set(current_sources.keys())):
            old_abs_path = os.path.join(data_dir, old_source)
            try:
                self.delete_file_documents(old_source, old_abs_path)
                manifest.pop(old_source, None)
                removed += 1
                manifest_dirty = True
            except Exception as e:
                logger.error(f"[load_documents]清理已删除文件{old_source}切片失败: {e}", exc_info=True)

        for source_name, path in sorted(current_sources.items()):
            md5_hex = get_file_md5_hex(path)
            if not md5_hex:
                logger.error(f"[load_documents]文件{path}无法计算MD5，跳过")
                continue

            if manifest.get(source_name) == md5_hex:
                logger.info(f"[load_documents]文件{source_name}未变化, 跳过")
                continue

            # 平滑迁移旧版纯文本 MD5 清单，避免重复计算已有文件向量
            if source_name not in manifest and md5_hex in legacy_md5s:
                manifest[source_name] = md5_hex
                migrated += 1
                manifest_dirty = True
                logger.info(f"[load_documents]文件{source_name}命中旧版MD5记录，已迁入JSON清单")
                continue

            is_update = source_name in manifest
            try:
                documents: list[Document] = get_file_documents(path)
                if not documents:
                    logger.warning(f"[load_documents]文件{path}没有有效文本内容, 跳过")
                    continue

                split_document: list[Document] = self.spliter.split_documents(documents)
                if not split_document:
                    logger.warning(f"[load_documents]文件{path}没有有效文本内容, 跳过")
                    continue

                if is_update:
                    self.delete_file_documents(source_name, path)

                chunk_ids: list[str] = []
                for idx, doc in enumerate(split_document):
                    metadata = dict(doc.metadata or {})
                    metadata["source"] = source_name
                    metadata["file_md5"] = md5_hex
                    metadata["chunk_index"] = idx
                    doc.metadata = metadata
                    chunk_ids.append(f"{source_name}:{md5_hex[:12]}:{idx}")

                self.vector_store.add_documents(split_document, ids=chunk_ids)
                manifest[source_name] = md5_hex
                manifest_dirty = True
                if is_update:
                    updated += 1
                    logger.info(f"[load_documents]文件{source_name}已更新并重新写入向量库({len(split_document)}条切片)")
                else:
                    added += 1
                    logger.info(f"[load_documents]文件{source_name}已添加到向量库({len(split_document)}条切片)")
            except Exception as e:
                # exc_info=True表示记录详细报错堆栈, False仅记录报错信息本身
                logger.error(f"[load_documents]文件{path}添加到向量库失败, 错误信息: {str(e)}", exc_info=True)
                continue

        if manifest_dirty or (legacy_md5s and not manifest):
            self._save_manifest(manifest_path, manifest)

        logger.info(
            f"[load_documents]同步完成: 新增={added}, 更新={updated}, 清理={removed}, 迁移={migrated}"
        )


if __name__ == '__main__':
    vs = VectorStoreService()
    vs.load_documents()
    retriever = vs.get_retriever()
    res = retriever.invoke("迷路")
    for r in res:
        print(r.page_content)