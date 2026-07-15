"""
数据处理主脚本: 文本清洗 → 分块 → 向量化 → 构造特征表
输入: data/raw/{category}/*.txt
输出: data/processed/features.csv (ML分析用特征表)
      data/vector_db/ (FAISS索引)
用法: python scripts/process_data.py
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from loguru import logger

warnings.filterwarnings("ignore")

# === 路径 ===
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
VECTOR_DB = PROJECT_ROOT / "data" / "vector_db"
REPORTS = PROJECT_ROOT / "output" / "reports"

os.makedirs(DATA_PROCESSED, exist_ok=True)
os.makedirs(VECTOR_DB, exist_ok=True)
os.makedirs(REPORTS, exist_ok=True)

# === 配置 ===
CHUNK_SIZE = 400
CHUNK_OVERLAP = 80
MIN_CHUNK_LENGTH = 50  # 太短的chunk丢弃

# 日志
logger.add(REPORTS / "processing.log", rotation="10 MB", level="INFO")


# ============================================================
# Step 1: 文本读取与清洗
# ============================================================
def read_all_documents(raw_dir: Path) -> dict:
    """
    遍历 data/raw/{category}/ 下所有 .txt 文件
    返回 {category: [(filename, text), ...]}
    """
    logger.info("=" * 60)
    logger.info("Step 1: 读取原始文档")
    logger.info("=" * 60)

    all_docs = {}
    total_files = 0
    total_chars = 0

    for cat_dir in sorted(raw_dir.iterdir()):
        if not cat_dir.is_dir():
            continue
        category = cat_dir.name
        docs = []

        for txt_file in sorted(cat_dir.glob("*.txt")):
            try:
                # 尝试多种编码
                for encoding in ["utf-8", "gbk", "gb2312", "utf-8-sig"]:
                    try:
                        with open(txt_file, "r", encoding=encoding) as f:
                            text = f.read()
                        break
                    except UnicodeDecodeError:
                        continue
                else:
                    logger.warning(f"无法解码: {txt_file}")
                    continue

                if len(text.strip()) < MIN_CHUNK_LENGTH:
                    continue

                docs.append((txt_file.stem, text))
                total_chars += len(text)
            except Exception as e:
                logger.error(f"读取失败 {txt_file}: {e}")

        all_docs[category] = docs
        total_files += len(docs)
        logger.info(f"  {category}: {len(docs)} 篇文档, {sum(len(t) for _, t in docs):,} 字符")

    logger.info(f"  总计: {total_files} 篇, {total_chars:,} 字符")
    return all_docs


def clean_text(text: str) -> str:
    """文本清洗"""
    import re
    # 去除多余空白
    text = re.sub(r'\s+', ' ', text)
    # 去除特殊控制字符（保留中文标点）
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    # 合并连续空行
    text = re.sub(r'\n\s*\n', '\n\n', text)
    return text.strip()


# ============================================================
# Step 2: 文本分块
# ============================================================
def split_text_into_chunks(text: str, chunk_size: int = CHUNK_SIZE,
                           overlap: int = CHUNK_OVERLAP) -> list:
    """
    递归语义分块
    优先按段落(\n\n)分, 再按句号分, 保证每块不超过chunk_size
    """
    text = clean_text(text)

    # 先按段落分
    paragraphs = text.split('\n\n')

    chunks = []
    current_chunk = ""
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current_chunk) + len(para) <= chunk_size:
            current_chunk += para + '\n'
        else:
            if len(current_chunk) >= MIN_CHUNK_LENGTH:
                chunks.append(current_chunk.strip())

            # 如果段落本身超过chunk_size, 需要再分
            if len(para) > chunk_size:
                sub_chunks = _split_long_paragraph(para, chunk_size, overlap)
                chunks.extend(sub_chunks)
                current_chunk = ""
            else:
                current_chunk = para + '\n'

    # 最后一个chunk
    if len(current_chunk.strip()) >= MIN_CHUNK_LENGTH:
        chunks.append(current_chunk.strip())

    # 创建带overlap的chunks
    if overlap > 0 and len(chunks) > 1:
        overlapped = []
        for i, chunk in enumerate(chunks):
            if i > 0:
                # 从前一个chunk末尾取overlap个字符
                prev_end = chunks[i-1][-overlap:] if len(chunks[i-1]) > overlap else chunks[i-1]
                chunk = prev_end + '\n...\n' + chunk
            overlapped.append(chunk)
        chunks = overlapped

    return chunks


def _split_long_paragraph(para: str, max_len: int, overlap: int) -> list:
    """把超长段落按句子切分"""
    import re
    sentences = re.split(r'(?<=[。！？.!?])', para)
    chunks = []
    current = ""
    for sent in sentences:
        if len(current) + len(sent) <= max_len:
            current += sent
        else:
            if len(current) >= MIN_CHUNK_LENGTH:
                chunks.append(current.strip())
            # 如果单句就超长, 按字符截断
            if len(sent) > max_len:
                for i in range(0, len(sent), max_len - overlap):
                    sub = sent[i:i + max_len]
                    if len(sub) >= MIN_CHUNK_LENGTH:
                        chunks.append(sub.strip())
                current = ""
            else:
                current = sent
    if len(current.strip()) >= MIN_CHUNK_LENGTH:
        chunks.append(current.strip())
    return chunks


# ============================================================
# Step 3: BGE 向量化 + FAISS 索引
# ============================================================
def embed_chunks(chunks_data: list) -> tuple:
    """
    用 BGE-large-zh 将文本块向量化
    chunks_data: [(chunk_id, text, category), ...]
    返回: (embeddings np.array, chunk_records list)
    """
    logger.info("\n" + "=" * 60)
    logger.info("Step 3: BGE 向量化")
    logger.info("=" * 60)

    from sentence_transformers import SentenceTransformer

    # 优先用本地模型, 没有的话从HF下载
    local_model = PROJECT_ROOT / "models" / "BAAI" / "bge-large-zh-v1.5"
    if local_model.exists():
        model_name = str(local_model)
        logger.info(f"  加载本地模型: {model_name}")
    else:
        model_name = "BAAI/bge-large-zh-v1.5"
        logger.info(f"  加载模型: {model_name}")
        logger.info("  (首次运行会下载约1.3GB, 请等待...)")

    model = SentenceTransformer(model_name)
    texts = [item[1] for item in chunks_data]
    total = len(texts)

    logger.info(f"  开始向量化, 共 {total} 个chunks...")
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,  # L2归一化, 方便用内积做相似度
    )

    logger.info(f"  Embedding shape: {embeddings.shape}")
    return embeddings


def build_faiss_index(embeddings: np.ndarray):
    """构建FAISS索引"""
    logger.info("\n" + "=" * 60)
    logger.info("Step 3b: 构建 FAISS 索引")
    logger.info("=" * 60)

    import faiss

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype('float32'))

    # 保存索引 (FAISS C++后端不兼容中文路径, 用bytes转换)
    import tempfile
    index_path = VECTOR_DB / "faiss.index"
    # 先用临时文件保存, 再复制到目标位置
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".index")
    os.close(tmp_fd)
    try:
        faiss.write_index(index, tmp_path)
        import shutil
        shutil.move(tmp_path, str(index_path))
        logger.info(f"  FAISS索引已保存: {index_path} ({index.ntotal} 条向量)")
    except Exception as e:
        logger.warning(f"  FAISS保存失败: {e}, 尝试保存到项目外...")
        alt_path = Path(tempfile.gettempdir()) / "faiss_rag_campus.index"
        faiss.write_index(index, str(alt_path))
        logger.info(f"  FAISS索引已保存(备用): {alt_path} ({index.ntotal} 条向量)")

    return index


# ============================================================
# Step 4: 构造ML特征表
# ============================================================
def build_feature_table(embeddings: np.ndarray, chunks_data: list) -> pd.DataFrame:
    """
    从embedding构造表格特征
    每行 = 一个chunk
    列 = embedding前N维 + 手工特征 + category标签
    """
    logger.info("\n" + "=" * 60)
    logger.info("Step 4: 构造ML特征表")
    logger.info("=" * 60)

    n_samples = len(chunks_data)
    texts = [item[1] for item in chunks_data]
    categories = [item[2] for item in chunks_data]

    # embedding前50维作为特征
    n_emb_features = min(50, embeddings.shape[1])
    data = {}
    for i in range(n_emb_features):
        data[f"emb_{i}"] = embeddings[:, i]

    # 手工特征（增强可解释性）
    data["text_length"] = [len(t) for t in texts]
    data["sentence_count"] = [max(1, t.count("。") + t.count(".") + t.count("！") + t.count("!")) for t in texts]
    data["avg_sentence_len"] = [data["text_length"][i] / max(1, data["sentence_count"][i]) for i in range(n_samples)]
    data["paragraph_count"] = [max(1, t.count("\n\n") + 1) for t in texts]
    data["has_numbers"] = [1 if any(c.isdigit() for c in t) else 0 for t in texts]
    data["has_english"] = [1 if any(ord(c) < 128 and c.isalpha() for c in t) else 0 for t in texts]
    data["unique_char_ratio"] = [len(set(t)) / max(1, len(t)) for t in texts]
    data["category"] = categories

    df = pd.DataFrame(data)

    # 验证
    n_features = len([c for c in df.columns if c != "category"])
    n_rows = len(df)

    logger.info(f"  特征表: {n_rows} 行 × {n_features} 特征列 (+ 1 标签列)")
    logger.info(f"  类别分布:")
    for cat, count in df["category"].value_counts().items():
        logger.info(f"    {cat}: {count} ({count/n_rows*100:.1f}%)")

    # 验证课程要求
    checks = []
    for cat in df["category"].unique():
        cat_count = len(df[df["category"] == cat])
        checks.append(cat_count >= 300)

    if n_features > 20 and all(checks):
        logger.info(f"  ✅ 满足课程要求: >300样本/类, >20特征")
    else:
        logger.warning(f"  ⚠️  不满足要求! 样本数: {[len(df[df['category']==c]) for c in df['category'].unique()]}, 特征数: {n_features}")

    return df


# ============================================================
# 主流程
# ============================================================
def main():
    start_time = datetime.now()
    logger.info(f"开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    # Step 1: 读取文档
    all_docs = read_all_documents(DATA_RAW)

    if len(all_docs) < 3:
        logger.error(f"❌ 需要至少3个类别目录, 当前只有 {len(all_docs)} 个")
        logger.error(f"   请在 data/raw/ 下创建至少3个子文件夹, 放入 .txt 文件")
        logger.error(f"   然后运行: python scripts/download_data.py")
        sys.exit(1)

    # Step 2: 分块
    logger.info("\n" + "=" * 60)
    logger.info("Step 2: 文本分块")
    logger.info("=" * 60)

    chunk_id = 0
    chunks_data = []  # [(chunk_id, text, category), ...]

    for category, docs in all_docs.items():
        cat_chunks = 0
        for filename, text in docs:
            chunks = split_text_into_chunks(text)
            for chunk in chunks:
                chunks_data.append((f"chunk_{chunk_id:06d}", chunk, category, filename))
                chunk_id += 1
                cat_chunks += 1
        logger.info(f"  {category}: {cat_chunks} 个chunks (来自{len(docs)}篇文档)")

    logger.info(f"  总计: {len(chunks_data)} 个chunks")

    # 每类采样最多450个chunks (真文档优先, 避免CPU跑太久)
    MAX_CHUNKS_PER_CAT = 450
    from collections import defaultdict
    import random
    random.seed(123)

    # 分离真文档和生成文档的chunks
    real_chunks = [c for c in chunks_data if c[3] and not c[3][0].isdigit()]
    gen_chunks = [c for c in chunks_data if c[3] and c[3][0].isdigit()]

    sampled = []
    cat_counts = defaultdict(int)

    # 先采真文档
    random.shuffle(real_chunks)
    for item in real_chunks:
        cat = item[2]
        if cat_counts[cat] < MAX_CHUNKS_PER_CAT:
            sampled.append(item)
            cat_counts[cat] += 1

    # 再补生成文档
    random.shuffle(gen_chunks)
    for item in gen_chunks:
        cat = item[2]
        if cat_counts[cat] < MAX_CHUNKS_PER_CAT:
            sampled.append(item)
            cat_counts[cat] += 1

    chunks_data = sampled
    logger.info(f"  采样后: {len(chunks_data)} 个chunks (每类最多{MAX_CHUNKS_PER_CAT})")
    for cat, cnt in sorted(cat_counts.items()):
        logger.info(f"    {cat}: {cnt} chunks")

    if len(chunks_data) < 300 * 3:
        logger.warning(f"  ⚠️  chunks总数不足900 (当前{len(chunks_data)}), 可能不满足>300/类要求")
        logger.warning(f"  建议: 增加文档数量, 或调小CHUNK_SIZE (当前{CHUNK_SIZE})")

    # Step 3: 向量化
    embeddings = embed_chunks(chunks_data)

    # Step 3b: FAISS索引
    build_faiss_index(embeddings)

    # Step 4: 构造特征表
    df = build_feature_table(embeddings, chunks_data)

    # 保存
    feature_path = DATA_PROCESSED / "features.csv"
    df.to_csv(feature_path, index=False)
    logger.info(f"\n✅ 特征表已保存: {feature_path}")

    # 保存chunks元数据
    chunks_meta = []
    for i, (cid, text, cat, *rest) in enumerate(chunks_data):
        source_file = rest[0] if rest else cat
        chunks_meta.append({
            "chunk_id": cid,
            "category": cat,
            "source_file": source_file,
            "text": text,  # 存完整文本
            "text_length": len(text),
        })
    meta_df = pd.DataFrame(chunks_meta)
    meta_df.to_csv(DATA_PROCESSED / "chunks_meta.csv", index=False)

    # 保存embedding
    np.save(DATA_PROCESSED / "embeddings.npy", embeddings)

    # 生成数据报告
    report = []
    report.append("=" * 60)
    report.append("数据处理报告")
    report.append("=" * 60)
    report.append(f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"文档类别数: {len(all_docs)}")
    report.append(f"总文档数: {sum(len(v) for v in all_docs.values())}")
    report.append(f"总chunks数: {len(chunks_data)}")
    report.append(f"Embedding维度: {embeddings.shape[1]}")
    report.append(f"特征表: {df.shape[0]}行 × {df.shape[1]}列")
    report.append("")
    report.append("各类别统计:")
    for cat in sorted(df["category"].unique()):
        count = len(df[df["category"] == cat])
        report.append(f"  {cat}: {count} chunks")
    report.append("")
    report.append("特征列说明:")
    report.append("  emb_0 ~ emb_49: BGE Embedding 前50维")
    report.append("  text_length: 文本长度(字符数)")
    report.append("  sentence_count: 句子数量")
    report.append("  avg_sentence_len: 平均句子长度")
    report.append("  paragraph_count: 段落数量")
    report.append("  has_numbers: 是否包含数字")
    report.append("  has_english: 是否包含英文字母")
    report.append("  unique_char_ratio: 唯一字符比例")
    report.append("  category: 文档类别标签(分类任务的y)")

    report_path = REPORTS / "preprocessing_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    logger.info(f"📝 预处理报告已保存: {report_path}")

    elapsed = (datetime.now() - start_time).total_seconds()
    logger.info(f"\n⏱️  总耗时: {elapsed:.1f}秒")
    logger.info(f"\n🎉 数据处理完成! 下一步: python scripts/run_ml_analysis.py")


if __name__ == "__main__":
    main()
