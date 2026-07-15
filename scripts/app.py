"""
RAG校园助手 — Web API（B+C双模式）
=====================================
模式C（默认）: 检索 + DeepSeek生成 → 高质量回答
模式B（本地）: 纯检索 → 数据零流出
=====================================
启动:
  python scripts/app.py              # 模式C（需DEEPSEEK_API_KEY）
  LOCAL_ONLY=1 python scripts/app.py  # 模式B（纯本地）

访问:
  http://localhost:8000          # 网页界面
  http://localhost:8000/docs     # Swagger API文档
  http://localhost:8000/chat?q=宿舍几点熄灯  # 直接问答
"""

import os, sys, io, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
import faiss
import torch
from transformers import AutoTokenizer, AutoModel
from loguru import logger

# 避免触发 sentence_transformers → sklearn → pyarrow 的 Windows DLL 崩溃
# 这里用 transformers 直接实现 BGE 的 CLS pooling，与原 SentenceTransformer 输出一致


class BGEEmbedder:
    """与 sentence_transformers.SentenceTransformer.encode() 接口兼容的轻量替身。

    BGE (bge-large-zh-v1.5) 使用 CLS token pooling + L2 归一化。
    """

    def __init__(self, model_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts, normalize_embeddings: bool = True, batch_size: int = 32):
        if isinstance(texts, str):
            texts = [texts]
        all_vecs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = self.tokenizer(
                batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
            )
            outputs = self.model(**inputs)
            cls_vec = outputs.last_hidden_state[:, 0]  # CLS pooling
            if normalize_embeddings:
                cls_vec = torch.nn.functional.normalize(cls_vec, p=2, dim=1)
            all_vecs.append(cls_vec.cpu().numpy())
        import numpy as _np
        return _np.concatenate(all_vecs, axis=0)


# ============================================================
# 初始化
# ============================================================
app = FastAPI(title="RAG校园智能助手", version="2.0")

# 模式判断
LOCAL_ONLY = os.getenv("LOCAL_ONLY", "0") == "1"
DEEPSEEK_KEY = os.getenv("DEEPSEEK_API_KEY", "")
MODE = "本地检索模式 (数据零流出)" if LOCAL_ONLY else ("DeepSeek生成模式" if DEEPSEEK_KEY else "本地检索模式 (未设置API Key)")

logger.info(f"启动模式: {MODE}")

# 加载BGE（本地路径优先，兼容在线回退）
MODEL_PATH = PROJECT_ROOT / "models" / "BAAI" / "bge-large-zh-v1.5"
embedder = BGEEmbedder(str(MODEL_PATH)) if MODEL_PATH.exists() else BGEEmbedder("BAAI/bge-large-zh-v1.5")

# 加载FAISS（中文路径兼容处理）
import tempfile, shutil
INDEX_PATH = PROJECT_ROOT / "data" / "vector_db" / "faiss.index"
try:
    index = faiss.read_index(str(INDEX_PATH))
except RuntimeError:
    # FAISS C++后端不兼容中文路径，复制到临时目录读取
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".index")
    os.close(tmp_fd)
    shutil.copy2(str(INDEX_PATH), tmp_path)
    index = faiss.read_index(tmp_path)
    os.unlink(tmp_path)
logger.info(f"FAISS: {index.ntotal} 条向量")

# 加载chunks元数据（用 stdlib csv，避开 pandas → pyarrow 在本环境的 DLL 崩溃）
import csv
_chunks_path = PROJECT_ROOT / "data" / "processed" / "chunks_meta.csv"
chunks_df = []
with open(_chunks_path, "r", encoding="utf-8") as _f:
    _reader = csv.DictReader(_f)
    for _row in _reader:
        chunks_df.append(_row)


class _ChunksList:
    """与原 pandas 风格接口一致的最小包装：支持 df.iloc[i] 访问行"""

    def __init__(self, rows):
        self._rows = rows

    def __len__(self):
        return len(self._rows)

    def __iter__(self):
        return iter(self._rows)

    class _ILocAccessor:
        def __init__(self, rows):
            self._rows = rows

        def __getitem__(self, i):
            return _Row(self._rows[i])

    @property
    def iloc(self):
        return _ChunksList._ILocAccessor(self._rows)


class _Row(dict):
    def get(self, key, default=None):
        return super().get(key, default)

    def __getitem__(self, key):
        v = super().__getitem__(key)
        return "" if v is None else v


chunks_df = _ChunksList(chunks_df)

# DeepSeek客户端（仅模式C需要）
openai_client = None
if not LOCAL_ONLY and DEEPSEEK_KEY:
    from openai import OpenAI
    openai_client = OpenAI(api_key=DEEPSEEK_KEY, base_url="https://api.deepseek.com")
    logger.info("DeepSeek API 已连接")


# ============================================================
# 数据结构
# ============================================================
class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    mode: str
    data_leaves_device: bool


# ============================================================
# 检索（本地，数据零流出）
# ============================================================
def search(query: str, top_k: int = 5) -> tuple:
    """BGE向量化 + FAISS检索（全程本地）"""
    q_emb = embedder.encode([query], normalize_embeddings=True)
    distances, indices = index.search(q_emb.astype('float32'), top_k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx < len(chunks_df):
            row = chunks_df.iloc[idx]
            sim = 1.0 / (1.0 + float(dist))
            source = row.get("source_file", row["category"])
            if isinstance(source, str) and source.endswith(".txt"):
                source = source[:-4]
            # 取完整文本，按句号截断到自然段落
            full_text = str(row.get("text", row.get("text_preview", "")))
            # 在400字内找最后一个完整句子结束位置
            if len(full_text) > 400:
                for punct in ["。", "；", "，", "、", "\n", "）", "」", "》"]:
                    cut = full_text[:400].rfind(punct)
                    if cut > 200:  # 至少过半才截
                        full_text = full_text[:cut+1]
                        break
                else:
                    # 没有合适的截断点，保留完整到400字
                    full_text = full_text[:400]
            results.append({
                "rank": len(results) + 1,
                "category": row["category"],
                "source": source,
                "text": full_text,
                "similarity": round(sim, 4),
            })

    avg_sim = float(np.mean([r["similarity"] for r in results])) if results else 0
    return results, avg_sim


def build_local_answer(query: str, sources: list, confidence: float) -> str:
    """模式B：纯本地回答生成（不调任何API）"""
    if confidence < 0.3:
        return ("【本地检索结果】\n"
                "未在知识库中找到与您问题高度匹配的文档。\n"
                "建议：\n"
                "1. 尝试更换关键词重新提问\n"
                "2. 联系学校相关部门咨询\n"
                "3. 该问题可能超出当前知识库覆盖范围")

    answer_parts = [f"【本地检索结果 · 数据零流出】\n"
                    f"找到 {len(sources)} 条相关文档（平均相似度: {confidence:.1%}）\n"]

    for s in sources:
        cat_map = {"regulations": "规章制度", "academic": "教务信息", "campus_life": "校园生活"}
        cat_cn = cat_map.get(s["category"], s["category"])
        source_label = s.get("source", cat_cn)
        answer_parts.append(
            f"━━━ 来源{s['rank']} [{cat_cn}] {source_label} 相似度{s['similarity']:.1%} ━━━\n"
            f"{s['text']}\n"
        )

    answer_parts.append(
        "─" * 40 + "\n"
        "💡 提示：如需更流畅的AI总结回答，请设置 DEEPSEEK_API_KEY 环境变量\n"
        "   此时将切换为\"本地检索 + AI生成\"双引擎模式"
    )
    return "\n".join(answer_parts)


def build_deepseek_answer(query: str, sources: list) -> str:
    """模式C：DeepSeek生成回答"""
    context = "\n\n".join([
        f"[来源{r['rank']} - {r['category']}]\n{r['text'][:400]}"
        for r in sources
    ])

    prompt = f"""你是YOUR_UNIVERSITY的校园智能助手。
基于提供的文档内容回答学生问题。
如果文档中没有相关信息，请诚实说明。

【参考资料】
{context}

【学生问题】
{query}

【回答要求】
1. 基于参考资料回答，引用来源编号
2. 回答简洁明了，300字以内
3. 不确定时明确说明"""

    response = openai_client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=600,
    )
    return response.choices[0].message.content


# ============================================================
# API
# ============================================================
@app.get("/", response_class=HTMLResponse)
def home():
    mode_badge = "🟢 本地模式 · 数据零流出" if LOCAL_ONLY else ("🟡 DeepSeek AI模式" if openai_client else "🟢 本地模式 · 未检测到API Key")
    return f"""
    <!DOCTYPE html>
    <html lang="zh">
    <head>
        <meta charset="UTF-8">
        <title>校园智能助手</title>
        <style>
            * {{ margin:0; padding:0; box-sizing:border-box; }}
            body {{ font-family: 'Microsoft YaHei', sans-serif; background: #f5f7fa; min-height:100vh; }}
            .header {{ background: linear-gradient(135deg, #1a73e8, #0d47a1); color:white; padding:20px 30px; }}
            .header h1 {{ font-size:24px; }}
            .header .badge {{ font-size:13px; opacity:0.85; margin-top:5px; }}
            .container {{ max-width:800px; margin:30px auto; padding:0 20px; }}
            .chat-box {{ background:white; border-radius:12px; box-shadow:0 2px 12px rgba(0,0,0,0.08); overflow:hidden; }}
            .messages {{ padding:20px; min-height:300px; max-height:500px; overflow-y:auto; }}
            .msg {{ margin-bottom:16px; padding:12px 16px; border-radius:8px; line-height:1.7; white-space:pre-wrap; }}
            .msg.user {{ background:#e3f2fd; border-left:3px solid #1a73e8; }}
            .msg.assistant {{ background:#f5f5f5; border-left:3px solid #4caf50; font-size:14px; }}
            .msg .meta {{ font-size:11px; color:#999; margin-top:8px; }}
            .input-bar {{ display:flex; padding:16px; border-top:1px solid #eee; background:#fafafa; }}
            .input-bar input {{ flex:1; padding:12px; border:1px solid #ddd; border-radius:8px; font-size:15px; outline:none; }}
            .input-bar input:focus {{ border-color:#1a73e8; }}
            .input-bar button {{ margin-left:10px; padding:12px 24px; background:#1a73e8; color:white; border:none; border-radius:8px; font-size:15px; cursor:pointer; }}
            .input-bar button:hover {{ background:#1557b0; }}
            .info {{ font-size:12px; color:#999; text-align:center; padding:20px; }}
            .info a {{ color:#1a73e8; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🎓 校园智能助手</h1>
            <div class="badge">{mode_badge}</div>
        </div>
        <div class="container">
            <div class="chat-box">
                <div class="messages" id="messages">
                    <div class="msg assistant">👋 你好！我是校园智能助手。<br><br>
                    当前模式：<b>{mode_badge}</b><br><br>
                    你可以问我：<br>
                    • 宿舍管理规定有哪些？<br>
                    • 学生奖励评定的条件是什么？<br>
                    • 第二课堂成绩单是什么？<br>
                    • 校园文化艺术节什么时候举办？</div>
                </div>
                <div class="input-bar">
                    <input id="query" placeholder="输入你的问题..." onkeypress="if(event.key==='Enter')send()">
                    <button onclick="send()">发送</button>
                </div>
            </div>
            <div class="info">
                API文档: <a href="/docs">/docs</a> &nbsp;|&nbsp;
                模式: {'纯本地检索' if LOCAL_ONLY else '检索+AI生成'}
            </div>
        </div>
        <script>
            async function send() {{
                const q = document.getElementById('query').value.trim();
                if (!q) return;
                const msgs = document.getElementById('messages');
                msgs.innerHTML += `<div class="msg user">${{q}}</div>`;
                document.getElementById('query').value = '';
                msgs.innerHTML += '<div class="msg assistant">⏳ 查询中...</div>';
                msgs.scrollTop = msgs.scrollHeight;

                try {{
                    const resp = await fetch(`/chat?q=${{encodeURIComponent(q)}}`);
                    const data = await resp.json();
                    const last = msgs.lastElementChild;
                    last.innerHTML = data.answer.replace(/\\n/g, '<br>')
                        + `<div class="meta">模式: ${{data.mode}} | 来源: ${{data.sources.length}}条 | 数据出域: ${{data.data_leaves_device ? '是(仅检索片段)' : '否'}}</div>`;
                }} catch(e) {{
                    msgs.lastElementChild.innerHTML = '❌ 请求失败: ' + e.message;
                }}
                msgs.scrollTop = msgs.scrollHeight;
            }}
        </script>
    </body>
    </html>
    """


@app.get("/chat", response_model=ChatResponse)
def chat(q: str = Query(..., description="用户问题"), top_k: int = Query(5, ge=1, le=10)):
    """问答接口（B+C双模式自动切换）"""
    # 1. 检索（始终本地）
    sources, confidence = search(q, top_k)

    # 2. 生成答案
    if openai_client and not LOCAL_ONLY:
        # 模式C：DeepSeek
        answer = build_deepseek_answer(q, sources) if confidence >= 0.3 else \
                 "抱歉，未在知识库中找到相关信息。建议联系学校相关部门咨询。"
        mode = "DeepSeek AI生成"
        leaves = True
    else:
        # 模式B：纯本地
        answer = build_local_answer(q, sources, confidence)
        mode = "本地检索（数据零流出）" if LOCAL_ONLY else "本地检索（未设置API Key）"
        leaves = False

    return ChatResponse(
        answer=answer,
        sources=sources,
        mode=mode,
        data_leaves_device=leaves,
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "mode": MODE,
        "faiss_vectors": index.ntotal,
        "data_leaves_device": not LOCAL_ONLY and openai_client is not None,
    }


if __name__ == "__main__":
    import uvicorn
    print(f"\n  {'='*50}")
    print(f"  🎓 RAG校园智能助手 v2.0")
    print(f"  {'='*50}")
    print(f"  模式: {MODE}")
    print(f"  访问: http://localhost:8000")
    print(f"  API文档: http://localhost:8000/docs")
    print(f"  {'='*50}\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
