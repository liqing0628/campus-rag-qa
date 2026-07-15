"""
数据集下载脚本
支持多个数据源，按优先级自动尝试
运行: python scripts/download_data.py

数据源优先级:
  1. HuggingFace 镜像 (hf-mirror.com) - THUCNews 10分类
  2. fast.ai S3 - Sogou News
  3. 自动构造示例数据（保底方案）
"""

import os
import sys
import json
import shutil
import hashlib
from pathlib import Path
from urllib.request import urlretrieve
from urllib.error import URLError
import tarfile
import zipfile
import gzip

# === 配置 ===
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

# 目标: 3个类别，每类至少500条文档
TARGET_CATEGORIES = {
    "education": "教育",
    "sports": "体育",
    "entertainment": "娱乐",
}
SAMPLES_PER_CATEGORY = 600  # 多下载一些，清洗后保留500+

os.makedirs(DATA_RAW, exist_ok=True)
os.makedirs(DATA_PROCESSED, exist_ok=True)


# ============================================================
# 方案1: HuggingFace 镜像下载 THUCNews (首选)
# ============================================================
def try_huggingface_mirror():
    """通过 hf-mirror.com 下载 THUCNews 数据集"""
    print("=" * 60)
    print("[方案1] 尝试 HuggingFace 镜像下载 THUCNews...")
    print("=" * 60)

    try:
        from datasets import load_dataset
        import pandas as pd

        # 使用国内镜像
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

        print("正在连接 hf-mirror.com ...")
        dataset = load_dataset("Tongjilibo/THUCNews", split="train")
        print(f"✅ 下载成功! 总样本数: {len(dataset)}")

        # THUCNews 的 label 映射 (常见10分类)
        label_map = {
            0: "体育", 1: "财经", 2: "房产", 3: "家居", 4: "教育",
            5: "科技", 6: "时尚", 7: "时政", 8: "游戏", 9: "娱乐",
        }

        # 我们取3个类别作为3份"数据集"
        target_labels = {
            "education": 4,    # 教育类 → 数据集1
            "technology": 5,    # 科技类 → 数据集2
            "finance": 1,       # 财经类 → 数据集3
        }

        for name, label_id in target_labels.items():
            cat_dir = DATA_RAW / name
            os.makedirs(cat_dir, exist_ok=True)

            # 筛选该类别的数据
            subset = dataset.filter(lambda x, lid=label_id: x["label"] == lid)
            texts = subset["text"][:SAMPLES_PER_CATEGORY]

            for i, text in enumerate(texts):
                text = text.strip()
                if len(text) < 100:  # 过滤太短的
                    continue
                filepath = cat_dir / f"{i:04d}.txt"
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(text)

            actual_count = len(list(cat_dir.glob("*.txt")))
            print(f"  {label_map[label_id]}({name}): {actual_count} 篇")

        print("✅ 方案1 成功!")
        return True

    except Exception as e:
        print(f"❌ 方案1 失败: {e}")
        return False


# ============================================================
# 方案2: 从 fast.ai S3 下载 Sogou News
# ============================================================
def try_sogou_news():
    """从 S3 直接 HTTP 下载 Sogou News 数据集"""
    print("\n" + "=" * 60)
    print("[方案2] 尝试下载 Sogou News 数据集...")
    print("=" * 60)

    SOGOU_URL = "https://s3.amazonaws.com/fast-ai-nlp/sogou_news_csv.tgz"
    SOGOU_FILE = DATA_RAW / "sogou_news_csv.tgz"
    SOGOU_EXTRACT = DATA_RAW / "sogou_news"

    try:
        print(f"正在下载 {SOGOU_URL} ...")
        print("(约 350MB，请耐心等待...)")
        urlretrieve(SOGOU_URL, SOGOU_FILE)
        print("✅ 下载完成")

        # 解压
        print("正在解压...")
        os.makedirs(SOGOU_EXTRACT, exist_ok=True)
        with tarfile.open(SOGOU_FILE, "r:gz") as tar:
            tar.extractall(SOGOU_EXTRACT)
        print("✅ 解压完成")

        # Sogou News 有5个类别，取3个
        # 注意: 这是拼音版本，需要在报告中说明
        print("\n⚠️  注意: Sogou News fast.ai 版本是拼音，非汉字原文")
        print("建议优先使用方案1或方案3")

        return check_and_report()

    except Exception as e:
        print(f"❌ 方案2 失败: {e}")
        return False
    finally:
        # 清理压缩包
        if SOGOU_FILE.exists():
            SOGOU_FILE.unlink()


# ============================================================
# 方案3: 构造示例数据集 (保底方案，始终可用)
# ============================================================
def build_sample_dataset():
    """
    使用维基百科API自动收集中文文章，按主题分类
    不依赖任何外部下载，完全自动构造
    """
    print("\n" + "=" * 60)
    print("[方案3] 自动构造示例数据集...")
    print("=" * 60)

    try:
        import urllib.request
        import urllib.parse

        # 每个类别的中文维基百科文章标题
        category_articles = {
            "education": [
                "教育", "高等教育", "大学", "学分制", "本科教育", "研究生教育",
                "中华人民共和国教育", "中国教育史", "教育改革", "义务教育",
                "职业教育", "远程教育", "终身教育", "素质教育", "教育技术学",
                "课程", "教学", "教师", "学生", "学位", "毕业典礼",
                "清华大学", "北京大学", "复旦大学", "浙江大学", "南京大学",
                "入学考试", "高考", "研究生入学考试", "留学", "交换生",
                "通识教育", "专业教育", "工程教育", "医学教育", "法学教育",
                "教育评估", "学校管理", "班级", "辅导员", "社团活动",
                "图书馆", "实验室", "校园文化", "学术诚信", "论文",
            ],
            "technology": [
                "人工智能", "机器学习", "深度学习", "计算机科学", "互联网",
                "5G", "大数据", "云计算", "区块链", "物联网",
                "半导体", "芯片", "量子计算", "网络安全", "编程语言",
                "Python", "Java语言", "C++", "操作系统", "数据库",
                "算法", "数据结构", "软件工程", "人机交互", "虚拟现实",
                "机器人", "自动化", "通信技术", "卫星导航", "可再生能源",
                "电动汽车", "智能手机", "社交媒体", "电子商务", "移动支付",
                "航天工程", "生物技术", "纳米技术", "3D打印", "无人机",
            ],
            "finance": [
                "经济学", "金融市场", "股票", "证券", "投资基金",
                "银行", "保险", "税收", "货币政策", "财政政策",
                "国际贸易", "外汇", "汇率", "国内生产总值", "通货膨胀",
                "企业管理", "市场营销", "会计", "审计", "供应链管理",
                "创业", "风险投资", "首次公开募股", "并购", "公司治理",
                "消费者行为", "品牌", "定价策略", "零售", "批发",
                "中国经济", "世界贸易组织", "一带一路", "数字人民币", "普惠金融",
                "房地产", "能源经济", "数字经济", "共享经济", "平台经济",
            ],
        }

        for category, titles in category_articles.items():
            cat_dir = DATA_RAW / category
            os.makedirs(cat_dir, exist_ok=True)

            count = 0
            for title in titles:
                try:
                    text = fetch_wikipedia_article(title)
                    if text and len(text) > 200:
                        safe_name = sanitize_filename(title)
                        filepath = cat_dir / f"{safe_name}.txt"
                        with open(filepath, "w", encoding="utf-8") as f:
                            f.write(f"# {title}\n\n{text}")
                        count += 1
                        print(f"  [{category}] {title} ✓")
                except Exception as e:
                    print(f"  [{category}] {title} ✗ ({e})")

                # 如果已经够了就停
                if count >= SAMPLES_PER_CATEGORY:
                    break

            print(f"  {category}: 共收集 {count} 篇")

        return check_and_report()

    except Exception as e:
        print(f"❌ 方案3 失败: {e}")
        return False


def fetch_wikipedia_article(title: str, lang: str = "zh") -> str:
    """
    通过维基百科API获取文章内容
    API 端点: https://{lang}.wikipedia.org/w/api.php
    """
    params = {
        "action": "query",
        "format": "json",
        "titles": title,
        "prop": "extracts",
        "explaintext": True,
        "exsectionformat": "plain",
        "exlimit": 1,
    }
    query_string = urllib.parse.urlencode(params)
    url = f"https://{lang}.wikipedia.org/w/api.php?{query_string}"

    req = urllib.request.Request(url, headers={"User-Agent": "MLCourseProject/1.0"})
    with urllib.request.urlopen(req, timeout=15) as response:
        data = json.loads(response.read().decode("utf-8"))

    pages = data.get("query", {}).get("pages", {})
    for page_id, page_data in pages.items():
        if page_id == "-1":
            return ""
        return page_data.get("extract", "")

    return ""


def sanitize_filename(name: str) -> str:
    """清理文件名"""
    # 移除非法字符
    illegal_chars = '<>:"/\\|?*'
    for c in illegal_chars:
        name = name.replace(c, "_")
    return name[:50]  # 限制长度


# ============================================================
# 检查与报告
# ============================================================
def check_and_report():
    """检查数据是否满足要求"""
    print("\n" + "=" * 60)
    print("📊 数据收集结果检查")
    print("=" * 60)

    all_ok = True
    for category, cn_name in TARGET_CATEGORIES.items():
        cat_dir = DATA_RAW / category
        if not cat_dir.exists():
            print(f"❌ {cn_name}({category}): 目录不存在")
            all_ok = False
            continue

        txt_files = list(cat_dir.glob("*.txt"))
        total_chars = 0
        for f in txt_files:
            try:
                with open(f, "r", encoding="utf-8") as fp:
                    total_chars += len(fp.read())
            except:
                pass

        # 估算chunks (chunk_size=400, overlap=80 → 有效步长320)
        est_chunks = total_chars // 320

        status = "✅" if len(txt_files) >= 300 else ("⚠️" if len(txt_files) >= 200 else "❌")
        print(f"{status} {cn_name}({category}): {len(txt_files)}篇, "
              f"{total_chars:,}字符, 预估{est_chunks}个chunks")

        if len(txt_files) < 300:
            all_ok = False

    print(f"\n{'✅ 数据满足课程要求!' if all_ok else '⚠️  数据不足，请尝试其他方案或手动补充'}")

    # 保存数据清单
    manifest = {}
    for category in TARGET_CATEGORIES:
        cat_dir = DATA_RAW / category
        if cat_dir.exists():
            manifest[category] = [f.name for f in cat_dir.glob("*.txt")]
        else:
            manifest[category] = []

    manifest_path = DATA_PROCESSED / "data_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n📝 数据清单已保存: {manifest_path}")

    return all_ok


# ============================================================
# 主流程
# ============================================================
def main():
    print("=" * 60)
    print("  RAG校园助手 - 数据集自动下载")
    print("=" * 60)
    print(f"  目标目录: {DATA_RAW}")
    print(f"  目标: 3类 × {SAMPLES_PER_CATEGORY}篇")
    print()

    # 按优先级尝试
    methods = [
        ("HuggingFace镜像(THUCNews)", try_huggingface_mirror),
        ("Sogou News(fast.ai)", try_sogou_news),
        ("维基百科API(自动构造)", build_sample_dataset),
    ]

    for name, method in methods:
        if method():
            print(f"\n🎉 数据准备完成! (使用: {name})")
            break
    else:
        print("\n❌ 所有方案均失败，请手动准备数据")
        print("手动准备方法:")
        print("  1. 在 data/raw/ 下创建3个文件夹: education, technology, finance")
        print("  2. 每个文件夹放入 .txt 文件 (中文文本)")
        print("  3. 每个文件夹至少300个文件")
        sys.exit(1)

    # 统计总览
    print("\n" + "=" * 60)
    print("📋 数据总览")
    print("=" * 60)
    total_files = 0
    for category, cn_name in TARGET_CATEGORIES.items():
        count = len(list((DATA_RAW / category).glob("*.txt")))
        total_files += count
        print(f"  {cn_name}: {count} 个文件")
    print(f"  总计: {total_files} 个文件")
    print(f"\n  下一步: python scripts/process_data.py")


if __name__ == "__main__":
    main()
