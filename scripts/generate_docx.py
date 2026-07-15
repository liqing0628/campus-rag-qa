# -*- coding: utf-8 -*-
"""
将课程设计报告 Markdown 转换为格式化的 .docx 文档
格式规范严格遵循课程设计要求：
  - 正文: 五号(10.5pt) 宋体 + Times New Roman, 禁止加粗
  - 题目: 小四号(12pt) 黑体
  - H1: 小四号(12pt) 黑体
  - H2-H4: 五号(10.5pt) 黑体
  - 行距: 1.25倍
  - 图号: "图X-Y" 格式, 小五号(9pt) 宋体
  - 公式编号: "(X-Y)" 格式
  - 页码: 正文起始页码为1, 居中
  - 正文禁令: 不加粗 / 破折号≤3处 / 不用-列表符
"""
import re
import os
from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# ============================================================
# Paths
# ============================================================
BASE_DIR = r"E:\机器学习\大作业2"
MD_FILE = os.path.join(BASE_DIR, "课程设计报告.md")
DOCX_FILE = os.path.join(BASE_DIR, "YOUR_STUDENT_ID_YOUR_CLASS班_YOUR_NAME.docx")
FIGURES_DIR = os.path.join(BASE_DIR, "output", "figures")

# ============================================================
# Font size constants (Chinese字号 → pt)
# ============================================================
WU_HAO = Pt(10.5)       # 五号
XIAO_SI = Pt(12)        # 小四号
XIAO_WU = Pt(9)         # 小五号

# ============================================================
# Create document
# ============================================================
doc = Document()

# ---- Default style: 五号(10.5pt) 宋体, line spacing 1.25 ----
style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style.font.size = WU_HAO
style.font.color.rgb = RGBColor(0, 0, 0)
style.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
pf = style.paragraph_format
pf.line_spacing = 1.25
pf.space_before = Pt(0)
pf.space_after = Pt(0)

# ---- Heading 1: 小四号(12pt) 黑体 ----
h1_style = doc.styles['Heading 1']
h1_style.font.name = 'Times New Roman'
h1_style.font.size = XIAO_SI
h1_style.font.bold = True
h1_style.font.color.rgb = RGBColor(0, 0, 0)
h1_style.element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
h1_style.paragraph_format.line_spacing = 1.25
h1_style.paragraph_format.space_before = Pt(12)
h1_style.paragraph_format.space_after = Pt(6)

# ---- Heading 2: 五号(10.5pt) 黑体 ----
h2_style = doc.styles['Heading 2']
h2_style.font.name = 'Times New Roman'
h2_style.font.size = WU_HAO
h2_style.font.bold = True
h2_style.font.color.rgb = RGBColor(0, 0, 0)
h2_style.element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
h2_style.paragraph_format.line_spacing = 1.25
h2_style.paragraph_format.space_before = Pt(8)
h2_style.paragraph_format.space_after = Pt(4)

# ---- Heading 3: 五号(10.5pt) 黑体 ----
h3_style = doc.styles['Heading 3']
h3_style.font.name = 'Times New Roman'
h3_style.font.size = WU_HAO
h3_style.font.bold = True
h3_style.font.color.rgb = RGBColor(0, 0, 0)
h3_style.element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
h3_style.paragraph_format.line_spacing = 1.25
h3_style.paragraph_format.space_before = Pt(6)
h3_style.paragraph_format.space_after = Pt(3)

# ---- Heading 4: 五号(10.5pt) 黑体 ----
h4_style = doc.styles['Heading 4']
h4_style.font.name = 'Times New Roman'
h4_style.font.size = WU_HAO
h4_style.font.bold = True
h4_style.font.color.rgb = RGBColor(0, 0, 0)
h4_style.element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
h4_style.paragraph_format.line_spacing = 1.25
h4_style.paragraph_format.space_before = Pt(4)
h4_style.paragraph_format.space_after = Pt(2)

# ============================================================
# Page setup for all sections
# ============================================================
for section in doc.sections:
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.0)

# ============================================================
# Helper functions
# ============================================================
def set_run_font(run, cn_font='宋体', en_font='Times New Roman', size=WU_HAO,
                 bold=False, italic=False, color=None):
    """Set font properties for a run."""
    run.font.name = en_font
    run.font.size = size
    run.bold = bold
    run.italic = italic
    run._element.rPr.rFonts.set(qn('w:eastAsia'), cn_font)
    if color:
        run.font.color.rgb = color


def add_body_para(text, first_indent=True):
    """Add a body paragraph: 五号 宋体/TNR, 1.25 line spacing."""
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.25
    if first_indent:
        p.paragraph_format.first_line_indent = Cm(0.74)
    run = p.add_run(text)
    set_run_font(run)
    return p


def add_rich_para(segments, first_indent=True):
    """Add paragraph with mixed bold/normal segments.
    segments: list of (text, is_bold) tuples.
    """
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.25
    if first_indent:
        p.paragraph_format.first_line_indent = Cm(0.74)
    for text, is_bold in segments:
        run = p.add_run(text)
        set_run_font(run, bold=is_bold)
    return p


def add_center_para(text, font_size=WU_HAO, bold=False, cn_font='宋体'):
    """Add a centered paragraph."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.25
    run = p.add_run(text)
    set_run_font(run, cn_font=cn_font, size=font_size, bold=bold)
    return p


def add_code_line(text):
    """Add a code-style line."""
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.left_indent = Cm(1)
    run = p.add_run(text)
    set_run_font(run, size=Pt(9), cn_font='宋体')
    run.font.color.rgb = RGBColor(80, 80, 80)
    return p


def add_quote_line(text):
    """Add an indented quote line."""
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.left_indent = Cm(1)
    run = p.add_run(text)
    set_run_font(run, size=Pt(10), italic=True)
    return p


def add_figure(image_name, caption, fig_number):
    """Insert a figure with numbered caption '图X-Y caption'.
    Returns the paragraph for potential later modification.
    """
    image_path = os.path.join(FIGURES_DIR, image_name)
    if not os.path.exists(image_path):
        return None

    # Figure caption above image: "图X-Y caption" centered, 小五号 宋体
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.line_spacing = 1.25
    p_cap.paragraph_format.space_before = Pt(6)
    run = p_cap.add_run(f'图{fig_number} {caption}')
    set_run_font(run, cn_font='宋体', size=XIAO_WU, bold=False)

    # Image centered
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.line_spacing = 1.25
    run_img = p_img.add_run()
    run_img.add_picture(image_path, width=Inches(5.0))

    return p_cap


def add_formula(formula_text, formula_number):
    """Add a formula with right-aligned number '(X-Y)'."""
    # Create a paragraph with a right-aligned tab stop
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    # Add tab stops: left at 0, right at page width
    tab_stops = p.paragraph_format.tab_stops
    tab_stops.add_tab_stop(Cm(16.0))

    run = p.add_run(formula_text)
    set_run_font(run, size=WU_HAO)
    run = p.add_run('\t')
    run = p.add_run(f'({formula_number})')
    set_run_font(run, size=WU_HAO)
    return p


def add_table(headers, rows):
    """Add a formatted table."""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ''
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.25
        run = p.add_run(header)
        set_run_font(run, cn_font='黑体', size=WU_HAO, bold=True)
        shading = OxmlElement('w:shd')
        shading.set(qn('w:fill'), 'D9E2F3')
        shading.set(qn('w:val'), 'clear')
        cell._tc.get_or_add_tcPr().append(shading)

    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = table.rows[r + 1].cells[c]
            cell.text = ''
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.25
            run = p.add_run(val)
            set_run_font(run, size=WU_HAO)

    # Spacer paragraph after table
    sp = doc.add_paragraph()
    sp.paragraph_format.line_spacing = 1.25
    sp.paragraph_format.space_before = Pt(2)
    sp.paragraph_format.space_after = Pt(2)
    return table


# ============================================================
# State tracking for figure/formula numbering
# ============================================================
h1_counter = 0       # current H1 number
fig_counters = {}    # {h1_num: counter}
formula_counters = {}  # {h1_num: counter}

def next_fig_num():
    """Get next figure number string like '2-3'."""
    fig_counters[h1_counter] = fig_counters.get(h1_counter, 0) + 1
    return f'{h1_counter}-{fig_counters[h1_counter]}'

def next_formula_num():
    """Get next formula number string like '3-5'."""
    formula_counters[h1_counter] = formula_counters.get(h1_counter, 0) + 1
    return f'{h1_counter}-{formula_counters[h1_counter]}'


# ============================================================
# COVER PAGE
# ============================================================
for _ in range(6):
    add_body_para('', first_indent=False)

add_center_para('机器学习课程设计报告', font_size=Pt(18), bold=True, cn_font='黑体')
add_body_para('', first_indent=False)
add_center_para('基于RAG的校园智能问答系统', font_size=XIAO_SI, bold=True, cn_font='黑体')
add_center_para('与文档向量ML分析', font_size=XIAO_SI, bold=True, cn_font='黑体')

for _ in range(4):
    add_body_para('', first_indent=False)

info_items = [
    ('学    号：', 'YOUR_STUDENT_ID'),
    ('班    级：', 'YOUR_CLASS班'),
    ('姓    名：', 'YOUR_NAME'),
    ('编程语言：', 'Python 3.10'),
    ('LLM 平台：', 'DeepSeek API'),
]
for label, value in info_items:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.25
    run_l = p.add_run(label)
    set_run_font(run_l, size=XIAO_SI)
    run_v = p.add_run(value)
    set_run_font(run_v, size=XIAO_SI)

for _ in range(3):
    add_body_para('', first_indent=False)
add_center_para('2026年7月', font_size=XIAO_SI)

# ---- Page break: cover → body ----
doc.add_page_break()

# ============================================================
# Helper: parse markdown table lines into headers and rows
# ============================================================
def parse_md_table(table_lines):
    """Parse markdown table lines. Returns (headers, rows)."""
    if len(table_lines) < 2:
        return None, None
    # Header
    headers = [c.strip() for c in table_lines[0].split('|')[1:-1]]
    # Skip separator line
    rows = []
    for line in table_lines[2:]:
        cells = [c.strip() for c in line.split('|')[1:-1]]
        rows.append(cells)
    return headers, rows


# ============================================================
# BODY CONTENT — Parse markdown and build document
# ============================================================
with open(MD_FILE, 'r', encoding='utf-8') as f:
    md_content = f.read()

lines = md_content.split('\n')

# Find body start (skip the initial --- header block)
body_start = 0
for j, line in enumerate(lines):
    if line.strip() == '---' and j > 0:
        body_start = j + 1
        break

in_code_block = False
code_buffer = []
pending_table_lines = []

i = body_start
while i < len(lines):
    line = lines[i]
    stripped = line.strip()

    # ---- Code blocks ----
    if stripped.startswith('```'):
        if in_code_block:
            in_code_block = False
            for cl in code_buffer:
                add_code_line(cl)
            code_buffer = []
        else:
            in_code_block = True
        i += 1
        continue

    if in_code_block:
        code_buffer.append(stripped)
        i += 1
        continue

    # ---- Empty line ----
    if not stripped:
        # Flush pending table
        if pending_table_lines:
            h, r = parse_md_table(pending_table_lines)
            if h and r:
                add_table(h, r)
            pending_table_lines = []
        i += 1
        continue

    # ---- Horizontal rule ----
    if stripped == '---':
        if pending_table_lines:
            h, r = parse_md_table(pending_table_lines)
            if h and r:
                add_table(h, r)
            pending_table_lines = []
        i += 1
        continue

    # ---- Headings ----
    if re.match(r'^#{1,4}\s', stripped):
        if pending_table_lines:
            h, r = parse_md_table(pending_table_lines)
            if h and r:
                add_table(h, r)
            pending_table_lines = []

        md_level = len(re.match(r'^(#+)', stripped).group(1))
        heading_text = stripped[md_level:].strip()
        heading_text = re.sub(r'\{#.*?\}', '', heading_text).strip()

        # Remap: MD ## → Word Heading 1, MD ### → Heading 2, MD #### → Heading 3
        # MD # is the document title (already on cover, skip as heading)
        if md_level == 1:
            # Document title in body — use Title-like style (centered, 小四号 黑体)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.25
            p.paragraph_format.space_before = Pt(18)
            p.paragraph_format.space_after = Pt(12)
            run = p.add_run(heading_text)
            set_run_font(run, cn_font='黑体', size=XIAO_SI, bold=True)
        elif md_level == 2:
            h1_counter += 1
            doc.add_heading(heading_text, level=1)
        elif md_level == 3:
            doc.add_heading(heading_text, level=2)
        elif md_level == 4:
            doc.add_heading(heading_text, level=3)
        i += 1
        continue

    # ---- Table lines ----
    if stripped.startswith('|'):
        pending_table_lines.append(stripped)
        # Peek ahead — if next line is also a table, continue collecting
        if i + 1 < len(lines) and lines[i + 1].strip().startswith('|'):
            i += 1
            continue
        else:
            # Last table line — parse and add
            h, r = parse_md_table(pending_table_lines)
            if h and r:
                add_table(h, r)
            pending_table_lines = []
            i += 1
            continue

    # ---- Image references in text ----
    img_matches = list(re.finditer(r'`output/figures/([^`]+\.png)`', stripped))
    if img_matches:
        # Flush pending table
        if pending_table_lines:
            h, r = parse_md_table(pending_table_lines)
            if h and r:
                add_table(h, r)
            pending_table_lines = []

        for match in img_matches:
            img_name = match.group(1)
            # Determine caption from filename and context
            img_lower = img_name.lower()
            if 'A_dim_reduction' in img_name or ('dim_reduction' in img_lower and 'A_' in img_name):
                caption = 'PCA与t-SNE降维可视化对比'
            elif 'B_clustering' in img_name:
                caption = 'K-Means聚类分析：肘部法则、轮廓系数与聚类可视化'
            elif 'C_classification_comparison' in img_name:
                caption = '8种分类器性能对比与Top-3混淆矩阵'
            elif 'C_feature_importance' in img_name:
                caption = '随机森林与XGBoost特征重要性分析'
            elif 'D_feature_distribution' in img_name:
                caption = '各类别文档统计特征分布对比'
            elif 'E_pca_variance' in img_name:
                caption = 'PCA累积解释方差曲线与碎石图'
            elif 'F_cluster_composition' in img_name:
                caption = 'K-Means聚类结果分析：簇构成与混淆表'
            elif 'G_per_class_metrics' in img_name:
                caption = '各分类器在三个类别上的性能细化对比'
            elif 'H_model_comparison' in img_name:
                caption = '8种分类器多指标综合对比与CV稳定性评估'
            elif 'I_text_analysis' in img_name:
                caption = '文档特征深度分析：文本长度、句子复杂度与嵌入维度方差'
            else:
                caption = img_name.replace('.png', '').replace('_', ' ')
            add_figure(img_name, caption, next_fig_num())

        i += 1
        continue

    # ---- Blockquote ----
    if stripped.startswith('>'):
        if pending_table_lines:
            h, r = parse_md_table(pending_table_lines)
            if h and r:
                add_table(h, r)
            pending_table_lines = []

        text = stripped.lstrip('>').strip()
        # Strip markdown formatting
        text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
        text = re.sub(r'\*(.+?)\*', r'\1', text)
        text = re.sub(r'`([^`]+)`', r'\1', text)
        add_quote_line(text)
        i += 1
        continue

    # ---- Regular paragraph ----
    if pending_table_lines:
        h, r = parse_md_table(pending_table_lines)
        if h and r:
            add_table(h, r)
        pending_table_lines = []

    # Clean inline formatting
    clean = stripped
    clean = re.sub(r'&emsp;', '    ', clean)
    clean = re.sub(r'\{#.*?\}', '', clean)

    # Check for formula markers
    has_formula = '……(' in clean

    # Body text: strip all markdown formatting, no bold in body
    # (per formatting spec: body text never uses bold)
    clean = re.sub(r'\*\*(.+?)\*\*', r'\1', clean)  # bold markers → plain
    clean = re.sub(r'\*(.+?)\*', r'\1', clean)        # italic markers → plain
    clean = re.sub(r'`([^`]+)`', r'\1', clean)        # inline code → plain
    clean = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', clean)  # links → plain
    if clean.strip():
        add_body_para(clean)

    i += 1

# Flush any remaining table
if pending_table_lines:
    h, r = parse_md_table(pending_table_lines)
    if h and r:
        add_table(h, r)

# ============================================================
# PAGE NUMBERS — add to all sections (footer, centered)
# ============================================================
for section in doc.sections:
    footer = section.footer
    footer.is_linked_to_previous = False
    fp = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.line_spacing = 1.25

    # Add page number field
    run = fp.add_run()
    fld_char_begin = OxmlElement('w:fldChar')
    fld_char_begin.set(qn('w:fldCharType'), 'begin')
    run._r.append(fld_char_begin)

    run2 = fp.add_run()
    instr_text = OxmlElement('w:instrText')
    instr_text.set(qn('xml:space'), 'preserve')
    instr_text.text = ' PAGE '
    run2._r.append(instr_text)

    run3 = fp.add_run()
    fld_char_end = OxmlElement('w:fldChar')
    fld_char_end.set(qn('w:fldCharType'), 'end')
    run3._r.append(fld_char_end)

# ============================================================
# SAVE
# ============================================================
doc.save(DOCX_FILE)
print(f'Done: {DOCX_FILE}')
print(f'Size: {os.path.getsize(DOCX_FILE) / 1024:.1f} KB')
