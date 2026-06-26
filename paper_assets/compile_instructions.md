# 编译说明

## 环境要求

- TeX Live 2023+（含 xelatex）
- 中文支持：ctex 宏包（TeX Live 自带）
- 算法排版：algorithm2e 宏包
- 编译命令：xelatex

## 编译步骤

```bash
cd paper_assets
xelatex main.tex     # 第一遍编译
xelatex main.tex     # 第二遍编译（生成目录和交叉引用）
```

## 输出文件

- `main.pdf` — 最终 20 页论文 PDF

## 注意事项

1. **字体**：需要系统安装 SimSun（宋体）、SimHei（黑体）、KaiTi（楷体）。Windows 自带，macOS/Linux 需要安装对应中文字体或修改 `\setCJKmainfont` 配置。

2. **图片路径**：所有图片从 `figures/` 子目录加载。确保 `main.tex` 所在目录下有 `figures/` 文件夹，内含图1到图10的 PNG 和 PDF 文件。

3. **表文件**：CSV 表已直接嵌入 `main.tex` 正文中，无需额外文件。

4. **Overleaf 编译**：上传 `paper_assets/` 整个目录（含 `figures/` 子目录），编译器选 XeLaTeX。

## 项目文件结构

```
paper_assets/
├── main.tex                  ← LaTeX 主文件
├── figures/                   ← 10 张图（PNG + PDF）
│   ├── fig1_ocr_failure_modes.png/pdf
│   ├── fig2_baseline_ocr_framework.png/pdf
│   ├── fig3_brainocr_lif_framework.png/pdf
│   ├── fig4_testset_construction.png/pdf
│   ├── fig5_accuracy_comparison.png/pdf
│   ├── fig6_unknown_falseaccept.png/pdf
│   ├── fig7_evidence_firingrate.png/pdf
│   ├── fig8_error_distribution.png/pdf
│   ├── fig9_brain_mechanism_mapping.png/pdf
│   └── fig10_lif_schematic.png/pdf
├── tables/                    ← 4 张 CSV 表（已嵌入 main.tex）
├── references.md              ← 参考文献详情
└── figure_caption_list.md     ← 图注清单

输出:
└── main.pdf                   ← 编译产物
```

## 排版检查清单

- [ ] 封面信息完整
- [ ] 目录自动生成
- [ ] 图1–10 全部插入且无缺失
- [ ] 图号引用正确（\ref{fig:...}）
- [ ] 算法1和算法2 格式正确
- [ ] 表1–3 无超页宽
- [ ] 参考文献[1]–[10] 编号正确
- [ ] PDF 总页数 18–22 页
- [ ] 300张测试集前后一致
- [ ] 无 Broken Character 警告
