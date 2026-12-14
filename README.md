# 基于 NumPy 的 OpenCLIP 图文检索

这是我的深圳大学《Python 程序设计》期末项目。我在课程框架上补全了 OpenCLIP ViT-B/32 的图像编码、文本编码和对比损失计算。输入一句话，程序返回最匹配的图片路径。输入一张本地图片，程序从候选文本中返回最匹配的图片描述（`caption`）和新闻标题（`headline`）。

模型使用课程提供的已微调 FP32 权重。本项目完成前向推理与损失复现，模型计算使用 NumPy 和 Python 标准库，Pillow 负责图像读取与预处理。

## 运行方法

本机验收环境为 macOS（Apple Silicon）、Python 3.11.3、NumPy 2.4.6 和 Pillow 12.3.0。

```bash
git clone https://github.com/Azura1772695/Python_final.git
cd Python_final
python3 -m pip install numpy==2.4.6 Pillow==12.3.0
```

将课程发放的 **`openclip.npz`**（约 585 MiB）放到项目根目录，与 `test.py` 同级。权重和 BPE 合并规则都在这个文件里，由课程单独发放。仓库已包含默认图库的 10 张图片、文本和教师参考数据。

### 双向检索示例

```bash
# 文字找图
python3 test.py --text "an ice cream scoop"

# 用命中的图片反查文字
python3 test.py --image \
  demo_data/images/n24_0001e992-dc11-5150-88f8-950f63d314c1.jpg
```

第一条命令返回冰淇淋图片的本地路径，第二条返回描述 Island Pops 冰淇淋的 `caption`，以及标题 `Celebrating America, Scoop by Frosty Scoop`。运行 `python3 test.py --interactive` 可以连续输入文字或图片路径，输入 `q` 退出。

## 我的实现

我完成了课程要求的 TODO-01 至 TODO-09，改动集中在三个文件。

| 文件 | 完成内容 |
| --- | --- |
| [`image_encoder.py`](image_encoder.py) | 切分图像块，构造块向量和 CLS，完成多头注意力与 Transformer 残差块，汇总图像向量 |
| [`text_encoder.py`](text_encoder.py) | 运行带因果掩码的 Transformer，提取首个 EOT 位置的特征并投影 |
| [`clip.py`](clip.py) | 计算图文余弦相似度矩阵，复现图搜文和文搜图两个方向的平均交叉熵 |

图像先被切成 49 个 32×32 像素块，经过视觉 Transformer 后取 CLS 特征。文本经过 BPE 编码和因果 Transformer 后取句末 EOT 特征。两个分支最终都输出 512 维单位向量。将图像向量与文本向量做点积得到相似度矩阵，固定一行可以找文字，固定一列可以找图片。

切块是我调试时印象最深的一步。直接 `reshape` 也能得到 `(B, 49, 3072)`，但同一组里可能混入来自不同区域的像素。我先用小矩阵手算左上角图像块应包含哪些元素，再确认换轴后的分组是否符合预期。

## 验收结果

```bash
python3 test.py --check
```

| 检查项 | 本机结果 |
| --- | --- |
| BPE token ID | 与教师参考逐元素一致 |
| 图像与文本向量 | 均通过教师 FP32 参考检查，`rtol=5e-4`、`atol=5e-5` |
| 对称 CLIP 损失 | 默认 10 对图文的损失约为 `1.29219e-5` |
| 文字找图 | 5 个固定用例均命中预期 Top-1 |
| 图片找文字 | 5 个固定用例均命中预期 Top-1 |

以上检索结果来自 10 对精选图文，每次查询在 10 个候选中排序。根目录的 [`data.csv`](data.csv) 保存 20,000 条来源记录，完整数据集上的检索表现仍待评估。

## 资料来源

- 深圳大学《Python 程序设计》课程提供项目框架、模型权重与教师参考数据。演示图文的来源记录见 [`demo_data/cases.json`](demo_data/cases.json)。
- 模型实现与论文背景见 [OpenCLIP 官方项目](https://github.com/mlfoundations/open_clip)、[CLIP 论文](https://proceedings.mlr.press/v139/radford21a.html)和 [ViT 论文](https://arxiv.org/abs/2010.11929)。
