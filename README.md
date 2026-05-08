# QQMsgAnalyser

QQ聊天记录相似度分析工具，通过 TF-IDF 和多种维度分析用户间的聊天风格相似度。

## 功能特性

- **多维度相似度分析**：支持 Style（发送习惯）、Timeslice（时间段）、TF-IDF（关键词）、Monthly（月度模式）四种维度
- **月度分析模式**：`avg` 模式计算月均重叠率，`pulse` 模式捕捉脉冲式相似
- **分组模式**：`all`（全员）、`same`（同组）、`cross`（跨组）
- **关键词提取**：基于 TF-IDF 算法提取每用户最具代表性的关键词
- **中文优化**：内置中文停用词表

## 项目结构

```
QQMsgAnalyser/
├── scripts/
│   ├── analyse.py     # 主入口，参数解析和流程控制
│   ├── parse.py       # QQ聊天记录解析
│   ├── extract.py     # TF-IDF关键词提取
│   └── calc.py        # 相似度矩阵计算
├── stopwords.txt      # 中文停用词表
├── outputs/           # 分析结果输出目录（自动创建）
└── README.md
```

## 使用方法

```bash
# 基本用法（需要至少开启一个分析维度）
python scripts/analyse.py --tf <输入文件> <输出文件>

# 开启所有维度分析
python scripts/analyse.py --style --timeslice --tf --monthly=avg data/chat.txt output/similarity.csv

# 仅启用 TF-IDF 分析
python scripts/analyse.py --tf data/chat.txt output/result.csv

# 设置月度分析模式
python scripts/analyse.py --tf --monthly=avg data/chat.txt output/result.csv  # 平均模式
python scripts/analyse.py --tf --monthly=pulse data/chat.txt output/result.csv  # 脉冲模式

# 分组模式
python scripts/analyse.py --tf --group=same data/chat.txt output/result.csv  # 同组用户
python scripts/analyse.py --tf --group=cross data/chat.txt output/result.csv  # 跨组用户

# 调整权重（格式：style,timeslice,tfidf,monthly）
python scripts/analyse.py --tf --weights=0.2,0.2,0.3,0.3 data/chat.txt output/result.csv

# 设置最大分析月数
python scripts/analyse.py --tf --max-months=6 data/chat.txt output/result.csv

# 调试模式
python scripts/analyse.py --tf --debuging data/chat.txt output/result.csv
```

## 命令行参数

| 参数 | 说明 |
|------|------|
| `--style` | 开启发送习惯分析 |
| `--timeslice` | 开启时间段分析 |
| `--tf` | 开启 TF-IDF 关键词分析 |
| `--monthly=avg/pulse` | 开启月度分析（avg平均模式/pulse脉冲模式） |
| `--max-months=<N>` | 最大分析月数，默认12 |
| `--group=all/same/cross` | 分组模式：全员/同组/跨组 |
| `--weights=<w1,w2,w3,w4>` | 四维权重设置 |
| `--random=<seed>` | 随机种子（整数或"random"） |
| `--debuging` | 开启调试输出 |
| `fast` | 使用已有的数据文件（跳过解析） |

## 输出格式

输出为 CSV 文件，包含以下列：
- `user1`, `user2`：用户对
- `similarity`：综合相似度（0-1）
- `style`, `timeslice`, `tfidf`, `monthly`：各维度相似度

## 依赖

- Python 3.x
- pandas
- scikit-learn
