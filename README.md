# QQMsgAnalyser

QQ聊天记录相似度分析工具，原本设计目的是跨群找同一个人和分析同一个群内大小号。实际上由于精确性问题没法完全实现，不过可以跨群找有一定相似性的人~~或者同群拉cp~~。


本项目使用四个可选维度，分别为口癖分析，发言时段分析，tfidf和月度高频词比对。但由于不是所有群员都是高强度水群所以后两者准确性有限。例如两个发言不多的人搬了同一段逆天文案就可能导致tfidf值极具升高。而发言平均没有强调性的话月度高频词则会拾取一些停用词以外的常用词。所以默认权重下这两个的权重偏低。而口癖和发言时段会更具有代表性，不过仍然不够精确，只能作为一个基础的分析工具。



## 使用方法

### 获取QQ聊天记录
老版本PC版QQ：主菜单-消息管理-群聊 右键目标群导出消息记录，保存为.txt文件并放置于项目data文件夹内

### 工具使用命令

```bash
# 基本用法（需要至少开启一个分析维度）
python scripts/analyse.py --tf 

# 开启所有维度分析
python scripts/analyse.py --style --timeslice --tf --monthly=avg 

# 仅启用 TF-IDF 分析
python scripts/analyse.py --tf 

# 设置月度分析模式
python scripts/analyse.py --tf --monthly=avg   # 平均模式
python scripts/analyse.py --tf --monthly=pulse   # 脉冲模式

# 分组模式
python scripts/analyse.py --tf --group=all   #混合
python scripts/analyse.py --tf --group=same   # 同组用户
python scripts/analyse.py --tf --group=cross   # 跨组用户

# 调整权重（格式：style,timeslice,tfidf,monthly）
python scripts/analyse.py --style --timeslice --tf --monthly=avg  --weights=0.2,0.2,0.3,0.3 

# 设置最大分析月数
python scripts/analyse.py --tf --monthly=avg --max-months=6 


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
| `fast` | 使用已有的数据文件（未实现） |

## 备注
目前输入参数没做准确匹配，如果没选--monthly则不要选--max-months。weight保证值之和不超过1