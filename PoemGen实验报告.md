北京邮电大学AI学院实验报告模板

人工智能导论实践

实验报告

实验题目：基于循环神经网络的古诗词自动生成系统

实验序号：________________

姓    名：________________

学    号：________________

日    期：2026年6月9日

自我评分：________________

自我评分说明：A+，A，B+，B，B-，C，D，分别对应分数95、90、85、80、75、70、60

诚信声明

本人郑重承诺：本实验程序和实验报告均是本人或小组独立学习和工作所获得的成果。尽我所知，实验报告中除特别标注的地方外，不包含其他同学已经发表或撰写过的成果；实验程序中对代码工作的任何帮助者所作的贡献均做了明确的说明，并表达了谢意。

如有抄袭，本人原因承担因此而造成的任何后果。

特此声明。

签名：________________

日期：________________

程序引用说明

本实验所用代码，总行数为______，有______%来源于教材，______%来源于网络，______%来源于自己编写。

1、实验简介

本实验基于老师提供的藏头诗生成代码，扩展为完整的古诗词自动生成系统，包含数据下载、模型训练、多模式生成和对比评估。核心功能：

（1）三种生成模式：藏头诗（指定藏头字逐句生成）、续写（仅给定开头自由续写，习题1）、自由生成。
（2）三种模型对比：LSTM（3层，10.9M参数）作为基线，GRU（1层，6.4M）和双层GRU（习题2）进行对比，通过model_type参数切换。
（3）采样策略：temperature + top-k + top-p 三层过滤。
（4）统一CLI接口，train/gen/compare一键切换。

训练在AutoDL平台RTX 4090D GPU上完成，采用BPTT序列分块训练（seq_len=50），三模型50轮总计约20分钟。

相比老师代码的改进：①从仅推理扩展到完整pipeline（下载→预处理→训练→生成→对比）；②显式实现三种RNN架构并公平对比；③新增续写模式；④逐token训练→BPTT序列训练，速度提升约50倍；⑤自动生成对比报告。

2、数据集介绍

数据来源：GitHub chinese-poetry仓库的全唐诗（54,863首），清洗后保留52,817首。构建6,728字字表，含[PAD]/[START]/[END]/[UNK]。每首转为[START]+诗句+[END]的token序列，9:1划分训练/验证集（248万/27.6万tokens）。BPTT训练时按seq_len=50切分，共388 batch。

3、程序框架

程序采用模块化架构，共7个文件：

- config.py：全局Config类，统一管理model_type、embedding_dim(256)、hidden_dim(512)、层数、lr(1e-3)、batch_size(128)、采样参数等。
- data.py：清洗→字表构建→PoetryDataset。PoetryDataset将token序列按seq_len=50切分为(input, target)样本对。
- models.py：PoetryModel统一封装Embedding→RNN→Dropout→Linear。通过model_type参数切换nn.LSTM(3层)/nn.GRU(1层)/nn.GRU(2层)。
- train.py：BPTT训练循环+验证评估，自动保存最佳checkpoint，绘制Loss曲线。
- generate.py：实现藏头(acrostic)/续写(continue)/自由(free)三种生成模式，配合temperature+top-k+top-p三层采样。
- compare.py：自动依次训练三模型，绘制Loss对比图，用相同输入生成对比样本并输出排名报告。
- main.py：基于fire库的统一CLI入口，支持preprocess/train/gen/compare/interactive子命令。

运行流程：download_data.py下载数据 → main.py preprocess预处理(生成poetry.npz) → main.py train训练(产出checkpoints/) → main.py gen生成诗歌 → main.py compare生成对比报告。

4、关键代码实现

（1）模型定义（models.py）

```python
class PoetryModel(nn.Module):
    def forward(self, x, hidden=None):
        emb = self.dropout(self.embedding(x))
        rnn_out, hidden = self.rnn(emb, hidden)
        return self.fc(self.dropout(rnn_out)), hidden
```

通过model_type选择nn.LSTM(3层) / nn.GRU(1层) / nn.GRU(2层)。init_hidden()对LSTM返回(h,c)，对GRU返回h——这是习题2的关键：GRU单隐状态，多层时维度为(num_layers, batch, hidden)。

（2）BPTT序列训练（data.py + train.py）

```python
# Dataset: token序列按50切块
def __getitem__(self, idx):
    s = idx * 50; chunk = self.data[s:s+51]
    return chunk[:-1], chunk[1:]   # 前50=输入, 后50=目标

# 训练: 50步隐状态贯通, BPTT回传梯度
hidden = model.init_hidden(batch_size, device)
output, _ = model(inputs, hidden)
loss = criterion(output.reshape(-1, vocab), targets.reshape(-1))
loss.backward()   # 梯度回传50步
```

（3）习题1续写模式（generate.py）

藏头诗：标点处强制塞入藏头字（老师逻辑）。续写：喂入开头字建上下文→自由采样，不强制替换。

```python
for ch in start_words:            # 建立上下文
    output, hidden = model(token, hidden)
for _ in range(max_len):          # 自由采样
    w = sample_token(logits, temperature, top_k, top_p)
```

（4）采样策略：temperature缩放→top-k截断→top-p nucleus→multinomial采样。

（5）对比框架：从checkpoint读取model_type动态创建正确架构，避免GRU/GRU2权重加载到LSTM模型形状不匹配。

5、最终性能评价

| 模型 | 参数量 | Val Loss | 排名 |
|------|--------|----------|------|
| LSTM (3层) | 10.9M | **4.5572** | 🥇 |
| GRU2 (2层) | ~8.0M | 4.6134 | 🥈 |
| GRU (1层) | 6.4M | 4.6418 | 🥉 |

训练效率：序列分块后每epoch约8秒（388 batch），三模型总计约20分钟。

生成质量（精选样本）：

- 藏头诗"深度学习"：GRU最佳——"深山橫水碧，度嶂清溪流。学水浮雲水，习山橫水濱。"
- 续写"白日"：GRU最佳——"白日，青山雲外山川上。不見江湖無限人，幾迴船動三千里。"
- 自由生成：GRU2最佳——"風波通白日，山色落青雲。日暮青山遠，山寒白草生。長生一千里，一夜不歸歸。"

**结论**：LSTM Loss最低但生成偏短（temperature=0.8对3层过保守）；GRU藏头/续写稳定；GRU2自由模式最流畅完整。综合推荐 **GRU2** 为最终版本。

6、课后习题分析

**习题1**：新增gen_continue模式，与藏头诗的区别——藏头诗在标点处强制替换藏头字；续写仅喂入开头后自由采样。输入"白日"GRU能续写出完整山水诗。

**习题2**：在PoetryModel中接入nn.GRU(num_layers=2)，GRU单隐状态不会与LSTM双状态混淆。双层GRU Loss(4.6134)优于单层(4.6418)，说明加深有效；但略逊于3层LSTM(4.5572)，说明LSTM门控+记忆单元的双状态机制更精细。

7、不足

（1）LSTM生成偏短；（2）生成不稳定，同输入多次运行差异大；（3）仅含唐诗，风格单一；（4）Embedding从零训练，未引入预训练词向量；（5）仅用Val Loss评价，缺乏人工评估。

8、心得体会

从老师的藏头诗推理代码出发，构架了完整的NLP训练/生成/对比pipeline。核心收获：①理解了LSTM与GRU的结构差异及门控机制；②体会到BPTT序列训练的速度和效果双重提升；③认识到"Loss最低≠生成最好"，生成任务必须看实际输出；④公平对比需控制变量；⑤积累了云服务器部署经验。此外temperature调参尤其微妙——太高混乱、太低保守，需反复试。

9、对老师或课程的意见或建议

（略）
