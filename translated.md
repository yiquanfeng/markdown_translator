# DeepEyes：通过强化学习激励图像思考

郑子为$^{1,2*}$，杨迈克$^{1*}$，洪杰克$^{1*}$，赵晨霄$^{1*}$，徐国海$^{1}$，杨乐$^{2}$，沈超$^{2}$，于星$^{1}$

¹ 小红书公司，² 西安交通大学   * 并列贡献者，随机顺序   † 主代码贡献者   ‡ 通讯作者

项目主页

† chenxiao2, xuguohai@xiaohongshu.com, yangle15@xjtu.edu.cn, ziwei.zheng@stu.xjtu.edu.cn, {yangminghao199, jaaackhong}@gmail.com

# 摘要

大视觉-语言模型（VLMs）在多模态理解和推理方面展现出了强大的能力，但它们主要受到基于文本的推理过程的限制。然而，要实现无缝融合视觉和文本推理的机制，这种机制能够模仿人类的认知过程，仍然是一个重大挑战。特别是，如何有效地将先进的视觉输入处理整合到推理机制中仍然是一个开放性的问题。因此，在本文中，我们探索了交错的多模态推理范式，并引入了DeepEyes模型，该模型通过端到端强化学习激励出“用图像进行推理”的能力，而无需依赖冷启动的监督微调（SFT）。值得注意的是，这种能力自然地产生于模型本身，利用其内在的 grounding 能力作为工具，而不是依赖于独立的专用模型。具体而言，我们提出了一种以工具使用为导向的数据选择机制和奖励策略，以鼓励成功使用工具的推理路径。DeepEyes在精细感知和推理基准测试中取得了显著的性能提升，并且在 grounding、幻觉和数学推理任务中也表现出改进。有趣的是，我们观察到了从初始探索到高效准确利用工具的明显演变，以及多种思维方式，这些方式紧密地模仿了人类的视觉推理过程。代码可在 https://github.com/Virusan-Agent/DeepEyes 获取。

# 1 引言

视觉-语言模型（VLMs）的最新进展通过采用长链思维（CoT）方法[1, 2, 3]，实现了对多模态输入的更深层次推理，使这些模型能够处理更复杂的任务。然而，这些模型仍然主要依赖基于文本的推理，其思维过程大多局限于语言模态。相比之下，人类推理自然而然地结合视觉与认知，通过连续的视觉注视从图像中提取信息，这种能力能够支持更准确的知觉决策，在早期人类进化中是生存的关键[4]。尽管一些近期研究提出了预定义的

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/e4327e4427b0fad9bb4cd3a2f7fd93c1eba0413e455bae6eb503a69093c0c420.jpg)  
Figure 1: Interleaved Multi-modal Chain-of-Thought (iMCoT). DeepEyes is incentivized to perform active perception throughout the reasoning process with end-to-end reinforcement learning. workflow-based strategies to incorporate visual information into CoT reasoning [5, 6], the modular designs suffer from suboptimal performance [7].

在最近的重要进展中，OpenAI的o3模型[8]成功地将视觉信息作为动态元素整合到推理过程中。o3通过将推理能力扩展到像人类一样“用图像思考”，突破了语言模态的限制。此外，它在CoT过程中以自然交错的方式结合文本CoT和图像处理工具，解决了协调方面的局限性。这种方法通过无缝整合视觉和文本推理，为推理时计算扩展提供了新的维度，代表了向真正的多模态推理迈出的重要一步。然而，其内部机制仍未向开源社区公开。

在本文中，我们介绍了DeepEyes，这是一个具有“以图像进行思考”能力的模型，该能力通过端到端的强化学习进行激励。这种能力自然产生，无需依赖于单独的专用模型。它直接由结果奖励信号引导，从而消除了以往方法需要进行冷启动监督微调的必要。具体来说，我们将模型的定位能力封装在一个图像缩放工具中，使其能够在智能体框架下通过调用工具函数，主动从原始图像中收集信息。如图1所示，模型自适应地生成图像定位坐标并裁剪相关区域，然后将这些区域连接到当前的推理轨迹中。这使得视觉和文本推理能够无缝融合，实现交错的多模态思维链（iMCoT）。

在早期尝试中，我们观察到模型最初不太愿意使用图像放大工具。此外，早期的探索往往导致选择的放大区域不佳，奖励较低，从而引起训练动态的不稳定性。为了解决这些问题，我们提出了一种数据选择机制，根据样本鼓励工具调用行为的潜力来选择训练样本。此外，我们

设计一种奖励策略，对通过调用工具成功完成任务的轨迹赋予条件性工具使用奖励。我们的消融和分析表明，上述两种策略有助于确保工具使用的效率和准确性得到适当的优化。

与中间步骤不进行任何监督微调不同，我们观察到在强化学习训练过程中，工具调用动态会经历三个明显阶段：（1）初步探索阶段效果有限；（2）随后进入积极且成功的使用阶段；（3）最终发展出具有高度性能的选择性高效利用阶段。这种发展趋势表明，随着工具使用，视觉推理能力逐步掌握。此外还出现了多样的iMCoT推理模式，包括搜索小物件或难以识别的物体、跨区域的视觉对比、通过视觉确认消除不确定性，以及通过关注细节来缓解幻觉现象。这些多样化的推理行为与人类认知过程高度相似，从而显著提升了系统的整体多模态能力。

实验结果表明，DeepEyes可以在多种视觉感知和推理任务中显著提升性能。在高分辨率基准测试中，使用7B模型的DeepEyes在V*上的准确率为90.1%（+18.9%），分别将HR-Bench-4K和HR-Bench-8K的准确率提高了6.3%和7.3%。此外，DeepEyes还在视觉定位、幻觉缓解和数学问题求解等广泛任务中提升了多模态能力。

主要贡献总结如下：

- 我们通过端到端强化学习激励并增强图像思维能力，从而形成iMCoT，能够无缝融合图文推理，无需冷启动的监督微调（SFT）或作为外部工具的独立专用模型。- 为了更好地激励模型的推理行为，我们引入了面向工具使用的数据选择方法以及一种奖励策略，该策略强烈鼓励借助工具解决问题。实验表明，这两个组成部分对iMCoT的进展都有显著贡献。- 我们揭示了iMCoT引人注目的强化学习训练动态，其中工具调用行为经历了不同的阶段，从最初的工具探索逐渐发展为高效且准确的工具利用。我们还观察到多样的推理模式，如视觉搜索、比较和确认等。

# 2 相关工作

多模态大语言模型。多模态大语言模型（MLLMs）已从早期松散结合视觉编码器与语言模型的系统，通过联合训练发展为更集成的架构。像BLIP-2 [9]和LLaVA [10, 11]这样的方法通过使用查询转换器或轻量级投影器将图像特征投射到冻结大语言模型的潜在空间中，来对齐视觉和语言模态，从而实现视觉问答和指令遵循等任务。为解决分辨率限制问题，AnyRes [12, 13]等方法允许使用灵活的图像尺寸并增强视觉保真度。这些进展已催生出强大的开源模型，包括LLaVA [14, 15, 16, 17, 18]、Qwen-VI [19, 20, 21]和InternVL [22, 23, 24]系列。同时，像Flamingo [25]、mPLUG-Owl [26, 27, 28]和GPT-4V [29]这样的大规模模型旨在统一视觉-语言理解，引入了专家混合[30,31,32]或图像生成[33,34]等机制。然而，这些模型缺乏思维链等推理能力以及测试时的可扩展性[35,36,37]，仍存在感知与推理解耦的问题。

视觉-语言模型推理。现有的多模态链式推理（MCoT）方法主要分为两类。早期方法依赖于预定义的工作流程、分阶段程序或辅助模型[38, 39, 40]，通常专注于目标区域定位[41, 42, 43, 44]、潜在特征再生[45, 46]和外部知识整合[6, 47]以提高互操作性。受LLMs中长链式推理的广泛研究[48]启发，基于强化学习的推理方法在多模态大语言模型（MLLMs）中日益受到关注[49, 50, 51]。这些方法主要通过将文本推理能力扩展到空间推理[52]、目标识别[53]和语义分割[54]等多个多模态任务。与之前硬编码推理流程或直接扩展文本链式推理的方法不同，我们的方法使模型能够自主决定何时以及如何整合视觉输入。通过结果奖励信号的引导，在推理过程中动态调整视觉探索，从而实现更灵活的处理流程。

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/b4e1b523645e96db6a174ae7f579a6cccf0798206702e740eacfdeba25dd7e75.jpg)  
Figure 2: Overview of DeepEyes. Our model itself decides whether to perform a second perception via zoom-in by generating grounding coordinates and cropping relevant regions, or to answer directly.

# 3 方法

在本节中，我们首先在第3.1节中概述所提出的DeepEyes。端到端的强化学习流程及其相应的奖励设计在3.2节中介绍。第3.3节介绍了我们的数据收集和数据选择机制。

# 深眸

DeepEyes 是一个统一的多模态智能体，能够通过 iMCoT 推理过程实现“以图像进行思考”。这种能力源于模型本身在视觉定位和动作决策规划方面的原生能力，并通过使用结果奖励信号进行端到端强化学习训练进一步激励和增强，从而消除了对冷启动监督微调的需求。

如图2所示，给定用户问题和图像I₀作为输入，DeepEyes可以在每一步文本CoT推理后自主决定是直接绘制答案，还是调用图像放大功能以进行进一步的图像检查。图像放大功能以边界框坐标列表作为输入，并输出指定区域内的裁剪图像。返回的裁剪图像（如I_{t1}和I_{t2}）会追加至当前轨迹，使模型能够基于所有先前的上下文进行推理。在得出最终答案前，DeepEyes可根据需要多次调用图像放大功能。这种迭代交互方式使得模型能够实现细粒度的感知，尤其是在图像中相关对象较小、模糊或难以辨认时。在强化学习训练阶段，奖励优化策略梯度应用于整个轨迹，从而实现对所有文本CoT和动作决策规划的端到端联合优化。

与基于工作流程或纯文本推理的先前工作相比，我们的iMCoT提供了几个显著优势。(1) 训练简便性。先前基于工作流程的方法依赖大量的监督微调数据，而获取这些数据具有挑战性，相比之下，我们的iMCoT只需问题-答案对，降低了数据收集的复杂性。(2) 增强的通用性。基于工作流程的模型受到其特定任务的手动设计约束，导致难以泛化到其他任务。而我们的iMCoT通过强化学习，在多种任务中动态选择最优推理过程，展现出稳健的泛化能力。(3) 统一优化。我们的iMCoT通过端到端训练实现了联合优化，从而确保系统的全局最优性。与单独优化每个组件通常导致次优性能相比，这种方法更有效。(4) 多模态集成。相较于纯文本推理，我们的iMCoT自然地交织视觉与文本信息，将视觉元素与

文本推理以实现更准确的感知决策。（5）原生工具调用。原生的“图像思考”能力可直接优化工具的使用效率和准确性，这是之前推理范式所无法实现的。

# 3.2 智能体强化学习

展开公式。在传统的仅使用文本思维链（CoT）的强化学习中，马尔可夫决策过程（MDP）将状态定义为输入提示的标记以及模型到当前步骤为止生成的所有标记。动作被定义为序列中的下一个标记。相比之下，智能体强化学习通过引入来自外部函数调用的观察标记来扩展这一公式，而不是来自模型自身。这些观察标记被添加到当前的展开序列中，并作为下一步骤的输入反馈给模型。

我们对iMCoT的MDP定义形式化如下。在每一步骤$t$，iMCoT的状态$s_t$定义为：

$$
s_{t} = {(X_{0},I_{0}),(X_{1},I_{1}),\ldots ,(X_{t},I_{t})} = {\mathbf{X}*{\leq t};\mathbf{I}*{\leq t}} , \tag{1}
$$

其中 $\mathbf{X}$*{\leq t} = {X_1,\ldots ,X_t}$  represents the accumulated sequence of text tokens before step  $t$ , and  $\mathbf{I}*{\leq t} = {I_1,\ldots ,I_t}$  represents the image observation tokens before step  $t$ . We omit other related special tokens that are not generated by VLM itself for simplicity. Given the state  $s_t$ , the action  $a_t \sim \pi_\theta (a \mid s_t)$  is sampled from the VLM policy  $\pi_\theta$ , serving as the next input token. This iMCoT continues to interleave until either an answer is generated or the maximum number of tool calls is reached. Note that the text tokens  $\mathbf{X}*{\leq t}$  and image tokens  $\mathbf{I}*{\leq t}$  are interleaved in the states. All observation tokens are considered as a whole, which does not contribute to the loss computation.

奖励设计。在多模态环境中，稀疏且以结果为导向的奖励信号对于引导视觉-语言模型进行有效推理和决策至关重要。鉴于中间视觉动作缺乏步骤级监督，我们采用了一种奖励设计，该设计基于最终结果质量与战略性工具使用来评估推理轨迹。

总奖励由三部分组成：准确性奖励 $R_{\mathrm{acc}}$、格式奖励 $R_{\mathrm{format}}$ 和条件工具使用奖金 $R_{\mathrm{tool}}$。准确性奖励用于评估最终答案是否正确，而格式奖励会对结构混乱的输出进行惩罚。只有当模型生成了正确答案并在轨迹中调用了至少一个外部感知工具时，才会获得工具使用奖金。形式上，给定一个推理轨迹 $\tau$，总奖励定义为：

$$
R(\tau) = R_{\mathrm{acc}}(\tau) + R_{\mathrm{form}}(\tau) + \mathbb{I}*{R*{\mathrm{acc}}(\tau) > 0}\cdot R_{\mathrm{tool}}(\tau), \tag{2}
$$

其中 $\mathbb{I}$*{R*{\mathrm{acc}}(\tau) > 0}$  is the indicator function which takes the value of 1 only when  $R_{\mathrm{acc}}(\tau) > 0$ . We find that directly rewarding the model for tool usage is essential to promote perception- aware reasoning (see Section 4.3). The tool reward is conditional: it only applies when the final answer is correct and at least one tool is used during the trajectory. This encourages the model to invoke tools meaningfully when they contribute to successful task completion, rather than as arbitrary or redundant actions.

优化。对于强化学习算法，我们采用组相对策略优化（GRPO）[55]，已被证明在多种任务中既有效又高效。对于多轮代理轨迹，我们应用逐词损失掩码，以忽略模型未生成的观测标记的损失。

# 3.3 训练数据

数据收集。我们的数据收集遵循三个基本原则：（1）多样的任务和图像分布。我们采用多样化数据来增强iMCoT的泛化能力。（2）工具有效性。我们选择工具使用能够明显提高准确性的场景。（3）推理能力提升。我们精心挑选能够有效提升模型推理能力的数据。因此，我们的训练数据集包括三个互补的组成部分：细粒度数据、图表数据和推理数据。细粒度数据选自$V^*$训练集的一部分[41]，重点关注高分辨率图像和详细感知问题，以最大化工具的有效性。ArxivQA[56]中的图表数据包含合成的图表和图形图像，以增强视觉元素的多样性。对于推理数据，我们引入了ThinkLite-VL[57]数据集，以拓展任务多样性并增强模型的分析能力。我们数据的更详细分析见附录B。

表1：高分辨率基准测试结果。E2E表示模型是否为端到端（无需人工定义的工作流程）。*表示结果由我们自行复现。

<table><tr><td rowspan="2">Model</td><td rowspan="2">E2E</td><td rowspan="2">Param Size</td><td colspan="3">V* Bench [41]</td><td colspan="3">HR-Bench 4K [59]</td><td colspan="3">HR-Bench 8K [59]</td></tr><tr><td>Attr</td><td>Spatial</td><td>Overall</td><td>FSP</td><td>FCP</td><td>Overall</td><td>FSP</td><td>FCP</td><td>Overall</td></tr><tr><td>GPT-4o [60]</td><td>✓</td><td>-</td><td>-</td><td>-</td><td>66.0</td><td>70.0</td><td>48.0</td><td>59.0</td><td>62.0</td><td>49.0</td><td>55.5</td></tr><tr><td>o3 [8]</td><td>✓</td><td>-</td><td>-</td><td>-</td><td>95.7</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>SEAL [41]</td><td>✘</td><td>7B</td><td>74.8</td><td>76.3</td><td>75.4</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>DyFo [44]</td><td>✘</td><td>7B</td><td>80.0</td><td>82.9</td><td>81.2</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>ZoomEye [61]</td><td>✘</td><td>7B</td><td>93.9</td><td>85.5</td><td>90.6</td><td>84.3</td><td>55.0</td><td>69.6</td><td>88.5</td><td>50.0</td><td>69.3</td></tr><tr><td>LLaVA-OneVision [62]</td><td>✓</td><td>7B</td><td>75.7</td><td>75.0</td><td>75.4</td><td>72.0</td><td>54.0</td><td>63.0</td><td>67.3</td><td>52.3</td><td>59.8</td></tr><tr><td>Qwen2.5-VL* [58]</td><td>✓</td><td>7B</td><td>73.9</td><td>67.1</td><td>71.2</td><td>85.2</td><td>52.2</td><td>68.8</td><td>78.8</td><td>51.8</td><td>65.3</td></tr><tr><td>Qwen2.5-VL* [58]</td><td>✓</td><td>32B</td><td>87.8</td><td>88.1</td><td>87.9</td><td>89.8</td><td>58.0</td><td>73.9</td><td>84.5</td><td>56.3</td><td>70.4</td></tr><tr><td rowspan="2">DeepEyes 
△ (vs Qwen2.5-VL 7B)</td><td>✓</td><td>7B</td><td>91.3</td><td>88.2</td><td>90.1</td><td>91.3</td><td>59.0</td><td>75.1</td><td>86.8</td><td>58.6</td><td>72.6</td></tr><tr><td>-</td><td>-</td><td>+17.4</td><td>+21.1</td><td>+18.9</td><td>+6.1</td><td>+6.8</td><td>+6.3</td><td>+10.0</td><td>+6.8</td><td>+7.3</td></tr></table>

表2：基础定位与幻觉基准测试结果。我们比较了DeepEyes与开源MLLMs在多个基础定位和幻觉基准测试上的表现。* 表示结果由我们自行复现。

<table><tr><td rowspan="2">Model</td><td rowspan="2">Param Size</td><td rowspan="2">refCOCO</td><td rowspan="2">refCOCO+</td><td rowspan="2">refCOCOg</td><td rowspan="2">ReasonSeg</td><td rowspan="2" colspan="5">POPE Adversarial Popular Random Overall</td></tr><tr></tr><tr><td>LLaVA-OneVision [62]</td><td>7B</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>88.4</td></tr><tr><td>Qwen2.5-VL [58]</td><td>7B</td><td>90.0</td><td>84.2</td><td>87.2</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Qwen2.5-VL* [58]</td><td>7B</td><td>89.1</td><td>82.6</td><td>86.1</td><td>68.3</td><td>85.9</td><td>86.5</td><td>87.2</td><td>85.9</td><td></td></tr><tr><td rowspan="2">DeepEyes 
△ (vs Qwen2.5-VL 7B)</td><td>7B</td><td>89.8</td><td>83.6</td><td>86.7</td><td>68.6</td><td>84.0</td><td>87.5</td><td>91.8</td><td>87.7</td><td></td></tr><tr><td>-</td><td>+0.7</td><td>+1.0</td><td>+0.6</td><td>+0.3</td><td>-1.9</td><td>+1.0</td><td>+4.6</td><td>+1.8</td><td></td></tr></table>

表3：多模态推理基准的结果。我们在多个多模态推理基准上评估了我们的模型。*表示结果由我们自行复现，表示结果复制自[63]。

<table><tr><td>Model</td><td>Param Size</td><td>Math 
Vista [64]</td><td>Math 
Verse [65]</td><td>Math 
Vision [66]</td><td>We 
Math [67]</td><td>Dyna 
Math [68]</td><td>Logic 
Vista [69]</td></tr><tr><td>LLaVA-OneVision [62]</td><td>7B</td><td>58.6†</td><td>19.3†</td><td>18.3†</td><td>20.9†</td><td>-</td><td>33.3†</td></tr><tr><td>Qwen2.5-VL [58]</td><td>7B</td><td>68.2</td><td>49.2</td><td>25.1</td><td>35.2†</td><td>-</td><td>44.1†</td></tr><tr><td>Qwen2.5-VL* [58]</td><td>7B</td><td>68.3</td><td>45.6</td><td>25.6</td><td>34.6</td><td>53.3</td><td>45.9</td></tr><tr><td rowspan="2">DeepEyes 
△ (vs Qwen2.5-VL 7B)</td><td>7B</td><td>70.1</td><td>47.3</td><td>26.6</td><td>38.9</td><td>55.0</td><td>47.7</td></tr><tr><td>-</td><td>+1.9</td><td>+1.7</td><td>+1.0</td><td>+4.3</td><td>+1.7</td><td>+1.8</td></tr></table>

数据选择。我们的工具使用导向的数据选择策略包括四个关键步骤：（1）管理难度：我们使用Qwen2.5-VL-7B [58] 为每个问题生成8个回答，并基于准确性来估计难度。准确性为0或1的样例被排除，因为它们要么过于困难，要么过于简单，无法有效进行学习。（2）构建问题格式：我们将原始问题重新格式化为开放式问题，排除那些无法可靠转换的问题。（3）确保可验证性：我们剔除无法正确验证的数据，例如答案不正确或无法阅读的问题。（4）促进工具集成：我们实施一个额外的过滤步骤，以优先选择通过工具调用能提供更高信息增益的样例。我们选择模型在单轮交互中给出错误答案，但在使用真实标注的裁剪区域时能正确回答的样例，突出显示视觉工具使用最有益的情况。具体来说，图表数据会免除工具集成过滤流程，而推理数据则保留原本的形式，因为它们已经过严格处理。通过这一全面的数据选择策略，我们构建了一个高质量数据集，特别优化用于开发和提升具备工具意识的视觉推理能力。

# 4 实验

# 4.1 设置

4.1 实验设置：基线模型与基准测试。为了全面评估DeepEyes的效果，我们将其与三类基线模型进行比较：(1) 先进的专有模型，包括GPT-4o [60] 和 o3 [8]；(2) 最先进的开源模型，如LLaVA-OneVision [62] 和 Qwen2.5-VL [58]；以及 (3) 明确设计了工作流的方法，如SEAL [41]、DyFo [44] 和 ZoomEye [61]。由于需要精细视觉理解的任务自然凸显了…

为了评估iMCoT的优势，我们首先在高分辨率基准测试中对DeepEyes进行验证。随后，我们通过在定位和幻觉基准测试中的表现，展示iMCoT对通用视觉能力的提升。此外，我们还采用通用推理基准测试对其有效性进行验证。

训练细节。我们在H100 GPU上使用GRPO对Qwen2.5-VL-7B进行80次迭代训练。每个批次采样256个提示，每个提示生成16个样本，最多调用6次工具。我们将KL系数设为0.0，最大响应长度定义为20480个令牌。

# 4.2 主要结果

高分辨率基准测试。高分辨率基准测试包括$V^{*}$  [41] and HR- Bench [59], feature images with very high resolutions ranging from 2K to 8K. Additionally, the target objects referred to in the questions are often quite small in these images, potentially occupying only one or two hundred pixels. The extreme resolution combined with the small size of objects makes it extremely challenging for VLMs to accurately locate the target objects, frequently resulting in incorrect responses. As shown in Table 1, our model achieves exceptional performance on high- resolution benchmarks and significantly outperforms existing open- source models, with results that surpass even manually engineered and complex workflows [41, 44, 61]. Compared to Qwen2.5- VL 7B, our model achieves remarkable performance gains of  $18.9%$  and  $7.3%$  on  $V^{*}$  Bench [41] and HR- Bench [8K [59] respectively, which demonstrates the critical importance of visual reasoning ability of "thinking with images" for high- resolution perception. Notably, without complex pipeline design or an elaborate training process, we can successfully unlock this capability through simple RL.

grounding和幻觉基准测试。此外，多模态CoT还能增强通用的视觉能力。我们在 grounding（refCOCO [70]、refCOCO+ [70]、refCOCOg [71] 和 ReasonSeg [72]）以及 hallucination（POPE [73]）基准测试中对我们的模型进行了评估。从表2可以看出，我们的模型在 grounding 任务中取得了更高的准确率，并在减少幻觉方面表现出显著的提升。这种改进源于我们的模型在视觉推理过程中能够专注于特定的兴趣区域，并对这些裁剪区域进行详细分析，从而更有信心地确认物体的存在或缺失。结果表明，iMCoT不仅能提高高分辨率感知能力，还通过提供对视觉内容更全面的关注和验证机制，增强了模型的通用可靠性。

多模态推理基准测试。此外，我们的模型还表现出强大的推理能力。我们在多个推理基准测试中对模型进行了评估，并将结果与先前模型进行比较，见表3。由于引入了思维链，我们的模型在多个多模态推理基准测试中实现了性能的全面提升。

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/ea1fbd64d29b64772747246fa64491f9d7871b8f04d5e22b11a454f5b7914b6b.jpg)  
Figure 3: Training dynamics of DeepEyes. s1/2/3 represent different stages.

# 4.3 主要发现：从随意工具使用者到熟练工具大师

训练动态。为了深入了解模型在整个端到端强化学习过程中的行为，我们对细粒度数据进行了详细分析。鉴于细粒度数据包含与目标答案高度对齐的真实边界框，我们使用交并比（Intersection-over-Union，IoU）来量化模型裁剪的准确性。在图3中，我们观察到模型与工具交互方式的明显转变。这种演变经历了三个明确的阶段，每个阶段都反映了工具使用在模型推理中更加有效的整合过程：

- 阶段1：初始工具探索（步骤0-20）模型开始通过响应系统提示来调用工具，但缺乏连贯或有效的使用策略。工具调用次数和响应

长度明显增加，表明其具有探索性行为。然而，grounding IoU仍保持较低水平，表明该模型经常调用工具却未能成功地将检索到的信息与视觉上下文关联起来。这一阶段以反应性的试错行为为特征，模型主要是在无外部指导的情况下探测可用工具的实用性。有趣的是，在8到20步之间，响应长度出现了显著下降，因为模型开始减少冗长的图像描述和与工具相关的意图陈述，同时学习基本的工具使用技能。

- 阶段2：高频工具使用（步骤20-45）模型进入积极使用工具的阶段，频繁调用工具以最大程度提高答案正确率和工具奖励。这种策略在所有关键性能指标上都带来了显著提升，包括定位交并比（IoU）和准确率。更长的响应内容和更高的工具调用频率表明模型采用了“广域搜索”策略：不再依赖内部推理，而是通过过度查询环境来外化视觉推理过程。这反映了模型处于一个过渡阶段，开始认识到工具的功能相关性，但尚未学会高效使用工具。

- 阶段3：高效工具利用（步骤45-80）模型转向更选择性和精确的工具使用，减少了工具调用的频率和响应长度，同时保持了较高的场景理解和任务准确性。这种行为表明模型已经内化了一个更加紧凑的视觉-语言策略：它现在不再将工具作为“拐杖”，而是作为一种辅助资源，仅在必要时才调用。通过较少的工具调用实现高场景理解IoU，反映出隐式规划机制的出现，即模型首先在内部缩小可能的视觉范围，然后选择性地利用工具来确认或细化其假设。

训练过程从广泛探索逐渐转向有针对性的利用，展示了模型学习使用工具并优化以获得奖励的能力。工具使用成为模型推理的重要组成部分，通过端到端训练与策略共同进化。这些策略突显了增强工具的视觉-语言模型在可扩展、可解释的多模态推理方面的潜力。

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/300fa6b9d9ae31d915a566d3d85271166b9d6e7c9bbb852ff38528702917a631.jpg)  
Figure 4: Training dynamics w.r.t. tool reward.

图5：关于工具奖励的评估。

<table><tr><td>Method</td><td>V*</td><td>HR-8k</td><td>HR-8k</td></tr><tr><td>w/o Tool Reward</td><td>87.4</td><td>53.4</td><td>55.4</td></tr><tr><td>Unconditional Reward</td><td>87.4</td><td>72.1</td><td>71.8</td></tr><tr><td>Conditional Reward</td><td>90.1</td><td>75.2</td><td>72.6</td></tr></table>

工具奖励。公式2中的奖励设计包含一种条件性工具奖励，只有当模型使用定位工具正确回答问题时，才会获得额外奖励。该机制对于鼓励有效且有目的的工具使用至关重要。作为对比，我们尝试去除工具奖励（无工具奖励）并去除其对任务准确率的依赖（无条件奖励）。这些变体的训练动态和评估结果如图4和表5所示。从结果来看，当不提供工具奖励时，模型会迅速减少对工具的依赖，最终完全停止使用工具。相比之下，引入不依赖正确性的工具奖励有助于维持基础的工具使用水平，但行为保持静态，无法随时间提升。模型对适应或探索更复杂的推理策略缺乏动力。另一方面，当工具奖励依赖于生成正确回答时，模型逐步增加工具使用频率，并生成更长、更具信息量的响应，这表明工具已更深入地整合到其推理过程中。这些训练行为的差异在评估结果中得到了清晰体现。条件性工具奖励取得了最高的准确率，优于无奖励或无条件奖励的设置。这表明，仅对工具使用进行奖励是不够的；真正推动DeepEyes产生智能且有效行为的是将奖励与有意义的结果对齐。

思维模式。在这里，我们分析在端到端强化学习训练过程中出现的多种思维模式，展示模型如何以模仿人类视觉认知的方式将其视觉工具整合到推理过程中，并根据任务需求调整这些工具的使用方式。可以识别出四种主要模式：

- 视觉搜索 当面对单一观测无法解决的复杂问题时，模型会使用放大工具扫描图像的不同区域，收集视觉线索并通过推理这些线索得出可靠的结论（图7）。

表4：对iMCoT的消融研究。我们将使用纯文本CoT和iMCoT进行的强化学习训练结果在相同的数据集上进行比较。

<table><tr><td rowspan="2">Model</td><td rowspan="2">Attr</td><td colspan="2">V* Bench</td><td colspan="3">HR-Bench 4K</td><td colspan="3">HR-Bench 8K</td></tr><tr><td>Spatial</td><td>Overall</td><td>FSP</td><td>FCP</td><td>Overall</td><td>FSP</td><td>FCP</td><td>Overall</td></tr><tr><td>Qwen2.5-VL [58]</td><td>73.9</td><td>67.1</td><td>71.2</td><td>85.2</td><td>52.2</td><td>68.8</td><td>78.8</td><td>51.8</td><td>65.3</td></tr><tr><td>RL w. Text-only CoT</td><td>90.4</td><td>85.5</td><td>88.5</td><td>92.3</td><td>58.5</td><td>75.4</td><td>69.3</td><td>52.3</td><td>60.8</td></tr><tr><td>DeepEyes</td><td>91.3</td><td>88.2</td><td>90.1</td><td>91.3</td><td>59.0</td><td>75.1</td><td>86.8</td><td>58.5</td><td>72.6</td></tr></table>

表5：训练数据的影响。Fine 表示细粒度数据。HR 表示 HR-Bench。行 $# 0$ 是 Qwen2.5-VL 7B 的原始得分。

<table><tr><td rowspan="2">#</td><td rowspan="2">Time</td><td rowspan="2">Reason</td><td rowspan="2">Chart</td><td colspan="3">High-Resolution</td><td colspan="2">Basic VL Capability</td><td colspan="2">Reasoning</td></tr><tr><td>V* Bench</td><td>HR-4K</td><td>HR-8K</td><td>ReasonSeg</td><td>POPE</td><td>MathVista</td><td>MathVerse</td></tr><tr><td>0</td><td></td><td></td><td></td><td>71.2</td><td>68.8</td><td>65.3</td><td>68.3</td><td>85.9</td><td>68.2</td><td>45.6</td></tr><tr><td>1</td><td>✓</td><td></td><td></td><td>86.9</td><td>68.9</td><td>67.3</td><td>69.0</td><td>86.6</td><td>67.0</td><td>42.9</td></tr><tr><td>2</td><td>✓</td><td></td><td></td><td>91.6</td><td>74.1</td><td>71.0</td><td>69.1</td><td>88.1</td><td>64.7</td><td>41.3</td></tr><tr><td>3</td><td>✓</td><td>✓</td><td></td><td>91.6</td><td>73.8</td><td>70.5</td><td>68.6</td><td>88.8</td><td>67.7</td><td>43.8</td></tr><tr><td>4</td><td>✓</td><td></td><td></td><td>90.1</td><td>74.6</td><td>74.6</td><td>68.5</td><td>87.9</td><td>64.6</td><td>38.1</td></tr><tr><td>5</td><td>✓</td><td>✓</td><td>✓</td><td>90.1</td><td>75.1</td><td>72.6</td><td>68.6</td><td>87.7</td><td>70.1</td><td>47.3</td></tr></table>

视觉比较 在处理多个图像或物体的细粒度理解时，模型会依次对每个图像或物体进行放大，从而在得出最终结论之前允许进行近距离的观察和比较（图8）。

视觉确认 在某些情况下，模型一开始存在不确定性，但通过放大图像细节来收集证据并解决疑虑，从而逐渐建立起信心（图9）。

幻觉缓解 虽然视觉-语言模型有时会产生幻觉，但调用放大工具有助于模型关注视觉细节，从而减轻幻觉现象。（图10）

# 4.4 消融实验

交替式多模态思维链。为了验证iMCoT的有效性，我们基于纯文本思维链，使用相同的训练数据集通过端到端强化学习来训练Qwen2.5-VL-7B模型。如表4所示，仅使用文本的思维链推理也提升了模型的感知能力。然而，我们观察到在极高分辨率图像（HR-Bench 8K）上的表现较差。这种限制可能源于训练数据中缺乏这种图像尺寸，导致这些图像被视为分布外样本，从而降低了模型的有效性。相比之下，DeepEyes将工具使用无缝地集成到推理过程中，有效地克服了分辨率限制，并在分析极高分辨率图像时表现出更优越的性能。

训练数据。我们进一步研究了不同训练数据的影响，并在表5中报告了结果。首先，使用细粒度数据（#2）进行训练显著提高了模型处理高分辨率图像的能力，而在未过滤数据（#1）上的实验几乎没有任何提升（在HRBench-4K上仅提升0.1%），这强调了我们以工具使用为导向的数据选择的必要性和有效性。此外，仅使用感知数据进行训练会导致推理能力的灾难性遗忘。加入推理数据（#3）可以部分缓解此遗忘问题，帮助模型保留一些数学推理能力的同时，仍然提升其在高分辨率感知任务上的表现。进一步地，加入图表数据（#4）扩大了训练图像的多样性，引入了新的视觉元素和结构。图表数据中的许多问题涉及理解多个图像元素之间的关系，这扩展了任务的多样性。这种增加的多样性通过让模型接触更复杂的相互关系推理场景，进一步增强了模型的思考能力。第#2、#3、#4行的结果清楚地表明了每种数据类型的互补性优势。高分辨率数据提高了感知能力，推理数据有助于保持关键的推理能力，而图表数据则扩展了对视觉关系的理解。因此，我们结合这些互补的数据源（#5），以更有效地、更全面地激活模型的视觉思考能力。

# 5 结论

5 结论  
在本文中，我们介绍了 DeepEyes，这是一种通过端到端强化学习训练的视觉-语言模型，能够无缝地将视觉输入与文本推理相结合，形成iMCoT。与之前的方法不同，DeepEyes 实现这一行为无需合成推理轨迹或外部专用模型。为了引导其推理行为，我们提出了以工具使用为导向的数据筛选方法和一种奖励策略，以促进高效的工具辅助问题解决。在训练过程中，模型的工具使用从最初的盲目探索逐步发展为高效的利用，同时准确率和视觉注意力也得到提升。DeepEyes 展现了多样化的推理行为，如视觉搜索和比较，并且仅使用一个7B规模的模型便在多个基准测试中取得了具有竞争力的结果。

# 参考文献

参考文献[1] Kimi团队，杜盎刚，高博飞，邢博威，姜昌举，陈程，李成，肖晨君，杜晨壮，廖彩虹等. Kimi k1.5：使用大型语言模型进行强化学习的扩展. arXiv预印本 arXiv:2501.12599, 2025. [2] Kimi团队，杜盎刚，尹博宏，邢博威，曲博文，王博文，陈程，张晨林，杜晨壮，魏矗等. Kimi-VL技术报告. arXiv预印本 arXiv:2504.07491, 2025. [3] 郭东，吴凡明，朱飞达，冷福星，石广，陈浩彬，樊浩奇，王健，江建宇，王嘉伟等. Seed1.5-VL技术报告. arXiv预印本 arXiv:2505.07062, 2025. [4] Jiri Najemnik和Wilson S Geisler. 视觉搜索中的最佳眼动策略. 自然, 434(7031):387-391, 2005. [5] 尹浩, 钱生举, 肖涵, 宋广禄, 宗卓凡, 王乐天, 刘雨, 李宏生. Visual-COT：通过全面的数据集和基准测试推进链式推理的多模态语言模型. 在神经信息处理系统进展中, 37:8612-8642, 2024. [6] 孙广炎, 金明宇, 王正廷, 王成龙, 马思琪, 王启帆, 耿彤, 吴英暖, 张永峰, 刘东芳. 视觉代理作为快速和慢速思考者. arXiv预印本 arXiv:2408.08862, 2024. [7] Stephane Ross, Geoffrey Gordon和Drew Bagnell. 模仿学习和结构化预测到无悔在线学习的约简. 在第十四届人工智能与统计国际会议论文集, 627-635页. JMLR研讨会和会议论文集, 2011. [8] OpenAI. 用图像思考. https://openai.com/index/thinking- with- images/, 2025. [9] Li Junnan, Li Dongxu, Savarese Silvio和Hoi Steven. BLIP-2：使用冻结的图像编码器和大语言模型进行语言-图像预训练的启动. 在机器学习国际会议论文集, 19730-19742页. PMLR, 2023. [10] Liu Haotian, Li Chunyuan, Wu Qingyang和Lee Yong Jae. 视觉指令调优. 在NeurIPS中, 2023. [11] Liu Haotian, Li Chunyuan, Li Yuheng和Lee Yong Jae. 改进的基础模型通过视觉指令调优. 2023. [12] Liu Haotian, Li Chunyuan, Li Yuheng, Li Bo, Zhang Yuanhan, Shen Sheng和Lee Yong Jae. LLaVA-Next：改进的推理、OCR和世界知识. 2024. [13] Chen Kezhen, Thapa Rahul, Chalamala Rahul, Atihwaratkun Ben, Shuaiwen Leon Song和Zou James. Dragonfly：多分辨率缩放加速大型视觉-语言模型. arXiv电子预印本, 页码 arXiv-2406, 2024. [14] Liu Shilong, Cheng Hao, Liu Haotian, Zhang Hao, Li Feng, Ren Tianhe, Zou Xueyan, Yang Jianwei, Su Hang, Zhu Jun等. LLaVA-Plus：学习使用工具创建多模态代理. 在欧洲计算机视觉会议论文集, 126-142页. Springer, 2024. [15] Guo Zonghao, Xu Ruyi, Yao Yuan, Cui Junbo, Ni Zanlin, Ge Chunjiang, Chua Tat-Seng, Liu Zhiyuan和Huang Gao. LLaVA-UHD：能够感知任何纵横比和高分辨率图像的语言-视觉模型. 在欧洲计算机视觉会议论文集, 390-406页. Springer, 2024. [16] Zhang Shaolei, Fang Qingkai, Yang Zhe和Feng Yang. LLaVA-Mini：具有一个视觉标记的高效图像和视频大 多模态模型. arXiv预印本 arXiv:2501.03895, 2025.

[17] 林斌，叶阳，朱斌，崔家曦，宁慕安，金鹏，袁丽。Video-Llava：通过投影前对齐学习联合视觉表示。arXiv预印本 arXiv:2311.10122，2023。[18] 李春渊，黄克利夫，张胜，须山直人，刘浩天，杨建伟，Naumann Tristan，Poon Hoifung，高健峰。Llava-Med：在一天内训练一个面向生物医学的大语言和视觉助手。神经信息处理系统进展，36:28541-28564，2023。[19] 白金泽，白帅，褚云飞，崔泽宇，党凯，邓晓东，范阳，葛文彬，韩宇，黄飞等。Qwen技术报告。arXiv预印本 arXiv:2309.16609，2023。[20] 王鹏，白帅，谭世楠，王世杰，范志浩，白金泽，陈 keqin，刘学京，王佳琳，葛文彬等。Qwen2-VL：在任何分辨率下增强视觉-语言模型对世界的感知。arXiv预印本 arXiv:2409.12191，2024。[21] 杨安，杨宝松，张奔城，惠斌元，郑波，余博文，李程远，刘得亨，黄飞，魏浩然等。Qwen2.5技术报告。arXiv预印本 arXiv:2412.15115，2024。[22] 陈哲，吴嘉楠，王文海，苏伟杰，陈国，邢森，钟慕言，张庆龙，朱西周，卢乐伟等。InternVL：扩展视觉基础模型并实现通用视觉语言任务的对齐。在IEEE/CVF计算机视觉与模式识别会议论文集中，页码24185-24198，2024。[23] 高张伟，陈哲，崔尔飞，任艺明，王维云，朱金国，田浩，叶圣龙，何俊俊，朱西周等。Mini-InternVL：一种灵活的具有5%参数和90%性能的多模态口袋模型。视觉智能，2(1):1-17，2024。[24] 卢东晨，孙雨尧，张子路，黄立平，曾建亮，舒茂，曹霍。InternVLX：通过高效的视觉token压缩推进和加速InternVL系列。arXiv预印本 arXiv:2501.21307，2025。[25] Alayrac Jean-Baptiste，Donahue Jeff，Luc Pauline，Miech Antoine，Barr Iain，Hasson Yana，Lenc Karel，Mensch Arthur，Millican Katherine，Reynolds Malcolm等。Flamingo：用于少样本学习的视觉语言模型。神经信息处理系统的进展，35:23716-23736，2022。[26] 叶清浩，徐海翔，徐国海，叶家博，严明，周奕扬，王俊阳，胡安雯， Shi Pengcheng， Shi Yaya 等。mplug-owl：通过模块化将大型语言模型赋能多模态。arXiv预印本 arXiv:2304.14178，2023年。[27] 叶清浩，徐海翔，叶家博，严明，胡安雯，刘浩伟，钱其，张 ji，黄飞。mplug-owl2：通过模态协作革新多模态大语言模型。在IEEE/CVF计算机视觉与模式识别会议论文集，页码13040-13051，2024。[28] 叶家博，徐海翔，刘浩伟，胡安雯，严明，钱其，张 ji，黄飞，周景仁。mplug-owl3：实现多模态大语言模型中的长图像序列理解。arXiv预印本 arXiv:2408.04840，2024。[29] 杨正文，李林杰，林凯，王建峰，Lin Chung-Ching，刘子程，王丽娟。Imms的黎明：与GPT-4V（vision）的初步探索。arXiv预印本 arXiv:2309.17421，9(1):1，2023年。[30] 禾芳训，廖越，邹乐，许晨宁，张磊，张广浩，石昊南，陈龙，钟涛，何望贵等。Llava-Mod：通过moe知识蒸馏让Llava变得更小巧。arXiv预印本 arXiv:2408.15881，2024。[31] 李云新，姜慎元，胡宝田，王龙越，钟万琦，罗文涵，马林，张敏。Uni-MoE：使用专家混合实现统一的多模态大语言模型。IEEE模式分析与机器智能汇刊，2025。[32] 沈乐洋，陈工伟，邵瑞，管伟丽，聂礼强。MOME：用于通用多模态大语言模型的多模态专家混合。arXiv预印本 arXiv:2407.12709，2024。[33] 谢金亨，毛伟佳，白泽辰，张大卫，王伟浩，林 kevin，顾育超，陈志杰，杨振恒，Shou Mike Zheng。Show-O：一个单一的变压器统一多模态理解和生成。arXiv预印本 arXiv:2408.12528，2024。[34] 徐晨凯，王旭，廖振一，李艺舒，侯天奇，邓志杰。Show-O Turbo：实现加速的统一多模态理解和生成。arXiv预印本 arXiv:2502.05415，2025。

[35] Niklas Muennighoff, Zitong Yang, Weijia Shi, Xiang Lisa Li, Li Fei-Fei, Hannaneh Hajishirzi, Luke Zettlemoyer, Percy Liang, Emmanuel Candes, Tatsunori Hashimoto. s1: 简单的测试时缩放。arXiv预印本 arXiv:2501.19393, 2025。  
[36] Qiyuan Zhang, Fuyuan Lyu, Zexu Sun, Lei Wang, Weixu Zhang, Zhihan Guo, Yufei Wang, Irwin King, Xue Liu, Chen Ma. 什么、如何、哪里、以及多好？关于大语言模型中测试时缩放的综述。arXiv预印本 arXiv:2503.24235, 2025。  
[37] Zhe Chen, Weiyun Wang, Yue Cao, Yangzhou Liu, Zhangwei Gao, Erfei Cui, Jinguo Zhu, Sheqlong Ye, Hao Tian, Zhaoyang Liu等。通过模型、数据和测试时缩放扩展开源多模态模型的性能边界。arXiv预印本 arXiv:2412.05271, 2024。  
[38] Zuyan Liu, Yuhao Dong, Yongming Rao, Jie Zhou, Jiwen Lu。Chain-of-spot：交互推理提升大视觉-语言模型。arXiv预印本 arXiv:2403.12966, 2024。  
[39] Debivoti Mondal, Suraj Modi, Subhadarshi Panda, Rituraj Singh, Godawari Sudhakar Rao。Kam-cot：知识增强的多模态思考链推理。在美国人工智能协会人工智能会议论文集（第38卷）中，第18798–18806页，2024。  
[40] Xuewen Luo, Fan Ding, Yinsheng Song, Xiaofeng Zhang, Junnyong Loo。Pkrd-cot：自动驾驶中多模态大语言模型的统一思考链提示方法。arXiv预印本 arXiv:2412.02025, 2024。  
[41] Penghao Wu, Saining Xie。V?：将引导视觉搜索作为多模态大型语言模型的核心机制。在IEEE/CVF 计算机视觉与模式识别会议论文集中，第13084–13094页，2024。  
[42] Xingyu Fu, Minqian Liu, Zhengyuan Yang, John Corring, Yijuan Lu, Jianwei Yang, Dan Roth, Dinei Florencic, Cha Zhang。Refocus：视觉编辑作为结构化图像理解的思考链。arXiv预印本 arXiv:2501.05452, 2025。  
[43] Yana Wei, Liang Zhao, Kangheng Lin, En Yu, Yuang Peng, Runpei Dong, Jianjian Sun, Haoran Wei, Zheng Ge, Xiangyu Zhang等。Reflection中的感知。arXiv预印本 arXiv:2504.07165, 2025。  
[44] Geng Li, Jinglin Xu, Yunzhen Zhao, Yuxin Peng。Dyfo：一种无需训练的动态焦点视觉搜索方法，用于增强大语言模型在细粒度视觉理解中的能力。arXiv预印本 arXiv:2504.14920, 2025。  
[45] Liqi He, Zuchao Li, Xiantao Cai, Ping Wang。语言模型中多模态隐空间学习用于思考链推理。在第38届美国人工智能协会人工智能会议论文集中，第18180–18187页，2024。  
[46] Mahtab Bigverdi, Zelun Luo, Cheng-Yu Hsieh, Ethan Shen, Dongping Chen, Linda G Shapiro, Ranjay Krishna。感知标记增强多模态语言模型的视觉推理。arXiv预印本 arXiv:2412.03548, 2024。  
[47] Chengzu Li, Wenshan Wu, Huanyu Zhang, Yan Xia, Shaoguang Mao, Li Dong, Ivan Vulić, Furu Wei。在空间中进行思考时的想象：多模态可视化思考链。arXiv预印本 arXiv:2501.07542, 2025。  
[48] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi等。Deepseek-r1：通过强化学习激励大型语言模型的推理能力。arXiv预印本 arXiv:2501.12948, 2025。  
[49] Fangjing Meng, Lingxiao Du, Zongqiu Liu, Zhixiang Zhou, Quanfeng Lu, Daocheng Fu, Tiancheng Han, Botian Shi, Wenhai Wang, Junjun He等。Mm-eureka：通过基于规则的强化学习探索多模态推理的前沿。arXiv预印本 arXiv:2503.07365, 2025。  
[50] Yingzhe Peng, Gongrui Zhang, Miaosen Zhang, Zhiyuan You, Jie Liu, Qipeng Zhu, Kai Yang, Xingzhong Xu, Xin Geng, Xu Yang。Lmm-r1：通过两阶段基于规则的RL为3B大语言模型赋予强大的推理能力。arXiv预印本 arXiv:2503.07536, 2025。  
[51] Haozhan Shen, Peng Liu, Jingcheng Li, Chunxin Fang, Yibo Ma, Jiajia Liao, Qiaoli Shen, Zilun Zhang, Kangjia Zhao, Qianqian Zhang等。Vlm-r1：一种稳定且通用的r1风格大视觉-语言模型。arXiv预印本 arXiv:2504.07615, 2025。  
[52] Hengguang Zhou, Xirui Li, Ruochen Wang, Minhao Cheng, Tianyi Zhou, Cho-Jui Hsieh。在未进行SFT的2B模型上，R1-zero的视觉推理“Aha moment”。arXiv预印本 arXiv:2503.05132, 2025。

[53] 刘子宇，孙泽毅，臧宇航，董晓轶，曹宇航，段浩东，林大华，王佳琪。视觉RAFT：视觉强化微调。arXiv预印本 arXiv:2503.01785，2025年。[54] 刘宇琪，彭博浩，钟志升，岳子浩，卢凡斌，余蓓，贾嘉琪。Seg-zero：通过认知强化进行推理链引导的分割。arXiv预印本 arXiv:2503.06520，2025年。[55] 邵志宏，王培毅，朱启昊，许润新，宋俊骁，毕晓，张浩伟，张明川，李永康，吴勇，郭达昌。DeepSeekMath：在开放语言模型中推动数学推理的极限，2024年。[56] 李磊，王宇琪，许润新，王培毅，冯夏充，孔令鹏，刘琦。多模态Arxiv：用于提升大型视觉-语言模型科学理解的数据集。在计算语言学协会第62届年会论文集（第1卷：长篇论文），第14369-14387页，2024年。[57] 王希尧，杨政远，冯超，卢宏进，李林杰，林仲呈，林凯文，黄福蓉，王丽娟。用更少达到更好：通过MCTS指导的样本选择实现数据高效视觉推理自提升。arXiv预印本 arXiv:2504.07934，2025年。[58] 白帅，陈开庆，刘雪静，王佳林，葛文彬，宋思博，党凯，王鹏，王世杰，唐军等。Qwen2.5-vl技术报告。arXiv预印本 arXiv:2502.13923，2025年。[59] 王文斌，丁良，曾敏燕，周夏彬，沈丽，罗勇，于伟，陶大力。分割、征服并结合：一种无需训练的用于多模态大语言模型中的高分辨率图像感知框架。在人工智能协会会议论文集，第39卷，第7907-7915页，2025年。[60] Josh Achiam，Steven Adler，Sandhini Agarwal，Lama Ahmad，Ilge Akkaya，Florencia Leoni Aleman，Diogo Albreida，Janko Altenschmidt，Sam Altman，Shyamal Anadkat等。GPT-4技术报告。arXiv预印本 arXiv:2303.08774，2023年。[61] 沈浩展，赵康佳，赵天成，徐若晨，张子伦，朱明伟，尹建伟。Zoomeye：通过基于树的图像探索增强多模态大语言模型的类似人类的缩放能力。arXiv预印本 arXiv:2411.16044，2024年。[62] 李博，张元翰，郭东，张仁瑞，李峰，张浩，张凯辰，张培远，李彦伟，刘子伟等。Llava-onevision：轻松实现视觉任务转换。arXiv预印本 arXiv:2408.03326，2024年。[63] 朱金国，王伟云，陈哲，刘兆阳，叶生龙，顾立新，段雨晨，田浩，苏伟杰，肖杰等。InternVL3：探索开源多模态模型的高级训练及测试时的配方。arXiv预印本 arXiv:2504.10479，2025年。[64] 卢潘，Hritik Bansal，Xia Tony，刘嘉诚，李春源，Hannaneh Hajishirzi，程浩，张开伟，Michel Galley，高建峰。MathVista：在视觉背景下评估基础模型的数学推理能力。arXiv预印本 arXiv:2310.02255，2023年。[65] 张仁睿，姜冬枝，张毅琪，林浩坤，郭子宇，邱鹏硕，周傲君，卢潘，张开伟，乔宇等。MathVerse：你的多模态LLM是否真正理解了视觉数学问题中的图表？在欧洲计算机视觉会议，第169-186页。Springer，2024年。[66] 王可，潘俊廷，史维康，卢子沐，任浩星，周傲君，詹明杰，李宏升。使用数学视觉数据集衡量多模态数学推理能力。神经信息处理系统进展，37：95095-95169，2024年。[67] Qiao Runqi，Tan Qiuna，Dong Guanting，Wu Minhui，Sun Chong，Song Xiaoshuai，Gong Que Zhuoma，Lei Shangjin，Wei Zhe，Zhang Miaoxuan等。We-Math：你的大型多模态模型是否实现了人类般的数学推理能力？arXiv预印本 arXiv:2407.01284，2024年。[68] Zou Chengke，Guo Xingang，Yang Rui，Zhang Junyu，Hu Bin，Zhang Huan。Dynamath：用于评估视觉语言模型数学推理鲁棒性的动态视觉基准。arXiv预印本 arXiv:2411.00836，2024年。[69] Xiao Yijia，Sun Edward，Liu Tianyu，Wang Wei。LogicVista：视觉背景下多模态LLM逻辑推理基准。arXiv预印本 arXiv:2407.04973，2024年。[70] Holger Caesar，Jasper Uijlings，Vittorio Ferrari。COCO-stuff：在上下文中区分事物与物品类别。在IEEE计算机视觉与模式识别会议论文集，第1209-1218页，2018年。

[71] Sahar Kazemzadeh，Vicente Ordonez，Mark Matten 和 Tamara Berg。Referitgame：在自然场景照片中指代物体。在 2014 年实证自然语言处理会议（EMNLP）论文集中，第 787-798 页，2014 年。[72] Xin Lai，Zhuotao Tian，Yukang Chen，Yanwei Li，Yuhui Yuan，Shu Liu 和 Jiaya Jia。Lisa：通过大语言模型进行分割推理。在 IEEE/CVF 计算机视觉与模式识别会议论文集中，第 9579-9589 页，2024 年。[73] Yifan Li，Yifan Du，Kun Zhou，Jinpeng Wang，Wayne Xin Zhao 和 Ji-Rong Wen。评估大视觉-语言模型中的物体幻觉。arXiv 预印本 arXiv:2305.10355，2023 年。[74] Tsung Yi Lin，Michael Maire，Serge Belongie，James Hays，Pietro Perona，Deva Ramanan，Piotr Dollár 和 C. Lawrence Zitnick。Microsoft Coco：上下文中的常见物体。在计算机视觉-ECCV2014：第 13 届欧洲会议论文集，瑞士苏黎世，2014 年 9 月 6 日至 12 日，第 5 部分 13，第 740-755 页。Springer，2014 年。

# 一个提示

# A.1 系统提示

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/4015065ff61dc07eba83928c58fd9d1967d901849ff842e8f268388f62265387.jpg)

# A.2 用户提示

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/9d11298a61c9e05fc688889f22422bc4b0678f049536ab20adb2ec5e3f2bfb72.jpg)

# B 数据分布

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/2cb32d2364e81d119a1f677e845e87aae13528341f2a5deb2b722a132d2a3b0e.jpg)  
Figure 6: Distribution of training data.

如图6所示，我们的训练语料库由三个不同的来源构建而成，每个来源都提供了一个独特的侧重点：

- 视觉搜索（47%，22k样本）：为支持模型的视觉基础和细粒度感知能力，我们利用了V*数据集[41]，该数据集来源于COCO2017[74]。该数据集强调自然图像理解，其中准确回答需要识别细微的视觉线索和物体级差异。- ArxivQA（30%，14k样本）：为多样化视觉输入类型，我们引入了ArxivQA数据集[56]，包含科学图表、示意图和示意图表格。这些样本引入了超越自然场景的结构化视觉语义，使模型能够更好地阐释抽象和符号化的视觉表示。- ThinkLite-VL（23%，11k样本）：尽管上述数据集涵盖了视觉理解与图表理解，但其在推理多样性方面存在局限。为解决这一问题，我们添加了来自ThinkLite-VL[57]的多模态问答示例，专注于算术推理、常识推理和问题解决等任务。这一补充旨在提高模型的一般推理鲁棒性，并减轻模态特定的过拟合现象。

# C. 共同第一作者贡献

- 陈霄：进行了早期阶段的探索，完成了主要的编码工作，并进行了实验。  
杰克：进行了早期阶段的探索并进行了评估。  
迈克尔：贡献了代码库，并进行了实验和分析。  
子威：进行了数据整理，完成了主要的论文撰写，并进行了分析。

# 更多案例

# D.1 成功案例

- 视觉搜索

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/2c2e216d14c99dc51eb57a747726b4f2a96902750b089655d856006a3e48dd20.jpg)

湿装是湿的吗？

用图像思考

# <think>

从图片中无法明显看出潜水服是否弄湿了。通常，未弄湿的潜水服看起来颜色更深，但这可能取决于光线和照片本身。可能需要进一步放大以确认是否有潮湿的迹象。调用放大工具可以帮助更仔细地查看这一点。

# </think>

# <tool_call>

{"name": "图像放大工具", "arguments": {"bbox_2d": [37, 125, 81, 231], "label": "潜水服"}}

翻译后的结果

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/8b59416005e3bbd80f8d81343feed17202198e14207f3f8383c6fe14533a2dd1.jpg)

看起来图片提供的信息不足以判断潜水服是否湿了。由于湿沙上有反光，而且潜水服似乎与水接触，因此有可能是湿的，但并不能确定。

在确认潜水服是否弄湿之前，放大观察潜水服可以提供更多明确的证据或迹象，例如服上的水滴或潮湿痕迹。

# </think>

# t

{"name": "图像放大工具", "参数": {"二维边界框": [73, 182, 164, 476], "标签": "潜水服"}}

（翻译后的结果将在此处显示）

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/9fbcbe984f7f0b9b22f3b009786f05d3594a0892986de89a8e01881579f84c93.jpg)

根据图片，湿衣看起来较深色且紧贴身体，这可能表明它已沾湿。光线和沙子的湿润状态表明湿衣可能因最近在水边使用而变湿。

# </think>

# <answer>

是的，潜水服的状态似乎湿了。</answer>

图7：思维模式：视觉搜索。

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/c33e3a9e3fcc8c6efd7b6ae6cc4cec8973102822da96e536ead8a5da0e3de518.jpg)  
Figure 8: Thinking Pattern: Visual Comparison.

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/82409556db01875526368622437dabe44acc70a564de757e4484c9e44e30d385.jpg)

车辆前面的窗户是黑色的正方形吗？

图像思维

# <think>

从图片来看，车辆前方的窗口似乎是黑色的正方形。然而，照片的分辨率和拍摄角度可能会让细节难以清晰辨认。如果需要更仔细观察，我们可以使用放大工具来更好地查看窗口。

</think> <tool_call>

{"name": "image_zoom_in_tool", "arguments": ["bbox_2d": [175, 44, 471, 137], "label": "车辆前面的窗户"}

请将以下文本翻译成中文，且只返回翻译后的结果，不包含任何其他信息。

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/08283e5b0edb3df6703d9bf2883fe2cd81cec29f6f763854238e87ad1189cb0e.jpg)

<think>From the zoomed- in image of the vehicle's window, the window appears to be booking a possible diagonal from corner to corner, suggesting at least one dimension might not be square. However, considering the relation of the window to the vehicle's body, which seems to conform to an overall rectangular configuration, the window itself might be square, but confirmation would require a closer view of a more specific tool analysis.

</think>

您尚未提供需要翻译的英文文本。请提供内容以便我进行翻译。

{"name": "image_zoom_in_tool", "arguments": ["bbox_2d": [222, 51, 455, 134], "label": "the window"}

好的。

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/230263df2f209b9c84a755c95e280d00545ce89387fb813292ee08eaaa0e23ad.jpg)

<think>The front window on the vehicle appears to be black and square, judging by the visible parts and typical vehicle design.

。

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/730407d7144ce600f03e8345c09cd40eb1e257b69f19831855909e6a16299e39.jpg)

（空）

仔细查看图片后，车辆前方的窗户确实是黑色且方形的。

图9：思维模式：视觉确认。

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/f610f3dd929984550ca148ebf0f4bcbe4ba58b1e8b69ffc0a068bde7bc66a7d1.jpg)  
Figure 10: Thinking Pattern: Hallucination Mitigation.

图7：在对整张图像进行初步观察后，模型认识到当前的视觉信息不足以判断是否湿润，并承认光照等因素可能导致误导性线索。因此决定进行更细致的检查。在首次工具调用时，定位不准确，裁剪后的图像未能提供部分线索。随后模型进行了第二次定位，这次积极聚焦于潜水服周围的区域，以寻找更直接的湿润迹象——例如水滴或湿润的明显痕迹。同时结合了周围环境提供的上下文线索，如湿沙的反光和潜水服与水的接触。最终，通过综合放大后的视觉细节——如潜水服的深色涂层及其紧贴身体的状态——与间接环境证据，模型得出结论，认为潜水服似乎处于湿润状态。

# 视觉对比

图8：为确定哪个部分的数据波动性最小，模型依次对四个部分（a、b、c和d）的图表进行放大，重点关注移动平均线附近的波动。通过比较发现，a部分表现出显著波动，而b部分相对较为平稳。然而，c部分的波动模式最为稳定，其波动幅度明显小于其他区域。基于此分析，模型得出结论：c部分具有最小的数据波动性。

# 视觉确认

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/ad20e1771b3a8f00d8ecb5553f459ce90dda43f28922ec43500ee4a13c6fdac4.jpg)  
Figure 11: Failure Case: Grounding Limitation.

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/64d67508cdb84fbb435dace8a91ea6afa260b022eb21c09e0c8d53749faef3e9.jpg)

# <think>

<think>Observing figure (b), we need to focus on the position of the peaks of the distributions corresponding to different (\phi). As (\phi) increases from 0.0 to 0.4, the peaks of the distribution shift to higher (R_{ee} / \sigma_{m}) values. This suggests that as the volume fraction (\phi) increases, the most probable (R_{ee}) value also increases. Therefore, the correct answer is D.

# <tool_call>

"name," "图像放大工具","arguments": {"bbox_2d": [1102,707,1520,1057] "label": "峰值位置"}}

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/5413b9f2157b00fae4f6e3469b2c44aa899dcb20b154ceccda48a635b97575b2.jpg)

{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [1102,707,1520,1057], "label": "peak_position"}}

# 𝕿

"名称", "图像放大工具", "参数": {"bbox_2d": [1102,707,1520,1057] "标签": "峰值位置"}}

![](https://cdn-mineru.openxlab.org.cn/result/2025-07-14/6a2ed125-c410-48ca-88a2-5407bfd0f371/c3e9709e2cb6a69c8184439b97556e2a36d57d6384d06ca300c94a4b6e9abc66.jpg)  
Figure 12: Failure Case: Reasoning Limitation.

<answer>D. The peak shifts to higher (R_{ee} / \sigma_{m}) values. </answer>

图9：在这种情况下，模型最初对窗户的形状存在不确定性。通过多次调用放大工具并对潜在的视觉细节进行仔细分析，它逐渐解决了内部的不确定性，并最终给出了一个自信的答案。

- 幻觉缓解 图10：模型最初混淆了裤子和夹克的颜色。然而，通过利用其感知能力并调用放大工具检查放大区域，最终纠正了这一幻觉。

# D.2 未成功案例

# - 接地限制

图11：模型最初假设遮阳棚是绿色的。随后它调用了放大工具进行更仔细的检查，在保持原有假设的同时指出需要更精确的验证。然而在第二次放大过程中，定位漂移发生——遮阳棚不再处于选定区域内，取而代之的是一个蓝色区域。这种错位导致了模型判断的反转，最终得出了错误的答案。

# - 推理限制

图12：尽管该模型能够准确定位图（b）的位置并调用工具进行详细检查，但它仍然缺乏细粒度的理解和推理能力。它未能彻底分析放大曲线的趋势变化，最终导致了错误的答案。

# E 局限

虽然简单的端到端强化学习可以激发视觉推理能力，但仍存在一些问题，例如推理过程的丰富性不足和目标定位不准确。我们认为这些问题源于基础模型能力较差的局限性。我们仅使用了Qwen2.5-VL-7b模型，由于其模型体积较小，因此具有相对薄弱的基础能力。

# F 更广泛的影响

我们对交错多模态推理链的研究为人工智能社区的未来发展提供了有价值的见解。通过研究模型如何通过交互对话实现逐步视觉推理，我们深化了对更透明、更可解释的AI系统的理解。这一研究方向可能激发新的网络架构和训练方法，使其更符合人类的推理过程。

# G 未来工作

目前，我们的视觉推理过程只包括裁剪操作。然而，在现实场景中，需要更广泛的工具，比如搜索和画辅助线。我们将在未来的工作中探索整合更多工具的使用。