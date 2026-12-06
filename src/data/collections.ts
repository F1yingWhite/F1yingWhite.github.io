export type CollectionShelf = "math" | "ai-eng";
export type CollectionSortMode = "chapter-asc" | "date-desc";

export interface CollectionDef {
	id: string;
	title: string;
	shortTitle?: string;
	description: string;
	shelf: CollectionShelf;
	icon: string;
	sort: CollectionSortMode;
	slugPrefixes?: string[];
	exactSlugs?: string[];
}

export const COLLECTION_SHELVES: Record<
	CollectionShelf,
	{ title: string; subtitle: string; icon: string }
> = {
	math: {
		title: "数学系统课程",
		subtitle: "从直觉例子、公式手推到课后自测的成体系数学教材",
		icon: "material-symbols:menu-book-rounded",
	},
	"ai-eng": {
		title: "AI、论文与工程专题",
		subtitle: "大模型、持续学习、RSI 自进化与工程实践笔记",
		icon: "material-symbols:layers-rounded",
	},
};

export const COLLECTION_DEFS: CollectionDef[] = [
	{
		id: "math-info-theory",
		title: "信息论与压缩",
		description:
			"00–03 系统课程：从香农熵、Kraft 不等式与算术编码、互信息与信息瓶颈，一路走到 MDL、Kolmogorov 复杂度、Solomonoff 归纳与「压缩即智能」的四条硬边界。",
		shelf: "math",
		icon: "material-symbols:compress-rounded",
		sort: "chapter-asc",
		slugPrefixes: ["数学/信息论与压缩/"],
	},
	{
		id: "math-opt-rl",
		title: "优化与强化学习",
		description:
			"00–05 完整课程：从 Bregman 散度、镜像下降、策略梯度方差缩减、鞅与持续 PAC 界、Stackelberg 双层协同进化到信息几何与上下文蒸馏。",
		shelf: "math",
		icon: "material-symbols:trending-up-rounded",
		sort: "chapter-asc",
		slugPrefixes: ["数学/优化与强化学习/"],
	},
	{
		id: "math-prob",
		title: "概率论与统计",
		description:
			"00–10 由浅入深：从贝叶斯更新与大数定律，一路走进概率校准、分布偏移去混杂与共形有限样本认证。",
		shelf: "math",
		icon: "material-symbols:bar-chart-rounded",
		sort: "chapter-asc",
		slugPrefixes: ["数学/概率论与统计/"],
	},
	{
		id: "math-calculus",
		title: "微积分",
		description:
			"00–10 图解微积分：从极限、局部线性近似、Taylor 展开到多重积分、约束优化与微分方程。",
		shelf: "math",
		icon: "material-symbols:functions-rounded",
		sort: "chapter-asc",
		slugPrefixes: ["数学/微积分/"],
	},
	{
		id: "math-linalg",
		title: "线性代数教程",
		description:
			"00–10 几何直观线代：从箭头、矩阵变换、四子空间到正交投影、特征谱、SVD 与矩阵微分。",
		shelf: "math",
		icon: "material-symbols:grid-view-rounded",
		sort: "chapter-asc",
		slugPrefixes: ["数学/线性代数教程/"],
	},
	{
		id: "math-functional",
		title: "泛函分析",
		description:
			"00–18 无穷维视角：Banach 压缩映射、Lp 空间、Hilbert 投影、算子谱理论、Sobolev 与再生核。",
		shelf: "math",
		icon: "material-symbols:waves-rounded",
		sort: "chapter-asc",
		slugPrefixes: ["数学/泛函分析/"],
	},
	{
		id: "math-toolkit",
		title: "信息论与数理工具箱",
		shortTitle: "数理工具箱",
		description:
			"信息量、交叉熵、KL 散度、互信息、Fisher 信息矩阵、拉普拉斯近似与重参数化等高频速查笔记。",
		shelf: "math",
		icon: "material-symbols:calculate-rounded",
		sort: "date-desc",
		slugPrefixes: ["数学/信息论/"],
		exactSlugs: [
			"数学/fisher信息矩阵",
			"数学/拉普拉斯近似",
			"数学/重参数化技巧",
			"数学/希腊字母对照表",
			"数学/线性代数/线性代数",
		],
	},
	{
		id: "dl-frontier",
		title: "前沿深度学习与智能体",
		shortTitle: "前沿深度学习",
		description:
			"00–07 系统硬核前沿课：Looped Transformer 循环深度、TTT 快权重记忆、MLA/无辅助损失 MoE、RLVR 与测试时扩展、Agent Harness/Dreaming、RSI 协同进化及 GPU 算子与 5D 分布式系统。",
		shelf: "ai-eng",
		icon: "material-symbols:rocket-launch-rounded",
		sort: "chapter-asc",
		slugPrefixes: ["前沿深度学习/"],
	},
	{
		id: "ai-rsi",
		title: "RSI 递归自我改进阅读系列",
		shortTitle: "RSI 阅读系列",
		description:
			"00–08 系统梳理递归自我改进（RSI）主线、前沿测量指标、自动化研究员与治理政策。",
		shelf: "ai-eng",
		icon: "material-symbols:auto-awesome-rounded",
		sort: "chapter-asc",
		slugPrefixes: ["ai/rsi/"],
	},
	{
		id: "ml-llm-rag",
		title: "大模型、多模态与 RAG",
		shortTitle: "LLM 与 RAG",
		description:
			"LLM 架构（MoE、KV-Cache、词表）、多模态视觉大模型（Qwen2.5-VL、LLaVA、Janus）与图谱 RAG 笔记。",
		shelf: "ai-eng",
		icon: "material-symbols:psychology-rounded",
		sort: "date-desc",
		slugPrefixes: ["machinelearning/nlp/"],
	},
	{
		id: "ml-cl",
		title: "持续学习论文笔记",
		shortTitle: "持续学习论文",
		description:
			"多模态与常规持续学习（CL）综述、提示学习、正则化与合成数据回放代表论文精读。",
		shelf: "ai-eng",
		icon: "material-symbols:school-rounded",
		sort: "date-desc",
		slugPrefixes: ["machinelearning/cl/"],
	},
	{
		id: "ml-foundations",
		title: "深度学习与生成模型",
		shortTitle: "生成模型与基础",
		description:
			"PPO、DDPM 扩散模型、VAE 与 DyT 归一化等核心深度学习基础机制笔记。",
		shelf: "ai-eng",
		icon: "material-symbols:memory-rounded",
		sort: "date-desc",
		slugPrefixes: [
			"machinelearning/生成模型/",
			"machinelearning/rl/",
			"machinelearning/基础模块/",
		],
	},
	{
		id: "dev-python",
		title: "Python、FastAPI 与 PyTorch 实战",
		shortTitle: "Python 实战",
		description:
			"Python 内置库、PyTorch 与爱因斯坦求和、FastAPI 后端与 SQLModel / Loguru 工程笔记。",
		shelf: "ai-eng",
		icon: "material-symbols:code-rounded",
		sort: "date-desc",
		slugPrefixes: ["编程语言/python小技巧/"],
	},
	{
		id: "linux-manjaro",
		title: "Manjaro & Wayland 折腾笔记",
		shortTitle: "Manjaro / Wayland",
		description:
			"Manjaro Linux 下的 Wayland、XWayland 缩放、Electron 适配与显卡/亮度配置记录。",
		shelf: "ai-eng",
		icon: "material-symbols:terminal-rounded",
		sort: "date-desc",
		slugPrefixes: ["linux工具/manjaro/"],
	},
];

// Upstream Fuwari demo posts remain accessible at /posts/... and /archive/,
// but are hidden from the curated Home feed.
export const HOME_HIDDEN_SLUGS = new Set([
	"expressive-code",
	"markdown-extended",
	"markdown",
]);
