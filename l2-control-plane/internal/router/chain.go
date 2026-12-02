// Package router 负责把推理需求映射成一条具体的算力链。
//
// 关键认知修正（DESIGN.md 7.3 原稿写的"最短 Hamilton 路径"是错的）：
// 流水线并行中各分片的先后顺序是物理固定的（shard 0 → 1 → … → N-1），
// 链上节点不可重排。因此这不是旅行商问题，而是"为每个分片各选一个副本，
// 使相邻跳 RTT 之和最小"的分层最短路径问题。
// 用 O(n·r²) 动态规划可精确求解；n=8、r≤4 时仅 8×16=128 次比较。
package router

import (
	"l2d/internal/model"
)

// Config 是选链与延迟估算所需的代价参数。
type Config struct {
	SamePoolRTT  int     // 实测缺失且同池时的估计 RTT(ms)
	CrossPoolRTT int     // 实测缺失且跨池时的估计 RTT(ms)
	LayerMs      float64 // 每层单 token 计算时间(ms)，M0 实测后替换
	MaxPerShard  int     // 每个分片保留的候选数上限，控制 DP 规模
}

// DefaultConfig 返回 DESIGN.md 5.5 使用的估值参数。
// 注意：这些数字是手算估值，M0 实测（附录 B）后必须替换。
func DefaultConfig() Config {
	return Config{
		SamePoolRTT:  15,
		CrossPoolRTT: 60,
		LayerMs:      1.7,
		MaxPerShard:  4,
	}
}

// BuildChain 为固定顺序的分片列表各挑一个节点，使相邻跳总代价最小。
//
// shards[i] 是第 i 个分片的候选节点（调用方已保证非空且已过滤不可用节点）。
// 返回选中的链、总跳代价(ms)、是否成功。
func BuildChain(shards [][]*model.Node, cfg Config) ([]*model.Node, int, bool) {
	n := len(shards)
	if n == 0 {
		return nil, 0, false
	}
	for i := range shards {
		if len(shards[i]) == 0 {
			return nil, 0, false
		}
	}

	const inf = int(^uint(0) >> 1)

	// prev[j] = 前 i 个分片成链、且第 i 个分片选 candidates[j] 时的最小累计代价
	prev := make([]int, len(shards[0]))
	// parent[i][j] = 第 i-1 个分片选中的下标
	parent := make([][]int, n)
	parent[0] = make([]int, len(shards[0]))
	for j := range parent[0] {
		parent[0][j] = -1
	}

	for i := 1; i < n; i++ {
		cur := make([]int, len(shards[i]))
		par := make([]int, len(shards[i]))
		for j, nb := range shards[i] {
			best, bestK := inf, -1
			for k, na := range shards[i-1] {
				c := prev[k] + HopCost(na, nb, cfg)
				if c < best {
					best, bestK = c, k
				}
			}
			cur[j] = best
			par[j] = bestK
		}
		parent[i] = par
		prev = cur
	}

	bestJ, bestCost := 0, prev[0]
	for j := 1; j < len(prev); j++ {
		if prev[j] < bestCost {
			bestJ, bestCost = j, prev[j]
		}
	}

	chain := make([]*model.Node, n)
	for i := n - 1; i >= 0; i-- {
		chain[i] = shards[i][bestJ]
		if i > 0 {
			bestJ = parent[i][bestJ]
		}
	}
	return chain, bestCost, true
}

// HopCost 返回从 a 跳到 b 的代价，单位毫秒。
//
// 代价 = 网络 RTT + 目标节点负载惩罚。
// 缺少实测 RTT 时按同池/跨池的保守默认值估算——宁可高估也不能低估，
// 否则调度器会系统性地偏向"没测过"的节点（DESIGN.md 5.4）。
func HopCost(a, b *model.Node, cfg Config) int {
	if a == nil || b == nil {
		return cfg.CrossPoolRTT
	}
	return rttBetween(a, b, cfg) + loadPenaltyMs(b)
}

func rttBetween(a, b *model.Node, cfg Config) int {
	if v, ok := a.RTT[b.ID]; ok && v > 0 {
		return v
	}
	if v, ok := b.RTT[a.ID]; ok && v > 0 {
		return v
	}
	if a.Pool != "" && a.Pool == b.Pool {
		return cfg.SamePoolRTT
	}
	return cfg.CrossPoolRTT
}

// loadPenaltyMs 把目标节点当前占用率折算成延迟惩罚，避免把请求压到快满的节点。
// 满载时最多 +10ms，量级与一跳 RTT 相当，足以在等价路径间形成区分度。
func loadPenaltyMs(n *model.Node) int {
	if n.TotalSlots <= 0 {
		return 0
	}
	used := 1 - float64(n.FreeSlots)/float64(n.TotalSlots)
	if used < 0 {
		used = 0
	}
	return int(used * 10)
}

// ChainRTT 估算一条链上每跳的平均 RTT（用于延迟公式的 2(n-1)·r 项）。
func ChainRTT(chain []*model.Node, cfg Config) int {
	if len(chain) < 2 {
		return 0
	}
	sum := 0
	for i := 1; i < len(chain); i++ {
		sum += rttBetween(chain[i-1], chain[i], cfg)
	}
	return sum / (len(chain) - 1)
}

// EstTokenMs 按 DESIGN.md 5.2 估算稳态每 token 延迟：
//
//	T = Σ(层数 × LayerMs) + 2(n-1)·r
//
// 系数 2 的来由：末段采样出新 token 后必须回到链首才能启动下一轮。
func EstTokenMs(chain []*model.Node, cfg Config) int {
	if len(chain) == 0 {
		return 0
	}
	compute := 0.0
	for _, n := range chain {
		layers := n.LayerTo - n.LayerFrom + 1
		if layers <= 0 {
			layers = 1
		}
		compute += float64(layers) * cfg.LayerMs
	}
	comm := 2 * float64(len(chain)-1) * float64(ChainRTT(chain, cfg))
	return int(compute + comm)
}

// prefill 相关常量。全部是估值，M0 实测后替换（DESIGN.md 5.6）。
const (
	// prefillComputeFactor prefill 每 token 每层计算量相对 decode 的系数。
	// prefill 是 compute-bound 的批量前向，单 token 摊销明显低于 decode。
	prefillComputeFactor = 0.15
	// prefillBWMBps 保守假设的上行带宽下限（20 Mbps）。
	prefillBWMBps = 2.5
	// hiddenBytes 单 token 的 hidden state 字节数（hidden=8192, fp16）。
	hiddenBytes = 8192 * 2
)

// EstTTFT 估算首 token 延迟（毫秒），含 prefill 的计算与逐跳传输。
//
// prefill 是带宽杀手而非 decode（DESIGN.md 5.6）：decode 阶段每 token 仅 16KB，
// 20Mbps 下 6ms 可忽略；但 1024 token 的 prompt 每跳要传 16MB，约 6.5s/跳。
func EstTTFT(chain []*model.Node, promptTokens int, cfg Config) int {
	if len(chain) == 0 || promptTokens <= 0 {
		return 0
	}
	compute := 0.0
	totalLayers := 0
	for _, n := range chain {
		layers := n.LayerTo - n.LayerFrom + 1
		if layers <= 0 {
			layers = 1
		}
		totalLayers += layers
	}
	compute = float64(promptTokens) * cfg.LayerMs * prefillComputeFactor * float64(totalLayers)

	// 链首之后的每一跳都要把完整序列的 hidden 传下去。
	bwMs := float64(len(chain)-1) * float64(promptTokens) * hiddenBytes / (prefillBWMBps * 1024 * 1024) * 1000

	return int(compute + bwMs)
}

// TimeoutMs 按 DESIGN.md 7.2 的"允许重放一次"预算给出客户端超时：
//
//	timeout = 2·TTFT + maxNew·T·1.5
//
// 系数 2 是重放预算，1.5 是稳态抖动余量。
func TimeoutMs(chain []*model.Node, promptTokens, maxNewTokens int, cfg Config) (ttftMs, timeoutMs int) {
	ttftMs = EstTTFT(chain, promptTokens, cfg)
	tokenMs := EstTokenMs(chain, cfg)
	if maxNewTokens <= 0 {
		maxNewTokens = 128
	}
	timeoutMs = 2*ttftMs + int(float64(maxNewTokens*tokenMs)*1.5)
	if timeoutMs < 30000 {
		timeoutMs = 30000 // 下限，避免客户端过早放弃
	}
	return ttftMs, timeoutMs
}
