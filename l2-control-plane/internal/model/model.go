// Package model 定义 L2 控制面的线协议与内存状态结构。
//
// 设计约束（见 docs/p2p-llm/DESIGN.md 3.2）：
//   - L2 只处理信令与元数据，任何字段都不得承载张量或激活值。
//   - 单节点状态必须控制在数百字节量级，否则 10 万节点时内存不可控。
package model

import "time"

// NAT 类型。对称型 NAT 无法打洞，只能作为纯客户端，不得进入推理链（DESIGN.md 6.2）。
const (
	NatFullCone       = "full-cone"
	NatRestricted     = "restricted"
	NatPortRestricted = "port-restricted"
	NatSymmetric      = "symmetric"
	NatUnknown        = "unknown"
)

const (
	// DefaultReputation 新节点初始信誉（DESIGN.md 8.3）。
	DefaultReputation = 0.5
	// ReputationFloor 低于此值不再分配路由。
	ReputationFloor = 0.2
	// ReputationCeiling 声誉自然增长上限。
	ReputationCeiling = 0.7
)

// Node 是一个可参与流水线推理的算力节点。
type Node struct {
	ID       string `json:"id"`
	Addr     string `json:"addr"`      // host:port，worker 的推理监听地址
	Pool     string `json:"pool"`      // 聚类键：城市+ASN，同池 RTT 目标 <= 15ms
	Model    string `json:"model"`     // 该节点所属模型（分片命名空间）
	NatType  string `json:"nat_type"`  // 见上方常量
	HasIPv6  bool   `json:"has_ipv6"`  // 具备可直连的全局 IPv6
	ShardIdx int    `json:"shard_idx"` // 分片序号，0 为链首
	LayerFrom int   `json:"layer_from"`
	LayerTo   int   `json:"layer_to"`
	GPUMemMB  int   `json:"gpu_mem_mb"`
	UpMbps    float64 `json:"up_mbps"`

	TotalSlots int     `json:"total_slots"` // 显存决定的并发槽位上限
	FreeSlots  int     `json:"free_slots"`  // 当前可用槽位
	Reputation float64 `json:"reputation"`

	// RTT 是对其他节点的稀疏实测延迟（毫秒），键为 peer node_id。
	// 只保留最近若干条，避免 O(N^2) 膨胀（DESIGN.md 7.3）。
	RTT map[string]int `json:"rtt,omitempty"`

	RegisteredAt time.Time `json:"registered_at"`
	LastSeenAt   time.Time `json:"last_seen_at"`
}

// Clone 返回浅层深拷贝：RTT map 单独复制，其余为值类型。
func (n *Node) Clone() *Node {
	if n == nil {
		return nil
	}
	c := *n
	if n.RTT != nil {
		c.RTT = make(map[string]int, len(n.RTT))
		for k, v := range n.RTT {
			c.RTT[k] = v
		}
	}
	return &c
}

// Ready 判断节点在当前时刻是否可作为链路中的一段。
func (n *Node) Ready(now time.Time, hbTTL time.Duration, minRep float64) bool {
	return n.Reason(now, hbTTL, minRep) == ""
}

// Reason 返回不可用原因；可用时返回空串。
// 分离出来是为了让 /v1/route 的拒绝响应能直接说明卡在哪一条，而不是笼统的 no candidate。
func (n *Node) Reason(now time.Time, hbTTL time.Duration, minRep float64) string {
	switch {
	case n.NatType == NatSymmetric:
		return "symmetric nat cannot be an intermediate hop"
	case n.FreeSlots <= 0:
		return "no free slot"
	case n.Reputation < minRep:
		return "reputation below floor"
	case now.Sub(n.LastSeenAt) > hbTTL:
		return "heartbeat expired"
	case n.Addr == "":
		return "empty addr"
	}
	return ""
}

// RegisterRequest 是 worker 注册时上报的硬件画像。
type RegisterRequest struct {
	Addr       string  `json:"addr"`
	Pool       string  `json:"pool"`
	Model      string  `json:"model"`
	NatType    string  `json:"nat_type"`
	HasIPv6    bool    `json:"has_ipv6"`
	ShardIdx   int     `json:"shard_idx"`
	LayerFrom  int     `json:"layer_from"`
	LayerTo    int     `json:"layer_to"`
	GPUMemMB   int     `json:"gpu_mem_mb"`
	UpMbps     float64 `json:"up_mbps"`
	TotalSlots int     `json:"total_slots"`
}

// BeatRequest 是心跳载荷。RTT 抽样可与心跳合并上报，减少一次往返。
type BeatRequest struct {
	FreeSlots int            `json:"free_slots"`
	RTT       map[string]int `json:"rtt,omitempty"`
}

// ChainHop 是链路中的一段。
type ChainHop struct {
	NodeID    string `json:"node_id"`
	Addr      string `json:"addr"`
	ShardIdx  int    `json:"shard_idx"`
	LayerFrom int    `json:"layer_from"`
	LayerTo   int    `json:"layer_to"`
}

// RouteRequest 描述一次推理请求的资源需求。
type RouteRequest struct {
	Model        string `json:"model"`
	PromptTokens int    `json:"prompt_tokens"`
	MaxNewTokens int    `json:"max_new_tokens"`
	ClientPool   string `json:"client_pool"`
	Debug        bool   `json:"debug"`
}

// RouteResponse 是路由结果。EstTokenMs 与 TimeoutMs 由 L2 依固定公式给出，
// 客户端不得自行调整（DESIGN.md 5.2 / 7.2）。
type RouteResponse struct {
	ChainID    string     `json:"chain_id"`
	Chain      []ChainHop `json:"chain"`
	EstTokenMs int        `json:"est_token_ms"`
	TimeoutMs  int        `json:"timeout_ms"`
	Pool       string     `json:"pool"`
	// Rejected 仅在 Debug=true 且无法成链时返回，列出各分片被拒原因。
	Rejected []string `json:"rejected,omitempty"`
}

// ReportRequest 是执行结果回报，用于信誉更新。
type ReportRequest struct {
	ChainID   string `json:"chain_id"`
	OK        bool   `json:"ok"`
	BadNode   string `json:"bad_node,omitempty"`
	Tokens    int    `json:"tokens"`
	ElapsedMs int    `json:"elapsed_ms"`
}
