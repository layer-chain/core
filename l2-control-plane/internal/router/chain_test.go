package router

import (
	"testing"

	"l2d/internal/model"
)

func node(id, pool string, shard int, rtt map[string]int) *model.Node {
	return &model.Node{
		ID:         id,
		Addr:       id + ":9000",
		Pool:       pool,
		ShardIdx:   shard,
		LayerFrom:  shard * 10,
		LayerTo:    shard*10 + 9,
		TotalSlots: 48,
		FreeSlots:  48,
		Reputation: 0.5,
		RTT:        rtt,
	}
}

// 两条候选路径：经 b 是 40ms，经 b2 是 20ms。DP 必须选便宜的，而不是候选列表里的第一个。
func TestBuildChainPrefersLowerRTT(t *testing.T) {
	cfg := DefaultConfig()
	a := node("a", "p1", 0, map[string]int{"b": 40, "b2": 20})
	a2 := node("a2", "p1", 0, map[string]int{"b": 40, "b2": 20})
	b := node("b", "p1", 1, nil)
	b2 := node("b2", "p1", 1, nil)

	chain, cost, ok := BuildChain([][]*model.Node{{a, a2}, {b, b2}}, cfg)
	if !ok {
		t.Fatal("BuildChain returned !ok")
	}
	if len(chain) != 2 {
		t.Fatalf("chain len = %d, want 2", len(chain))
	}
	if cost != 20 {
		t.Fatalf("cost = %d, want 20", cost)
	}
	if chain[1].ID != "b2" {
		t.Fatalf("chain[1] = %q, want b2 (must pick the cheaper hop)", chain[1].ID)
	}
}

func TestBuildChainFailsOnEmptyShard(t *testing.T) {
	cfg := DefaultConfig()
	if _, _, ok := BuildChain([][]*model.Node{{node("a", "p", 0, nil)}, {}}, cfg); ok {
		t.Fatal("expected failure when a shard has no candidate")
	}
	if _, _, ok := BuildChain(nil, cfg); ok {
		t.Fatal("expected failure on empty input")
	}
}

// 缺少实测 RTT 时必须回落到同池/跨池默认值，不能当成 0。
func TestHopCostFallback(t *testing.T) {
	cfg := Config{SamePoolRTT: 15, CrossPoolRTT: 60}
	a := node("a", "p1", 0, nil)
	b := node("b", "p1", 1, nil)
	c := node("c", "p2", 1, nil)

	if got := HopCost(a, b, cfg); got != 15 {
		t.Fatalf("same pool hop = %d, want 15", got)
	}
	if got := HopCost(a, c, cfg); got != 60 {
		t.Fatalf("cross pool hop = %d, want 60", got)
	}
}

// 满载节点的负载惩罚应让等价路径产生区分度。
func TestHopCostLoadPenalty(t *testing.T) {
	cfg := Config{SamePoolRTT: 15, CrossPoolRTT: 60}
	a := node("a", "p1", 0, nil)
	full := node("f", "p1", 1, nil)
	full.FreeSlots = 0

	if got := HopCost(a, full, cfg); got != 25 {
		t.Fatalf("full node hop = %d, want 15+10", got)
	}
}

// T = Σ(层数 × LayerMs) + 2(n-1)·r
func TestEstTokenMs(t *testing.T) {
	cfg := Config{LayerMs: 1.7, SamePoolRTT: 15, CrossPoolRTT: 60}
	chain := []*model.Node{
		{LayerFrom: 0, LayerTo: 9, Pool: "p", TotalSlots: 48, FreeSlots: 48},
		{LayerFrom: 10, LayerTo: 19, Pool: "p", TotalSlots: 48, FreeSlots: 48},
	}
	// compute = 20 层 × 1.7 = 34ms；comm = 2 × 1 跳 × 15 = 30ms
	if got := EstTokenMs(chain, cfg); got != 64 {
		t.Fatalf("EstTokenMs = %d, want 64", got)
	}
}

// prefill 的带宽项必须随 prompt 长度线性增长——这是 5.6 节的核心结论。
func TestEstTTFTScalesWithPrompt(t *testing.T) {
	cfg := DefaultConfig()
	chain := []*model.Node{
		{LayerFrom: 0, LayerTo: 9, Pool: "p", TotalSlots: 48, FreeSlots: 48},
		{LayerFrom: 10, LayerTo: 19, Pool: "p", TotalSlots: 48, FreeSlots: 48},
	}
	short := EstTTFT(chain, 128, cfg)
	long := EstTTFT(chain, 1024, cfg)
	if long <= short*6 {
		t.Fatalf("TTFT(1024)=%d should be >> 8×TTFT(128)=%d", long, short)
	}
	if long < 4000 {
		t.Fatalf("TTFT(1024)=%d ms on a 2-hop chain looks too optimistic", long)
	}
}
