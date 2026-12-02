package store

import (
	"path/filepath"
	"testing"
	"time"

	"l2d/internal/model"
)

func newTestStore(t *testing.T) *Store {
	t.Helper()
	o := DefaultOptions()
	o.StatePath = "" // 测试默认禁用持久化
	o.HeartbeatTTL = time.Second
	o.NodeMaxAge = 3 * time.Second
	return New(o)
}

func regReq(shard int) model.RegisterRequest {
	return model.RegisterRequest{
		Addr:       "10.0.0." + string(rune('1'+shard)) + ":9000",
		Pool:       "suzhou-ct",
		Model:      "llama3-70b",
		NatType:    model.NatFullCone,
		ShardIdx:   shard,
		LayerFrom:  shard * 10,
		LayerTo:    shard*10 + 9,
		TotalSlots: 8,
	}
}

// worker 重启后重复注册必须复用同一个 ID，否则会留下永不心跳的僵尸节点。
func TestRegisterIsIdempotent(t *testing.T) {
	s := newTestStore(t)
	req := regReq(0)

	n1, err := s.Register(req)
	if err != nil {
		t.Fatalf("register: %v", err)
	}
	n2, err := s.Register(req)
	if err != nil {
		t.Fatalf("re-register: %v", err)
	}
	if n1.ID != n2.ID {
		t.Fatalf("id changed on re-register: %s -> %s", n1.ID, n2.ID)
	}
	if got := len(s.List()); got != 1 {
		t.Fatalf("node count = %d, want 1", got)
	}
}

func TestRegisterRejectsEmptyAddr(t *testing.T) {
	s := newTestStore(t)
	req := regReq(0)
	req.Addr = ""
	if _, err := s.Register(req); err == nil {
		t.Fatal("expected error for empty addr")
	}
}

// FreeSlots=-1 是"本次不更新"的哨兵值；0 必须被当成真的满了。
func TestBeatSentinelSemantics(t *testing.T) {
	s := newTestStore(t)
	n, err := s.Register(regReq(0))
	if err != nil {
		t.Fatal(err)
	}

	// -1：不更新，仍应为初始的 8
	if err := s.Beat(n.ID, model.BeatRequest{FreeSlots: -1}); err != nil {
		t.Fatal(err)
	}
	got, _ := s.Get(n.ID)
	if got.FreeSlots != 8 {
		t.Fatalf("after sentinel beat FreeSlots = %d, want 8", got.FreeSlots)
	}

	// 0：确实满了
	if err := s.Beat(n.ID, model.BeatRequest{FreeSlots: 0}); err != nil {
		t.Fatal(err)
	}
	got, _ = s.Get(n.ID)
	if got.FreeSlots != 0 {
		t.Fatalf("after zero beat FreeSlots = %d, want 0", got.FreeSlots)
	}
	if got.Ready(time.Now(), time.Second, model.ReputationFloor) {
		t.Fatal("node with 0 free slots must not be ready")
	}
}

func TestBeatUnknownNode(t *testing.T) {
	s := newTestStore(t)
	if err := s.Beat("nope", model.BeatRequest{FreeSlots: -1}); err != ErrNotFound {
		t.Fatalf("err = %v, want ErrNotFound", err)
	}
}

func TestBeatUpdatesRTT(t *testing.T) {
	s := newTestStore(t)
	n, _ := s.Register(regReq(0))
	// 用节点自己的真实 ID 作为 key，模拟 worker 上报了指向自己的测量。
	err := s.Beat(n.ID, model.BeatRequest{FreeSlots: -1, RTT: map[string]int{"peer-a": 12, n.ID: 1}})
	if err != nil {
		t.Fatal(err)
	}
	got, _ := s.Get(n.ID)
	if got.RTT["peer-a"] != 12 {
		t.Fatalf("RTT[peer-a] = %d, want 12", got.RTT["peer-a"])
	}
	if _, ok := got.RTT[n.ID]; ok {
		t.Fatal("self RTT sample must be dropped")
	}
}

// 对称型 NAT 无法打洞，永远不得进入路由（DESIGN.md 6.2）。
func TestSymmetricNatNeverReady(t *testing.T) {
	s := newTestStore(t)
	req := regReq(0)
	req.NatType = model.NatSymmetric
	n, err := s.Register(req)
	if err != nil {
		t.Fatal(err)
	}
	got, _ := s.Get(n.ID)
	if got.Ready(time.Now(), time.Second, model.ReputationFloor) {
		t.Fatal("symmetric NAT node must never be ready")
	}

	cands, rejected := s.Candidates("llama3-70b", 1, 4)
	if len(cands) != 0 {
		t.Fatalf("candidates = %v, want none", cands)
	}
	if len(rejected) == 0 {
		t.Fatal("expected a rejection reason explaining why the shard is unusable")
	}
}

// 心跳过期后必须从候选集中消失。
func TestCandidatesDropsExpiredNode(t *testing.T) {
	s := newTestStore(t)
	n, _ := s.Register(regReq(0))

	cands, _ := s.Candidates("llama3-70b", 1, 4)
	if len(cands[0]) != 1 {
		t.Fatalf("expected 1 candidate, got %d", len(cands[0]))
	}

	time.Sleep(1100 * time.Millisecond) // 超过 1s 的 HeartbeatTTL
	cands, rejected := s.Candidates("llama3-70b", 1, 4)
	if len(cands) != 0 {
		t.Fatalf("expired node still routed: %v", cands)
	}
	if len(rejected) == 0 {
		t.Fatal("expected rejection reason for expired node")
	}
	_ = n
}

func TestReportPenalizesBadNode(t *testing.T) {
	s := newTestStore(t)
	n, _ := s.Register(regReq(0))
	s.RecordChain("chain-1", []*model.Node{n})

	if err := s.Report(model.ReportRequest{ChainID: "chain-1", OK: true}); err != nil {
		t.Fatal(err)
	}
	afterGood, _ := s.Get(n.ID)
	if afterGood.Reputation <= model.DefaultReputation {
		t.Fatalf("reputation should rise on OK: %f", afterGood.Reputation)
	}

	if err := s.Report(model.ReportRequest{ChainID: "chain-1", OK: false, BadNode: n.ID}); err != nil {
		t.Fatal(err)
	}
	afterBad, _ := s.Get(n.ID)
	if afterBad.Reputation >= afterGood.Reputation-0.4 {
		t.Fatalf("bad node reputation did not drop enough: %f -> %f", afterGood.Reputation, afterBad.Reputation)
	}
}

func TestReportUnknownChain(t *testing.T) {
	s := newTestStore(t)
	if err := s.Report(model.ReportRequest{ChainID: "ghost"}); err == nil {
		t.Fatal("expected error for unknown chain")
	}
}

func TestSweepRemovesStaleNodes(t *testing.T) {
	s := newTestStore(t)
	n, _ := s.Register(regReq(0))
	removed, _ := s.Sweep(time.Now().Add(5 * time.Second)) // 超过 NodeMaxAge=3s
	if removed != 1 {
		t.Fatalf("removed = %d, want 1", removed)
	}
	if _, ok := s.Get(n.ID); ok {
		t.Fatal("stale node still present after sweep")
	}
}

func TestSaveLoadRoundtrip(t *testing.T) {
	dir := t.TempDir()
	o := DefaultOptions()
	o.StatePath = filepath.Join(dir, "state.json")

	s := New(o)
	n, err := s.Register(regReq(2))
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Beat(n.ID, model.BeatRequest{FreeSlots: 5}); err != nil {
		t.Fatal(err)
	}
	if err := s.Save(); err != nil {
		t.Fatalf("save: %v", err)
	}

	s2 := New(o)
	if err := s2.Load(); err != nil {
		t.Fatalf("load: %v", err)
	}
	got, ok := s2.Get(n.ID)
	if !ok {
		t.Fatal("node lost after reload")
	}
	if got.ShardIdx != 2 || got.FreeSlots != 5 {
		t.Fatalf("restored node mismatch: shard=%d slots=%d", got.ShardIdx, got.FreeSlots)
	}
}

func TestSanitizePathRejectsTraversal(t *testing.T) {
	if _, err := sanitizePath("../etc/passwd"); err == nil {
		t.Fatal("expected traversal to be rejected")
	}
	if _, err := sanitizePath("/var/lib/l2d/state.json"); err != nil {
		t.Fatalf("absolute path should be allowed: %v", err)
	}
}
