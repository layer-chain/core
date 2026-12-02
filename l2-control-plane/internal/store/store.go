// Package store 是 L2 控制面的全部状态。
//
// 设计要点（DESIGN.md 3.2 / 9.1）：
//   - 1000 节点的完整状态约 500KB，一个进程内 map 足够，不引入 Redis。
//   - 持久化只做 JSON 快照，用于进程重启后恢复，不承担查询。
//   - 所有导出方法返回深拷贝，避免调用方在锁外读到正在被心跳修改的结构体。
package store

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"l2d/internal/model"
)

// ErrNotFound 表示节点不存在（worker 应重新注册）。
var ErrNotFound = errors.New("node not found")

// Options 是 Store 的运行参数。
type Options struct {
	StatePath      string        // 快照路径；空串表示禁用持久化
	HeartbeatTTL   time.Duration // 心跳有效期，超过即视为不可路由
	NodeMaxAge     time.Duration // 超过此时间无心跳则从内存删除
	MinReputation  float64       // 低于此信誉不参与路由
	MaxRTTPeers    int           // 每节点保留的 RTT 样本上限，防 O(N²) 膨胀
	ChainRecordTTL time.Duration // 路由记录保留时长，供 /v1/report 关联
}

// DefaultOptions 返回一组适合单机 2C4G 的默认值。
func DefaultOptions() Options {
	return Options{
		StatePath:      "l2d-state.json",
		HeartbeatTTL:   30 * time.Second,
		NodeMaxAge:     10 * time.Minute,
		MinReputation:  model.ReputationFloor,
		MaxRTTPeers:    16,
		ChainRecordTTL: 10 * time.Minute,
	}
}

type chainRecord struct {
	nodes   []string
	created time.Time
}

// Store 是线程安全的节点注册表。
type Store struct {
	mu     sync.RWMutex
	opts   Options
	nodes  map[string]*model.Node
	chains map[string]*chainRecord
}

// New 构造一个空的 Store。
func New(opts Options) *Store {
	if opts.HeartbeatTTL <= 0 {
		opts.HeartbeatTTL = 30 * time.Second
	}
	if opts.NodeMaxAge <= 0 {
		opts.NodeMaxAge = 10 * time.Minute
	}
	if opts.ChainRecordTTL <= 0 {
		opts.ChainRecordTTL = 10 * time.Minute
	}
	return &Store{
		opts:   opts,
		nodes:  make(map[string]*model.Node),
		chains: make(map[string]*chainRecord),
	}
}

// Register 登记一个 worker。同一 (addr, model, shard) 重复注册视为幂等更新，
// 避免 worker 重启后留下一个再也不会心跳的僵尸节点。
func (s *Store) Register(req model.RegisterRequest) (*model.Node, error) {
	if req.Addr == "" {
		return nil, errors.New("addr is required")
	}
	if req.ShardIdx < 0 {
		return nil, errors.New("shard_idx must be >= 0")
	}
	if req.TotalSlots <= 0 {
		req.TotalSlots = 1
	}
	if req.NatType == "" {
		req.NatType = model.NatUnknown
	}
	if req.Pool == "" {
		req.Pool = "default"
	}
	if req.Model == "" {
		req.Model = "default"
	}

	now := time.Now()

	s.mu.Lock()
	defer s.mu.Unlock()

	for _, n := range s.nodes {
		if n.Addr == req.Addr && n.Model == req.Model && n.ShardIdx == req.ShardIdx {
			n.Pool = req.Pool
			n.NatType = req.NatType
			n.HasIPv6 = req.HasIPv6
			n.LayerFrom = req.LayerFrom
			n.LayerTo = req.LayerTo
			n.GPUMemMB = req.GPUMemMB
			n.UpMbps = req.UpMbps
			n.TotalSlots = req.TotalSlots
			n.FreeSlots = req.TotalSlots
			n.LastSeenAt = now
			return n.Clone(), nil
		}
	}

	n := &model.Node{
		ID:           newID(),
		Addr:         req.Addr,
		Pool:         req.Pool,
		Model:        req.Model,
		NatType:      req.NatType,
		HasIPv6:      req.HasIPv6,
		ShardIdx:     req.ShardIdx,
		LayerFrom:    req.LayerFrom,
		LayerTo:      req.LayerTo,
		GPUMemMB:     req.GPUMemMB,
		UpMbps:       req.UpMbps,
		TotalSlots:   req.TotalSlots,
		FreeSlots:    req.TotalSlots,
		Reputation:   model.DefaultReputation,
		RegisteredAt: now,
		LastSeenAt:   now,
	}
	s.nodes[n.ID] = n
	return n.Clone(), nil
}

// Beat 更新心跳。FreeSlots 与 RTT 抽样可以与心跳合并上报。
func (s *Store) Beat(id string, req model.BeatRequest) error {
	now := time.Now()

	s.mu.Lock()
	defer s.mu.Unlock()

	n, ok := s.nodes[id]
	if !ok {
		return ErrNotFound
	}
	n.LastSeenAt = now

	if req.FreeSlots >= 0 {
		if req.FreeSlots > n.TotalSlots {
			req.FreeSlots = n.TotalSlots
		}
		n.FreeSlots = req.FreeSlots
	}

	if len(req.RTT) > 0 {
		if n.RTT == nil {
			n.RTT = make(map[string]int, len(req.RTT))
		}
		for k, v := range req.RTT {
			if k == id || v <= 0 {
				continue
			}
			n.RTT[k] = v
		}
		s.trimRTT(n)
	}
	return nil
}

// Get 返回节点快照。
func (s *Store) Get(id string) (*model.Node, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	n, ok := s.nodes[id]
	if !ok {
		return nil, false
	}
	return n.Clone(), true
}

// List 返回全部节点快照。
func (s *Store) List() []*model.Node {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]*model.Node, 0, len(s.nodes))
	for _, n := range s.nodes {
		out = append(out, n.Clone())
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].ShardIdx != out[j].ShardIdx {
			return out[i].ShardIdx < out[j].ShardIdx
		}
		return out[i].ID < out[j].ID
	})
	return out
}

// Candidates 按分片分组返回可用候选。
//
// 返回的 map 以分片序号为键；rejected 汇总每个分片为空的原因，
// 供 /v1/route 在 debug 模式下直接回答"为什么组不出链"。
func (s *Store) Candidates(modelName string, nshards, limit int) (map[int][]*model.Node, []string) {
	now := time.Now()

	s.mu.RLock()
	defer s.mu.RUnlock()

	groups := make(map[int][]*model.Node, nshards)
	reasons := make(map[int][]string, nshards)

	for _, n := range s.nodes {
		if n.Model != modelName {
			continue
		}
		if n.ShardIdx < 0 || n.ShardIdx >= nshards {
			continue
		}
		if r := n.Reason(now, s.opts.HeartbeatTTL, s.opts.MinReputation); r != "" {
			reasons[n.ShardIdx] = append(reasons[n.ShardIdx], fmt.Sprintf("%s(%s)", n.ID, r))
			continue
		}
		groups[n.ShardIdx] = append(groups[n.ShardIdx], n.Clone())
	}

	out := make(map[int][]*model.Node, nshards)
	rejected := make([]string, 0, nshards)

	for i := 0; i < nshards; i++ {
		list := groups[i]
		if len(list) == 0 {
			if rs := reasons[i]; len(rs) > 0 {
				rejected = append(rejected, fmt.Sprintf("shard %d unusable: %v", i, rs))
			} else {
				rejected = append(rejected, fmt.Sprintf("shard %d: no worker registered for model %q", i, modelName))
			}
			continue
		}
		sortCandidates(list)
		if limit > 0 && len(list) > limit {
			list = list[:limit]
		}
		out[i] = list
	}
	return out, rejected
}

// RecordChain 记录一次路由结果，供 Report 关联到具体节点。
func (s *Store) RecordChain(id string, chain []*model.Node) {
	if id == "" || len(chain) == 0 {
		return
	}
	ids := make([]string, len(chain))
	for i, n := range chain {
		ids[i] = n.ID
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.chains[id] = &chainRecord{nodes: ids, created: time.Now()}
}

// Report 依据执行结果调整信誉（DESIGN.md 8.3）。
func (s *Store) Report(req model.ReportRequest) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	rec, ok := s.chains[req.ChainID]
	if !ok {
		return fmt.Errorf("unknown chain: %s", req.ChainID)
	}

	if req.OK {
		for _, id := range rec.nodes {
			n, ok := s.nodes[id]
			if !ok || n.Reputation >= model.ReputationCeiling {
				continue
			}
			n.Reputation += 0.001
			if n.Reputation > model.ReputationCeiling {
				n.Reputation = model.ReputationCeiling
			}
		}
	}

	if req.BadNode != "" {
		if n, ok := s.nodes[req.BadNode]; ok {
			n.Reputation -= 0.5
			if n.Reputation < 0 {
				n.Reputation = 0
			}
		}
	}
	return nil
}

// Sweep 清理超时节点与过期路由记录。
func (s *Store) Sweep(now time.Time) (removedNodes, removedChains int) {
	s.mu.Lock()
	defer s.mu.Unlock()

	for id, n := range s.nodes {
		if now.Sub(n.LastSeenAt) > s.opts.NodeMaxAge {
			delete(s.nodes, id)
			removedNodes++
		}
	}
	for id, r := range s.chains {
		if now.Sub(r.created) > s.opts.ChainRecordTTL {
			delete(s.chains, id)
			removedChains++
		}
	}
	return removedNodes, removedChains
}

// Stats 返回瞬时汇总，供 /healthz 与调试接口使用。
func (s *Store) Stats() map[string]any {
	now := time.Now()

	s.mu.RLock()
	defer s.mu.RUnlock()

	ready, unready := 0, 0
	pools := make(map[string]int, 8)
	for _, n := range s.nodes {
		if n.Ready(now, s.opts.HeartbeatTTL, s.opts.MinReputation) {
			ready++
		} else {
			unready++
		}
		pools[n.Pool]++
	}
	return map[string]any{
		"nodes_total":    len(s.nodes),
		"nodes_ready":    ready,
		"nodes_unready":  unready,
		"pools":          pools,
		"chains_tracked": len(s.chains),
		"heartbeat_ttl":  s.opts.HeartbeatTTL.String(),
	}
}

// ---- 持久化 ----

type snapshot struct {
	Version string        `json:"version"`
	SavedAt time.Time     `json:"saved_at"`
	Nodes   []*model.Node `json:"nodes"`
}

// Save 原子写入 JSON 快照。空路径时不做任何事。
func (s *Store) Save() error {
	path, err := sanitizePath(s.opts.StatePath)
	if err != nil {
		return err
	}
	if path == "" {
		return nil
	}

	s.mu.RLock()
	nodes := make([]*model.Node, 0, len(s.nodes))
	for _, n := range s.nodes {
		nodes = append(nodes, n.Clone())
	}
	s.mu.RUnlock()

	data, err := json.MarshalIndent(snapshot{
		Version: "1",
		SavedAt: time.Now(),
		Nodes:   nodes,
	}, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal snapshot: %w", err)
	}

	dir := filepath.Dir(path)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("mkdir state dir: %w", err)
		}
	}

	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return fmt.Errorf("write tmp snapshot: %w", err)
	}
	if err := os.Rename(tmp, path); err != nil {
		return fmt.Errorf("rename snapshot: %w", err)
	}
	return nil
}

// Load 从快照恢复。文件不存在视为成功（首次启动）。
func (s *Store) Load() error {
	path, err := sanitizePath(s.opts.StatePath)
	if err != nil {
		return err
	}
	if path == "" {
		return nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return fmt.Errorf("read snapshot: %w", err)
	}
	var snap snapshot
	if err := json.Unmarshal(data, &snap); err != nil {
		return fmt.Errorf("unmarshal snapshot: %w", err)
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	for _, n := range snap.Nodes {
		if n == nil || n.ID == "" {
			continue
		}
		s.nodes[n.ID] = n
	}
	return nil
}

// ---- 内部工具 ----

// sanitizePath 对状态文件路径做防御性校验。
// StatePath 来自启动参数（由运维控制，不走请求），这里仍拒绝上级目录跳转，
// 避免配置疏忽把快照写到预期之外的位置。
func sanitizePath(p string) (string, error) {
	if p == "" {
		return "", nil
	}
	clean := filepath.Clean(p)
	if clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("invalid state path: %q", p)
	}
	return clean, nil
}

func (s *Store) trimRTT(n *model.Node) {
	lim := s.opts.MaxRTTPeers
	if lim <= 0 || len(n.RTT) <= lim {
		return
	}
	keys := make([]string, 0, len(n.RTT))
	for k := range n.RTT {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	// 按键名截断而非按时间，是为了让行为可预测、可单元测试。
	for _, k := range keys[:len(keys)-lim] {
		delete(n.RTT, k)
	}
}

// sortCandidates 让"信誉高 + 空闲多"的节点排在前面。
// 真正的路径最优由 router 的 DP 决定，这里只影响截断时谁被保留。
func sortCandidates(list []*model.Node) {
	sort.Slice(list, func(i, j int) bool {
		si, sj := score(list[i]), score(list[j])
		if si != sj {
			return si > sj
		}
		return list[i].ID < list[j].ID
	})
}

func score(n *model.Node) float64 {
	free := 1.0
	if n.TotalSlots > 0 {
		free = float64(n.FreeSlots) / float64(n.TotalSlots)
	}
	return n.Reputation * free
}

func newID() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		// crypto/rand 失败极罕见；退化为时间戳，进程内仍唯一。
		return fmt.Sprintf("n%d", time.Now().UnixNano())
	}
	return "n" + hex.EncodeToString(b[:])
}
