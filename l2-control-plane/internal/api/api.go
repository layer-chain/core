// Package api 是 L2 控制面的 HTTP 层。
//
// 设计约束（DESIGN.md 3.3）：所有路由接口都是无状态纯函数风格——
// 读 store 快照、计算、返回，不在请求路径上做阻塞或长期持有的状态，
// 这样单机 2C4G 在 1000 节点下仍有充足余量。
package api

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"strconv"
	"sync/atomic"
	"time"

	"l2d/internal/model"
	"l2d/internal/router"
	"l2d/internal/store"
)

// maxBodyBytes 限制请求体。信令报文通常在 1KB 以内，64KB 已是宽松上限。
const maxBodyBytes = 64 << 10

var chainSeq atomic.Uint64

// Server 持有路由所需的最小依赖。
type Server struct {
	store    *store.Store
	cfg      router.Config
	nshards  int
	startAt  time.Time
	requests atomic.Uint64
}

// New 构造 HTTP 服务。
func New(st *store.Store, cfg router.Config, nshards int) *Server {
	if nshards <= 0 {
		nshards = 8
	}
	return &Server{
		store:   st,
		cfg:     cfg,
		nshards: nshards,
		startAt: time.Now(),
	}
}

// Handler 返回挂好路由与中间件的 http.Handler。
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", s.handleHealth)
	mux.HandleFunc("GET /v1/nodes", s.handleList)
	mux.HandleFunc("POST /v1/nodes", s.handleRegister)
	mux.HandleFunc("POST /v1/nodes/{id}/beat", s.handleBeat)
	mux.HandleFunc("POST /v1/route", s.handleRoute)
	mux.HandleFunc("POST /v1/report", s.handleReport)
	return withRecover(withLog(mux))
}

// ---- handlers ----

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"status":     "ok",
		"uptime_s":   int(time.Since(s.startAt).Seconds()),
		"requests":   s.requests.Load(),
		"store":      s.store.Stats(),
		"nshards":    s.nshards,
		"layer_ms":   s.cfg.LayerMs,
		"same_pool_rtt_ms":  s.cfg.SamePoolRTT,
		"cross_pool_rtt_ms": s.cfg.CrossPoolRTT,
	})
}

func (s *Server) handleList(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"nodes": s.store.List()})
}

func (s *Server) handleRegister(w http.ResponseWriter, r *http.Request) {
	var req model.RegisterRequest
	if err := decodeJSON(r, &req); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	n, err := s.store.Register(req)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, n)
}

func (s *Server) handleBeat(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if id == "" {
		writeErr(w, http.StatusBadRequest, "missing node id")
		return
	}

	// FreeSlots 缺省值 -1 表示"本次心跳不更新槽位"。
	// 直接给 0 会被误当成"节点已满"，因此必须用哨兵值区分。
	req := model.BeatRequest{FreeSlots: -1}
	if err := decodeJSON(r, &req); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}

	if err := s.store.Beat(id, req); err != nil {
		if errors.Is(err, store.ErrNotFound) {
			writeErr(w, http.StatusNotFound, "unknown node, please re-register")
			return
		}
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (s *Server) handleRoute(w http.ResponseWriter, r *http.Request) {
	var req model.RouteRequest
	if err := decodeJSON(r, &req); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	if req.Model == "" {
		req.Model = "default"
	}
	if req.PromptTokens < 0 {
		req.PromptTokens = 0
	}
	if req.MaxNewTokens <= 0 {
		req.MaxNewTokens = 128
	}

	cands, rejected := s.store.Candidates(req.Model, s.nshards, s.cfg.MaxPerShard)

	shards := make([][]*model.Node, s.nshards)
	for i := 0; i < s.nshards; i++ {
		if list, ok := cands[i]; ok {
			shards[i] = list
		}
	}

	chain, hopMs, ok := router.BuildChain(shards, s.cfg)
	if !ok {
		log.Printf("route rejected model=%s prompt=%d reasons=%v", req.Model, req.PromptTokens, rejected)
		resp := model.RouteResponse{Pool: req.ClientPool}
		if req.Debug {
			resp.Rejected = rejected
		}
		writeJSON(w, http.StatusServiceUnavailable, resp)
		return
	}

	chainID := newChainID()
	s.store.RecordChain(chainID, chain)

	tokenMs := router.EstTokenMs(chain, s.cfg)
	ttftMs, timeoutMs := router.TimeoutMs(chain, req.PromptTokens, req.MaxNewTokens, s.cfg)

	hops := make([]model.ChainHop, len(chain))
	for i, n := range chain {
		hops[i] = model.ChainHop{
			NodeID:    n.ID,
			Addr:      n.Addr,
			ShardIdx:  n.ShardIdx,
			LayerFrom: n.LayerFrom,
			LayerTo:   n.LayerTo,
		}
	}

	log.Printf("route chain=%s model=%s hops=%d hop_total_ms=%d token_ms=%d ttft_ms=%d timeout_ms=%d",
		chainID, req.Model, len(chain), hopMs, tokenMs, ttftMs, timeoutMs)

	writeJSON(w, http.StatusOK, model.RouteResponse{
		ChainID:    chainID,
		Chain:      hops,
		EstTokenMs: tokenMs,
		TimeoutMs:  timeoutMs,
		Pool:       chain[0].Pool,
	})
}

func (s *Server) handleReport(w http.ResponseWriter, r *http.Request) {
	var req model.ReportRequest
	if err := decodeJSON(r, &req); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	if err := s.store.Report(req); err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

// ---- 中间件 ----

func withRecover(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer func() {
			if v := recover(); v != nil {
				log.Printf("panic %s %s: %v", r.Method, r.URL.Path, v)
				writeErr(w, http.StatusInternalServerError, "internal error")
			}
		}()
		next.ServeHTTP(w, r)
	})
}

type statusRecorder struct {
	http.ResponseWriter
	status int
}

func (r *statusRecorder) WriteHeader(code int) {
	r.status = code
	r.ResponseWriter.WriteHeader(code)
}

// withLog 只记录错误与路由决策。
// 心跳与注册的成功路径不落盘——1000 节点 × 每 10s 一次心跳 = 864 万条/天，
// 全量记日志会把这台机器的 journal 迅速撑爆（当前已 698MB）。
func withLog(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		rec := &statusRecorder{ResponseWriter: w, status: http.StatusOK}
		next.ServeHTTP(rec, r)
		if rec.status >= http.StatusBadRequest {
			log.Printf("%s %s %d %s", r.Method, r.URL.Path, rec.status, time.Since(start).Round(time.Millisecond))
		}
	})
}

// ---- 工具 ----

func decodeJSON(r *http.Request, v any) error {
	if r.Body == nil {
		return errors.New("empty body")
	}
	dec := json.NewDecoder(io.LimitReader(r.Body, maxBodyBytes))
	// 严格模式：未知字段直接报错，尽早暴露线协议版本不一致。
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return fmt.Errorf("invalid json: %w", err)
	}
	return nil
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func writeErr(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]string{"error": msg})
}

func newChainID() string {
	return "c" + strconv.FormatInt(time.Now().UnixNano(), 36) + "-" + strconv.FormatUint(chainSeq.Add(1), 36)
}
