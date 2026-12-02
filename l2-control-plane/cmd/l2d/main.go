// Command l2d 是 P2P 分布式推理网络的 L2 控制面。
//
// 职责边界（DESIGN.md 3.2）：只做节点注册、心跳存活、分片元数据与选链，
// 任何代码路径都不得触碰张量或转发推理流量。
package main

import (
	"context"
	"errors"
	"flag"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"l2d/internal/api"
	"l2d/internal/router"
	"l2d/internal/store"
)

func main() {
	var (
		listen   = flag.String("listen", "127.0.0.1:9080", "HTTP 监听地址")
		state    = flag.String("state", "/var/lib/l2d/state.json", "状态快照路径，空串禁用持久化")
		hbTTL    = flag.Duration("hb-ttl", 30*time.Second, "心跳有效期，超过即不可路由")
		nodeAge  = flag.Duration("node-max-age", 10*time.Minute, "多久无心跳后从内存删除")
		minRep   = flag.Float64("min-rep", 0.2, "路由最低信誉")
		sweepIvl = flag.Duration("sweep", 10*time.Second, "超时清理周期")
		saveIvl  = flag.Duration("save", 60*time.Second, "快照落盘周期")
		nshards  = flag.Int("shards", 8, "流水线分片数")
		layerMs  = flag.Float64("layer-ms", 1.7, "每层单 token 计算时间(ms)，M0 实测后替换")
	)
	flag.Parse()

	log.SetFlags(log.LstdFlags)

	opts := store.DefaultOptions()
	opts.StatePath = *state
	opts.HeartbeatTTL = *hbTTL
	opts.NodeMaxAge = *nodeAge
	opts.MinReputation = *minRep

	st := store.New(opts)
	if err := st.Load(); err != nil {
		// 快照损坏不应阻止启动：控制面是纯内存态，丢失状态只是让已注册节点重新注册。
		log.Printf("load state: %v (starting with empty store)", err)
	}

	cfg := router.DefaultConfig()
	cfg.LayerMs = *layerMs

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	go sweepLoop(ctx, st, *sweepIvl)
	go saveLoop(ctx, st, *saveIvl)

	httpSrv := &http.Server{
		Addr:              *listen,
		Handler:           api.New(st, cfg, *nshards).Handler(),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       15 * time.Second,
		WriteTimeout:      30 * time.Second,
		IdleTimeout:       60 * time.Second,
		MaxHeaderBytes:    16 << 10,
	}

	go func() {
		log.Printf("l2d up: listen=%s shards=%d state=%s hb_ttl=%s", *listen, *nshards, *state, *hbTTL)
		if err := httpSrv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Fatalf("listen: %v", err)
		}
	}()

	<-ctx.Done()
	log.Printf("shutting down")

	shutCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := httpSrv.Shutdown(shutCtx); err != nil {
		log.Printf("graceful shutdown: %v", err)
	}
	if err := st.Save(); err != nil {
		log.Printf("final save: %v", err)
	}
	log.Printf("bye")
}

func sweepLoop(ctx context.Context, st *store.Store, ivl time.Duration) {
	t := time.NewTicker(ivl)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case now := <-t.C:
			if rn, rc := st.Sweep(now); rn > 0 || rc > 0 {
				log.Printf("sweep: nodes_removed=%d chains_removed=%d", rn, rc)
			}
		}
	}
}

func saveLoop(ctx context.Context, st *store.Store, ivl time.Duration) {
	t := time.NewTicker(ivl)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			if err := st.Save(); err != nil {
				log.Printf("save state: %v", err)
			}
		}
	}
}
