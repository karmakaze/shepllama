package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/spf13/cobra"
	"github.com/spf13/viper"
)

const bufferSize = 32768

var (
	cfgFile    string
	ErrConfig  = errors.New("config error")
	ErrRuntime = errors.New("runtime error")
)

// --- BUFFER POOL ---
var bufferPool = sync.Pool{
	New: func() interface{} {
		b := make([]byte, bufferSize)
		return &b
	},
}

type pooledBufferProvider struct{}

func (p *pooledBufferProvider) Get() []byte { return *bufferPool.Get().(*[]byte) }
func (p *pooledBufferProvider) Put(b []byte) {
	if cap(b) >= bufferSize {
		b = b[:bufferSize]
		bufferPool.Put(&b)
	}
}

// --- BACKEND MANAGER ---
type BackendManager struct {
	mu       sync.Mutex
	fallback []*url.URL
	routes   map[string][]*url.URL
	stats    map[string]int
}

func NewBackendManager(backends []string, routeMap map[string][]string) (*BackendManager, error) {
	var fallback []*url.URL
	for _, u := range backends {
		parsed, err := url.Parse(u)
		if err != nil {
			return nil, fmt.Errorf("invalid backend url '%s'", u)
		}
		fallback = append(fallback, parsed)
	}

	parsedRoutes := make(map[string][]*url.URL)
	for modelName, urls := range routeMap {
		var uList []*url.URL
		for _, u := range urls {
			parsed, err := url.Parse(u)
			if err == nil {
				uList = append(uList, parsed)
			}
		}
		if len(uList) > 0 {
			parsedRoutes[modelName] = uList
		}
	}

	return &BackendManager{
		fallback: fallback,
		routes:   parsedRoutes,
		stats:    make(map[string]int),
	}, nil
}

// selectBest finds the Least Loaded backend and optionally increments the stat count.
func (bm *BackendManager) selectBest(candidates []*url.URL, model string, track bool) (*url.URL, []*url.URL) {
	if len(candidates) == 0 {
		return nil, candidates
	}

	bestIdx := -1
	minCount := math.MaxInt

	// 1. Find the best candidate (Least Connections)
	for i, target := range candidates {
		key := target.Host + "|" + model
		count := bm.stats[key]

		if count < minCount {
			minCount = count
			bestIdx = i
		}
		// Optimization: If count is 0, we can't get lower.
		if minCount == 0 {
			break
		}
	}

	if bestIdx == -1 {
		return nil, candidates
	}

	selected := candidates[bestIdx]

	// 2. Conditionally increment stats (Atomic Reservation)
	// We only reserve the slot if this is a request type we are tracking.
	if track {
		bm.stats[selected.Host+"|"+model]++
	}

	// 3. Move selected to end (LRU maintenance)
	copy(candidates[bestIdx:], candidates[bestIdx+1:])
	candidates[len(candidates)-1] = nil
	candidates = candidates[:len(candidates)-1]
	candidates = append(candidates, selected)

	return selected, candidates
}

func (bm *BackendManager) GetModelTarget(modelName string, track bool) *url.URL {
	bm.mu.Lock()
	defer bm.mu.Unlock()

	if modelName == "" {
		return nil
	}

	candidates, exists := bm.routes[modelName]
	if !exists {
		return nil
	}

	target, newOrder := bm.selectBest(candidates, modelName, track)
	bm.routes[modelName] = newOrder
	return target
}

func (bm *BackendManager) GetAnyTarget(modelName string, track bool) *url.URL {
	bm.mu.Lock()
	defer bm.mu.Unlock()

	target, newOrder := bm.selectBest(bm.fallback, modelName, track)
	bm.fallback = newOrder
	return target
}

func (bm *BackendManager) GetAllTargets() []*url.URL {
	bm.mu.Lock()
	defer bm.mu.Unlock()

	targets := make([]*url.URL, len(bm.fallback))
	copy(targets, bm.fallback)
	return targets
}

func (bm *BackendManager) Done(backendHost, model string) {
	bm.mu.Lock()
	defer bm.mu.Unlock()

	key := backendHost + "|" + model
	bm.stats[key]--
	if bm.stats[key] <= 0 {
		delete(bm.stats, key)
	}
}

// --- API STRUCTURES ---

type ModelResponse struct {
	Data []struct {
		ID string `json:"id"`
	} `json:"data"`
}

type OpenAIModelsList struct {
	Object string                   `json:"object"`
	Data   []map[string]interface{} `json:"data"`
}

type ModelRequest struct {
	Model string `json:"model"`
}

// --- DISCOVERY LOGIC ---

func discoverModels(backends []string) (map[string][]string, error) {
	rawMap := make(map[string][]string)
	var mu sync.Mutex
	var wg sync.WaitGroup

	client := &http.Client{Timeout: 5 * time.Second}

	for _, backendURL := range backends {
		wg.Add(1)
		go func(uStr string) {
			defer wg.Done()
			u, err := url.Parse(uStr)
			if err != nil {
				log.Printf("Skipping invalid backend %s: %v", uStr, err)
				return
			}
			modelsURL := u.JoinPath("/v1/models").String()

			resp, err := client.Get(modelsURL)
			if err != nil {
				log.Printf("Discovery failed for %s: %v", uStr, err)
				return
			}
			defer resp.Body.Close()

			if resp.StatusCode != http.StatusOK {
				log.Printf("Backend %s returned status %d on discovery", uStr, resp.StatusCode)
				return
			}

			var payload ModelResponse
			if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
				log.Printf("Failed to decode models from %s: %v", uStr, err)
				return
			}

			mu.Lock()
			for _, item := range payload.Data {
				rawMap[item.ID] = append(rawMap[item.ID], uStr)
			}
			mu.Unlock()
			log.Printf("Backend %s supports %d models", uStr, len(payload.Data))
		}(backendURL)
	}

	wg.Wait()
	return rawMap, nil
}

// --- HANDLER & PROXY ---

type contextKey string

const targetKey contextKey = "targetHost"

type LoadBalancerHandler struct {
	manager *BackendManager
	proxy   *httputil.ReverseProxy
	client  *http.Client
}

func (h *LoadBalancerHandler) handleModelsBroadcast(w http.ResponseWriter, r *http.Request) {
	targets := h.manager.GetAllTargets()
	var wg sync.WaitGroup
	var mu sync.Mutex

	mergedModels := make(map[string]map[string]interface{})

	for _, target := range targets {
		wg.Add(1)
		go func(t *url.URL) {
			defer wg.Done()
			backendURL := t.JoinPath("/v1/models").String()

			resp, err := h.client.Get(backendURL)
			if err != nil {
				log.Printf("Failed to fetch models from %s: %v", t.Host, err)
				return
			}
			defer resp.Body.Close()

			if resp.StatusCode != http.StatusOK {
				return
			}

			var list OpenAIModelsList
			if err := json.NewDecoder(resp.Body).Decode(&list); err != nil {
				return
			}

			mu.Lock()
			for _, model := range list.Data {
				if id, ok := model["id"].(string); ok {
					if _, exists := mergedModels[id]; !exists {
						mergedModels[id] = model
					}
				}
			}
			mu.Unlock()
		}(target)
	}

	wg.Wait()

	finalList := make([]map[string]interface{}, 0, len(mergedModels))
	for _, m := range mergedModels {
		finalList = append(finalList, m)
	}

	response := OpenAIModelsList{
		Object: "list",
		Data:   finalList,
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(response)
}

func (h *LoadBalancerHandler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	// 1. Intercept Model Listing (Broadcast)
	if r.Method == http.MethodGet && r.URL.Path == "/v1/models" {
		h.handleModelsBroadcast(w, r)
		return
	}

	// 2. Parse Model (if POST)
	var requestedModel string
	if r.Method == http.MethodPost {
		bodyBytes, err := io.ReadAll(r.Body)
		if err == nil {
			r.Body = io.NopCloser(bytes.NewBuffer(bodyBytes))
			var reqPayload ModelRequest
			if json.Unmarshal(bodyBytes, &reqPayload) == nil {
				requestedModel = reqPayload.Model
			}
		}
	}

	// 3. Determine if we should track stats
	shouldTrack := requestedModel != "" && (strings.HasPrefix(r.URL.Path, "/v1/completions") || strings.HasPrefix(r.URL.Path, "/v1/chat/completions"))

	// 4. Get Target (Passing tracking intent)
	var target *url.URL

	// A. Try Model specific route
	if requestedModel != "" {
		target = h.manager.GetModelTarget(requestedModel, shouldTrack)
	}

	// B. Fallback to global
	if target == nil {
		target = h.manager.GetAnyTarget(requestedModel, shouldTrack)
	}

	if target == nil {
		http.Error(w, "No available backends", http.StatusServiceUnavailable)
		return
	}

	// 5. Cleanup Stats (Only if we tracked it)
	if shouldTrack {
		defer h.manager.Done(target.Host, requestedModel)
	}

	ctx := context.WithValue(r.Context(), targetKey, target)
	h.proxy.ServeHTTP(w, r.WithContext(ctx))
}

// --- COBRA & VIPER SETUP ---

var rootCmd = &cobra.Command{
	Use:           "shepllama",
	Short:         "High-performance load balancer with TOML support",
	RunE:          runLoadBalancer,
	SilenceErrors: true,
	SilenceUsage:  true,
}

func init() {
	cobra.OnInitialize(initConfig)
	rootCmd.PersistentFlags().StringVar(&cfgFile, "config", "", "config file")
	rootCmd.PersistentFlags().String("addr", "0.0.0.0", "Address to listen on")
	rootCmd.PersistentFlags().Int("port", 8114, "Port to listen on")
	rootCmd.PersistentFlags().StringSlice("backends", []string{}, "List of backend URLs")

	viper.BindPFlag("server.host", rootCmd.PersistentFlags().Lookup("addr"))
	viper.BindPFlag("server.port", rootCmd.PersistentFlags().Lookup("port"))
	viper.BindPFlag("backends.hosts", rootCmd.PersistentFlags().Lookup("backends"))
}

func initConfig() {
	viper.AutomaticEnv()
	if cfgFile != "" {
		viper.SetConfigFile(cfgFile)
		viper.SetConfigType("toml")
		if err := viper.ReadInConfig(); err != nil {
			fmt.Fprintf(os.Stderr, "Failed to load config file '%s': %v\n", cfgFile, err)
			os.Exit(2)
		}
		log.Printf("Using config file: %s", viper.ConfigFileUsed())
	}
}

// --- RUNNER ---

func runLoadBalancer(cmd *cobra.Command, args []string) error {
	listenAddr := viper.GetString("server.host")
	listenPort := viper.GetInt("server.port")
	backendURLs := viper.GetStringSlice("backends.hosts")

	if len(backendURLs) == 0 {
		return fmt.Errorf("No backends provided. Use --backends flag or a config file")
	}

	log.Println("Discovering models on backends...")
	modelMap, err := discoverModels(backendURLs)
	if err != nil {
		log.Printf("Warning: Model discovery encountered errors: %v", err)
	}

	lbManager, err := NewBackendManager(backendURLs, modelMap)
	if err != nil {
		return fmt.Errorf("Failed to initialize backend manager: %v", err)
	}
	log.Printf("Routing initialized. Known models: %d. Total backends: %d.", len(lbManager.routes), len(backendURLs))

	transport := &http.Transport{
		Proxy: http.ProxyFromEnvironment,
		DialContext: (&net.Dialer{
			Timeout:   30 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		ForceAttemptHTTP2:   true,
		MaxIdleConns:        1000,
		MaxIdleConnsPerHost: 100,
		IdleConnTimeout:     90 * time.Second,
	}

	proxy := &httputil.ReverseProxy{
		Transport:  transport,
		BufferPool: &pooledBufferProvider{},
		Director: func(req *http.Request) {
			target, ok := req.Context().Value(targetKey).(*url.URL)
			if !ok || target == nil {
				return
			}
			req.URL.Scheme = target.Scheme
			req.URL.Host = target.Host
			req.Header.Del("X-Forwarded-For")
		},
	}

	handler := &LoadBalancerHandler{
		manager: lbManager,
		proxy:   proxy,
		client:  &http.Client{Timeout: 10 * time.Second},
	}

	listenAddrPort := net.JoinHostPort(listenAddr, strconv.Itoa(listenPort))
	server := &http.Server{
		Addr:    listenAddrPort,
		Handler: handler,
	}

	log.Printf("Load Balancer listening on %s", listenAddrPort)
	if err := server.ListenAndServe(); err != nil {
		return fmt.Errorf("Server failed: %v", err)
	}

	return nil
}

func main() {
	if err := rootCmd.Execute(); err != nil {
		exitCode := 1
		if errors.Is(err, ErrConfig) {
			exitCode = 2
			fmt.Fprintf(os.Stderr, "%v\n", err)
		} else if errors.Is(err, ErrRuntime) {
			exitCode = 3
			fmt.Fprintf(os.Stderr, "%v\n", err)
		} else {
			fmt.Fprintf(os.Stderr, "%v\n", err)
		}
		os.Exit(exitCode)
	}
}
