package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"strconv"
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

// --- ROUND ROBIN POOL ---
// Manages a list of URLs and rotates through them safely.
type targetPool struct {
	targets []*url.URL
	mu      sync.Mutex
	index   int
}

func newTargetPool(urls []string) (*targetPool, error) {
	var targets []*url.URL
	for _, u := range urls {
		parsed, err := url.Parse(u)
		if err != nil {
			return nil, fmt.Errorf("invalid backend url '%s'", u)
		}
		targets = append(targets, parsed)
	}
	return &targetPool{targets: targets}, nil
}

func (tp *targetPool) Next() *url.URL {
	tp.mu.Lock()
	defer tp.mu.Unlock()
	if len(tp.targets) == 0 {
		return nil
	}
	target := tp.targets[tp.index]
	tp.index = (tp.index + 1) % len(tp.targets)
	return target
}

// --- BACKEND MANAGER ---
// Holds the routing logic: map of model -> specific pool, plus a fallback pool.
type BackendManager struct {
	fallback *targetPool
	routes   map[string]*targetPool
}

func NewBackendManager(backends []string, routes map[string][]string) (*BackendManager, error) {
	fallbackPool, err := newTargetPool(backends)
	if err != nil {
		return nil, err
	}

	routePools := make(map[string]*targetPool)
	for modelName, urls := range routes {
		pool, err := newTargetPool(urls)
		if err == nil && len(urls) > 0 {
			routePools[modelName] = pool
		}
	}

	return &BackendManager{
		fallback: fallbackPool,
		routes:   routePools,
	}, nil
}

// GetModelTarget returns a target ONLY if the model is explicitly known.
// Returns nil if the model is not found.
func (bm *BackendManager) GetModelTarget(modelName string) *url.URL {
	if modelName == "" {
		return nil
	}
	if pool, exists := bm.routes[modelName]; exists {
		return pool.Next()
	}
	return nil
}

// GetAnyTarget returns a target from the global pool (Round Robin).
func (bm *BackendManager) GetAnyTarget() *url.URL {
	return bm.fallback.Next()
}

// GetAllTargets returns all backends for broadcasting.
func (bm *BackendManager) GetAllTargets() []*url.URL {
	return bm.fallback.targets
}

// --- API STRUCTURES ---

// ModelResponse used for initial discovery parsing
type ModelResponse struct {
	Data []struct {
		ID string `json:"id"`
	} `json:"data"`
}

// OpenAIModelsList used for runtime merging (generic to preserve fields)
type OpenAIModelsList struct {
	Object string                   `json:"object"`
	Data   []map[string]interface{} `json:"data"`
}

// ModelRequest is a minimal struct to peek at the "model" field in POST requests
type ModelRequest struct {
	Model string `json:"model"`
}

// --- DISCOVERY LOGIC ---

// discoverModels queries all backends in parallel to map models to hosts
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
			// Use JoinPath for correct slash handling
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

// handleModelsBroadcast queries all backends in real-time, merges lists, and returns combined JSON
func (h *LoadBalancerHandler) handleModelsBroadcast(w http.ResponseWriter, r *http.Request) {
	targets := h.manager.GetAllTargets()
	var wg sync.WaitGroup
	var mu sync.Mutex

	// Map to deduplicate models by ID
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

	// 2. Determine Target for Generation Requests
	var requestedModel string
	var target *url.URL

	// Only parse body for POST requests to find the model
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

	// 3. Routing Policy (Explicit)

	// A. Try to find a backend specific to the model
	if requestedModel != "" {
		target = h.manager.GetModelTarget(requestedModel)
	}

	// B. If no specific backend found (or no model requested), fallback to global Round-Robin
	if target == nil {
		target = h.manager.GetAnyTarget()
		// Optional: Log fallback if you want visibility
		// log.Printf("Falling back to global pool for model: %s", requestedModel)
	}

	// C. If still nil, we truly have no backends
	if target == nil {
		http.Error(w, "No available backends", http.StatusServiceUnavailable)
		return
	}

	// 4. Forward Request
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

	// 1. Initial Discovery (Parallel)
	log.Println("Discovering models on backends...")
	modelMap, err := discoverModels(backendURLs)
	if err != nil {
		log.Printf("Warning: Model discovery encountered errors: %v", err)
	}

	// 2. Initialize Routing Logic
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
