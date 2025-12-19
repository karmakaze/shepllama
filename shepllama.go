package main

import (
	"errors"
	"fmt"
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

// --- BUFFER POOL (Unchanged) ---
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

// --- BACKEND MANAGER (Unchanged) ---
type BackendManager struct {
	targets []*url.URL
	mu      sync.Mutex
	index   int
}

func NewBackendManager(urls []string) (*BackendManager, error) {
	var targets []*url.URL
	for _, u := range urls {
		parsed, err := url.Parse(u)
		if err != nil {
			return nil, fmt.Errorf("Invalid backend url '%s'", u)
		}
		targets = append(targets, parsed)
	}
	return &BackendManager{targets: targets}, nil
}

func (bm *BackendManager) Next() *url.URL {
	bm.mu.Lock()
	defer bm.mu.Unlock()
	if len(bm.targets) == 0 {
		return nil
	}
	target := bm.targets[bm.index]
	bm.index = (bm.index + 1) % len(bm.targets)
	return target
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
	// Viper retrieves values in this order of precedence:
	// 1. CLI Flags (via BindPFlag)
	// 2. Environment Variables (via AutomaticEnv)
	// 3. Config File (if loaded)
	// 4. Defaults (we aren't setting any, forcing explicit config)

	listenAddr := viper.GetString("server.host")
	listenPort := viper.GetInt("server.port")
	backendURLs := viper.GetStringSlice("backends.hosts")

	// Validation: Ensure we have backends from somewhere (Flag or File)
	if len(backendURLs) == 0 {
		return fmt.Errorf("No backends provided. Use --backends flag or a config file")
	}

	lb, err := NewBackendManager(backendURLs)
	if err != nil {
		return fmt.Errorf("Failed to parse backend URLs: %v", err)
	}
	log.Printf("Proxying requests to %d backends: %v", len(lb.targets), backendURLs)

	// Configure Transport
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
			target := lb.Next()
			req.URL.Scheme = target.Scheme
			req.URL.Host = target.Host
			req.Header.Del("X-Forwarded-For")
		},
	}

	listenAddrPort := net.JoinHostPort(listenAddr, strconv.Itoa(listenPort))
	server := &http.Server{
		Addr:    listenAddrPort,
		Handler: proxy,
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
