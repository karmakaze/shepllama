# shepllama
Whipping all the Llamas and other Limini asses into shape.

`shepllama` is a high-performance, model-aware load balancer designed specifically for `llama.cpp`'s `llama-server` (and other OpenAI API-compatible backends). It intelligently routes requests based on model availability and real-time backend load.

## Features

* **Model-Aware Routing**: Automatically discovers which models are hosted on which backends at startup.
* **Smart Load Balancing**:
    * **Least-Busy Strategy**: Routes requests to the backend with the fewest active requests for the specific model requested.
    * **LRU Tie-Breaking**: When backends have equal load, it selects the Least Recently Used one to ensure fair distribution.
    * **Global Fallback**: If a requested model is unknown or no specific backend is found, requests fall back to a global Least-Loaded pool of all available backends.
* **Unified Model Directory**: Intercepts `GET /v1/models` requests, queries all backends in real-time, and returns a unified, deduplicated list of all available models across your cluster.
* **High Performance**: Built with Go's `httputil.ReverseProxy` and optimized with custom buffer pools and keep-alive configurations.
* **Configuration**: Supports configuration via command-line flags, environment variables, or a TOML config file.

## Usage

```
shepllama: High-performance OpenAI API load balancer

Usage:
  shepllama [flags]

Flags:
      --addr string        Address to listen on (default "0.0.0.0")
      --backends strings   List of backend URLs
      --config string      config file
  -h, --help               help for shepllama
      --port int           Port to listen on (default 8114)
```

Example `config.ini` (TOML format)
```
[server]
host = "0.0.0.0"
port = 8114

[backends]
hosts = [
    "http://localhost:8080"
]
```

### Prerequisites
* Multiple running instances of `llama-server` (or compatible OpenAI API servers).

### Running the Load Balancer

```bash
# Using CLI flags
./shepllama --addr 0.0.0.0 --port 8114 --backends "http://192.168.1.10:8080,http://192.168.1.11:8080"

# Using a config file
./shepllama --config config.toml
