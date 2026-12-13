#!/usr/bin/env bash
# Start a local HydraDB node for Tenure and print the env lines to put in .env.
# Uses graph-node from PATH, else builds it from github.com/hydra-db/hydradb, else Docker (ghcr.io/hydra-db/hydradb).
# Building needs Rust plus: apt-get install libcypher-parser-dev libgraphblas-dev libffi-dev pkg-config clang libclang-dev cmake
# and LAGraph 1.0.2 as a static lib (hydradb/scripts/install_lagraph.sh <prefix>), with LAGRAPH_LIB_DIR=<prefix>/lib.
set -euo pipefail

DIR="${HYDRADB_DIR:-$PWD/.hydradb}"
PORT="${HYDRADB_PORT:-7687}"
mkdir -p "$DIR/store" "$DIR/cache"
[ -f "$DIR/auth-token" ] || (umask 077 && openssl rand -hex 32 > "$DIR/auth-token")

export CLOUD_PROVIDER=local GRAPH_ALLOW_PLAINTEXT=true GRAPH_NODE_LOG=warn RUST_MIN_STACK=33554432 GRAPH_USAGE_REPORT_ENABLED=false
export LOCAL_PATH="$DIR/store" GRAPH_DATA_CACHE_DIR="$DIR/cache" GRAPH_AUTH_TOKEN_FILE="$DIR/auth-token"

if ! command -v graph-node >/dev/null && [ "${HYDRADB_BUILD:-0}" = "1" ]; then
  git clone --depth 1 https://github.com/hydra-db/hydradb "$DIR/src" 2>/dev/null || true
  [ -f "$DIR/lagraph/lib/liblagraph.a" ] || "$DIR/src/scripts/install_lagraph.sh" "$DIR/lagraph"
  (cd "$DIR/src" && LAGRAPH_LIB_DIR="$DIR/lagraph/lib" cargo build --locked --release \
     --features server-runtime,experimental-cypher-engine,datafusion-cypher-engine --bin graph-node)
  export PATH="$DIR/src/target/release:$PATH"
fi

if command -v graph-node >/dev/null; then
  GRAPH_BOLT_ADDR="127.0.0.1:$PORT" nohup graph-node > "$DIR/node.log" 2>&1 &
  echo "graph-node started (log: $DIR/node.log)"
elif command -v docker >/dev/null; then
  docker run -d --rm --name "tenure-hydradb-$PORT" --user "$(id -u):$(id -g)" \
    -p "127.0.0.1:$PORT:7687" --mount "type=bind,src=$DIR,dst=/data" \
    -e CLOUD_PROVIDER=local -e GRAPH_ALLOW_PLAINTEXT=true -e GRAPH_NODE_LOG=warn -e RUST_MIN_STACK=33554432 \
    -e LOCAL_PATH=/data/store -e GRAPH_DATA_CACHE_DIR=/data/cache -e GRAPH_AUTH_TOKEN_FILE=/data/auth-token \
    ghcr.io/hydra-db/hydradb:0.5.0
else
  echo "Need graph-node on PATH, HYDRADB_BUILD=1 (cargo), or docker." >&2
  exit 1
fi

echo "HYDRADB_URI=bolt://127.0.0.1:$PORT"
echo "HYDRADB_TOKEN_FILE=$DIR/auth-token"
