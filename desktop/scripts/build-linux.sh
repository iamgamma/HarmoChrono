#!/usr/bin/env bash
# Build & optionally install HarmoChrono Studio Desktop on Linux (Arch/CachyOS, Ubuntu/Debian, Fedora).
# Usage:
#   ./desktop/scripts/build-linux.sh                      # Run tests + build optimized release binary
#   ./desktop/scripts/build-linux.sh --install-local      # Also install to ~/.local/bin + Application Menu (no sudo)
#   ./desktop/scripts/build-linux.sh --cuda               # Enable NVIDIA CUDA execution provider
#   ./desktop/scripts/build-linux.sh --packages [bundles] # Build Tauri packages (default: deb,rpm,appimage; e.g. pacman)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DESKTOP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

INSTALL_LOCAL=0
BUILD_PACKAGES=0
BUNDLES="deb,rpm,appimage"
FEATURES=""
SKIP_TESTS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --install-local)
      INSTALL_LOCAL=1
      shift
      ;;
    --cuda)
      FEATURES="cuda"
      shift
      ;;
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    --packages)
      BUILD_PACKAGES=1
      if [[ $# -gt 1 && "$2" != --* ]]; then
        BUNDLES="$2"
        shift 2
      else
        shift
      fi
      ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if ! command -v cargo >/dev/null 2>&1; then
  echo "Error: cargo/rustc not found. Install Rust from https://rustup.rs" >&2
  exit 1
fi

cd "$DESKTOP_DIR"

FEAT_ARGS=()
if [[ -n "$FEATURES" ]]; then
  FEAT_ARGS=(--features "$FEATURES")
fi

if [[ "$SKIP_TESTS" -eq 0 ]]; then
  echo "=== Running Rust engine tests ==="
  cargo test --manifest-path Cargo.toml --workspace "${FEAT_ARGS[@]}"
fi

if [[ "$BUILD_PACKAGES" -eq 1 ]]; then
  if ! command -v node >/dev/null 2>&1; then
    echo "Error: Node.js is required for Tauri package bundling (--packages)." >&2
    exit 1
  fi
  if [[ ! -d node_modules ]]; then
    npm install
  fi
  echo "=== Building Linux Tauri packages ($BUNDLES) ==="
  npx tauri build --bundles "$BUNDLES" "${FEAT_ARGS[@]}"
  echo "Packages generated under desktop/target/release/bundle/"
else
  echo "=== Building optimized Linux release binary ==="
  cargo build --release --manifest-path src-tauri/Cargo.toml "${FEAT_ARGS[@]}"
  echo "Release binary: $DESKTOP_DIR/target/release/harmochrono-studio"
fi

if [[ "$INSTALL_LOCAL" -eq 1 ]]; then
  BIN_SRC="$DESKTOP_DIR/target/release/harmochrono-studio"
  if [[ ! -x "$BIN_SRC" ]]; then
    echo "Error: expected compiled binary at $BIN_SRC" >&2
    exit 1
  fi
  mkdir -p "$HOME/.local/bin" \
           "$HOME/.local/share/applications" \
           "$HOME/.local/share/icons/hicolor/128x128/apps"
  install -m 755 "$BIN_SRC" "$HOME/.local/bin/harmochrono-studio"
  install -m 644 "$DESKTOP_DIR/src-tauri/icons/128x128.png" \
    "$HOME/.local/share/icons/hicolor/128x128/apps/harmochrono-studio.png"
  sed "s|^Exec=.*|Exec=$HOME/.local/bin/harmochrono-studio|" \
    "$DESKTOP_DIR/linux/harmochrono-studio.desktop" \
    > "$HOME/.local/share/applications/harmochrono-studio.desktop"
  command -v update-desktop-database >/dev/null 2>&1 && \
    update-desktop-database "$HOME/.local/share/applications" >/dev/null 2>&1 || true
  echo ""
  echo "Installed locally (no sudo):"
  echo "  Binary:   $HOME/.local/bin/harmochrono-studio"
  echo "  Launcher: $HOME/.local/share/applications/harmochrono-studio.desktop"
fi
