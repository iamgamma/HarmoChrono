#!/usr/bin/env bash
# HarmoChrono Studio — Linux PipeWire / PulseAudio Virtual Microphone Manager
# Usage:
#   ./desktop/scripts/setup-linux-virtual-mic.sh create   # Create HarmoChrono_Virtual_Sink + HarmoChrono_Virtual_Mic (no sudo)
#   ./desktop/scripts/setup-linux-virtual-mic.sh remove   # Unload virtual mic modules cleanly
#   ./desktop/scripts/setup-linux-virtual-mic.sh status   # Check whether virtual mic is active

set -euo pipefail

SINK_NAME="harmochrono_virtual_sink"
MIC_NAME="harmochrono_virtual_mic"

if ! command -v pactl >/dev/null 2>&1; then
  echo "Error: pactl is required (install pipewire-pulse or pulseaudio-utils)." >&2
  exit 1
fi

cmd="${1:-status}"

case "$cmd" in
  create)
    if ! pactl list short sinks | grep -q "$SINK_NAME"; then
      pactl load-module module-null-sink \
        "sink_name=$SINK_NAME" \
        rate=48000 \
        channels=2 \
        "sink_properties=device.description=HarmoChrono_Virtual_Sink" >/dev/null
      echo "Created virtual sink: $SINK_NAME"
    else
      echo "Virtual sink already exists: $SINK_NAME"
    fi

    if ! pactl list short sources | grep -q "$MIC_NAME"; then
      pactl load-module module-remap-source \
        "master=${SINK_NAME}.monitor" \
        "source_name=$MIC_NAME" \
        rate=48000 \
        channels=1 \
        remix=yes \
        "source_properties=device.description=HarmoChrono_Virtual_Mic" >/dev/null
      echo "Created virtual microphone: $MIC_NAME"
    else
      echo "Virtual microphone already exists: $MIC_NAME"
    fi

    echo ""
    echo "Ready! Next steps:"
    echo "  1. In HarmoChrono Studio, select Output = '[Virtual Mic] HarmoChrono_Virtual_Sink'."
    echo "  2. In Zoom, Discord, Chrome/Meet, Teams, or OBS, select Microphone = 'HarmoChrono_Virtual_Mic'."
    ;;

  remove)
    unloaded=0
    while IFS=$'\t' read -r mod_id _mod_name mod_args; do
      if [[ "$mod_args" == *"$MIC_NAME"* ]]; then
        pactl unload-module "$mod_id" && unloaded=$((unloaded + 1))
      fi
    done < <(pactl list short modules)

    while IFS=$'\t' read -r mod_id _mod_name mod_args; do
      if [[ "$mod_args" == *"$SINK_NAME"* ]]; then
        pactl unload-module "$mod_id" && unloaded=$((unloaded + 1))
      fi
    done < <(pactl list short modules)

    echo "Unloaded $unloaded HarmoChrono virtual audio module(s)."
    ;;

  status)
    echo "=== HarmoChrono Linux Virtual Mic Status ==="
    if pactl list short sinks | grep -q "$SINK_NAME"; then
      echo "  Sink: active ($SINK_NAME)"
    else
      echo "  Sink: not loaded"
    fi
    if pactl list short sources | grep -q "$MIC_NAME"; then
      echo "  Mic:  active ($MIC_NAME)"
    else
      echo "  Mic:  not loaded"
    fi
    ;;

  *)
    echo "Usage: $0 {create|remove|status}" >&2
    exit 2
    ;;
esac
