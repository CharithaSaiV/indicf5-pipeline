#!/usr/bin/env bash
# Copies the patched model.py into the HuggingFace cache.
# Run this AFTER the app has downloaded ai4bharat/IndicF5 at least once.

CACHE="$HOME/.cache/huggingface/modules/transformers_modules/ai4bharat/IndicF5"
SNAPSHOT=$(ls "$CACHE" 2>/dev/null | head -1)

if [ -z "$SNAPSHOT" ]; then
  echo "ERROR: IndicF5 not yet downloaded. Run the app once first."
  exit 1
fi

TARGET="$CACHE/$SNAPSHOT/model.py"
cp patches/model.py "$TARGET"
echo "Patched model.py -> $TARGET"
