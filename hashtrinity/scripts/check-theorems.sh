#!/usr/bin/env bash
# check-theorems.sh — every Lean citation in the crate must resolve to a theorem/def in the
# shipped proof corpus (proof/HashTrinity/) or sit on the external allowlist (proven in sanguine,
# not shipped — see proof/THEOREMS.md). Fails if a citation resolves to nothing.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 2
CORPUS=proof/HashTrinity

# Module label -> corpus file. HashTrinityCore is the sanguine name for Core.lean.
declare -A CORPUS_FILE=(
  [RadixDescent]="$CORPUS/RadixDescent.lean"
  [FoldDepth]="$CORPUS/FoldDepth.lean"
  [GroupProbe]="$CORPUS/GroupProbe.lean"
  [Core]="$CORPUS/Core.lean"
  [HashTrinityCore]="$CORPUS/Core.lean"
  [Song.Table]="$CORPUS/Song/Table.lean"
  [Song.Foundation]="$CORPUS/Song/Foundation.lean"
  [Foundation]="$CORPUS/Song/Foundation.lean"
)

# External modules: proven in sanguine, not shipped. Cited for secondary/codec claims.
EXTERNAL="Web CoordinateReadout EncryptionProjection SangClone NullCell MonadTrinity SanguinePath ListOpsClosedForm SimtSelect WebOfNodes SpinorReadout Train TernaryDP4A InstructionEnergy"

# Collect "Module.symbol" citations from library + test sources (skip the *.lean filename tokens).
cites=$(/usr/bin/grep -rhoE "(RadixDescent|FoldDepth|GroupProbe|HashTrinityCore|Core|Song\.Table|Song\.Foundation|Foundation|Web|CoordinateReadout|EncryptionProjection|SangClone|NullCell|MonadTrinity|SanguinePath|ListOpsClosedForm|SimtSelect|WebOfNodes|SpinorReadout|Train|TernaryDP4A|InstructionEnergy)\.[A-Za-z_][A-Za-z0-9_₀₁₂₃₄]*" src tests --include='*.rs' \
  | /usr/bin/grep -vE "\.lean$" | sort -u)

if [[ -z "$cites" ]]; then echo "ERROR: no citations collected — grep/glob broken"; exit 2; fi

fail=0
unresolved=()
for c in $cites; do
  mod=${c%.*}; sym=${c##*.}
  # Song.Table.foo / Song.Foundation.foo have two dots — recompute.
  case "$c" in
    Song.Table.*)      mod="Song.Table";      sym=${c#Song.Table.} ;;
    Song.Foundation.*) mod="Song.Foundation"; sym=${c#Song.Foundation.} ;;
  esac
  if [[ -n "${CORPUS_FILE[$mod]:-}" ]]; then
    if /usr/bin/grep -qE "^(theorem|lemma|def|abbrev) +$sym\b" "${CORPUS_FILE[$mod]}"; then
      : # resolved in corpus
    else
      unresolved+=("$c  (corpus $mod, symbol not found)"); fail=1
    fi
  elif [[ " $EXTERNAL " == *" $mod "* ]]; then
    : # external allowlist
  else
    unresolved+=("$c  (unknown module)"); fail=1
  fi
done

if (( fail )); then
  echo "UNRESOLVED citations (tighten the doc-comment or add to the allowlist):"
  printf '  %s\n' "${unresolved[@]}"
  exit 1
fi
echo "OK — every Lean citation resolves to the corpus or the external allowlist."
