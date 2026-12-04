# Qwen4 35B-A3B

Qwen4 35B-A3B is a mixture-of-experts model that reads text and images and
writes text. Gufo runs its Q4 GGUF on the [Qwen3.8 Flash-Next](qwen3.8-flash-next.md)
engine: the two share an architecture, and Qwen4 is the smaller one, with 40
layers, a 2048-wide stream and 256 experts, 8 of them per token.

## Files

| File | Needed for |
| --- | --- |
| `UD-Q4_K_XL/*` (two shards) | Text |
| `mmproj-BF16.gguf` | Images |
| `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | MTP (optional) |

```sh
gufo model install qwen4-35b-a3b-q4 --component mtp
```

It installs the weights and the image projector; `--component mtp` adds the
2 GB MTP head.

## Run

Pass the model ID, or the path of the first shard; Gufo finds the other.

```sh
gufo chat --model qwen4-35b-a3b-q4
MTP=~/.local/share/gufo/models/qwen4-35b-a3b-q4/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
gufo serve llm --model qwen4-35b-a3b-q4 --speculative mtp \
  --mtp-model "$MTP" --sessions 2 --context 32768
```

## Decoding and thinking

Qwen4 has no DFlash2 drafter yet; use AR or MTP. Its chat format differs from
Qwen3.8's: the reasoning effort is `low`, `high` (the default) or `xhigh`,
and turning thinking off sets it to `off`. Gufo maps `--reasoning-effort
minimal` and `low` to `low`, `medium` and `high` to `high`, and higher
efforts to `xhigh`.
