# Qwen4 35B-A3B

Qwen4 35B-A3B is a mixture-of-experts model that reads text and images and
writes text: 40 layers, a 2048-wide stream and 256 experts, 8 of them per
token. Gufo runs its Q4 GGUF, optionally with the model's own multi-token
prediction (MTP) head.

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

## Performance

As of December 4, 2026, on Strix Halo, one user, 2,048-token prompts:

| Cached prefix (tokens) | Prompt (tok/s) | Generation, AR (tok/s) |
| ---: | ---: | ---: |
| 0 | 3,306 | 58.4 |
| 8,192 | 3,166 | 56.4 |
| 32,768 | 3,010 | 56.2 |

MTP generates about 75 tok/s on the same text. For llama.cpp comparisons and
quality measurements see the [benchmarks](../internal/models/qwen4-35b-a3b/BENCHMARKS.md) and [quality notes](../internal/models/qwen4-35b-a3b/QUALITY.md).
