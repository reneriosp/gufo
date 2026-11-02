Sampling (`src/core/sampling.hpp`): `SamplingConfig::logit_bias` (sorted,
unique, finite) shifts the raw logits before every other filter. `SamplerState`
gains `Suppress`, `suppressed`, `CanUsePlainArgmax`, `HasLogitTransform` and
`NeedsHostLogits`; GPU samplers that cannot apply bias or a suppression mask
must gate on `NeedsHostLogits()` instead of `NeedsConstraintMask()` alone.
`can_use_unmodified_argmax()` is false while a bias is set.

Text (`src/ext/text.hpp`): `TextRunner::ResolveLiteral` maps an OpenAI
`logit_bias` key to one vocabulary token; the default resolves a piece that
tokenizes to one token or a decimal ID below `VocabularySize()`.

Image (`src/core/image.hpp`): `kMaxRequestImageBytes` (256 MiB) bounds all
images of one request; `ImageReadBudget::remaining_bytes` starts there. A single
image keeps the `kMaxEncodedImageBytes` limit.
