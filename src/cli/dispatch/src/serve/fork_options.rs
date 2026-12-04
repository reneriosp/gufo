//! Options of this fork that set one environment variable each.
//!
//! The flag and its variable are one setting: a flag overrides a variable
//! already in the environment. The host applies the assignments (`NAME=VALUE`
//! lines of `GufoCliServeLlm::fork_env`) before the model loads. The
//! `--paged-kv-*` names are those of the paged-KV work, which now rides on the
//! shared session state: they control the cache tier's preemption, idle spill
//! and the host margin; `--vision-cache-*` size the image embedding caches.

use crate::parser::{Kind, Parsed};

/// How a flag's value is checked and passed on.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Setting {
    /// Digits only; passed on as given.
    Number,
    /// `on` or `off`; passed on as `1` or `0`.
    Toggle,
    /// A non-empty single-line path; passed on as given.
    Path,
}

pub(crate) struct ForkOption {
    flag: &'static [u8],
    env: &'static [u8],
    setting: Setting,
    /// The value placeholder of a number; a toggle reads `on|off`.
    hint: &'static [u8],
    help: &'static [u8],
    group: &'static [u8],
}

const fn number(
    flag: &'static [u8],
    env: &'static [u8],
    hint: &'static [u8],
    help: &'static [u8],
    group: &'static [u8],
) -> ForkOption {
    ForkOption { flag, env, setting: Setting::Number, hint, help, group }
}

const fn toggle(
    flag: &'static [u8],
    env: &'static [u8],
    help: &'static [u8],
    group: &'static [u8],
) -> ForkOption {
    ForkOption { flag, env, setting: Setting::Toggle, hint: b"on|off", help, group }
}

const fn path(
    flag: &'static [u8],
    env: &'static [u8],
    hint: &'static [u8],
    help: &'static [u8],
    group: &'static [u8],
) -> ForkOption {
    ForkOption { flag, env, setting: Setting::Path, hint, help, group }
}

const STATE: &[u8] = b"Shared state";
const MODEL: &[u8] = b"Model";
const CACHE: &[u8] = b"Cache";

pub(crate) const OPTIONS: &[ForkOption] = &[
    path(
        b"--engram",
        b"GUFO_ENGRAM",
        b"FILE",
        b"Qwen4: read the n-gram (engram) embedding table from this GGUF instead of the \
main model's, to trade memory for accuracy (for example the BF16 table, about 41 GB \
against 11.5 GB; it is read from disk, not loaded)",
        MODEL,
    ),
    toggle(
        b"--paged-kv-spill",
        b"GUFO_PAGED_KV_SPILL",
        b"Before reclaiming a slot with uncheckpointed work, save it to --cache-disk \
(default: on)",
        STATE,
    ),
    number(
        b"--paged-kv-host-margin-mib",
        b"GUFO_PAGED_KV_HOST_MARGIN_MIB",
        b"MIB",
        b"Free host RAM the state pool keeps beyond the background floor before it makes \
pages (default: 4096)",
        STATE,
    ),
    number(
        b"--paged-kv-idle-spill-s",
        b"GUFO_PAGED_KV_IDLE_SPILL_S",
        b"SECONDS",
        b"When the server has been idle and a conversation (8192+ tokens) has gone unused \
this long, write its state to --cache-disk and release it; its next request restores it \
from disk instead of recomputing (default: 0 = off; needs --cache-disk and \
--cache-ram-bytes off)",
        STATE,
    ),
    toggle(
        b"--paged-kv-preempt",
        b"GUFO_PAGED_KV_PREEMPT",
        b"When a request waits for shared state, suspend a running request to the cache \
tier (--cache-disk, --cache-ram-bytes off for large states) and bring it back \
afterwards, with aging so nothing starves (default: off)",
        STATE,
    ),
    toggle(
        b"--paged-kv-preempt-partial",
        b"GUFO_PAGED_KV_PREEMPT_PARTIAL",
        b"With preemption, take only the state a waiting request needs from a running one \
(its tail pages, written under --cache-disk) instead of suspending the whole request \
(default: off; needs --cache-disk)",
        STATE,
    ),
    number(
        b"--paged-kv-preempt-after-ms",
        b"GUFO_PAGED_KV_PREEMPT_AFTER_MS",
        b"MS",
        b"How long a waiting request must have waited before it may preempt (default: \
8000; small requests: 2000)",
        STATE,
    ),
    number(
        b"--paged-kv-preempt-small-after-ms",
        b"GUFO_PAGED_KV_PREEMPT_SMALL_AFTER_MS",
        b"MS",
        b"Same for small requests (default: 2000)",
        STATE,
    ),
    number(
        b"--paged-kv-preempt-small-tokens",
        b"GUFO_PAGED_KV_PREEMPT_SMALL_TOKENS",
        b"N",
        b"Requests below this many tokens (prompt plus budget) are small (default: 16384)",
        STATE,
    ),
    number(
        b"--paged-kv-preempt-medium-tokens",
        b"GUFO_PAGED_KV_PREEMPT_MEDIUM_TOKENS",
        b"N",
        b"Requests below this are medium, above it big (default: 98304)",
        STATE,
    ),
    number(
        b"--paged-kv-preempt-aging-ms",
        b"GUFO_PAGED_KV_PREEMPT_AGING_MS",
        b"MS",
        b"Waiting time worth one priority point (default: 2000)",
        STATE,
    ),
    number(
        b"--paged-kv-preempt-margin",
        b"GUFO_PAGED_KV_PREEMPT_MARGIN",
        b"N",
        b"A waiter must outrank a victim by more than this (default: 30)",
        STATE,
    ),
    number(
        b"--paged-kv-preempt-max-per-session",
        b"GUFO_PAGED_KV_PREEMPT_MAX_PER_SESSION",
        b"N",
        b"Most times one request may be preempted (default: 2)",
        STATE,
    ),
    number(
        b"--paged-kv-preempt-max-paused-s",
        b"GUFO_PAGED_KV_PREEMPT_MAX_PAUSED_S",
        b"S",
        b"Most total seconds one request may spend suspended (default: 90)",
        STATE,
    ),
    number(
        b"--paged-kv-preempt-immune-grace-ms",
        b"GUFO_PAGED_KV_PREEMPT_IMMUNE_GRACE_MS",
        b"MS",
        b"A restored request cannot be preempted again for this long (default: 30000)",
        STATE,
    ),
    number(
        b"--paged-kv-preempt-finish-soon-ms",
        b"GUFO_PAGED_KV_PREEMPT_FINISH_SOON_MS",
        b"MS",
        b"Never preempt a request estimated to finish within this (default: 10000)",
        STATE,
    ),
    number(
        b"--paged-kv-preempt-max-per-min",
        b"GUFO_PAGED_KV_PREEMPT_MAX_PER_MIN",
        b"N",
        b"Most preemptions server-wide per minute (default: 6)",
        STATE,
    ),
    number(
        b"--paged-kv-preempt-max-victims",
        b"GUFO_PAGED_KV_PREEMPT_MAX_VICTIMS",
        b"N",
        b"Most requests suspended for one waiter (default: 2)",
        STATE,
    ),
    number(
        b"--paged-kv-preempt-wait-small-ms",
        b"GUFO_PAGED_KV_PREEMPT_WAIT_SMALL_MS",
        b"MS",
        b"State-wait limit for small requests with preemption on (default: 120000)",
        STATE,
    ),
    number(
        b"--paged-kv-preempt-wait-medium-ms",
        b"GUFO_PAGED_KV_PREEMPT_WAIT_MEDIUM_MS",
        b"MS",
        b"State-wait limit for medium requests (default: 600000)",
        STATE,
    ),
    number(
        b"--paged-kv-preempt-wait-big-ms",
        b"GUFO_PAGED_KV_PREEMPT_WAIT_BIG_MS",
        b"MS",
        b"State-wait limit for big requests (default: 3600000)",
        STATE,
    ),
    number(
        b"--paged-kv-preempt-max-spill-gib",
        b"GUFO_PAGED_KV_PREEMPT_MAX_SPILL_GIB",
        b"GIB",
        b"Space suspended states may use; 0 disables preemption (default: unlimited)",
        STATE,
    ),
    number(
        b"--paged-kv-preempt-max-write-gib-per-day",
        b"GUFO_PAGED_KV_PREEMPT_MAX_WRITE_GIB_PER_DAY",
        b"GIB",
        b"Wear budget: most GiB preemption writes per 24 hours (default: unlimited)",
        STATE,
    ),
    number(
        b"--vision-cache-disk-bytes",
        b"GUFO_VISION_CACHE_DISK_BYTES",
        b"N",
        b"Qwen image embeddings kept under DIR/vision so a restart does not re-encode them \
(default: 0 = the --cache-disk-bytes value; needs --cache-disk)",
        CACHE,
    ),
    number(
        b"--vision-cache-ram-bytes",
        b"GUFO_VISION_CACHE_RAM_BYTES",
        b"N",
        b"Host RAM kept for encoded-image embeddings so a repeated image is not \
re-encoded (default: 1073741824; 0 = off). One embedding is about 21 MB for a 1080p \
screenshot and 166 MB for a 16.6 MP photo",
        CACHE,
    ),
];

/// Registers every fork option with the parser; the indexes it returns are
/// those of `OPTIONS`, in order.
pub(crate) fn register(
    add: &mut impl FnMut(&[u8], &[u8], &[u8], &[u8], &[u8], Kind) -> usize,
) -> Vec<usize> {
    OPTIONS
        .iter()
        .map(|option| add(b"", option.flag, option.hint, option.help, option.group, Kind::Custom))
        .collect()
}

/// The check of `OPTIONS[position]`'s value; the error is the message.
pub(crate) fn check(position: usize, value: &[u8]) -> Result<(), Vec<u8>> {
    let option = &OPTIONS[position];
    let valid = match option.setting {
        Setting::Number => !value.is_empty() && value.iter().all(u8::is_ascii_digit),
        Setting::Toggle => value == b"on" || value == b"off",
        Setting::Path => !value.is_empty() && !value.contains(&b'\n'),
    };
    if valid {
        return Ok(());
    }
    let what: &[u8] = match option.setting {
        Setting::Number => b" must be a non-negative integer",
        Setting::Toggle => b" must be on or off",
        Setting::Path => b" must be a single-line file path",
    };
    Err([option.flag, what].concat())
}

/// The `NAME=VALUE` lines of the options given on the command line, in the
/// table's order; `indexes` are those `register` returned.
pub(crate) fn assignments(indexes: &[usize], parsed: &Parsed) -> Vec<u8> {
    let mut lines = Vec::new();
    for (option, &index) in OPTIONS.iter().zip(indexes) {
        let Some(value) = parsed.bytes(index) else { continue };
        lines.extend_from_slice(option.env);
        lines.push(b'=');
        match option.setting {
            Setting::Number => lines.extend_from_slice(&value),
            Setting::Toggle => lines.push(if value == b"on" { b'1' } else { b'0' }),
            Setting::Path => lines.extend_from_slice(&value),
        }
        lines.push(b'\n');
    }
    lines
}
