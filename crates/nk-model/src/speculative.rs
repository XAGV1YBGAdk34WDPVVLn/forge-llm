//! Exact lossless Speculative Decoding (Draft + Target) across CPU, CUDA, and Vulkan.
//!
//! Pairs a fast draft model with a larger target model:
//! 1. Draft proposes `K` candidate tokens autoregressively (`draft_tokens[0..K]`).
//! 2. Target verifies `[last_tok, draft_tokens[0..K-1]]` (`K + 1` tokens) in ONE batched
//!    forward pass (`forward_gpu_batch` or `forward_prefill_batch_at`), reading every
//!    target weight matrix once instead of `K + 1` times.
//! 3. Exact rejection sampling (greedy argmax match for `temperature <= 0.0`, or
//!    Leviathan/Chen rejection sampling `u < min(1, p(x)/q(x))` + residual `norm(max(0, p - q))`
//!    for `temperature > 0.0`) guarantees a mathematically identical output distribution.
//! 4. Rejected KV slots require zero memory movement: we simply rewind `kv_pos` so the
//!    next round overwrites them in place.

use std::time::Instant;

use nk_core::{NkError, Result};

use crate::gpu_runtime;
use crate::{GenerationStats, ModelSessionCache, SamplerConfig, TransformerModel};

/// Summary metrics for a speculative decoding generation run.
#[derive(Debug, Clone)]
pub struct SpeculativeStats {
    pub stats: GenerationStats,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
    pub rounds: usize,
}

impl SpeculativeStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.draft_proposed == 0 {
            0.0
        } else {
            (self.draft_accepted as f64) / (self.draft_proposed as f64)
        }
    }
}

/// Run a single or batched forward pass on either GPU or CPU, writing `tokens.len() * vocab_size`
/// logits into `logits_out` (or `vocab_size` if only the last token's logits are requested).
fn forward_model_batch(
    model: &TransformerModel,
    cache: &mut ModelSessionCache,
    tokens: &[u32],
    start_pos: usize,
    logits_out: Option<&mut [f32]>,
) -> Result<()> {
    if let Some(gpu_st) = cache.gpu.as_mut() {
        gpu_runtime::forward_gpu_batch(
            model,
            tokens,
            start_pos,
            start_pos,
            false,
            gpu_st,
            logits_out,
            None,
        )
    } else if tokens.len() == 1
        && let Some(out) = logits_out
    {
        model.forward_token(tokens[0], start_pos, &mut cache.kv, &mut cache.arena, out)
    } else {
        model.forward_prefill_batch_at(
            tokens,
            start_pos,
            start_pos,
            false,
            &mut cache.kv,
            logits_out,
        )
    }
}

/// Prefill a prompt slice in safe tile chunks (<= 64 tokens for GPU tile limits), returning
/// logits for the final prompt token in `last_logits`.
fn prefill_prompt(
    model: &TransformerModel,
    cache: &mut ModelSessionCache,
    prompt_tokens: &[u32],
    last_logits: &mut [f32],
) -> Result<()> {
    cache.kv.clear();
    if let Some(gpu_st) = cache.gpu.as_mut() {
        gpu_st.clear()?;
    }
    cache.cached_tokens.clear();
    cache.compacted = false;

    const TILE: usize = 64;
    let total = prompt_tokens.len();
    let mut pos = 0usize;
    while pos < total {
        let end = (pos + TILE).min(total);
        let is_last = end == total;
        let out = if is_last {
            Some(&mut last_logits[..])
        } else {
            None
        };
        forward_model_batch(model, cache, &prompt_tokens[pos..end], pos, out)?;
        pos = end;
    }
    Ok(())
}

#[inline]
fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

/// Convert logits into a temperature-scaled probability distribution in `probs` (in-place).
fn softmax_temp(logits: &[f32], temp: f32, probs: &mut [f32]) {
    let inv_t = 1.0 / temp.max(1e-5);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for (p, &l) in probs.iter_mut().zip(logits.iter()) {
        let e = ((l - max_l) * inv_t).exp();
        *p = e;
        sum += e;
    }
    let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for p in probs.iter_mut() {
        *p *= inv_sum;
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
    }
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

fn sample_categorical(probs: &[f32], rng: &mut XorShift64) -> u32 {
    let u = rng.next_f32();
    let mut cdf = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p;
        if u < cdf {
            return i as u32;
        }
    }
    probs.len().saturating_sub(1) as u32
}

/// Generate up to `max_tokens` using exact speculative decoding with `draft` proposing
/// `gamma` tokens per target verification pass.
#[allow(clippy::too_many_arguments)]
pub fn generate_speculative<F>(
    target: &TransformerModel,
    target_cache: &mut ModelSessionCache,
    draft: &TransformerModel,
    draft_cache: &mut ModelSessionCache,
    prompt: &str,
    max_tokens: usize,
    gamma: usize,
    sampler_cfg: SamplerConfig,
    mut on_token: F,
) -> Result<SpeculativeStats>
where
    F: FnMut(&str),
{
    if target.config.vocab_size != draft.config.vocab_size {
        return Err(NkError::InvalidFormat(format!(
            "speculative decoding requires matching vocabularies (target={} vs draft={})",
            target.config.vocab_size, draft.config.vocab_size
        )));
    }
    if target_cache.kv.has_ssm()
        || draft_cache.kv.has_ssm()
        || target_cache.qwen4.is_some()
        || draft_cache.qwen4.is_some()
    {
        // Recurrent SSM models cannot rewind state without per-step snapshots; fall back cleanly.
        let stats = target.generate_with_cache(
            prompt,
            None,
            max_tokens,
            sampler_cfg,
            target_cache,
            |_, _, _| {},
            on_token,
        )?;
        return Ok(SpeculativeStats {
            stats,
            draft_proposed: 0,
            draft_accepted: 0,
            rounds: 0,
        });
    }

    let prompt_tokens = target.tokenizer.encode(prompt, true);
    if prompt_tokens.is_empty() {
        return Err(NkError::Tokenizer("prompt encoded to 0 tokens".into()));
    }
    let vocab = target.config.vocab_size;
    let gamma = gamma.clamp(1, 8);
    let max_seq = target.config.max_seq_len.min(draft.config.max_seq_len);
    if prompt_tokens.len() + 2 >= max_seq {
        return Err(NkError::Bounds(format!(
            "prompt length {} exceeds speculative max_seq {}",
            prompt_tokens.len(),
            max_seq
        )));
    }

    let greedy = sampler_cfg.temperature <= 0.0;
    let mut rng = XorShift64::new(sampler_cfg.seed);

    // Pre-allocate all reusable scratch buffers (zero heap allocations in decode loop).
    let mut target_logits = vec![0.0f32; (gamma + 1) * vocab];
    let mut draft_logits = vec![0.0f32; vocab];
    let mut target_probs = if greedy { Vec::new() } else { vec![0.0f32; vocab] };
    let mut draft_probs_buf = if greedy {
        Vec::new()
    } else {
        vec![0.0f32; gamma * vocab]
    };
    let mut residual_probs = if greedy { Vec::new() } else { vec![0.0f32; vocab] };
    let mut draft_tokens = Vec::with_capacity(gamma);
    let mut verify_batch = Vec::with_capacity(gamma + 1);

    // 1. Prefill both models on the prompt.
    let t_prefill0 = Instant::now();
    prefill_prompt(target, target_cache, &prompt_tokens, &mut target_logits[..vocab])?;
    prefill_prompt(draft, draft_cache, &prompt_tokens, &mut draft_logits[..vocab])?;
    let prefill_ms = t_prefill0.elapsed().as_secs_f64() * 1000.0;

    let mut pos = prompt_tokens.len();
    let mut generated_text = String::new();
    let mut generated_tokens = 0usize;
    let mut draft_proposed = 0usize;
    let mut draft_accepted = 0usize;
    let mut rounds = 0usize;

    let t_decode0 = Instant::now();

    // Sample first token from target's prompt-end logits.
    let mut last_tok = if greedy {
        argmax(&target_logits[..vocab])
    } else {
        softmax_temp(&target_logits[..vocab], sampler_cfg.temperature, &mut target_probs);
        sample_categorical(&target_probs, &mut rng)
    };

    if max_tokens == 0 || target.tokenizer.is_stop_token(last_tok) {
        return Ok(SpeculativeStats {
            stats: GenerationStats {
                prompt_tokens: prompt_tokens.len(),
                cached_prompt_tokens: 0,
                generated_tokens: 0,
                kv_compactions: 0,
                kv_tokens_evicted: 0,
                prefill_ms,
                decode_ms: t_decode0.elapsed().as_secs_f64() * 1000.0,
                text: generated_text,
            },
            draft_proposed: 0,
            draft_accepted: 0,
            rounds: 0,
        });
    }

    let piece0 = target.tokenizer.decode_token(last_tok);
    on_token(&piece0);
    generated_text.push_str(&piece0);
    generated_tokens += 1;

    // 2. Speculative decode loop.
    let mut draft_kv_pos = pos;
    while generated_tokens < max_tokens && pos + 1 < max_seq {
        let remaining = max_tokens - generated_tokens;
        let max_room = max_seq.saturating_sub(pos + 1);
        let k = gamma.min(remaining).min(max_room);
        if k == 0 {
            break;
        }
        rounds += 1;

        // 2a. Draft proposes `k` tokens starting from `last_tok` at `pos`.
        // Sync draft KV position if target previously emitted a bonus token that draft hasn't seen.
        draft_tokens.clear();
        let mut cur_draft_tok = last_tok;
        for step in 0..k {
            forward_model_batch(
                draft,
                draft_cache,
                &[cur_draft_tok],
                pos + step,
                Some(&mut draft_logits[..vocab]),
            )?;
            let next_d = if greedy {
                argmax(&draft_logits[..vocab])
            } else {
                let q_slice = &mut draft_probs_buf[step * vocab..(step + 1) * vocab];
                softmax_temp(&draft_logits[..vocab], sampler_cfg.temperature, q_slice);
                sample_categorical(q_slice, &mut rng)
            };
            draft_tokens.push(next_d);
            cur_draft_tok = next_d;
        }
        let _ = draft_kv_pos;
        draft_proposed += k;

        // 2b. Target verifies `[last_tok, draft_tokens[0..k]]` in ONE batched pass!
        verify_batch.clear();
        verify_batch.push(last_tok);
        verify_batch.extend_from_slice(&draft_tokens);
        let vlen = verify_batch.len(); // k + 1
        forward_model_batch(
            target,
            target_cache,
            &verify_batch,
            pos,
            Some(&mut target_logits[..vlen * vocab]),
        )?;

        // 2c. Exact acceptance / rejection over `0..k` + optional bonus token at `k`.
        let mut accepted_in_round = 0usize;
        let mut emitted_eos = false;
        let mut rejected_with: Option<u32> = None;

        for i in 0..k {
            let t_log = &target_logits[i * vocab..(i + 1) * vocab];
            let d_tok = draft_tokens[i];
            if greedy {
                let t_star = argmax(t_log);
                if t_star == d_tok {
                    accepted_in_round += 1;
                } else {
                    rejected_with = Some(t_star);
                    break;
                }
            } else {
                softmax_temp(t_log, sampler_cfg.temperature, &mut target_probs);
                let q_slice = &draft_probs_buf[i * vocab..(i + 1) * vocab];
                let p_d = target_probs[d_tok as usize];
                let q_d = q_slice[d_tok as usize].max(1e-12);
                let accept_prob = (p_d / q_d).min(1.0);
                if rng.next_f32() < accept_prob {
                    accepted_in_round += 1;
                } else {
                    // Sample correction token from norm(max(0, p - q)).
                    let mut rsum = 0.0f32;
                    for ((r, &p), &q) in residual_probs
                        .iter_mut()
                        .zip(target_probs.iter())
                        .zip(q_slice.iter())
                    {
                        let diff = (p - q).max(0.0);
                        *r = diff;
                        rsum += diff;
                    }
                    let corr = if rsum > 1e-12 {
                        let inv = 1.0 / rsum;
                        for r in residual_probs.iter_mut() {
                            *r *= inv;
                        }
                        sample_categorical(&residual_probs, &mut rng)
                    } else {
                        sample_categorical(&target_probs, &mut rng)
                    };
                    rejected_with = Some(corr);
                    break;
                }
            }
        }

        draft_accepted += accepted_in_round;

        // Emit all accepted draft tokens.
        for &tok in &draft_tokens[..accepted_in_round] {
            pos += 1;
            if target.tokenizer.is_stop_token(tok) {
                emitted_eos = true;
                break;
            }
            let piece = target.tokenizer.decode_token(tok);
            on_token(&piece);
            generated_text.push_str(&piece);
            generated_tokens += 1;
            last_tok = tok;
            if generated_tokens >= max_tokens {
                break;
            }
        }
        if emitted_eos || generated_tokens >= max_tokens {
            break;
        }

        // Emit either the rejection correction token or (if all `k` accepted) the free bonus token!
        let next_tok = if let Some(corr) = rejected_with {
            corr
        } else {
            // All `k` draft tokens accepted! Also feed the last draft token into draft KV so
            // draft's KV at `pos` stays aligned before the bonus token becomes `last_tok`.
            if pos < max_seq {
                let _ = forward_model_batch(draft, draft_cache, &[last_tok], pos - 1, None);
            }
            let bonus_log = &target_logits[k * vocab..(k + 1) * vocab];
            if greedy {
                argmax(bonus_log)
            } else {
                softmax_temp(bonus_log, sampler_cfg.temperature, &mut target_probs);
                sample_categorical(&target_probs, &mut rng)
            }
        };

        pos += 1;
        draft_kv_pos = pos;
        if target.tokenizer.is_stop_token(next_tok) {
            break;
        }
        let piece = target.tokenizer.decode_token(next_tok);
        on_token(&piece);
        generated_text.push_str(&piece);
        generated_tokens += 1;
        last_tok = next_tok;
    }

    let decode_ms = t_decode0.elapsed().as_secs_f64() * 1000.0;
    Ok(SpeculativeStats {
        stats: GenerationStats {
            prompt_tokens: prompt_tokens.len(),
            cached_prompt_tokens: 0,
            generated_tokens,
            kv_compactions: 0,
            kv_tokens_evicted: 0,
            prefill_ms,
            decode_ms,
            text: generated_text,
        },
        draft_proposed,
        draft_accepted,
        rounds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::ScalarTestBackend;
    use std::sync::Arc;

    #[test]
    fn speculative_greedy_matches_standard_decoding_bit_for_bit() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/tiny_llama_f32.gguf");
        if !path.exists() {
            return;
        }
        let mut target = TransformerModel::load_path(&path, Arc::new(ScalarTestBackend)).unwrap();
        let mut draft = TransformerModel::load_path(&path, Arc::new(ScalarTestBackend)).unwrap();
        // Clear stop tokens on the synthetic tiny fixture so we always exercise multiple full
        // speculative rounds (12 tokens across 3 rounds of gamma=4) without early EOS.
        target.tokenizer.eos_id = u32::MAX;
        target.tokenizer.eot_ids.clear();
        draft.tokenizer.eos_id = u32::MAX;
        draft.tokenizer.eot_ids.clear();
        let cfg = SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        };

        let mut std_cache = ModelSessionCache::new(&target);
        let std_stats = target
            .generate_with_cache("ab", None, 12, cfg.clone(), &mut std_cache, |_, _, _| {}, |_| {})
            .unwrap();

        let mut t_cache = ModelSessionCache::new(&target);
        let mut d_cache = ModelSessionCache::new(&draft);
        let spec_stats = generate_speculative(
            &target,
            &mut t_cache,
            &draft,
            &mut d_cache,
            "ab",
            12,
            4,
            cfg,
            |_| {},
        )
        .unwrap();

        assert_eq!(std_stats.generated_tokens, 12);
        assert_eq!(
            spec_stats.stats.text, std_stats.text,
            "Speculative decoding must match standard greedy output bit-for-bit!"
        );
        assert_eq!(spec_stats.stats.generated_tokens, std_stats.generated_tokens);
        assert!(spec_stats.draft_proposed >= 8);
        assert!(
            spec_stats.acceptance_rate() > 0.99,
            "Self-drafting should have 100% acceptance, got {:.1}% (proposed={}, accepted={}, gen={})",
            spec_stats.acceptance_rate() * 100.0,
            spec_stats.draft_proposed,
            spec_stats.draft_accepted,
            spec_stats.stats.generated_tokens
        );
    }

    #[test]
    fn speculative_stochastic_sampling_runs_cleanly_across_rounds() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/tiny_llama_f32.gguf");
        if !path.exists() {
            return;
        }
        let mut target = TransformerModel::load_path(&path, Arc::new(ScalarTestBackend)).unwrap();
        let mut draft = TransformerModel::load_path(&path, Arc::new(ScalarTestBackend)).unwrap();
        target.tokenizer.eos_id = u32::MAX;
        target.tokenizer.eot_ids.clear();
        draft.tokenizer.eos_id = u32::MAX;
        draft.tokenizer.eot_ids.clear();
        let cfg = SamplerConfig {
            temperature: 0.8,
            seed: 1337,
            ..Default::default()
        };
        let mut t_cache = ModelSessionCache::new(&target);
        let mut d_cache = ModelSessionCache::new(&draft);
        let spec_stats = generate_speculative(
            &target,
            &mut t_cache,
            &draft,
            &mut d_cache,
            "ab",
            10,
            3,
            cfg,
            |_| {},
        )
        .unwrap();
        assert_eq!(spec_stats.stats.generated_tokens, 10);
        assert!(spec_stats.rounds >= 2);
    }
}
