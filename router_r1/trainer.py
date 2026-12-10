"""
Modern single-GPU State-Masked Multi-Turn GRPO trainer & evaluator for Router-R1.

Built on native PyTorch + Transformers + PEFT (LoRA) + Google GenAI Interactions API:
- Zero legacy veRL / Ray / vLLM 0.6 / FlashAttention-2 dependencies.
- Runs natively on Google Colab (T4, L4, or A100) with Python 3.10–3.13.
- Computes policy loss only on router-generated tokens (state-masking out prompt and
  <information>...</information> observations from the Gemini 4 pool).
"""

import argparse
import os
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from router_r1.llm_agent.route_service import access_routing_pool
from router_r1.reward import CostNormalizer, compute_reward, extract_routed_models


@dataclass
class Trajectory:
    input_ids: List[int]
    loss_mask: List[int]  # 1 for router-generated tokens, 0 for prompt & <information> observations
    completion_text: str
    raw_api_cost: float
    routed_models: List[str]


def extract_last_search(text: str) -> Optional[str]:
    matches = re.findall(r"<search>(.*?)</search>", text, re.DOTALL)
    return matches[-1].strip() if matches else None


def build_chat_prompt(tokenizer, prompt_messages) -> str:
    if isinstance(prompt_messages, np.ndarray):
        prompt_messages = prompt_messages.tolist()
    if isinstance(prompt_messages, str):
        messages = [{"role": "user", "content": prompt_messages}]
    else:
        messages = list(prompt_messages)
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return messages[-1]["content"]


def load_parquet_examples(path: str) -> List[Dict]:
    df = pd.read_parquet(path)
    examples = []
    for _, row in df.iterrows():
        gt = row["reward_model"]["ground_truth"]["target"]
        if isinstance(gt, np.ndarray):
            gt = gt.tolist()
        examples.append({
            "prompt": row["prompt"],
            "ground_truth": list(gt) if isinstance(gt, (list, tuple)) else [str(gt)],
            "data_source": row.get("data_source", "qa"),
        })
    return examples


def _truncate_sequence(input_ids: List[int], loss_mask: List[int], max_seq_len: int) -> Tuple[List[int], List[int]]:
    if len(input_ids) <= max_seq_len:
        return input_ids, loss_mask
    return input_ids[:max_seq_len], loss_mask[:max_seq_len]


@torch.no_grad()
def rollout_batch(
    model,
    tokenizer,
    prompts: Sequence[str],
    api_key: str,
    max_turns: int = 4,
    max_new_tokens: int = 384,
    max_obs_tokens: int = 512,
    max_seq_len: int = 3072,
    temperature: float = 0.8,
    dry_run: bool = False,
) -> List[Trajectory]:
    """Run batched multi-turn rollouts interleaving local generation with parallel Gemini 4 routing."""
    model.eval()
    device = next(model.parameters()).device
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    n = len(prompts)
    seq_ids: List[List[int]] = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    seq_masks: List[List[int]] = [[0] * len(ids) for ids in seq_ids]
    completions: List[str] = ["" for _ in range(n)]
    costs: List[float] = [0.0 for _ in range(n)]
    routed_models: List[List[str]] = [[] for _ in range(n)]
    active: List[bool] = [True for _ in range(n)]

    try:
        for _turn in range(max_turns + 1):
            active_indices = [i for i, a in enumerate(active) if a and len(seq_ids[i]) < max_seq_len - 16]
            if not active_indices:
                break

            # Left-pad active trajectories for a single batched generate call
            max_len = max(len(seq_ids[i]) for i in active_indices)
            pad_id = tokenizer.pad_token_id
            batch_ids = torch.full((len(active_indices), max_len), pad_id, dtype=torch.long, device=device)
            batch_attn = torch.zeros((len(active_indices), max_len), dtype=torch.long, device=device)
            for row_idx, i in enumerate(active_indices):
                cur = seq_ids[i]
                batch_ids[row_idx, max_len - len(cur):] = torch.tensor(cur, dtype=torch.long, device=device)
                batch_attn[row_idx, max_len - len(cur):] = 1

            gen_kwargs = dict(
                input_ids=batch_ids,
                attention_mask=batch_attn,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0),
                stop_strings=["</search>", "</answer>"],
                tokenizer=tokenizer,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            if temperature > 0:
                gen_kwargs["temperature"] = temperature

            outputs = model.generate(**gen_kwargs)

            pending_route_indices: List[int] = []
            pending_queries: List[str] = []

            for row_idx, i in enumerate(active_indices):
                new_tokens = outputs[row_idx, max_len:].tolist()
                # Strip trailing pad tokens if any
                while new_tokens and new_tokens[-1] == pad_id:
                    new_tokens.pop()

                gen_text = tokenizer.decode(new_tokens, skip_special_tokens=True)

                # Normalize closing tag if generation stopped right at stop_string
                if "<answer>" in gen_text and "</answer>" not in gen_text:
                    gen_text += "</answer>"
                    new_tokens = tokenizer.encode(gen_text, add_special_tokens=False)
                elif "<search>" in gen_text and "</search>" not in gen_text:
                    gen_text += "</search>"
                    new_tokens = tokenizer.encode(gen_text, add_special_tokens=False)

                seq_ids[i].extend(new_tokens)
                seq_masks[i].extend([1] * len(new_tokens))
                completions[i] += gen_text

                if "<answer>" in gen_text or _turn == max_turns:
                    active[i] = False
                    continue

                query = extract_last_search(gen_text)
                if query and ":" in query:
                    pending_route_indices.append(i)
                    pending_queries.append(query)
                else:
                    # Invalid search format — stop trajectory so format reward penalizes it
                    active[i] = False

            if pending_queries:
                if dry_run:
                    route_results = [f"[DRY-RUN response for {q}]" for q in pending_queries]
                    route_costs = [100.0 for _ in pending_queries]
                else:
                    ret = access_routing_pool(queries=pending_queries, api_key=api_key)
                    route_results = ret["result"]
                    route_costs = ret["completion_tokens_list"]

                for idx, query, obs_text, call_cost in zip(pending_route_indices, pending_queries, route_results, route_costs):
                    costs[idx] += float(call_cost)
                    routed_models[idx].extend(extract_routed_models(f"<search>{query}</search>"))
                    if obs_text.strip().lower() in ("llm name error", "api request error"):
                        obs_clean = "None"
                    else:
                        obs_clean = obs_text.strip()
                    obs_tokens = tokenizer.encode(obs_clean, add_special_tokens=False)[:max_obs_tokens]
                    obs_str = "\n<information>" + tokenizer.decode(obs_tokens, skip_special_tokens=True) + "</information>\n"
                    obs_ids = tokenizer.encode(obs_str, add_special_tokens=False)
                    seq_ids[idx].extend(obs_ids)
                    seq_masks[idx].extend([0] * len(obs_ids))
                    completions[idx] += obs_str
    finally:
        tokenizer.padding_side = orig_padding_side

    trajectories = []
    for i in range(n):
        ids, mask = _truncate_sequence(seq_ids[i], seq_masks[i], max_seq_len)
        trajectories.append(
            Trajectory(
                input_ids=ids,
                loss_mask=mask,
                completion_text=completions[i],
                raw_api_cost=costs[i],
                routed_models=routed_models[i],
            )
        )
    return trajectories


def compute_token_logprobs(model, input_ids: torch.Tensor) -> torch.Tensor:
    """Return per-token log-probabilities for positions 1..T-1 given input_ids [1, T]."""
    logits = model(input_ids=input_ids).logits[:, :-1, :]
    targets = input_ids[:, 1:]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)


def compute_group_advantages(rewards: Sequence[float]) -> List[float]:
    arr = np.array(rewards, dtype=np.float64)
    std = float(arr.std())
    if std < 1e-6:
        return [0.0 for _ in rewards]
    mean = float(arr.mean())
    return [float((r - mean) / (std + 1e-8)) for r in rewards]


def grpo_update_step(
    model,
    optimizer,
    trajectories: Sequence[Trajectory],
    advantages: Sequence[float],
    clip_eps: float = 0.2,
    kl_coef: float = 0.01,
    grpo_epochs: int = 1,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """Perform state-masked GRPO update using PEFT disable_adapter() as the frozen reference policy."""
    device = next(model.parameters()).device
    valid_items = []

    model.eval()
    with torch.no_grad():
        for traj, adv in zip(trajectories, advantages):
            if abs(adv) < 1e-8 or sum(traj.loss_mask[1:]) == 0:
                continue
            ids_t = torch.tensor([traj.input_ids], dtype=torch.long, device=device)
            mask_t = torch.tensor([traj.loss_mask[1:]], dtype=torch.float32, device=device)
            old_lp = compute_token_logprobs(model, ids_t)
            with model.disable_adapter():
                ref_lp = compute_token_logprobs(model, ids_t)
            valid_items.append((ids_t, mask_t, old_lp.detach(), ref_lp.detach(), adv))

    if not valid_items:
        return {"loss": 0.0, "kl": 0.0, "updated": 0.0}

    model.train()
    total_loss_val = 0.0
    total_kl_val = 0.0

    for _ in range(grpo_epochs):
        optimizer.zero_grad()
        step_loss_sum = 0.0
        step_kl_sum = 0.0

        for ids_t, mask_t, old_lp, ref_lp, adv in valid_items:
            cur_lp = compute_token_logprobs(model, ids_t)
            ratio = torch.exp(cur_lp - old_lp)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            pg_loss = -torch.min(surr1, surr2)

            # Schulman k3 unbiased KL estimator: exp(ref - cur) - (ref - cur) - 1
            log_diff = torch.clamp(ref_lp - cur_lp, -20.0, 20.0)
            kl = torch.exp(log_diff) - log_diff - 1.0

            denom = mask_t.sum().clamp(min=1.0)
            traj_loss = ((pg_loss + kl_coef * kl) * mask_t).sum() / denom
            (traj_loss / len(valid_items)).backward()

            step_loss_sum += float(traj_loss.detach().cpu())
            step_kl_sum += float(((kl * mask_t).sum() / denom).detach().cpu())

        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss_val += step_loss_sum / len(valid_items)
        total_kl_val += step_kl_sum / len(valid_items)

    return {
        "loss": total_loss_val / grpo_epochs,
        "kl": total_kl_val / grpo_epochs,
        "updated": float(len(valid_items)),
    }


def evaluate(
    model,
    tokenizer,
    eval_examples: Sequence[Dict],
    api_key: str,
    cost_normalizer: CostNormalizer,
    cost_coe: float,
    reward_metric: str,
    max_turns: int,
    max_new_tokens: int,
    max_obs_tokens: int,
    max_seq_len: int,
    eval_batch_size: int = 4,
    dry_run: bool = False,
) -> Dict[str, float]:
    metrics_acc = Counter()
    model_counts = Counter()
    n = len(eval_examples)

    for start in range(0, n, eval_batch_size):
        batch = eval_examples[start:start + eval_batch_size]
        prompts = [build_chat_prompt(tokenizer, ex["prompt"]) for ex in batch]
        trajs = rollout_batch(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            api_key=api_key,
            max_turns=max_turns,
            max_new_tokens=max_new_tokens,
            max_obs_tokens=max_obs_tokens,
            max_seq_len=max_seq_len,
            temperature=0.0,
            dry_run=dry_run,
        )
        for ex, traj in zip(batch, trajs):
            scores = compute_reward(
                completion=traj.completion_text,
                golden_answers=ex["ground_truth"],
                raw_api_cost=traj.raw_api_cost,
                cost_normalizer=cost_normalizer,
                cost_coe=cost_coe,
                reward_metric=reward_metric,
                update_normalizer=False,
            )
            for k, v in scores.items():
                metrics_acc[k] += v
            for m in traj.routed_models:
                model_counts[m] += 1

    summary = {k: v / max(1, n) for k, v in metrics_acc.items()}
    print(
        f"[EVAL n={n}] EM={summary.get('em', 0):.3f} | F1={summary.get('f1', 0):.3f} | "
        f"Reward={summary.get('reward', 0):.3f} | Routes/Q={summary.get('routes', 0):.2f} | "
        f"ModelMix={dict(model_counts)}"
    )
    return summary


def load_model_and_tokenizer(base_model: str, adapter_path: Optional[str], lora_r: int, lora_alpha: int, lora_dropout: float, trainable: bool):
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )

    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=trainable)
    elif trainable:
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

    if trainable:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.print_trainable_parameters()

    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description="Router-R1 Modern Single-GPU GRPO Trainer (Gemini 4 Pool)")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter_path", type=str, default=None, help="Optional LoRA adapter to resume or evaluate")
    parser.add_argument("--train_file", type=str, default="data/nq_search/train_nh_qwen.parquet")
    parser.add_argument("--val_file", type=str, default="data/nq_search/test_nh_qwen.parquet")
    parser.add_argument("--output_dir", type=str, default="checkpoints/router-r1-gemini4")
    parser.add_argument("--api_key", type=str, default=os.environ.get("GEMINI_API_KEY", ""))
    parser.add_argument("--max_steps", type=int, default=50)
    parser.add_argument("--prompts_per_step", type=int, default=2)
    parser.add_argument("--group_size", type=int, default=4, help="GRPO rollouts per question")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl_coef", type=float, default=0.01)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--grpo_epochs", type=int, default=1)
    parser.add_argument("--cost_coe", type=float, default=0.3)
    parser.add_argument("--reward_metric", type=str, default="em", choices=["em", "f1"])
    parser.add_argument("--max_turns", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=384)
    parser.add_argument("--max_obs_tokens", type=int, default=512)
    parser.add_argument("--max_seq_len", type=int, default=3072)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--save_freq", type=int, default=15)
    parser.add_argument("--eval_freq", type=int, default=15)
    parser.add_argument("--eval_samples", type=int, default=20)
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--dry_run", action="store_true", help="Mock Gemini 4 responses for offline smoke tests")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="Router-R1-Gemini4")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if not args.dry_run and not args.api_key:
        raise ValueError("Missing GEMINI_API_KEY. Pass --api_key or set GEMINI_API_KEY env var (or use --dry_run).")

    model, tokenizer = load_model_and_tokenizer(
        base_model=args.base_model,
        adapter_path=args.adapter_path,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        trainable=not args.eval_only,
    )

    cost_normalizer = CostNormalizer()
    val_examples = load_parquet_examples(args.val_file)[: args.eval_samples]

    if args.eval_only:
        evaluate(
            model=model,
            tokenizer=tokenizer,
            eval_examples=val_examples,
            api_key=args.api_key,
            cost_normalizer=cost_normalizer,
            cost_coe=args.cost_coe,
            reward_metric=args.reward_metric,
            max_turns=args.max_turns,
            max_new_tokens=args.max_new_tokens,
            max_obs_tokens=args.max_obs_tokens,
            max_seq_len=args.max_seq_len,
            dry_run=args.dry_run,
        )
        return

    train_examples = load_parquet_examples(args.train_file)
    random.shuffle(train_examples)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    wandb_run = None
    if args.use_wandb:
        import wandb
        wandb_run = wandb.init(project=args.wandb_project, config=vars(args))

    cursor = 0
    for step in range(1, args.max_steps + 1):
        step_trajs: List[Trajectory] = []
        step_advs: List[float] = []
        step_scores: List[Dict[str, float]] = []
        step_models = Counter()

        for _ in range(args.prompts_per_step):
            if cursor >= len(train_examples):
                random.shuffle(train_examples)
                cursor = 0
            ex = train_examples[cursor]
            cursor += 1

            prompt_str = build_chat_prompt(tokenizer, ex["prompt"])
            group_trajs = rollout_batch(
                model=model,
                tokenizer=tokenizer,
                prompts=[prompt_str] * args.group_size,
                api_key=args.api_key,
                max_turns=args.max_turns,
                max_new_tokens=args.max_new_tokens,
                max_obs_tokens=args.max_obs_tokens,
                max_seq_len=args.max_seq_len,
                temperature=args.temperature,
                dry_run=args.dry_run,
            )
            group_rewards = []
            for traj in group_trajs:
                sc = compute_reward(
                    completion=traj.completion_text,
                    golden_answers=ex["ground_truth"],
                    raw_api_cost=traj.raw_api_cost,
                    cost_normalizer=cost_normalizer,
                    cost_coe=args.cost_coe,
                    reward_metric=args.reward_metric,
                    update_normalizer=True,
                )
                step_scores.append(sc)
                group_rewards.append(sc["reward"])
                for m in traj.routed_models:
                    step_models[m] += 1

            step_trajs.extend(group_trajs)
            step_advs.extend(compute_group_advantages(group_rewards))

        opt_stats = grpo_update_step(
            model=model,
            optimizer=optimizer,
            trajectories=step_trajs,
            advantages=step_advs,
            clip_eps=args.clip_eps,
            kl_coef=args.kl_coef,
            grpo_epochs=args.grpo_epochs,
        )

        mean_rew = float(np.mean([s["reward"] for s in step_scores]))
        mean_em = float(np.mean([s["em"] for s in step_scores]))
        mean_f1 = float(np.mean([s["f1"] for s in step_scores]))
        mean_routes = float(np.mean([s["routes"] for s in step_scores]))
        fmt_ok = float(np.mean([1.0 if s["format"] == 0.0 else 0.0 for s in step_scores]))

        print(
            f"[Step {step}/{args.max_steps}] reward={mean_rew:.3f} em={mean_em:.3f} f1={mean_f1:.3f} "
            f"fmt_ok={fmt_ok:.2f} routes={mean_routes:.2f} loss={opt_stats['loss']:.4f} "
            f"kl={opt_stats['kl']:.4f} models={dict(step_models)}"
        )

        if wandb_run is not None:
            wandb_run.log({
                "train/reward": mean_rew,
                "train/em": mean_em,
                "train/f1": mean_f1,
                "train/format_ok": fmt_ok,
                "train/routes": mean_routes,
                "train/loss": opt_stats["loss"],
                "train/kl": opt_stats["kl"],
                "step": step,
            })

        if step % args.save_freq == 0 or step == args.max_steps:
            ckpt_dir = Path(args.output_dir) / f"step_{step}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            print(f"Saved LoRA checkpoint to {ckpt_dir}")

        if step % args.eval_freq == 0:
            eval_summary = evaluate(
                model=model,
                tokenizer=tokenizer,
                eval_examples=val_examples,
                api_key=args.api_key,
                cost_normalizer=cost_normalizer,
                cost_coe=args.cost_coe,
                reward_metric=args.reward_metric,
                max_turns=args.max_turns,
                max_new_tokens=args.max_new_tokens,
                max_obs_tokens=args.max_obs_tokens,
                max_seq_len=args.max_seq_len,
                dry_run=args.dry_run,
            )
            if wandb_run is not None:
                wandb_run.log({f"val/{k}": v for k, v in eval_summary.items()} | {"step": step})

    final_dir = Path(args.output_dir) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Training complete! Final LoRA checkpoint saved to {final_dir}")

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
