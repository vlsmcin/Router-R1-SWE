"""
Self-contained hierarchical reward module for Router-R1 (Gemini 4 pool).

Combines:
1. Strict multi-turn tag & model-name format reward
2. QA outcome reward (Exact Match or token F1)
3. Normalized Gemini 4 API cost reward (applied when answer is correct)
"""

import math
import re
import string
from collections import Counter, deque
from typing import Dict, List, Optional, Sequence, Union

from router_r1.llm_agent.route_service import check_llm_name


PUNISH_REWARD = -1.0


def normalize_answer(text: str) -> str:
    text = text.lower()
    exclude = set(string.punctuation)
    text = "".join(ch for ch in text if ch not in exclude)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def extract_answer(completion: str) -> Optional[str]:
    matches = list(re.finditer(r"<answer>(.*?)</answer>", completion, re.DOTALL))
    if not matches:
        return None
    return matches[-1].group(1).strip()


def compute_em(prediction: str, golden_answers: Union[str, Sequence[str]]) -> float:
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    norm_pred = normalize_answer(prediction)
    for gold in golden_answers:
        if normalize_answer(str(gold)) == norm_pred:
            return 1.0
    return 0.0


def compute_f1(prediction: str, golden_answers: Union[str, Sequence[str]]) -> float:
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    norm_pred = normalize_answer(prediction)
    pred_tokens = norm_pred.split()
    best_f1 = 0.0
    for gold in golden_answers:
        norm_gold = normalize_answer(str(gold))
        if norm_pred in ("yes", "no", "noanswer") and norm_pred != norm_gold:
            continue
        if norm_gold in ("yes", "no", "noanswer") and norm_pred != norm_gold:
            continue
        gold_tokens = norm_gold.split()
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        precision = num_same / len(pred_tokens)
        recall = num_same / len(gold_tokens)
        f1 = (2.0 * precision * recall) / (precision + recall)
        if f1 > best_f1:
            best_f1 = f1
    return best_f1


def is_valid_llm_name(target_llm: str) -> bool:
    llm_name, _ = check_llm_name(target_llm)
    return bool(llm_name)


def format_reward(completion: str) -> float:
    """Return 0.0 for valid Router-R1 multi-turn format, or -1.0 otherwise."""
    tag_pattern = r"<(search|answer|think|information)>(.*?)</\1>"
    matches = re.findall(tag_pattern, completion, re.DOTALL)
    if not matches:
        return PUNISH_REWARD

    for tag in ("search", "think", "answer", "information"):
        if completion.count(f"<{tag}>") != completion.count(f"</{tag}>"):
            return PUNISH_REWARD

    route_count_val = 0
    answer_count = 0
    think_count = 0
    info_count = 0
    nested_tags = ("<search>", "</search>", "<think>", "</think>", "<answer>", "</answer>", "<information>", "</information>")

    for action, content in matches:
        content = content.strip()
        if any(t in content for t in nested_tags):
            return PUNISH_REWARD

        if action == "search":
            route_count_val += 1
            if ":" not in content:
                return PUNISH_REWARD
            target_llm, query = content.split(":", 1)
            lower_content = content.lower()
            if (
                not query.strip()
                or "llm-name" in lower_content
                or "your-query" in lower_content
                or target_llm.strip().lower() in query.strip().lower()
                or not is_valid_llm_name(target_llm)
            ):
                return PUNISH_REWARD
        elif action == "answer":
            answer_count += 1
            if not content:
                return PUNISH_REWARD
        elif action == "think":
            think_count += 1
            if content in ("", "..."):
                return PUNISH_REWARD
        elif action == "information":
            info_count += 1

    if answer_count != 1 or think_count == 0 or route_count_val != info_count:
        return PUNISH_REWARD

    stripped = completion.strip()
    if not stripped.startswith("<think>") or not stripped.endswith("</answer>"):
        return PUNISH_REWARD

    return 0.0


def count_valid_routes(completion: str) -> int:
    matches = re.findall(r"<search>(.*?)</search>", completion, re.DOTALL)
    count = 0
    for raw in matches:
        content = raw.strip()
        if ":" not in content:
            continue
        target_llm, query = content.split(":", 1)
        lower = content.lower()
        if query.strip() and "llm-name" not in lower and "your-query" not in lower and is_valid_llm_name(target_llm):
            count += 1
    return count


def extract_routed_models(completion: str) -> List[str]:
    models = []
    for raw in re.findall(r"<search>(.*?)</search>", completion, re.DOTALL):
        if ":" in raw:
            llm_name, _ = check_llm_name(raw.split(":", 1)[0])
            if llm_name:
                models.append(llm_name)
    return models


class CostNormalizer:
    """Sliding-window percentile normalizer mapping lower API cost to higher reward in [0, 1]."""

    def __init__(self, window_size: int = 1000, q_low: float = 0.05, q_high: float = 0.95, eps: float = 1e-8):
        self.buffer = deque(maxlen=window_size)
        self.q_low = q_low
        self.q_high = q_high
        self.eps = eps

    @staticmethod
    def _percentile(sorted_vals: List[float], q: float) -> float:
        idx = q * (len(sorted_vals) - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return sorted_vals[lo]
        return sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo])

    def normalize(self, raw_cost: float, update: bool = True) -> float:
        val = math.sqrt(max(0.0, float(raw_cost)))
        if update or not self.buffer:
            self.buffer.append(val)
        sorted_vals = sorted(self.buffer)
        if len(sorted_vals) >= 2:
            r_min = self._percentile(sorted_vals, self.q_low)
            r_max = self._percentile(sorted_vals, self.q_high)
        else:
            r_min, r_max = sorted_vals[0], sorted_vals[-1]
        denom = r_max - r_min
        if denom < self.eps:
            return 0.5
        scaled = (val - r_min) / denom
        clipped = min(1.0, max(0.0, scaled))
        return 1.0 - clipped


def compute_reward(
    completion: str,
    golden_answers: Union[str, Sequence[str]],
    raw_api_cost: float,
    cost_normalizer: CostNormalizer,
    cost_coe: float = 0.3,
    reward_metric: str = "em",
    update_normalizer: bool = True,
) -> Dict[str, float]:
    """Compute Router-R1 hierarchical reward combining format, EM/F1, and API cost."""
    fmt = format_reward(completion)
    cost_rew = cost_normalizer.normalize(raw_api_cost, update=update_normalizer)
    routes = count_valid_routes(completion)
    answer = extract_answer(completion)

    if answer is None:
        em, f1 = 0.0, 0.0
    else:
        em = compute_em(answer, golden_answers)
        f1 = compute_f1(answer, golden_answers)

    outcome = f1 if reward_metric == "f1" else em

    if fmt <= PUNISH_REWARD:
        total_reward = PUNISH_REWARD
    elif outcome == 0.0:
        total_reward = 0.0
    else:
        total_reward = outcome * (1.0 - cost_coe) + cost_rew * cost_coe

    return {
        "reward": float(total_reward),
        "em": float(em),
        "f1": float(f1),
        "format": float(fmt),
        "cost_reward": float(cost_rew),
        "raw_cost": float(raw_api_cost),
        "routes": float(routes),
    }
