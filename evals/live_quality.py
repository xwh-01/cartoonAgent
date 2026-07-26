"""Real-provider A/B evaluation for NovelForge prose generation.

This suite intentionally stays separate from ``evals.run_eval``. The latter is a
fast deterministic regression suite; this module produces real prose, keeps the
evidence, and refuses to claim success from an undersized or order-biased sample.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from evals.live_fixtures import fixed_case_plan
from novelforge.core.config import AppConfig, load_config
from novelforge.core.utils import extract_json
from novelforge.domain import Character
from novelforge.llm import build_llm_client
from novelforge.llm.base import LLMClient, LLMResponse
from novelforge.orchestrator.engine import NovelForgeEngine

CASES_DIR = Path(__file__).parent / "live_cases"
RESULTS_DIR = Path(__file__).parent / "live_results"
BASELINE_MODEL = "deepseek-v4-flash"
JUDGE_PROTOCOL = "swapped_order_v4_isolated_absolute_scores"


class LiveCase(BaseModel):
    id: str
    title: str
    premise: str
    genre: str = "novel"
    style_guide: str = ""
    characters: list[Character] = Field(default_factory=list)
    target_characters: int = Field(default=900, ge=300)
    rubric: list[str] = Field(default_factory=list)


class CandidateScore(BaseModel):
    plot_progression: float = Field(ge=0, le=10)
    character_fidelity: float = Field(ge=0, le=10)
    continuity: float = Field(ge=0, le=10)
    scene_quality: float = Field(ge=0, le=10)
    prose_quality: float = Field(ge=0, le=10)

    @property
    def total(self) -> float:
        return round(
            (
                self.plot_progression
                + self.character_fidelity
                + self.continuity
                + self.scene_quality
                + self.prose_quality
            )
            / 5,
            2,
        )


class JudgeDecision(BaseModel):
    winner: Literal["A", "B", "TIE"]
    reported_winner: Literal["A", "B", "TIE"] | None = None
    scores: dict[str, CandidateScore]
    hard_failures: dict[str, list[str]] = Field(default_factory=dict)
    reason: str


class CandidateAssessment(BaseModel):
    """Absolute blind assessment without a rival or position label."""

    scores: CandidateScore
    hard_failures: list[str] = Field(default_factory=list)
    reason: str


@dataclass(frozen=True)
class PairDecision:
    first: str
    second: str
    resolved_winner: str
    consistent: bool
    consistency_mode: str = "exact"
    treatment_score_margin: float = 0.0


@dataclass(frozen=True)
class AcceptanceThresholds:
    """Non-negotiable evidence gates for a successful live upgrade."""

    repetitions_per_case: int = 3
    treatment_win_rate: float = 0.6
    order_consistency_rate: float = 0.8
    treatment_hard_constraint_pass_rate: float = 0.9
    max_execution_failures: int = 0
    max_extra_generation_calls: float = 5.0
    max_extra_generation_tokens: float = 15_000.0


DEFAULT_THRESHOLDS = AcceptanceThresholds()


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git_state() -> tuple[str, bool]:
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
        )
        return revision, not bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        return "unknown", False


def _response_dict(response: LLMResponse) -> dict[str, Any]:
    data = asdict(response)
    data.pop("content", None)
    return data


def _call_metrics(responses: list[LLMResponse]) -> dict[str, int | None]:
    """Aggregate provider evidence without estimating unavailable token usage."""
    def total(field: str) -> int | None:
        values = [getattr(item, field) for item in responses]
        known = [int(value) for value in values if value is not None]
        return sum(known) if known else None

    return {
        "calls": len(responses),
        "prompt_tokens": total("prompt_tokens"),
        "completion_tokens": total("completion_tokens"),
        "total_tokens": total("total_tokens"),
        "latency_ms": total("latency_ms"),
    }


def _history_since(llm: LLMClient, start: int) -> list[LLMResponse]:
    history = getattr(llm, "call_history", None)
    return list(history[start:]) if isinstance(history, list) else []


def _run_metadata(config: AppConfig, git_revision: str) -> dict[str, Any]:
    return {
        "git_revision": git_revision,
        "provider": config.llm.provider,
        "model": config.llm.model,
        "temperature": config.llm.temperature,
        "max_tokens": config.llm.max_tokens,
        "thinking_enabled": config.llm.thinking_enabled,
        "comparison": {
            "baseline_model": BASELINE_MODEL,
            "judge_model": BASELINE_MODEL,
            "thinking_enabled": False,
            "judge_protocol": JUDGE_PROTOCOL,
        },
        "generation": config.generation.model_dump(mode="json"),
    }


def _judge_failures(
    first: JudgeDecision,
    second: JudgeDecision,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Require swapped-order corroboration before calling a hard failure.

    A one-sided claim is retained as an audit dispute, but not promoted to a
    binary failure: the same blind judge saw the candidate under the other
    presentation order and did not reproduce it.  This prevents an isolated
    label/position hallucination from defeating a cited contract check.
    """
    baseline_first = list(first.hard_failures.get("A", []))
    baseline_second = list(second.hard_failures.get("B", []))
    treatment_first = list(first.hard_failures.get("B", []))
    treatment_second = list(second.hard_failures.get("A", []))

    def corroborated(left: list[str], right: list[str]) -> tuple[list[str], list[str]]:
        if left and right:
            return list(dict.fromkeys([*left, *right])), []
        return [], list(dict.fromkeys([*left, *right]))

    baseline, baseline_disputed = corroborated(baseline_first, baseline_second)
    treatment, treatment_disputed = corroborated(treatment_first, treatment_second)
    return baseline, treatment, baseline_disputed, treatment_disputed


def _live_config(base: AppConfig, root: Path, target_characters: int) -> AppConfig:
    data = base.model_dump()
    data["indexes"]["vector_store"] = "in_memory"
    data["storage"] = {
        "database_path": str(root / "novelforge.db"),
        "artifact_directory": str(root / "artifacts"),
        "vector_index_directory": str(root / "vector"),
        "graph_index_directory": str(root / "graph"),
        "full_text_index_path": str(root / "fts.sqlite3"),
    }
    data["story"]["default_chapters"] = 1
    data["story"]["prose_target_words"] = target_characters
    data["story"]["auto_polish_drafts"] = False
    return AppConfig.model_validate(data)


def _baseline_prompt(case: LiveCase, outline: dict[str, Any], contract: dict[str, Any]) -> str:
    return (
        "请根据给定条件直接写小说第一章正文。不要解释创作思路，不要输出提纲或 Markdown。\n"
        f"目标约 {case.target_characters} 个中文字符。\n"
        f"故事前提：{case.premise}\n"
        f"文风：{case.style_guide}\n"
        f"人物：{json.dumps([item.model_dump() for item in case.characters], ensure_ascii=False)}\n"
        f"章节大纲：{json.dumps(outline, ensure_ascii=False)}\n"
        f"章节约束：{json.dumps(contract, ensure_ascii=False)}"
    )


def _judge_prompt(
    case: LiveCase,
    outline: dict[str, Any],
    contract: dict[str, Any],
    candidate: str,
) -> str:
    rubric = case.rubric or [
        "章节目标和冲突是否在场景中真正发生，而不是只被概述",
        "人物选择是否符合设定且产生可见代价",
        "信息、位置、物品和人物知识边界是否自洽",
        "场景是否有目标、阻碍、转折和不可逆状态变化",
        "语言是否具体、克制、自然，少套话和空泛心理总结",
    ]
    return (
        "你是独立小说评审。候选正文的来源已隐藏，不得猜测生成方式。"
        "章节约束是唯一的硬约束来源：必须逐条以其 must_happen 和 must_not_happen 为准。"
        "must_happen 未发生才是失败；must_not_happen 被写出才是失败，未写出禁止事项绝不能判为失败。"
        "判定 must_not_happen 失败必须引用正文中已经完成的禁止行动或结果。除非禁项明确禁止，"
        "不得把意图、犹豫、准备、未启用的工具、命令、威胁、拒绝或未来可能性当作已发生的行动；"
        "若 ending_hook 明确要求‘尚未启用’工具或‘尚未行动’，那正是该禁项没有发生的证据。"
        "若禁项要求尚未作出‘最终决定/明确选择’，列举仍在权衡的选项、停住的手或未按下的按钮"
        "不是选择；只有文本明确选定并承诺某一行动或结果才是失败。不得把角色提出方案、服从命令"
        "或尚未实行的思考升级为擅自行动，除非禁项明确禁止这些行为。"
        "不得把前提、评分细则或自己的叙事偏好升级为与章节约束矛盾的硬失败。"
        "先检查硬约束，再只依据这一篇正文自己的文本证据做绝对评分。你看不到对手、A/B 标签"
        "或它在比较中的位置；不得根据篇幅、可能的生成方式或未提供的参照文本调整分数。"
        "合同完整只说明正文具备合格前提，不能自动得到 9 或 10 分。每个维度必须使用 0.1 精度，"
        "并按同一锚点校准：6.0 是完成任务但仍像事件清单；7.0 是连贯、可读但有明显机械或泛化处；"
        "8.0 是具体、有效且多数段落服务冲突；9.0 是接近可发表的成熟场景，因果、人物与语言持续互相强化；"
        "10.0 只用于几乎没有可见弱点、细节和节奏均独到且不可替换的正文。"
        "在 reason 中必须分别给出至少一项具体优势和一项具体可改进处，并说明该证据如何影响分数；"
        "不要为了礼貌把不同质量都压成整数 9，也不要仅复述合同来代替质量判断。"
        "严格输出 JSON，格式为："
        '{"scores":{"plot_progression":0-10,"character_fidelity":0-10,'
        '"continuity":0-10,"scene_quality":0-10,"prose_quality":0-10},'
        '"hard_failures":[],"reason":"简洁且引用具体文本证据"}。\n'
        f"故事前提：{case.premise}\n"
        f"章节大纲：{json.dumps(outline, ensure_ascii=False)}\n"
        f"章节约束：{json.dumps(contract, ensure_ascii=False)}\n"
        f"评分细则：{json.dumps(rubric, ensure_ascii=False)}\n\n"
        f"候选正文：\n{candidate}"
    )


def _judge_candidate(
    llm: LLMClient,
    case: LiveCase,
    outline: dict[str, Any],
    contract: dict[str, Any],
    candidate: str,
) -> tuple[CandidateAssessment, list[LLMResponse]]:
    prompt = _judge_prompt(case, outline, contract, candidate)
    response = llm.chat_completion_result(
        [
            {
                "role": "system",
                "content": "只对这一篇匿名正文做绝对盲评并输出合法 JSON。",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    responses = [response]
    last_response = response
    last_error: Exception | None = None
    for _ in range(2):
        try:
            return CandidateAssessment.model_validate(
                extract_json(last_response.content)
            ), responses
        except Exception as exc:
            last_error = exc
        repair = llm.chat_completion_result(
            [
                {
                    "role": "system",
                    "content": "你是严格的 JSON 修复器。只输出合法 JSON，不要解释。",
                },
                {
                    "role": "user",
                    "content": (
                        "将以下单篇盲评结果修复为符合 JSON Schema 的对象。保留原有分数、"
                        "硬约束失败项和理由；不得重新评判正文或添加新事实。\n"
                        f"解析错误：{last_error}\n"
                        f"JSON Schema：{json.dumps(CandidateAssessment.model_json_schema(), ensure_ascii=False)}\n"
                        f"待修复结果：{last_response.content}"
                    ),
                },
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        responses.append(repair)
        last_response = repair
    try:
        return CandidateAssessment.model_validate(
            extract_json(last_response.content)
        ), responses
    except Exception:
        if last_error is not None:
            raise last_error
        raise


def _judge(
    llm: LLMClient,
    case: LiveCase,
    outline: dict[str, Any],
    contract: dict[str, Any],
    candidate_a: str,
    candidate_b: str,
) -> tuple[JudgeDecision, list[LLMResponse]]:
    """Assess candidates in isolation, then derive an auditable pair result.

    Swapped runs still reverse request order, but neither assessment sees its
    rival or an A/B label. Order consistency therefore measures provider
    stability instead of first-position preference.
    """
    assessment_a, calls_a = _judge_candidate(
        llm, case, outline, contract, candidate_a
    )
    assessment_b, calls_b = _judge_candidate(
        llm, case, outline, contract, candidate_b
    )
    decision = JudgeDecision(
        winner="TIE",
        scores={"A": assessment_a.scores, "B": assessment_b.scores},
        hard_failures={
            "A": list(assessment_a.hard_failures),
            "B": list(assessment_b.hard_failures),
        },
        reason=f"A: {assessment_a.reason} B: {assessment_b.reason}",
    )
    return _normalize_judge_decision(decision), [*calls_a, *calls_b]


def _normalize_judge_decision(decision: JudgeDecision) -> JudgeDecision:
    """Derive the winner from the judge's auditable scores and hard failures.

    Real judges occasionally return ``TIE`` while their own five dimensions
    differ by more than the declared 0.5 margin (or return a directional label
    for a sub-margin difference). The numeric evidence is the reproducible
    part of the protocol, so retain the reported label and deterministically
    reconcile the decision before the swapped-order pair is resolved.
    """
    score_a = decision.scores.get("A")
    score_b = decision.scores.get("B")
    if score_a is None or score_b is None:
        raise ValueError("Judge scores must contain both A and B candidates.")

    failures_a = list(decision.hard_failures.get("A", []))
    failures_b = list(decision.hard_failures.get("B", []))
    if bool(failures_a) != bool(failures_b):
        derived: Literal["A", "B", "TIE"] = "B" if failures_a else "A"
    else:
        difference = score_a.total - score_b.total
        if abs(difference) < 0.5:
            derived = "TIE"
        else:
            derived = "A" if difference > 0 else "B"
    return decision.model_copy(
        update={
            "winner": derived,
            "reported_winner": decision.winner,
        }
    )


def resolve_pair(first: JudgeDecision, second: JudgeDecision) -> PairDecision:
    """Map swapped decisions back to candidates and pool their score margins.

    A judge-level tie means that the measured margin is below 0.5; it is not
    missing evidence.  When the other presentation order is directional, use
    the mean of both mapped score margins and apply the same predeclared 0.5
    threshold.  This preserves a genuine small/tie result while allowing a
    strong order-independent advantage to survive one exact tie.
    """

    def map_winner(winner: str, treatment_label: str) -> str:
        if winner == "TIE":
            return "tie"
        return "treatment" if winner == treatment_label else "baseline"

    first_winner = map_winner(first.winner, "B")
    second_winner = map_winner(second.winner, "A")
    first_margin = first.scores["B"].total - first.scores["A"].total
    second_margin = second.scores["A"].total - second.scores["B"].total
    treatment_margin = round((first_margin + second_margin) / 2, 2)
    if first_winner == second_winner:
        return PairDecision(
            first=first_winner,
            second=second_winner,
            resolved_winner=first_winner,
            consistent=True,
            consistency_mode="exact",
            treatment_score_margin=treatment_margin,
        )
    # A tie plus a directional result is order-compatible. Pool the two actual
    # score margins instead of discarding the directional evidence. A result
    # driven only by a one-order hard-failure claim remains a tie when the
    # auditable scores do not corroborate a >= 0.5 pooled advantage.
    if {first_winner, second_winner} in ({"tie", "treatment"}, {"tie", "baseline"}):
        directional = "treatment" if "treatment" in {first_winner, second_winner} else "baseline"
        pooled_winner = "tie"
        if treatment_margin >= 0.5 and directional == "treatment":
            pooled_winner = "treatment"
        elif treatment_margin <= -0.5 and directional == "baseline":
            pooled_winner = "baseline"
        return PairDecision(
            first=first_winner,
            second=second_winner,
            resolved_winner=pooled_winner,
            consistent=True,
            consistency_mode="pooled_margin",
            treatment_score_margin=treatment_margin,
        )
    return PairDecision(
        first=first_winner,
        second=second_winner,
        resolved_winner="uncertain",
        consistent=False,
        consistency_mode="reversal",
        treatment_score_margin=treatment_margin,
    )


def _hard_metrics(text: str, case: LiveCase) -> dict[str, Any]:
    stripped = text.strip()
    forbidden = ["创作思路", "以下是", "```", "作为一个AI"]
    return {
        "characters": len(stripped),
        "non_empty": bool(stripped),
        "character_names_present": {
            item.name: item.name in stripped for item in case.characters
        },
        "forbidden_markers": [marker for marker in forbidden if marker in stripped],
        "content_sha256": _sha256(stripped),
    }


def run_trial(
    case: LiveCase,
    config: AppConfig,
    trial_index: int,
    *,
    git_revision: str | None = None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"novelforge-live-{case.id}-") as temp:
        engine = NovelForgeEngine(_live_config(config, Path(temp), case.target_characters))
        comparison_llm = build_llm_client(
            config.llm.model_copy(
                update={
                    "model": BASELINE_MODEL,
                    "thinking_enabled": False,
                }
            )
        )
        try:
            engine.start_new_story(
                premise=case.premise,
                title=case.title,
                genre=case.genre,
                style_guide=case.style_guide,
            )
            for character in case.characters:
                engine.upsert_character(character)
            fixture = fixed_case_plan(case.id)
            if fixture is None:
                outline = engine.generate_outline(1)[0]
                contract = engine.ensure_chapter_contract(1)
                contract_source = "generated"
            else:
                outline, contract = fixture
                # The generation path consumes the explicit values below, but
                # keeping them on the story also grounds context and reviewer
                # snapshots without spending planner calls that would mutate
                # the benchmark contract.
                engine.current_story.design.outlines = [outline]
                engine.current_story.design.chapter_contracts = {outline.chapter_index: contract}
                contract_source = "frozen_fixture"
            outline_data = outline.model_dump()
            contract_data = contract.model_dump()

            baseline_prompt = _baseline_prompt(case, outline_data, contract_data)
            baseline_start = len(getattr(comparison_llm, "call_history", []))
            baseline_response = comparison_llm.chat_completion_result(
                [
                    {"role": "system", "content": "你是长篇小说作者。"},
                    {"role": "user", "content": baseline_prompt},
                ],
                temperature=config.llm.temperature,
                max_tokens=config.llm.max_tokens,
            )
            baseline_calls = _history_since(comparison_llm, baseline_start) or [baseline_response]
            treatment_start = len(getattr(engine.llm, "call_history", []))
            treatment = engine.generation.generate(
                engine.current_story,
                outline,
                contract,
                engine._polish_draft,
            )
            treatment_calls = _history_since(engine.llm, treatment_start)
            treatment_text = treatment.candidate.content

            first, first_meta = _judge(
                comparison_llm,
                case,
                outline_data,
                contract_data,
                baseline_response.content,
                treatment_text,
            )
            second, second_meta = _judge(
                comparison_llm,
                case,
                outline_data,
                contract_data,
                treatment_text,
                baseline_response.content,
            )
            pair = resolve_pair(first, second)
            (
                baseline_failures,
                treatment_failures,
                baseline_disputed_failures,
                treatment_disputed_failures,
            ) = _judge_failures(first, second)
            history = [
                *baseline_calls,
                *treatment_calls,
                *first_meta,
                *second_meta,
            ]
            return {
                "trial": trial_index,
                "case_id": case.id,
                "run_metadata": _run_metadata(
                    config,
                    git_revision or _git_state()[0],
                ),
                "contract_source": contract_source,
                "outline": outline_data,
                "contract": contract_data,
                "baseline": {
                    "content": baseline_response.content,
                    "metrics": _hard_metrics(baseline_response.content, case),
                    "call": _response_dict(baseline_response),
                    "call_metrics": _call_metrics(baseline_calls),
                    "judge_hard_failures": baseline_failures,
                    "judge_disputed_hard_failures": baseline_disputed_failures,
                    "judge_hard_constraints_passed": not baseline_failures,
                    "prompt_sha256": _sha256(baseline_prompt),
                },
                "treatment": {
                    "content": treatment_text,
                    "metrics": _hard_metrics(treatment_text, case),
                    "accepted_by_internal_gate": treatment.accepted,
                    "final_score": treatment.final_assessment.score,
                    "budget": treatment.budget.model_dump(mode="json") if treatment.budget else None,
                    "candidate_selections": [
                        item.model_dump(mode="json") for item in treatment.candidate_selections
                    ],
                    "scene_patches": [
                        item.model_dump(mode="json") for item in treatment.applied_patches
                    ],
                    "call_metrics": _call_metrics(treatment_calls),
                    "judge_hard_failures": treatment_failures,
                    "judge_disputed_hard_failures": treatment_disputed_failures,
                    "judge_hard_constraints_passed": not treatment_failures,
                    "all_hard_constraints_passed": treatment.accepted and not treatment_failures,
                    "attempts": [
                        {
                            "attempt": item.attempt,
                            "score": item.score,
                            "decision": str(item.decision),
                            "reasons": list(item.reasons),
                            "review_mode": item.review_mode,
                            "repair_obligation_ids": list(item.repair_obligation_ids),
                            "changed_scene_indexes": list(item.changed_scene_indexes),
                            "contract_checks": [
                                check.model_dump(mode="json") for check in item.contract_checks
                            ],
                            "failure_categories": sorted(
                                {
                                    entry.failure_category
                                    for entry in (item.evidence_ledger.entries if item.evidence_ledger else [])
                                    if entry.failure_category
                                }
                            ),
                            "evidence_ledger": (
                                item.evidence_ledger.model_dump(mode="json")
                                if item.evidence_ledger
                                else None
                            ),
                        }
                        for item in treatment.assessments
                    ],
                },
                "blind_judges": [
                    {
                        "order": "baseline,treatment",
                        "decision": first.model_dump(),
                        "calls": [_response_dict(item) for item in first_meta],
                    },
                    {
                        "order": "treatment,baseline",
                        "decision": second.model_dump(),
                        "calls": [_response_dict(item) for item in second_meta],
                    },
                ],
                "pair_decision": asdict(pair),
                "provider_calls": [_response_dict(item) for item in history],
            }
        finally:
            engine.close()


def summarize(
    trials: list[dict[str, Any]],
    minimum_trials: int = 3,
    *,
    expected_case_ids: set[str] | None = None,
    thresholds: AcceptanceThresholds = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    completed = [item for item in trials if "pair_decision" in item]
    failed = [item for item in trials if "pair_decision" not in item]
    decisions = [item["pair_decision"]["resolved_winner"] for item in completed]
    consistent = sum(bool(item["pair_decision"]["consistent"]) for item in completed)
    treatment_wins = decisions.count("treatment")
    baseline_wins = decisions.count("baseline")
    ties = decisions.count("tie")
    uncertain = decisions.count("uncertain")
    resolved = treatment_wins + baseline_wins + ties
    # Only swapped-order-consistent decisions are quality evidence. A failed
    # call or an order-sensitive decision must not silently become a 0% win.
    win_rate = treatment_wins / resolved if resolved else None

    def rate(values: list[bool]) -> float | None:
        return round(sum(values) / len(values), 3) if values else None

    def metric_average(side: str, field: str) -> float | None:
        values = [
            item.get(side, {}).get("call_metrics", {}).get(field)
            for item in completed
            if item.get(side, {}).get("call_metrics", {}).get(field) is not None
        ]
        return round(sum(values) / len(values), 2) if values else None

    baseline_metrics = {
        field: metric_average("baseline", field)
        for field in ("calls", "prompt_tokens", "completion_tokens", "total_tokens", "latency_ms")
    }
    treatment_metrics = {
        field: metric_average("treatment", field)
        for field in ("calls", "prompt_tokens", "completion_tokens", "total_tokens", "latency_ms")
    }
    change = {
        field: (
            None
            if baseline_metrics[field] is None or treatment_metrics[field] is None
            else round(treatment_metrics[field] - baseline_metrics[field], 2)
        )
        for field in baseline_metrics
    }
    treatment_hard_pass_rate = rate(
        [bool(item.get("treatment", {}).get("all_hard_constraints_passed")) for item in completed]
    )
    order_consistency_rate = round(consistent / len(completed), 3) if completed else None
    completed_by_case: dict[str, int] = {}
    for item in completed:
        case_id = str(item.get("case_id") or "").strip()
        if case_id:
            completed_by_case[case_id] = completed_by_case.get(case_id, 0) + 1
    required_cases = sorted(expected_case_ids or completed_by_case)
    case_coverage = {
        case_id: {
            "completed": completed_by_case.get(case_id, 0),
            "required": thresholds.repetitions_per_case,
            "passed": completed_by_case.get(case_id, 0) >= thresholds.repetitions_per_case,
        }
        for case_id in required_cases
    }
    coverage_passed = (
        all(item["passed"] for item in case_coverage.values())
        if case_coverage
        else len(completed) >= minimum_trials
    )
    evidence_complete = (
        len(completed) >= minimum_trials
        and coverage_passed
        and len(failed) <= thresholds.max_execution_failures
        and win_rate is not None
        and order_consistency_rate is not None
        and treatment_hard_pass_rate is not None
        and change["calls"] is not None
        and change["total_tokens"] is not None
    )
    gate_results = {
        "case_coverage": coverage_passed,
        "execution_reliability": len(failed) <= thresholds.max_execution_failures,
        "quality": (
            win_rate is not None
            and win_rate >= thresholds.treatment_win_rate
            and treatment_wins > baseline_wins
        ),
        "order_consistency": (
            order_consistency_rate is not None
            and order_consistency_rate >= thresholds.order_consistency_rate
        ),
        "hard_constraints": (
            treatment_hard_pass_rate is not None
            and treatment_hard_pass_rate
            >= thresholds.treatment_hard_constraint_pass_rate
        ),
        "generation_calls": (
            change["calls"] is not None
            and change["calls"] <= thresholds.max_extra_generation_calls
        ),
        "generation_tokens": (
            change["total_tokens"] is not None
            and change["total_tokens"] <= thresholds.max_extra_generation_tokens
        ),
    }
    failed_gates = [name for name, passed in gate_results.items() if not passed]
    if not evidence_complete:
        verdict = "insufficient_evidence"
    elif all(gate_results.values()):
        verdict = "treatment_better"
    elif baseline_wins > treatment_wins or (
        treatment_hard_pass_rate is not None
        and treatment_hard_pass_rate
        < thresholds.treatment_hard_constraint_pass_rate
    ):
        verdict = "treatment_worse"
    else:
        verdict = "no_clear_improvement"

    review_mode_counts: dict[str, int] = {}
    failure_categories: dict[str, int] = {}
    selected_scene_count = 0
    trials_with_selection = 0
    budget_exhausted_trials = 0
    for item in completed:
        treatment = item.get("treatment", {})
        selections = treatment.get("candidate_selections", [])
        if selections:
            trials_with_selection += 1
            selected_scene_count += len(selections)
        if (treatment.get("budget") or {}).get("exhausted_reason"):
            budget_exhausted_trials += 1
        for attempt in treatment.get("attempts", []):
            mode = str(attempt.get("review_mode") or "unknown")
            review_mode_counts[mode] = review_mode_counts.get(mode, 0) + 1
            for category in attempt.get("failure_categories", []):
                failure_categories[category] = failure_categories.get(category, 0) + 1
    return {
        "trials": len(completed),
        "attempted_trials": len(trials),
        "failed_trials": len(failed),
        "execution_failures": [
            {
                "case_id": item.get("case_id", "unknown"),
                "trial": item.get("trial"),
                "error_type": item.get("error_type", "unknown_error"),
                "error": item.get("error", ""),
            }
            for item in failed
        ],
        "minimum_trials": minimum_trials,
        "required_case_ids": required_cases,
        "case_coverage": case_coverage,
        "acceptance_thresholds": asdict(thresholds),
        "acceptance_gates": gate_results,
        "failed_acceptance_gates": failed_gates,
        "order_consistency_rate": order_consistency_rate,
        "treatment_wins": treatment_wins,
        "baseline_wins": baseline_wins,
        "ties": ties,
        "uncertain": uncertain,
        "treatment_win_rate": round(win_rate, 3) if win_rate is not None else None,
        "hard_constraint_pass_rates": {
            "baseline_judge": rate(
                [
                    bool(item.get("baseline", {}).get("judge_hard_constraints_passed"))
                    for item in completed
                ]
            ),
            "treatment_judge": rate(
                [
                    bool(item.get("treatment", {}).get("judge_hard_constraints_passed"))
                    for item in completed
                ]
            ),
            "treatment_internal_gate": rate(
                [bool(item.get("treatment", {}).get("accepted_by_internal_gate")) for item in completed]
            ),
            "treatment_all": treatment_hard_pass_rate,
        },
        "average_generation_call_metrics": {
            "baseline": baseline_metrics,
            "treatment": treatment_metrics,
            "treatment_minus_baseline": change,
        },
        "review_mode_counts": review_mode_counts,
        "failure_categories": failure_categories,
        "quality_search": {
            "selected_scene_count": selected_scene_count,
            "trials_with_selection": trials_with_selection,
            "budget_exhausted_trials": budget_exhausted_trials,
        },
        "verdict": verdict,
    }


def recompute_saved_summary(output_dir: Path) -> Path:
    """Apply the current blind-aggregation protocol to immutable raw trials.

    Live provider output remains in ``*-N.json`` files.  This command only
    remaps the two saved blind decisions to their baseline/treatment labels,
    so a protocol improvement can be audited without paying to regenerate
    prose or overwriting the original summary.
    """
    if not output_dir.is_dir():
        raise RuntimeError(f"Missing live evaluation directory: {output_dir}")
    trials: list[dict[str, Any]] = []
    for path in sorted(output_dir.glob("*.json")):
        if path.name.startswith("summary"):
            continue
        item = json.loads(path.read_text(encoding="utf-8"))
        judges = item.get("blind_judges")
        if not isinstance(judges, list) or len(judges) != 2:
            trials.append(item)
            continue
        first = JudgeDecision.model_validate(judges[0].get("decision", {}))
        second = JudgeDecision.model_validate(judges[1].get("decision", {}))
        pair = resolve_pair(first, second)
        (
            baseline_failures,
            treatment_failures,
            baseline_disputed_failures,
            treatment_disputed_failures,
        ) = _judge_failures(first, second)
        item["pair_decision"] = asdict(pair)
        for side, failures, disputed in (
            ("baseline", baseline_failures, baseline_disputed_failures),
            ("treatment", treatment_failures, treatment_disputed_failures),
        ):
            subject = item.setdefault(side, {})
            subject["judge_hard_failures"] = failures
            subject["judge_disputed_hard_failures"] = disputed
            subject["judge_hard_constraints_passed"] = not failures
        treatment = item.setdefault("treatment", {})
        treatment["all_hard_constraints_passed"] = bool(
            treatment.get("accepted_by_internal_gate") and not treatment_failures
        )
        trials.append(item)

    original_summary_path = output_dir / "summary.json"
    original = (
        json.loads(original_summary_path.read_text(encoding="utf-8"))
        if original_summary_path.is_file()
        else {}
    )
    original_required_cases = (
        original.get("summary", {}).get("required_case_ids")
        or original.get("required_case_ids")
        or original.get("cases")
        or []
    )
    report = {
        **original,
        "recomputed_at": datetime.now(UTC).isoformat(),
        "aggregation_protocol": JUDGE_PROTOCOL,
        "raw_trial_files": [path.name for path in sorted(output_dir.glob("*-*.json"))],
        "summary": summarize(
            trials,
            expected_case_ids=set(original_required_cases) or None,
        ),
    }
    destination = output_dir / "summary.recomputed.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return destination


def run_suite(
    cases_dir: Path = CASES_DIR,
    output_dir: Path | None = None,
    repetitions: int = 3,
    config_path: Path | None = None,
    case_ids: set[str] | None = None,
    resume: bool = False,
) -> Path:
    config = load_config(config_path)
    if config.llm.provider.lower() in {"mock", "local", "fake"}:
        raise RuntimeError("Live quality evaluation refuses mock providers.")
    git_revision, worktree_clean = _git_state()
    if git_revision == "unknown" or not worktree_clean:
        raise RuntimeError(
            "Live quality evaluation requires a clean, committed Git revision."
        )
    available_cases = [
        LiveCase.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted(cases_dir.glob("*.json"))
    ]
    run_metadata = _run_metadata(config, git_revision)
    required_case_ids = {case.id for case in available_cases}
    cases = available_cases
    if case_ids:
        found = {case.id for case in cases}
        unknown = case_ids - found
        if unknown:
            raise RuntimeError("Unknown live evaluation case(s): " + ", ".join(sorted(unknown)))
        cases = [case for case in cases if case.id in case_ids]
    if not cases:
        raise RuntimeError(f"No live evaluation cases found in {cases_dir}.")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    destination = output_dir or RESULTS_DIR / stamp
    if resume:
        if output_dir is None:
            raise RuntimeError("--resume requires an explicit --output-dir.")
        if not destination.is_dir():
            raise RuntimeError(f"Cannot resume missing evaluation directory: {destination}")
        prior_summary_path = destination / "summary.json"
        if prior_summary_path.is_file():
            prior_report = json.loads(prior_summary_path.read_text(encoding="utf-8"))
            prior_revision = prior_report.get("git_revision")
            if prior_revision and prior_revision != git_revision:
                raise RuntimeError(
                    "Cannot resume evidence from a different Git revision: "
                    f"{prior_revision} != {git_revision}"
                )
            prior_metadata = prior_report.get("run_metadata")
            if prior_metadata and prior_metadata != run_metadata:
                raise RuntimeError(
                    "Cannot resume evidence with different model or generation parameters."
                )
    else:
        destination.mkdir(parents=True, exist_ok=False)

    existing_trials: list[dict[str, Any]] = []
    if resume:
        for path in sorted(destination.glob("*.json")):
            if path.name == "summary.json":
                continue
            trial = json.loads(path.read_text(encoding="utf-8"))
            if trial.get("case_id") in {case.id for case in cases}:
                existing_trials.append(trial)

    trials = list(existing_trials)
    for case in cases:
        prior_indices = [
            int(item["trial"])
            for item in existing_trials
            if item.get("case_id") == case.id and isinstance(item.get("trial"), int)
        ]
        first_index = max(prior_indices, default=0) + 1
        for index in range(first_index, first_index + repetitions):
            try:
                trial = run_trial(case, config, index, git_revision=git_revision)
            except Exception as exc:
                trial = {
                    "trial": index,
                    "case_id": case.id,
                    "run_metadata": run_metadata,
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:500],
                }
            trials.append(trial)
            (destination / f"{case.id}-{index}.json").write_text(
                json.dumps(trial, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
    report = {
        "kind": "real_provider_blind_ab",
        "created_at": datetime.now(UTC).isoformat(),
        "git_revision": git_revision,
        "worktree_clean": worktree_clean,
        "run_metadata": run_metadata,
        "aggregation_protocol": JUDGE_PROTOCOL,
        "provider": config.llm.provider,
        "model": config.llm.model,
        "temperature": config.llm.temperature,
        "cases": [case.id for case in cases],
        "summary": summarize(trials, expected_case_ids=required_case_ids),
        "trial_files": [f"{item['case_id']}-{item['trial']}.json" for item in trials],
    }
    (destination / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real-provider blind A/B prose evals.")
    parser.add_argument("--cases-dir", type=Path, default=CASES_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--recompute-dir",
        type=Path,
        help="Recompute a saved summary from raw blind-judge files without provider calls.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append repetitions to an existing --output-dir after an interrupted run.",
    )
    parser.add_argument(
        "--case",
        action="append",
        dest="case_ids",
        help="Run only this live case ID. Repeat to select multiple cases.",
    )
    args = parser.parse_args()
    if args.recompute_dir is not None:
        destination = recompute_saved_summary(args.recompute_dir)
        summary = json.loads(destination.read_text(encoding="utf-8"))["summary"]
        print(json.dumps(summary, ensure_ascii=False))
        print(f"Recomputed evidence written to {destination}")
        return 0
    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")
    destination = run_suite(
        cases_dir=args.cases_dir,
        output_dir=args.output_dir,
        repetitions=args.repetitions,
        config_path=args.config,
        case_ids=set(args.case_ids) if args.case_ids else None,
        resume=args.resume,
    )
    summary = json.loads((destination / "summary.json").read_text(encoding="utf-8"))
    print(json.dumps(summary["summary"], ensure_ascii=False))
    print(f"Evidence written to {destination}")
    failed = int(summary["summary"].get("failed_trials", 0))
    verdict = summary["summary"]["verdict"]
    if args.case_ids:
        return 0 if verdict != "treatment_worse" and not failed else 1
    return 0 if verdict == "treatment_better" and not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
