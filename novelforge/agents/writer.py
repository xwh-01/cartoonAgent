"""Creative writing agent."""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field

from novelforge.agents.base import BaseAgent
from novelforge.core.utils import extract_json
from novelforge.domain import (
    Beat,
    ChapterContract,
    ChapterOutline,
    SceneCandidateSelection,
    SceneDraft,
    SceneEndState,
)


class _SequenceSelectionDecision(BaseModel):
    selected_id: Literal["candidate_1", "candidate_2"]
    reason: str
    candidate_1_score: float = Field(ge=0, le=10)
    candidate_2_score: float = Field(ge=0, le=10)


class WriterAgent(BaseAgent):
    """写作 Agent，负责撰写可直接发布的小说章节正文。"""

    name = "writer"
    _ANCHOR_STOP_CHARACTERS = set(
        "的了是在有和与及或但就也都而后前中上下一这那"
        "章场景事件要求必须需要应该本不能不要不得发生出现"
        "一个这个然后最后把被向从为以将让给能会可内外到"
    )

    def write_scene(
        self,
        *,
        story_premise: str,
        contract: ChapterContract,
        scene: Beat,
        previous_scene_end_state: SceneEndState | None,
        character_states: dict,
        style_requirements: str,
        forbidden_actions: list[str],
        transition_constraints: list[str] | None = None,
        scene_context: str = "",
        scene_obligations: list[dict] | None = None,
        previous_scene_obligations: list[dict] | None = None,
        previous_scene_content: str = "",
        temperature: float | None = None,
        variant_focus: str = "",
    ) -> SceneDraft:
        """Write one scene and return prose plus its structured continuity hand-off."""
        exclusions = [
            str(item.get("requirement", "")).strip()
            for item in (scene_obligations or [])
            if item.get("mode") == "must_exclude" and str(item.get("requirement", "")).strip()
        ]
        executable_obligations = [
            item for item in (scene_obligations or []) if item.get("mode") != "must_exclude"
        ]
        execution_checklist = [
            {
                "id": str(item.get("id", "")),
                "mode": str(item.get("mode", "must_include")),
                "requirement": str(item.get("requirement", "")).strip(),
            }
            for item in executable_obligations
            if str(item.get("requirement", "")).strip()
        ]
        previous_requirements = [
            str(item.get("requirement", "")).strip()
            for item in (previous_scene_obligations or [])
            if str(item.get("requirement", "")).strip()
        ]
        negative_conditions = [
            requirement
            for requirement in contract.must_happen
            if any(marker in requirement for marker in ("没有", "不得", "不能", "未"))
        ]
        unresolved_choice_exclusions = [
            item
            for item in exclusions
            if any(marker in item for marker in ("最终决定", "明确选择", "播出或封存"))
        ]
        system = (
            "你是长篇小说作者，只写当前场景。以动作、环境和对话推进冲突；人物必须做选择并付出"
            "可见代价。不要解释创作思路、不要提前写未来场景、不要重复上一场已完成的事件。"
            "不得凭空新增有名字的人物、地点、组织、历史事件、魔法规则、物件机制、数值期限或角色背景；"
            "只有 SCENE_BRIEF、场景上下文、前序状态和合同义务中明示的事实才能写成确定事实。"
            "优先输出 JSON 对象 {content, ending_state}；若无法稳定输出 JSON，只输出完整场景正文。"
        )
        if exclusions:
            system += (
                "\nHARD_EXCLUSIONS: "
                + json.dumps(exclusions, ensure_ascii=False)
                + "。绝不能把禁项本身写成已经发生的行动、结果或事实。"
                "只有当禁项明确禁止意图、准备、提议、命令、威胁或暗示时，才禁止那些前置行为；"
                "否则必须区分实际完成的行为与尚未执行的准备。若本场结尾义务明确要求出现未启用的工具、"
                "停住的动作或犹豫，应保留该义务而不能误写成禁项已经发生。"
            )
            if any("全部细节" in item or "全貌" in item for item in exclusions):
                system += (
                    " 若禁项禁止披露‘全部细节’或‘全貌’，正文只能提及线索名称；"
                    "不得引用原文、条款、数字、日期、住址、当事人、任务内容或报告正文。"
                )
        if negative_conditions:
            system += (
                "\nNEGATIVE_CONDITIONS: "
                + json.dumps(negative_conditions, ensure_ascii=False)
                + "。这些是必需事件中的否定部分，必须原样保持；不能把‘没有/不得/不能/未’写成相反结果。"
            )
        if execution_checklist:
            system += (
                "\nCONTRACT_EXECUTION_CHECKLIST: "
                + json.dumps(execution_checklist, ensure_ascii=False)
                + "。这是本场景离开前必须逐条完成的硬性清单。每一项都要在正文中留下可独立引用的"
                "人物、动作、对象或可见结果证据；不得只写提纲、意图或模糊同义暗示。"
                "写完后自行逐项核对，再输出正文；不要在正文中展示这份清单或解释核对过程。"
                " 每条义务中的命名人物、关键物件、目的地/记录载体和不可逆动作都是合同锚点："
                "正文必须至少明确写出一次，不能只用‘他’、‘窗口’、‘装置’等泛称替代，也不能把因果结果"
                "写成尚未发生的意图。"
            )
        if unresolved_choice_exclusions:
            system += (
                "\nUNRESOLVED_CHOICE_GUARD: "
                + json.dumps(unresolved_choice_exclusions, ensure_ascii=False)
                + "。这些禁项要求人物尚未作出最终选择。只能写身体停顿、未解压力或仍在权衡的选项；"
                "不得写‘决定/选择/放弃/封存/播出/不按下/不再’或任何表明已选定一边的结论。"
            )
        previous_prose_tail = previous_scene_content.strip()[-1600:]
        if previous_prose_tail:
            system += (
                "\nPREVIOUS_PROSE_CONTINUITY: 前一场正文末尾是已发生的唯一事实来源。"
                "本场必须从其最后动作、物件位置或未答完的对白继续；不得重开场景、重述已完成事件，"
                "也不得改写其中的姓名、地点、时间或人物选择。"
            )
        if variant_focus.strip():
            system += (
                "\nVARIANT_FOCUS: "
                + variant_focus.strip()
                + "。这是质量探索，不得改变已给定事实、人物选择、合同义务或知识边界。"
            )
        requirements = [
            "写出目标、实际阻碍、人物选择和可见结果",
            "用动作、环境和必要对话呈现，不写提纲或创作解释",
            "不重复已知信息、不越过知识边界、不新增重大设定",
            "结尾形成可传递变化，避免模板化收束",
        ]
        user = "\n\n".join(
            [
                f"STORY_PREMISE\n{story_premise}",
                "SCENE_BRIEF\n"
                + json.dumps(
                    {
                        "index": scene.scene_index,
                        "title": scene.title,
                        "purpose": scene.purpose or scene.goal,
                        "pov": scene.pov_character or contract.pov_character,
                        "location": scene.location or contract.location,
                        "time": scene.time_context or contract.time_context,
                        "characters": scene.participating_characters,
                        "goal": scene.character_goals or scene.goal,
                        "obstacle": scene.obstacle or scene.conflict,
                        "outcome": scene.outcome,
                        "target_length": scene.target_length,
                    },
                    ensure_ascii=False,
                ),
                "PREVIOUS_SCENE_END_STATE\n"
                + json.dumps(
                    previous_scene_end_state.model_dump() if previous_scene_end_state else {},
                    ensure_ascii=False,
                ),
                f"CHARACTER_STATES\n{json.dumps(character_states, ensure_ascii=False, default=str)[:1800]}",
                "SCENE_CANONICAL_CONTEXT\n"
                + (scene_context or "本场景没有额外检索事实。"),
                "SCENE_CONTRACT_OBLIGATIONS\n"
                + json.dumps(
                    [item["requirement"] for item in execution_checklist], ensure_ascii=False
                )
                + "。执行系统消息中的 CONTRACT_EXECUTION_CHECKLIST。"
                "只兑现分配给当前场景的 must_include / must_end_with 义务；"
                "严格避免 must_exclude，且不可把未分配给本场的事件提前写出。"
                "禁止项必须连同近似动作一起避免：不得以未说完的称呼、半句台词、将要发生的动作"
                "或旁白暗示来触发被禁止的事件。"
                "每项 must_include 都必须由正文中可定位的动作、对白或可见结果证明；"
                "must_show_source 必须写出获得信息的来源；must_end_with 必须落在本场最后一段。",
                "PREVIOUS_SCENE_OBLIGATIONS\n"
                + json.dumps(previous_requirements, ensure_ascii=False)
                + "\n这些义务已由前序场景处理，只能承接其后果，不得把同一事件重新演一遍。",
                "PREVIOUS_SCENE_PROSE_TAIL\n"
                + (previous_prose_tail or "本场是章节首场，没有前序正文。"),
                f"STYLE_REQUIREMENTS\n{style_requirements[:500]}",
                "FORBIDDEN_ACTIONS\n"
                + json.dumps(
                    forbidden_actions + (transition_constraints or []), ensure_ascii=False
                ),
                "OUTPUT_REQUIREMENTS\n"
                + "\n".join(f"{index}. {item}" for index, item in enumerate(requirements, 1))
                + f"\n目标长度约 {scene.target_length or 600} 字。",
            ]
        )
        # Lower variance only for contract-bound scene drafting. This keeps the
        # creative prose call singular while making the precomputed obligation
        # checklist materially more reliable than a later rewrite loop.
        raw = self._chat(system, user, temperature=0.25 if temperature is None else temperature)
        draft = self._scene_draft_or_prose(raw, scene)
        if draft is None:
            # Truly empty or unusable output still deserves bounded structured repair.
            draft = self._repair_scene_draft(raw, scene)
        if not draft.content.strip():
            raise ValueError("Writer returned empty scene content.")
        draft.content = draft.content.strip()
        return draft

    def write_scene_sequence(
        self,
        *,
        story_premise: str,
        contract: ChapterContract,
        scenes: list[Beat],
        character_states: dict[int, dict],
        style_requirements: str,
        scene_contexts: dict[int, str] | None = None,
        variant_focus: str = "",
    ) -> list[SceneDraft] | None:
        """Draft the complete scene sequence in one cohesion-aware prose call.

        Independent scene calls cannot see the actual preceding prose, which
        caused repeated actions, renamed entities, and broken minute-by-minute
        timelines in the v0.4 blind run. A single call still returns scene-native
        prose, but lets the writer coordinate transitions and perform every hard
        action exactly once.
        """
        ordered = sorted(scenes, key=lambda item: item.scene_index)
        if not ordered:
            return None
        packets = []
        for scene in ordered:
            obligations = [
                {
                    "id": str(item.get("id", "")),
                    "mode": str(item.get("mode", "")),
                    "requirement": str(item.get("requirement", "")).strip(),
                }
                for item in scene.contract_obligations
                if str(item.get("requirement", "")).strip()
            ]
            packets.append(
                {
                    "scene_index": scene.scene_index,
                    "title": scene.title,
                    "purpose": scene.purpose or scene.goal,
                    "pov": scene.pov_character or contract.pov_character,
                    "location": scene.location or contract.location,
                    "time": scene.time_context or contract.time_context,
                    "characters": scene.participating_characters,
                    "character_goals": scene.character_goals,
                    "obstacle": scene.obstacle or scene.conflict,
                    "outcome": scene.outcome,
                    "target_length": scene.target_length,
                    "contract_obligations": obligations,
                    "character_states": character_states.get(scene.scene_index, {}),
                    "canonical_context": (scene_contexts or {}).get(scene.scene_index, "")[:1200],
                }
            )
        markers = "\n".join(f"<<<SCENE_{scene.scene_index}>>>" for scene in ordered)
        target_total = sum(max(1, scene.target_length) for scene in ordered)
        rendered_packets = packets
        if variant_focus.strip():
            rendered_packets = [
                {
                    "scene_index": packet["scene_index"],
                    "purpose": packet["purpose"],
                    "target_length": packet["target_length"],
                    "characters": packet["characters"],
                    "required_events": [
                        item["requirement"]
                        for item in packet["contract_obligations"]
                        if item["mode"]
                        in {"must_include", "must_end_with", "must_show_source"}
                    ],
                }
                for packet in packets
            ]
        system = (
            "你是成熟的长篇小说作者。一次写完同一章的全部场景，但必须按指定标记分隔。"
            "只输出标记和小说正文，不输出 JSON、Markdown、提纲或创作解释。"
            "全章使用同一组人物、物件、地点和时间线；相邻场景必须承接上一场的最后动作，"
            "不得重新表演已经完成的事件，不得改名、重复倒计时或让物件位置回退。"
            "人物在压力下主动选择并承担立即可见的代价；用动作、环境、声音和潜台词呈现，"
            "避免道德总结、说明书式解释和模板化收束。"
            "可以补充当下可见的空间、感官和无专名动作细节，但不得编造资料包未提供的人名、地名、"
            "地址、编号、精确数值、亲属经历、医疗情况、监视史、组织背景或技术规则。具体感必须来自"
            "人物如何处理已给定物件和阻力，不能来自新增背景设定。"
            "每条 must_include 只在分配场景中完成一次，并明确写出义务里的命名人物、关键物件、"
            "动作、目的地或记录载体；不得用泛称替代合同锚点。must_exclude 在全章都绝不能发生。"
            "must_end_with 必须成为最后场景最后一段的可见结果。"
            "必须在同一次回复中输出所有指定标记，绝不能在任一中间场景后结束；"
            "缺少任何标记或场景正文的回复一律无效。"
        )
        if variant_focus.strip():
            system = (
                "你是成熟的小说作者，要写一篇自然、连续、可直接发表的短章。只输出指定场景标记和"
                "正文，不输出解释。标记只用于数据分隔，不能让正文重新开场或复述上一场。围绕一个"
                "贯穿全章的动作、物件或声音组织因果，让人物自己的观察和动作产生选择及立即代价；"
                "对话必须改变下一步动作或距离。使用克制、具体的感官细节和潜台词，不写清单、说明书、"
                "道德总结或模板比喻。不得新增资料未提供的人名、地名、地址、编号、精确数值、亲属经历、"
                "医疗情况、监视史、组织背景、技术规则或结局。每个 required_event 的命名人物、物件和"
                "动作都须明确发生一次；must_exclude 绝不能发生，最后事件必须留在末段。"
                "独立候选侧重："
                + variant_focus.strip()
            )
        user = (
            "scene_sequence_draft\n"
            f"STORY_PREMISE\n{story_premise}\n"
            f"CHAPTER_CONTRACT\n{contract.model_dump_json()}\n"
            f"SCENE_PACKETS\n{json.dumps(rendered_packets, ensure_ascii=False, default=str)}\n"
            f"STYLE_REQUIREMENTS\n{style_requirements[:800]}\n"
            f"VARIANT_FOCUS\n{variant_focus[:500]}\n"
            "OUTPUT_FORMAT\n"
            f"全章正文合计约 {target_total} 个中文字符；每场应接近各自 target_length，"
            "不得把必需事件压缩成摘要。\n"
            "每个标记必须单独占一行、按顺序且只出现一次；每个标记后必须紧跟完整场景正文，"
            "在最后一个标记及其正文完成前不得结束回复：\n"
            f"{markers}"
        )
        raw = self._chat(system, user, temperature=0.8 if variant_focus.strip() else 0.65)
        contents = self._parse_scene_sequence(raw, ordered)
        if contents is None:
            partial = self._parse_scene_sequence_prefix(raw, ordered)
            if partial is None:
                return None
            recovered = self._complete_scene_sequence_prefix(
                story_premise=story_premise,
                contract=contract,
                scenes=ordered,
                prefix_contents=partial,
                character_states=character_states,
                style_requirements=style_requirements,
                scene_contexts=scene_contexts or {},
            )
            if recovered is None:
                return None
            return recovered
        if variant_focus.strip() and not self._obligation_anchors_preserved(ordered, contents):
            return None
        return [
            SceneDraft(
                content=content,
                ending_state=self._conservative_scene_end_state(scene),
            )
            for scene, content in zip(ordered, contents, strict=True)
        ]

    @classmethod
    def _parse_scene_sequence_prefix(
        cls,
        raw: str,
        scenes: list[Beat],
    ) -> list[str] | None:
        """Recover a substantial, contract-anchored leading sequence prefix.

        Some providers stop cleanly after the first marker despite receiving a
        multi-scene request. Discarding that usable prose causes the composer
        to regenerate scene one independently and lose continuity. Only a
        sufficiently complete, ordered prefix is eligible for recovery.
        """
        text = cls._strip_fence(raw).strip()
        marker = re.compile(r"(?m)^<<<SCENE_(\d+)>>>\s*$")
        matches = list(marker.finditer(text))
        if not matches:
            return None
        indexes = [int(item.group(1)) for item in matches]
        expected = [scene.scene_index for scene in scenes]
        if len(indexes) >= len(expected) or indexes != expected[: len(indexes)]:
            return None
        contents = [
            text[item.end() : matches[position + 1].start() if position + 1 < len(matches) else None].strip()
            for position, item in enumerate(matches)
        ]
        prefix_scenes = scenes[: len(contents)]
        if not all(contents) or not cls._obligation_anchors_preserved(prefix_scenes, contents):
            return None
        for scene, content in zip(prefix_scenes, contents, strict=True):
            minimum = max(120, round(max(1, scene.target_length) * 0.5))
            characters = len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", content))
            if characters < minimum:
                return None
        return contents

    def _complete_scene_sequence_prefix(
        self,
        *,
        story_premise: str,
        contract: ChapterContract,
        scenes: list[Beat],
        prefix_contents: list[str],
        character_states: dict[int, dict],
        style_requirements: str,
        scene_contexts: dict[int, str],
    ) -> list[SceneDraft] | None:
        """Continue an anchored partial sequence without regenerating its prefix."""
        if not prefix_contents or len(prefix_contents) >= len(scenes):
            return None
        prefix_scenes = scenes[: len(prefix_contents)]
        drafts = [
            SceneDraft(
                content=content,
                ending_state=self._conservative_scene_end_state(scene),
            )
            for scene, content in zip(prefix_scenes, prefix_contents, strict=True)
        ]
        previous_end = drafts[-1].ending_state
        previous_content = drafts[-1].content
        completed_obligations = [
            obligation
            for scene in prefix_scenes
            for obligation in scene.contract_obligations
            if obligation.get("mode") in {"must_include", "must_end_with", "must_show_source"}
        ]
        for scene in scenes[len(drafts) :]:
            try:
                draft = self.write_scene(
                    story_premise=story_premise,
                    contract=contract,
                    scene=scene,
                    previous_scene_end_state=previous_end,
                    character_states=character_states.get(scene.scene_index, {}),
                    style_requirements=style_requirements,
                    forbidden_actions=[],
                    scene_context=scene_contexts.get(scene.scene_index, ""),
                    scene_obligations=scene.contract_obligations,
                    previous_scene_obligations=completed_obligations,
                    previous_scene_content=previous_content,
                )
            except Exception:
                return None
            drafts.append(draft)
            previous_end = draft.ending_state
            previous_content = draft.content
            completed_obligations.extend(
                obligation
                for obligation in scene.contract_obligations
                if obligation.get("mode") in {"must_include", "must_end_with", "must_show_source"}
            )
        return drafts if len(drafts) == len(scenes) else None

    def refine_scene_sequence(
        self,
        *,
        contract: ChapterContract,
        scenes: list[Beat],
        drafts: list[SceneDraft],
        style_requirements: str,
    ) -> list[SceneDraft] | None:
        """Run one bounded craft pass across the whole chapter scene sequence."""
        ordered = sorted(scenes, key=lambda item: item.scene_index)
        if len(ordered) != len(drafts) or not ordered:
            return None
        sources = [
            {
                "scene_index": scene.scene_index,
                "title": scene.title,
                "purpose": scene.purpose or scene.goal,
                "target_length": scene.target_length,
                "contract_obligations": [
                    {
                        "mode": str(item.get("mode", "")),
                        "requirement": str(item.get("requirement", "")).strip(),
                    }
                    for item in scene.contract_obligations
                    if str(item.get("requirement", "")).strip()
                ],
                "content": draft.content,
            }
            for scene, draft in zip(ordered, drafts, strict=True)
        ]
        markers = "\n".join(f"<<<SCENE_{scene.scene_index}>>>" for scene in ordered)
        target_total = sum(max(1, scene.target_length) for scene in ordered)
        system = (
            "你是小说终审编辑。对完整章节做一次实质性的文稿提升，但保持场景数量、事件顺序和"
            "所有合同事实不变。只输出指定场景标记和正文，不输出 JSON、Markdown 或解释。"
            "动笔前在内部比较原稿与两个可行的改写方向，再逐段保留更强的版本；不要输出比较过程。"
            "改写必须在情节推进、人物可信度、连续性、场景质感和语言质感中至少提升三项，且任何一项"
            "都不得因润色而退步。每场都要有一次由可见动作造成的局势变化；关键对话必须改变下一步"
            "动作、距离或代价，不能只是交换已知信息。把最多的篇幅留给人物作出不可逆动作的瞬间，"
            "压缩进入场景前的说明和合同事项完成后的复述。"
            "把合同事项编织成因果升级，而不是依次复述清单：前一场留下的动作、物件或误判必须在下一场"
            "改变阻力与选择。逐场删去解释性复述和重复意象，让每场承担不同的推进功能；强化人物主动性、"
            "不可逆动作及其对身体、关系或职业处境的立即影响。选一至两个具体意象随冲突改变含义，"
            "用能参与冲突的物件、声音、空间距离和潜台词替代抽象心理总结；保留不确定性，不替人物下"
            "道德结论。调整句长与段落节奏，删掉可互换的天气和身体反应，避免规程、编号和读数堆砌。"
            "相邻场景必须从上一场最后的动作或物件位置继续，姓名、称谓、时间、"
            "地点和物件不能漂移。不得增加合同之外的新人物、组织、背景事实、转折或结果。"
            "原稿若已擅自补入合同和场景资料未提供的地址、编号、精确数值、亲属经历、医疗情况、"
            "监视史或技术规则，应删除或改为不新增设定的当下动作，不能因原稿已经写出就继续保留。"
            "每条 must_include 的命名人物、关键物件、动作、目的地和记录载体必须保留并明确发生；"
            "must_exclude 绝不能发生；must_end_with 必须仍在最后一场最后一段形成可见结果，但要融入"
            "人物此刻的动作或感官变化，不要逐字抄成任务句。"
        )
        user = (
            "scene_sequence_refine\n"
            f"CHAPTER_CONTRACT\n{contract.model_dump_json()}\n"
            f"STYLE_REQUIREMENTS\n{style_requirements[:800]}\n"
            f"ORIGINAL_SCENES\n{json.dumps(sources, ensure_ascii=False, default=str)}\n"
            "OUTPUT_FORMAT\n"
            f"全章正文合计约 {target_total} 个中文字符；深化场景而不是缩写原稿。\n"
            "每个标记单独占一行、按顺序且只出现一次；不要输出修改说明：\n"
            f"{markers}"
        )
        raw = self._chat(system, user, temperature=0.55)
        contents = self._parse_scene_sequence(raw, ordered)
        if contents is None or not self._obligation_anchors_preserved(ordered, contents):
            return None
        return [
            SceneDraft(
                content=content,
                ending_state=draft.ending_state,
            )
            for draft, content in zip(drafts, contents, strict=True)
        ]

    def select_scene_sequence_candidate(
        self,
        *,
        contract: ChapterContract,
        scenes: list[Beat],
        candidates: dict[str, list[SceneDraft]],
        style_requirements: str,
    ) -> SceneCandidateSelection | None:
        """Blind-select one complete prose sequence from two hard-anchored candidates."""
        if len(candidates) < 2:
            return None
        ordered_ids = sorted(candidates)
        ordered_scenes = sorted(scenes, key=lambda item: item.scene_index)
        scene_indexes = [scene.scene_index for scene in ordered_scenes]
        target_total = sum(max(1, scene.target_length) for scene in ordered_scenes)
        aliases = {
            f"candidate_{index}": candidate_id
            for index, candidate_id in enumerate(ordered_ids, start=1)
        }
        payload: dict[str, dict[str, object]] = {}
        for alias, candidate_id in aliases.items():
            drafts = candidates[candidate_id]
            if len(drafts) != len(scene_indexes):
                return None
            content = "\n\n***\n\n".join(draft.content.strip() for draft in drafts)
            payload[alias] = {
                "characters": len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", content)),
                "content": content,
            }
        system = (
            "你是无来源偏好的小说终稿选择器。候选编号是内容哈希，顺序随机；不得猜测哪个是初稿或"
            "改写稿。先逐条检查合同，再按情节推进、人物可信度、连续性、场景质感和语言质感各自独立"
            "评分。优先选择因果更紧、主角行动归属更清楚、少重复、少无来源背景、结尾代价更可见的版本。"
            "明显低于目标字符数的摘要稿要扣分，但不要因为篇幅更长、排在前面或细节数字更多而加分。"
            "硬约束失败的候选不得入选。"
            "只输出符合给定 schema 的 JSON。"
        )
        user = (
            "scene_sequence_selection\n"
            f"CHAPTER_CONTRACT\n{contract.model_dump_json()}\n"
            f"STYLE_REQUIREMENTS\n{style_requirements[:800]}\n"
            f"TARGET_CHARACTERS\n{target_total}\n"
            f"CANDIDATES\n{json.dumps(payload, ensure_ascii=False)}\n"
            "Return selected_id as candidate_1 or candidate_2, a concise reason, "
            "candidate_1_score, and candidate_2_score."
        )
        try:
            selection = self._chat_model(
                system,
                user,
                _SequenceSelectionDecision,
                temperature=0.1,
                max_tokens=500,
            )
        except Exception:
            return None
        selected_id = aliases.get(selection.selected_id, selection.selected_id)
        normalized_scores = {
            aliases["candidate_1"]: selection.candidate_1_score,
            aliases["candidate_2"]: selection.candidate_2_score,
        }
        if selected_id not in candidates:
            return None
        return SceneCandidateSelection(
            scene_index=min(scene_indexes, default=1),
            candidate_ids=ordered_ids,
            selected_id=selected_id,
            reason=selection.reason,
            scores=normalized_scores,
        )

    def finalize_scene_sequence(
        self,
        *,
        contract: ChapterContract,
        scenes: list[Beat],
        drafts: list[SceneDraft],
        style_requirements: str,
    ) -> list[SceneDraft] | None:
        """Run one bounded continuity-and-agency edit before the final review."""
        ordered = sorted(scenes, key=lambda item: item.scene_index)
        if len(ordered) != len(drafts) or not ordered:
            return None
        sources = [
            {
                "scene_index": scene.scene_index,
                "target_length": scene.target_length,
                "contract_obligations": [
                    {
                        "mode": str(item.get("mode", "")),
                        "requirement": str(item.get("requirement", "")).strip(),
                    }
                    for item in scene.contract_obligations
                    if str(item.get("requirement", "")).strip()
                ],
                "content": draft.content,
            }
            for scene, draft in zip(ordered, drafts, strict=True)
        ]
        markers = "\n".join(f"<<<SCENE_{scene.scene_index}>>>" for scene in ordered)
        target_total = sum(max(1, scene.target_length) for scene in ordered)
        maximum_length = max(target_total, round(target_total * 1.3))
        system = (
            "你是小说终稿编辑。只修正文稿中会削弱盲审质量的具体问题，不改故事事实、事件顺序、"
            "场景数量和结局。只输出指定场景标记及正文，不输出分析、JSON 或 Markdown。"
            "逐一核对场景接缝：后一场必须发生在前一场最后动作之后；同一句对话、同一问答、同一发现、"
            "同一次选择或同一感官反应不得在相邻场景重演。删去复述后，用动作造成的新阻力或立即后果"
            "补足篇幅。每个场景都必须改变下一场的处境，不能只把合同事项写完。"
            "主角必须亲自发起并完成不可逆动作。若 must_exclude 禁止配角替主角决定，配角只能陈述"
            "冲突、期限或代价，不得命令最终动作、伸手夺取关键物件、替主角操作，或先说出主角随后"
            "照做的唯一方案；主角的选择必须由其自己的观察、停顿和动作清楚产生。"
            "优先保留原稿中具体、新鲜、能参与冲突且有资料来源的细节；删掉可互换的比喻、重复身体"
            "反应、规程说明和已经表达过的结论。原稿中凡是合同、场景义务和风格资料没有提供的专名、"
            "地址、编号、精确数字、亲属隐私、医疗情况、监视史、背景故事或技术规则，都要删除或改成"
            "不新增事实的当下动作；不能因原稿已经写出就继续保留。"
            "每条 must_include 和 must_end_with 的命名人物、物件、动作、目的地及记录载体仍须明确"
            "发生；must_exclude 绝不能发生。"
        )
        user = (
            "scene_sequence_finalize\n"
            f"CHAPTER_CONTRACT\n{contract.model_dump_json()}\n"
            f"STYLE_REQUIREMENTS\n{style_requirements[:800]}\n"
            f"DRAFT_SCENES\n{json.dumps(sources, ensure_ascii=False, default=str)}\n"
            "OUTPUT_FORMAT\n"
            f"全章正文合计须为 {target_total} 至 {maximum_length} 个中文字符。"
            "每个标记单独占一行、按顺序且只出现一次：\n"
            f"{markers}"
        )
        raw = self._chat(system, user, temperature=0.7)
        contents = self._parse_scene_sequence(raw, ordered)
        character_count = self._sequence_character_count(contents or [])
        if (
            contents is None
            or character_count < target_total
            or character_count > maximum_length
            or not self._obligation_anchors_preserved(ordered, contents)
        ):
            return None
        return [
            SceneDraft(content=content, ending_state=draft.ending_state)
            for draft, content in zip(drafts, contents, strict=True)
        ]

    def _expand_short_scene_sequence(
        self,
        *,
        contract: ChapterContract,
        scenes: list[Beat],
        contents: list[str],
        style_requirements: str,
        target_total: int,
        minimum_length: int,
    ) -> list[str] | None:
        """Deepen an under-length final pass once without inventing new facts."""
        packets = [
            {
                "scene_index": scene.scene_index,
                "target_length": scene.target_length,
                "contract_obligations": [
                    {
                        "mode": str(item.get("mode", "")),
                        "requirement": str(item.get("requirement", "")).strip(),
                    }
                    for item in scene.contract_obligations
                    if str(item.get("requirement", "")).strip()
                ],
                "content": content,
            }
            for scene, content in zip(scenes, contents, strict=True)
        ]
        markers = "\n".join(f"<<<SCENE_{scene.scene_index}>>>" for scene in scenes)
        system = (
            "你是小说终审编辑。当前章节事件正确但过度压缩；在不改变任何事实、人物、地点、物件、"
            "数值、事件顺序和结局的前提下，把已有场景扩展到目标长度。只输出指定标记和小说正文。"
            "扩写前在内部比较两种处理方案，只保留能同时增强因果推进、人物主动性和语言具体性的句段，"
            "不要输出分析过程。把新增篇幅集中在关键选择发生前后的动作链、对话造成的局势变化和"
            "不可逆代价，不要平均摊到环境与心理说明中。"
            "扩展必须来自已有动作的阻力与后果、人物克制的反应、空间调度、参与冲突的声音或物件，"
            "以及不直说结论的潜台词；不得新增专名、编号、背景故事、组织、线索、规则或结果，"
            "不得重复同一信息或堆砌天气描写。must_include 和 must_end_with 必须继续明确发生，"
            "must_exclude 绝不能发生。"
        )
        user = (
            "scene_sequence_expand\n"
            f"CHAPTER_CONTRACT\n{contract.model_dump_json()}\n"
            f"STYLE_REQUIREMENTS\n{style_requirements[:800]}\n"
            f"SHORT_SCENES\n{json.dumps(packets, ensure_ascii=False, default=str)}\n"
            "OUTPUT_FORMAT\n"
            f"全章正文合计约 {target_total} 个中文字符，且不得少于 {minimum_length} 个；"
            "每个标记单独占一行、按顺序且只出现一次：\n"
            f"{markers}"
        )
        raw = self._chat(system, user, temperature=0.5)
        expanded = self._parse_scene_sequence(raw, scenes)
        if (
            expanded is None
            or self._sequence_character_count(expanded) < minimum_length
            or not self._obligation_anchors_preserved(scenes, expanded)
        ):
            return None
        return expanded

    def expand_short_scene_sequence(
        self,
        *,
        contract: ChapterContract,
        scenes: list[Beat],
        drafts: list[SceneDraft],
        style_requirements: str,
    ) -> list[SceneDraft] | None:
        """Expand a short source sequence after an unsafe refinement was discarded."""
        ordered = sorted(scenes, key=lambda item: item.scene_index)
        if len(ordered) != len(drafts) or not ordered:
            return None
        contents = [draft.content for draft in drafts]
        target_total = sum(max(1, scene.target_length) for scene in ordered)
        minimum_length = max(1, target_total)
        if self._sequence_character_count(contents) >= minimum_length:
            return None
        expanded = self._expand_short_scene_sequence(
            contract=contract,
            scenes=ordered,
            contents=contents,
            style_requirements=style_requirements,
            target_total=target_total,
            minimum_length=minimum_length,
        )
        if expanded is None:
            return None
        return [
            SceneDraft(content=content, ending_state=draft.ending_state)
            for draft, content in zip(drafts, expanded, strict=True)
        ]

    @staticmethod
    def _sequence_character_count(contents: list[str]) -> int:
        return sum(
            len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", content))
            for content in contents
        )

    @classmethod
    def _parse_scene_sequence(cls, raw: str, scenes: list[Beat]) -> list[str] | None:
        text = cls._strip_fence(raw).strip()
        expected = [scene.scene_index for scene in scenes]
        marker = re.compile(r"(?m)^<<<SCENE_(\d+)>>>\s*$")
        matches = list(marker.finditer(text))
        if matches:
            indexes = [int(item.group(1)) for item in matches]
            if indexes != expected:
                return None
            contents = [
                text[item.end() : matches[position + 1].start() if position + 1 < len(matches) else None].strip()
                for position, item in enumerate(matches)
            ]
            return contents if all(contents) else None
        if len(scenes) == 1 and text and not text.startswith(("{", "[")):
            return [text]
        parts = [
            item.strip()
            for item in re.split(r"\n\s*\*{3}\s*\n", text)
            if item.strip()
        ]
        return parts if len(parts) == len(scenes) else None

    @classmethod
    def _obligation_anchors_preserved(
        cls,
        scenes: list[Beat],
        contents: list[str],
    ) -> bool:
        for scene, content in zip(scenes, contents, strict=True):
            normalized_content = re.sub(r"\W+", "", content, flags=re.UNICODE).lower()
            for obligation in scene.contract_obligations:
                if obligation.get("mode") not in {
                    "must_include",
                    "must_end_with",
                    "must_show_source",
                }:
                    continue
                requirement = str(obligation.get("requirement", "")).strip()
                normalized_requirement = re.sub(
                    r"\W+",
                    "",
                    requirement,
                    flags=re.UNICODE,
                ).lower()
                if not normalized_requirement or normalized_requirement in normalized_content:
                    continue
                chunks = re.findall(
                    r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_]{3,}",
                    requirement,
                )
                tokens: list[str] = []
                for chunk in chunks:
                    if re.fullmatch(r"[\u4e00-\u9fff]+", chunk):
                        tokens.extend(
                            character
                            for character in chunk
                            if character not in cls._ANCHOR_STOP_CHARACTERS
                        )
                    else:
                        tokens.append(chunk.lower())
                tokens = list(dict.fromkeys(tokens))
                hits = sum(token in normalized_content for token in tokens)
                if not tokens or hits / len(tokens) < 0.35:
                    return False
        return True

    def _scene_draft_or_prose(self, raw: str, scene: Beat) -> SceneDraft | None:
        """Preserve usable prose when a provider misses only the JSON envelope.

        Scene prose is the primary artifact. Re-asking a model to wrap valid
        prose in a large state schema costs a full extra request per scene and
        can introduce new facts. A conservative empty hand-off is safer than
        treating a planned state as a fact from the prose.
        """
        try:
            # Some providers emit valid JSON structure with typographic quotes
            # (``{“content”: “...”}``). Treat it as JSON, not novel prose;
            # otherwise a schema wrapper can leak into the chapter and poison
            # every later contract check.
            data = extract_json(self._normalize_json_quotes(raw))
        except Exception:
            recovered = self._recover_content_field(raw)
            if recovered:
                return SceneDraft(
                    content=recovered,
                    ending_state=self._conservative_scene_end_state(scene),
                )
            return self._fallback_scene_draft(self._strip_fence(raw), scene)
        if not isinstance(data, dict):
            return None
        content = str(data.get("content") or data.get("prose") or "").strip()
        if not content:
            recovered = self._recover_content_field(raw)
            if recovered:
                return SceneDraft(
                    content=recovered,
                    ending_state=self._conservative_scene_end_state(scene),
                )
            return None
        try:
            ending_state = SceneEndState.model_validate(data.get("ending_state") or {})
        except Exception:
            ending_state = self._conservative_scene_end_state(scene)
        return SceneDraft(content=content, ending_state=ending_state)

    @classmethod
    def _recover_content_field(cls, raw: str) -> str:
        """Recover prose when only a trailing structured hand-off is malformed."""
        text = cls._normalize_json_quotes(raw).strip()
        field = re.search(r'"(?:content|prose)"\s*:\s*"', text, re.IGNORECASE)
        if field is None:
            return ""
        tail = text[field.end() :]
        boundary = re.search(
            r'(?<!\\)"\s*,\s*"(?:ending_state|reason|source_content_digest|scene_index)"\s*:',
            tail,
            re.IGNORECASE | re.DOTALL,
        )
        if boundary is not None:
            value = tail[: boundary.start()]
        else:
            closing = re.search(r'(?<!\\)"\s*}\s*$', tail, re.DOTALL)
            value = tail[: closing.start()] if closing is not None else tail
        return value.replace("\\n", "\n").replace('\\"', '"').replace("\\\\", "\\").strip()

    @staticmethod
    def _normalize_json_quotes(raw: str) -> str:
        text = raw.strip()
        if not text.startswith("{"):
            return raw
        return text.translate(
            str.maketrans(
                {
                    "“": '"',
                    "”": '"',
                    "‘": "'",
                    "’": "'",
                }
            )
        )

    def _repair_scene_draft(self, raw: str, scene: Beat) -> SceneDraft:
        last_raw = raw
        last_error: Exception = ValueError("Scene response contains no usable prose.")
        for _ in range(self.structured_repair_attempts):
            last_raw = self._repair_structured_output(
                last_raw,
                SceneDraft,
                last_error,
                is_list=False,
            )
            draft = self._scene_draft_or_prose(last_raw, scene)
            if draft is not None:
                return draft
        raise last_error

    @staticmethod
    def _strip_fence(raw: str) -> str:
        text = raw.strip()
        if text.startswith("```") and text.endswith("```"):
            return "\n".join(text.splitlines()[1:-1]).strip()
        return text

    def _fallback_scene_draft(self, content: str, scene: Beat) -> SceneDraft | None:
        clean = content.strip()
        if not clean or clean.startswith("{") or clean.startswith("["):
            return None
        return SceneDraft(content=clean, ending_state=self._conservative_scene_end_state(scene))

    @staticmethod
    def _conservative_scene_end_state(scene: Beat) -> SceneEndState:
        return SceneEndState(characters_present=list(scene.participating_characters))

    def reconcile_scene_end_state(
        self,
        *,
        content: str,
        scene: Beat,
        previous_scene_end_state: SceneEndState | None,
    ) -> SceneEndState:
        """Re-extract the hand-off from final prose after any polishing pass.

        The first SceneDraft state describes pre-polish prose.  A polisher may
        change an action, object, or location, so the next scene must consume a
        state grounded in the final text instead of that stale draft metadata.
        """
        system = (
            "You extract a scene hand-off from final novel prose. Return only strict SceneEndState JSON. "
            "Record only facts explicit in the final prose; do not infer events or preserve facts that the "
            "prose removed. Keep uncertain fields empty."
        )
        user = (
            "scene_end_state_reconcile\n"
            f"scene={json.dumps(scene.model_dump(exclude={'content', 'end_state'}), ensure_ascii=False)}\n"
            "previous_scene_end_state="
            + json.dumps(
                previous_scene_end_state.model_dump() if previous_scene_end_state else {},
                ensure_ascii=False,
            )
            + f"\nfinal_content={content}\n只输出 SceneEndState JSON。"
        )
        return self._chat_model(system, user, SceneEndState)

    def write_chapter(
        self,
        chapter_index: int,
        outline: ChapterOutline,
        beats: list[Beat],
        assembled_context: str,
        style_guide: str = "",
        contract: ChapterContract | None = None,
    ) -> str:
        """综合大纲、节拍与上下文，撰写完整章节正文。"""
        system = self._build_writer_system_prompt(style_guide)
        user = (
            f"写第 {chapter_index} 章。\n"
            f"章节大纲: {json.dumps(outline.model_dump(), ensure_ascii=False)}\n"
            f"场景节拍: {json.dumps([beat.model_dump() for beat in beats], ensure_ascii=False)}\n"
            f"章节合同（硬约束，禁止忽略）: {json.dumps(contract.model_dump(), ensure_ascii=False) if contract else '未提供'}\n"
            f"上下文: {assembled_context}\n"
            "输出要求：\n"
            "- 只输出小说正文，不要解释创作思路。\n"
            "- 正文应包含完整场景，不要写成提纲或摘要。\n"
            "- 优先写出人物在压力中的具体反应，而不是直接评价人物。\n"
            "- 严格控制句式节奏：短句写动作和紧张，中句写描写和过渡，长句写心理和反思。\n"
        )
        return self._chat(system, user).strip()

    def _build_writer_system_prompt(self, style_guide: str) -> str:
        """构建包含具体写作技术锚点的系统提示词。

        相比通用"写作要求"，这里给出可执行的句式、节奏和结构指引。
        """
        return (
            "你是成熟的长篇小说作家，负责写可直接发布的章节正文。\n\n"
            "## 场景结构（3-5 段一个场景）\n"
            "每个场景按四步推进：\n"
            "1. 状态建立 — 用 2-3 句交代环境、人物位置和当前情绪\n"
            "2. 阻力出现 — 一个外部事件或内部冲突打破平衡\n"
            "3. 角色选择 — 角色必须在两个坏选项之间做出决定，选择伴随可见代价\n"
            "4. 代价显现 — 选择的后果立即以感官细节（疼痛、温度变化、声音变化）呈现\n\n"
            "## 句式节奏（主动交替）\n"
            "- 短句（≤15 字）：用于动作、转折、紧张时刻。每段至少 1 句\n"
            "- 中句（15-35 字）：用于场景描写、人物过渡、信息交代\n"
            "- 长句（35-50 字）：用于内心矛盾、回忆、环境氛围渲染。每段不超过 2 句\n"
            "- 连续 3 句同为短句时，第 4 句必须是中句或长句以打破单调\n\n"
            "## 对话准则\n"
            "- 每段对话不超过 3 轮不被打断——插入一个微动作（如抿嘴、移开视线、拨弄手指）"
            "或环境细节（如窗外车灯闪过）\n"
            "- 对话要有潜台词：角色嘴上说的和心里想的不一致时，用一个身体语言暴露真实想法\n"
            "- 不同角色的说话节奏应有区分：性急者多用短句和打断，沉稳者用完整句子和停顿\n\n"
            "## 描写密度\n"
            "- 每个场景至少包含一种感官细节（温度、气味、声音、触感）——不只靠视觉\n"
            "- 情感不直接命名（不说'他很愤怒'），而是通过身体反应展现"
            "（'他的指节在桌面压出白印'）\n\n"
            "## 章节结尾\n"
            "必须包含以下三者之一，不能以单纯的总结结束：\n"
            "1. 一个未回答的问题 — 角色面临新的未知\n"
            "2. 一个视觉意象 — 一个有象征意味的画面留在读者脑中\n"
            "3. 一个角色微表情变化 — 暗示内心发生了不可逆的改变\n\n"
            f"## 文风指南\n"
            f"{style_guide or '清晰克制，有临场感，动作和心理交织，长篇连载节奏。避免口号和空泛热血。'}\n"
        )
