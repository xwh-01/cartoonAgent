from __future__ import annotations

import json

from novelforge.agents.writer import WriterAgent
from novelforge.domain import Beat, ChapterContract, SceneDraft


class _RecordingLLM:
    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.systems: list[str] = []

    def chat_completion(self, messages, **kwargs) -> str:
        self.systems.append(messages[0]["content"])
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        if "scene_end_state_reconcile" in prompt:
            return json.dumps(
                {
                    "location_changes": {"林砚": "黑曜门内"},
                    "knowledge_gained": {"林砚": ["旧钟开启机关"]},
                    "ending_state": {"source": "final_prose"},
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "content": "林砚把月纹钥匙贴上黑曜门，旧钟在掌心发烫。",
                "ending_state": {"location_changes": {"林砚": "门外"}},
            },
            ensure_ascii=False,
        )


def _scene() -> Beat:
    return Beat(
        scene_index=1,
        title="开门",
        purpose="兑现承诺",
        goal="打开黑曜门",
        outcome="机关被启动",
        obstacle="钥匙会暴露秘密",
        participating_characters=["林砚"],
        character_goals={"林砚": "守住钥匙"},
    )


def test_writer_receives_traceable_scene_context_and_reconciles_final_prose() -> None:
    llm = _RecordingLLM()
    writer = WriterAgent(llm)
    scene = _scene()
    draft = writer.write_scene(
        story_premise="守门人必须保护钥匙。",
        contract=ChapterContract(chapter_index=30),
        scene=scene,
        previous_scene_end_state=None,
        character_states={},
        style_requirements="克制",
        forbidden_actions=[],
        scene_context="[待处理伏笔 | 来源: 第1章正式正文 | 入选原因: 避免提前泄露]\n月纹钥匙对应黑曜门机关。",
        scene_obligations=[
            {
                "id": "ending",
                "constraint_type": "ending_hook",
                "requirement": "林砚的手停在门锁上",
                "mode": "must_end_with",
            }
        ],
        previous_scene_obligations=[
            {
                "id": "recording",
                "constraint_type": "must_happen",
                "requirement": "林砚已经拿到钥匙",
                "mode": "must_include",
            }
        ],
    )
    end_state = writer.reconcile_scene_end_state(
        content="林砚带着旧钟走进黑曜门内。",
        scene=scene,
        previous_scene_end_state=draft.ending_state,
    )

    assert "SCENE_CANONICAL_CONTEXT" in llm.prompts[0]
    assert "月纹钥匙对应黑曜门机关" in llm.prompts[0]
    assert "来源: 第1章正式正文" in llm.prompts[0]
    assert "SCENE_CONTRACT_OBLIGATIONS" in llm.prompts[0]
    assert "林砚的手停在门锁上" in llm.prompts[0]
    assert "CONTRACT_EXECUTION_CHECKLIST" in llm.systems[0]
    assert "林砚的手停在门锁上" in llm.systems[0]
    assert "PREVIOUS_SCENE_OBLIGATIONS" in llm.prompts[0]
    assert "林砚已经拿到钥匙" in llm.prompts[0]
    assert "final_content=林砚带着旧钟走进黑曜门内。" in llm.prompts[1]
    assert end_state.location_changes["林砚"] == "黑曜门内"
    assert end_state.ending_state["source"] == "final_prose"


def test_writer_recovers_typographic_json_quotes_without_a_repair_call() -> None:
    class CurlyQuoteLLM:
        def chat_completion(self, _messages, **_kwargs) -> str:
            return '{“content”: “林砚停在门锁前。”, “ending_state”: {}}'

    draft = WriterAgent(CurlyQuoteLLM()).write_scene(
        story_premise="测试",
        contract=ChapterContract(chapter_index=1),
        scene=_scene(),
        previous_scene_end_state=None,
        character_states={},
        style_requirements="",
        forbidden_actions=[],
    )

    assert draft.content == "林砚停在门锁前。"


def test_writer_recovers_prose_when_only_the_trailing_state_json_is_malformed() -> None:
    class MalformedStateLLM:
        def chat_completion(self, _messages, **_kwargs) -> str:
            return '{"content":"林砚把证词递到监察登记窗口。","ending_state":{"decisions":{},}}'

    draft = WriterAgent(MalformedStateLLM()).write_scene(
        story_premise="测试",
        contract=ChapterContract(chapter_index=1),
        scene=_scene(),
        previous_scene_end_state=None,
        character_states={},
        style_requirements="",
        forbidden_actions=[],
    )

    assert draft.content == "林砚把证词递到监察登记窗口。"
    assert draft.ending_state.characters_present == ["林砚"]


def test_writer_promotes_negative_parts_of_required_events_to_hard_conditions() -> None:
    llm = _RecordingLLM()
    WriterAgent(llm).write_scene(
        story_premise="测试",
        contract=ChapterContract(chapter_index=1, must_happen=["林砚拿住证词，没有塞进口袋"]),
        scene=_scene(),
        previous_scene_end_state=None,
        character_states={},
        style_requirements="",
        forbidden_actions=[],
    )

    assert "NEGATIVE_CONDITIONS" in llm.systems[0]
    assert "没有塞进口袋" in llm.systems[0]


def test_writer_drafts_a_cohesive_scene_sequence_in_one_call() -> None:
    class SequenceLLM:
        def __init__(self) -> None:
            self.calls = 0
            self.prompt = ""

        def chat_completion(self, messages, **_kwargs) -> str:
            self.calls += 1
            self.prompt = messages[-1]["content"]
            return (
                "<<<SCENE_1>>>\n林砚找到原始证词，雨声压住他的呼吸。\n"
                "<<<SCENE_2>>>\n他承接刚才的动作，亲手把原始证词递交给监察登记窗口。"
            )

    llm = SequenceLLM()
    first = _scene()
    first.target_length = 20
    first.contract_obligations = [
        {
            "id": "find",
            "mode": "must_include",
            "requirement": "林砚找到原始证词",
        }
    ]
    second = _scene().model_copy(
        update={
            "scene_index": 2,
            "target_length": 30,
            "title": "递交",
            "contract_obligations": [
                {
                    "id": "submit",
                    "mode": "must_include",
                    "requirement": "林砚亲手把原始证词递交给监察登记窗口",
                }
            ],
        }
    )

    drafts = WriterAgent(llm).write_scene_sequence(
        story_premise="真相需要付出代价。",
        contract=ChapterContract(chapter_index=1),
        scenes=[first, second],
        character_states={1: {}, 2: {}},
        style_requirements="克制",
    )

    assert llm.calls == 1
    assert drafts is not None
    assert [item.content for item in drafts] == [
        "林砚找到原始证词，雨声压住他的呼吸。",
        "他承接刚才的动作，亲手把原始证词递交给监察登记窗口。",
    ]
    assert "林砚亲手把原始证词递交给监察登记窗口" in llm.prompt
    assert "CHAPTER_CONTRACT" in llm.prompt


def test_writer_rejects_an_incomplete_scene_sequence_without_repair_calls() -> None:
    class IncompleteSequenceLLM:
        def __init__(self) -> None:
            self.calls = 0

        def chat_completion(self, _messages, **_kwargs) -> str:
            self.calls += 1
            return "<<<SCENE_1>>>\n只有第一场"

    llm = IncompleteSequenceLLM()
    second = _scene().model_copy(update={"scene_index": 2})

    drafts = WriterAgent(llm).write_scene_sequence(
        story_premise="测试",
        contract=ChapterContract(chapter_index=1),
        scenes=[_scene(), second],
        character_states={1: {}, 2: {}},
        style_requirements="",
    )

    assert drafts is None
    assert llm.calls == 1


def test_writer_preserves_a_substantial_sequence_prefix_and_continues_it() -> None:
    prefix = (
        "林砚在雨声里找到原始证词，纸页被风吹得贴在石阶上。"
        "他把证词压进掌心，确认署名与日期都还清楚，才转身走向监察登记窗口。"
        "雨水顺着他的袖口往下淌，窗口里的灯仍亮着。"
        "他没有立刻迈步，先把被雨浸软的封口压平，听见走廊尽头有人推开铁门。"
        "证词边缘擦过掌纹，留下一道发白的湿痕，他把它护在外套下面。"
    )

    class PrefixLLM:
        def __init__(self) -> None:
            self.calls = 0
            self.continuation_prompt = ""

        def chat_completion(self, messages, **_kwargs) -> str:
            self.calls += 1
            prompt = messages[-1]["content"]
            if prompt.startswith("scene_sequence_draft"):
                return f"<<<SCENE_1>>>\n{prefix}"
            self.continuation_prompt = prompt
            return '{"content":"林砚承接掌心的湿纸，亲手把原始证词递交给监察登记窗口。"}'

    llm = PrefixLLM()
    first = _scene().model_copy(update={"target_length": 200})
    first.contract_obligations = [
        {"id": "find", "mode": "must_include", "requirement": "林砚找到原始证词"}
    ]
    second = _scene().model_copy(
        update={
            "scene_index": 2,
            "target_length": 200,
            "title": "递交",
            "contract_obligations": [
                {
                    "id": "submit",
                    "mode": "must_include",
                    "requirement": "林砚亲手把原始证词递交给监察登记窗口",
                }
            ],
        }
    )

    drafts = WriterAgent(llm).write_scene_sequence(
        story_premise="真相需要付出代价。",
        contract=ChapterContract(chapter_index=1),
        scenes=[first, second],
        character_states={1: {}, 2: {}},
        style_requirements="克制",
    )

    assert drafts is not None
    assert [draft.content for draft in drafts] == [
        prefix,
        "林砚承接掌心的湿纸，亲手把原始证词递交给监察登记窗口。",
    ]
    assert llm.calls == 2
    assert "PREVIOUS_SCENE_PROSE_TAIL" in llm.continuation_prompt
    assert prefix in llm.continuation_prompt


def test_writer_refines_all_scenes_while_preserving_contract_anchors() -> None:
    class RefineLLM:
        def chat_completion(self, _messages, **_kwargs) -> str:
            return (
                "<<<SCENE_1>>>\n雨声里，林砚找到原始证词，纸边在指腹发潮。\n"
                "<<<SCENE_2>>>\n林砚亲手把原始证词递交给监察登记窗口，回执割进掌心。"
            )

    first = _scene()
    first.contract_obligations = [
        {"mode": "must_include", "requirement": "林砚找到原始证词"}
    ]
    second = _scene().model_copy(
        update={
            "scene_index": 2,
            "contract_obligations": [
                {
                    "mode": "must_include",
                    "requirement": "林砚亲手把原始证词递交给监察登记窗口",
                }
            ],
        }
    )
    source = [
        SceneDraft(content="林砚找到原始证词。"),
        SceneDraft(content="林砚递交证词。"),
    ]

    refined = WriterAgent(RefineLLM()).refine_scene_sequence(
        contract=ChapterContract(chapter_index=1),
        scenes=[first, second],
        drafts=source,
        style_requirements="克制",
    )

    assert refined is not None
    assert "回执割进掌心" in refined[1].content


def test_writer_finalizes_sequence_with_preserved_anchors_and_length() -> None:
    class FinalizeLLM:
        def chat_completion(self, messages, **_kwargs) -> str:
            assert messages[-1]["content"].startswith("scene_sequence_finalize")
            padding = "他没有重复刚才的问答，只让回执割进掌心，随后向前走了一步。" * 4
            return (
                f"<<<SCENE_1>>>\n林砚找到原始证词。{padding}\n"
                f"<<<SCENE_2>>>\n林砚亲手把原始证词递交给监察登记窗口。{padding}"
            )

    first = _scene().model_copy(update={"target_length": 100})
    second = _scene().model_copy(
        update={
            "scene_index": 2,
            "target_length": 100,
            "contract_obligations": [
                {
                    "id": "submit",
                    "mode": "must_include",
                    "requirement": "林砚亲手把原始证词递交给监察登记窗口",
                }
            ],
        }
    )
    finalized = WriterAgent(FinalizeLLM()).finalize_scene_sequence(
        contract=ChapterContract(chapter_index=1),
        scenes=[first, second],
        drafts=[SceneDraft(content="旧场景一"), SceneDraft(content="旧场景二")],
        style_requirements="克制",
    )

    assert finalized is not None
    assert "亲手把原始证词递交给监察登记窗口" in finalized[1].content


def test_writer_rejects_an_oversized_finalization() -> None:
    class OversizedFinalizeLLM:
        def chat_completion(self, _messages, **_kwargs) -> str:
            padding = "多余的背景说明和重复动作没有推进场景。" * 30
            return f"<<<SCENE_1>>>\n林砚亲手递交原始证词。{padding}"

    scene = _scene().model_copy(
        update={
            "target_length": 100,
            "contract_obligations": [
                {
                    "mode": "must_include",
                    "requirement": "林砚亲手递交原始证词",
                }
            ],
        }
    )

    finalized = WriterAgent(OversizedFinalizeLLM()).finalize_scene_sequence(
        contract=ChapterContract(chapter_index=1),
        scenes=[scene],
        drafts=[SceneDraft(content="林砚亲手递交原始证词。")],
        style_requirements="克制",
    )

    assert finalized is None


def test_writer_blind_selects_a_complete_sequence_with_auditable_scores() -> None:
    class SelectorLLM:
        def chat_completion(self, messages, **_kwargs) -> str:
            prompt = messages[-1]["content"]
            assert prompt.startswith("scene_sequence_selection")
            return json.dumps(
                {
                    "selected_id": "candidate_2",
                    "reason": "动作产生的后果更具体，重复更少。",
                    "candidate_1_score": 7.8,
                    "candidate_2_score": 8.8,
                },
                ensure_ascii=False,
            )

    selection = WriterAgent(SelectorLLM()).select_scene_sequence_candidate(
        contract=ChapterContract(chapter_index=1),
        scenes=[_scene()],
        candidates={
            "sequence-a": [SceneDraft(content="他解释了自己的选择。")],
            "sequence-b": [SceneDraft(content="回执割进掌心，他仍没有收手。")],
        },
        style_requirements="克制",
    )

    assert selection is not None
    assert selection.selected_id == "sequence-b"
    assert selection.scores["sequence-b"] == 8.8


def test_writer_leaves_under_length_refinement_for_bounded_finalization() -> None:
    class RefineLLM:
        def __init__(self) -> None:
            self.calls = 0

        def chat_completion(self, messages, **_kwargs) -> str:
            self.calls += 1
            return (
                "<<<SCENE_1>>>\n林砚找到原始证词。\n"
                "<<<SCENE_2>>>\n林砚亲手把原始证词递交给监察登记窗口。"
            )

    first = _scene()
    first.target_length = 40
    first.contract_obligations = [
        {"mode": "must_include", "requirement": "林砚找到原始证词"}
    ]
    second = _scene().model_copy(
        update={
            "scene_index": 2,
            "target_length": 50,
            "contract_obligations": [
                {
                    "mode": "must_include",
                    "requirement": "林砚亲手把原始证词递交给监察登记窗口",
                }
            ],
        }
    )
    llm = RefineLLM()

    refined = WriterAgent(llm).refine_scene_sequence(
        contract=ChapterContract(chapter_index=1),
        scenes=[first, second],
        drafts=[
            SceneDraft(content="林砚找到原始证词。"),
            SceneDraft(content="林砚递交证词。"),
        ],
        style_requirements="克制",
    )

    assert refined is not None
    assert llm.calls == 1
    assert refined[1].content.endswith("监察登记窗口。")


def test_writer_can_expand_a_short_source_after_refinement_fallback() -> None:
    class ExpandLLM:
        def chat_completion(self, messages, **_kwargs) -> str:
            assert messages[-1]["content"].startswith("scene_sequence_expand")
            return (
                "<<<SCENE_1>>>\n"
                "林砚找到原始证词。雨水沿着档案袋边缘滴落，他把父亲的签名压在掌下，"
                "听着走廊里的脚步越来越近，仍没有把纸页塞回去。"
                "日光灯闪了一次，他把证词继续留在桌面。\n"
                "<<<SCENE_2>>>\n"
                "林砚亲手把原始证词递交给监察登记窗口。登记员落笔时，回执的纸边割进掌心，"
                "他站在原处，看着封存门一寸一寸落锁。"
                "登记员收起笔，他仍没有后退。"
            )

    first = _scene()
    first.target_length = 40
    first.contract_obligations = [
        {"mode": "must_include", "requirement": "林砚找到原始证词"}
    ]
    second = _scene().model_copy(
        update={
            "scene_index": 2,
            "target_length": 50,
            "contract_obligations": [
                {
                    "mode": "must_include",
                    "requirement": "林砚亲手把原始证词递交给监察登记窗口",
                }
            ],
        }
    )

    expanded = WriterAgent(ExpandLLM()).expand_short_scene_sequence(
        contract=ChapterContract(chapter_index=1),
        scenes=[first, second],
        drafts=[
            SceneDraft(content="林砚找到原始证词。"),
            SceneDraft(content="林砚递交证词。"),
        ],
        style_requirements="克制",
    )

    assert expanded is not None
    assert "封存门一寸一寸落锁" in expanded[1].content


def test_writer_discards_a_refinement_that_drops_contract_anchors() -> None:
    class AnchorDroppingLLM:
        def chat_completion(self, _messages, **_kwargs) -> str:
            return "<<<SCENE_1>>>\n他想了很久，却什么也没有做。"

    scene = _scene()
    scene.contract_obligations = [
        {
            "mode": "must_include",
            "requirement": "林砚亲手把原始证词递交给监察登记窗口",
        }
    ]

    refined = WriterAgent(AnchorDroppingLLM()).refine_scene_sequence(
        contract=ChapterContract(chapter_index=1),
        scenes=[scene],
        drafts=[SceneDraft(content="林砚亲手递交原始证词。")],
        style_requirements="",
    )

    assert refined is None
