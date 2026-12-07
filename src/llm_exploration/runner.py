from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from llm_exploration.backend import OpenAICompatibleBackend
from llm_exploration.paprika import (
    PaprikaGameConfig,
    Scenario,
)

from llm_exploration.judging import (
    evaluate_strict_guess,
    recover_binary_answer,
)


Message = dict[str, str]


@dataclass
class EpisodeResult:
    game: str
    split: str
    scenario_index: int

    agent_game_scenario: str
    env_game_scenario: str

    goal_reached: bool
    judge_label: bool
    success: bool

    num_turns: int
    max_turns: int

    conversation: list[Message]
    env_conversation: list[Message]
    judge_conversation: list[Message] | None

    strict_turns: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:

        data = asdict(self)

        # Preserve the original legacy JSON structure.
        if self.strict_turns is None:
            data.pop("strict_turns", None)

        return data

class GuessingGameRunner:
    def __init__(
        self,
        *,
        agent: OpenAICompatibleBackend,
        environment: OpenAICompatibleBackend,
        judge: OpenAICompatibleBackend,
        agent_temperature: float = 0.7,
        agent_top_p: float = 1.0,
        agent_max_tokens: int = 128,
        environment_temperature: float = 0.0,
        environment_top_p: float = 1.0,
        environment_max_tokens: int = 1024,
        judge_temperature: float = 0.0,
        judge_top_p: float = 1.0,
        judge_max_tokens: int = 128,
        max_environment_attempts: int = 5,
        use_judge: bool = True,
        judging_mode: str = "legacy",
    ) -> None:
        self.agent = agent
        self.environment = environment
        self.judge = judge

        self.agent_temperature = agent_temperature
        self.agent_top_p = agent_top_p
        self.agent_max_tokens = agent_max_tokens

        self.environment_temperature = environment_temperature
        self.environment_top_p = environment_top_p
        self.environment_max_tokens = environment_max_tokens

        self.judge_temperature = judge_temperature
        self.judge_top_p = judge_top_p
        self.judge_max_tokens = judge_max_tokens

        self.max_environment_attempts = max_environment_attempts

        self.use_judge = use_judge
        self.judging_mode = judging_mode

        if judging_mode not in ("legacy", "strict"):

            raise ValueError(
                f"Unsupported judging mode: {judging_mode}"
            )

        if use_judge and judge is None:

            raise ValueError(
                "judge must be provided when use_judge=True"
            )

        if judging_mode == "strict":

            if not use_judge or judge is None:

                raise ValueError(
                    "Strict judging requires an enabled judge"
                )

    @staticmethod
    def _extract_twenty_questions_environment_response(
        response: str,
    ) -> str:
        normalized = response.strip().lower()

        if normalized in {"yes", "yes."}:
            return "Yes"

        if normalized in {"no", "no."}:
            return "No"

        if normalized in {
            "goal reached",
            "goal reached.",
        }:
            return "Goal reached"

        raise ValueError(
            "Twenty Questions environment response "
            f"is not valid: {response!r}"
        )

    def _generate_environment_response(
        self,
        game_config: PaprikaGameConfig,
        messages: list[Message],
    ) -> tuple[str, str]:
        if game_config.name != "twenty_questions":
            raw = self.environment.generate(
                messages,
                temperature=self.environment_temperature,
                top_p=self.environment_top_p,
                max_tokens=self.environment_max_tokens,
            )

            return raw, raw

        last_raw_response = ""

        for _ in range(self.max_environment_attempts):
            last_raw_response = self.environment.generate(
                messages,
                temperature=self.environment_temperature,
                top_p=self.environment_top_p,
                max_tokens=self.environment_max_tokens,
            )

            try:
                extracted = (
                    self
                    ._extract_twenty_questions_environment_response(
                        last_raw_response
                    )
                )

                return last_raw_response, extracted

            except ValueError:
                continue

        default_response = (
            game_config.environment_default_response
        )

        if default_response is None:
            raise RuntimeError(
                "Environment produced no valid response "
                "and the game has no default response."
            )

        return last_raw_response, default_response

    @staticmethod
    def _judge_user_message(
        game_config: PaprikaGameConfig,
        scenario: Scenario,
        agent_response: str,
    ) -> str:
        suffix = game_config.judge_suffix(scenario)

        return (
            "The conversation begins here: \n\n"
            f"Agent: {agent_response}\n\n"
            " (End of Agent Turn)\n\n"
            f"{suffix}"
        )

    def _run_judge(
        self,
        game_config: PaprikaGameConfig,
        scenario: Scenario,
        agent_response: str,
    ) -> tuple[bool, list[Message] | None]:
        system_prompt = game_config.judge_prompt(
            scenario
        )

        if system_prompt is None:
            return True, None

        messages: list[Message] = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": self._judge_user_message(
                    game_config,
                    scenario,
                    agent_response,
                ),
            },
        ]

        response = self.judge.generate(
            messages,
            temperature=self.judge_temperature,
            top_p=self.judge_top_p,
            max_tokens=self.judge_max_tokens,
        ).strip()

        messages.append(
            {
                "role": "assistant",
                "content": response,
            }
        )

        return response == "<VALID>", messages

    def _resolve_strict_turn(
        self,
        scenario: Scenario,
        agent_response: str,
        raw_environment_response: str,
        extracted_environment_response: str,
        turn_number: int,
    ) -> tuple[str, bool, list[Message], dict[str, Any]]:

        strict_valid, judge_messages = evaluate_strict_guess(
            self.judge,
            scenario,
            agent_response,
        )

        environment_goal = (
            "goal reached"
            in extracted_environment_response.lower()
        )

        recovery_used = False
        recovery_attempts = []

        delivered_response = extracted_environment_response

        if strict_valid:

            delivered_response = "Goal reached"

        elif environment_goal:

            recovery_used = True

            (
                delivered_response,
                recovery_attempts,
            ) = recover_binary_answer(
                self.environment,
                scenario,
                agent_response,
            )

        turn_record = {
            "turn": turn_number,

            "question": agent_response,

            "raw_environment_response": (
                raw_environment_response
            ),

            "original_environment_response": (
                extracted_environment_response
            ),

            "environment_goal": environment_goal,

            "strict_valid": strict_valid,

            "goal_disagreement": (
                environment_goal != strict_valid
            ),

            "environment_no_but_strict_valid": (
                extracted_environment_response.strip().lower()
                == "no"
                and strict_valid
            ),

            "recovery_used": recovery_used,

            "recovery_attempts": recovery_attempts,

            "delivered_response": delivered_response,

            "strict_judge_conversation": judge_messages,
        }

        return (
            delivered_response,
            strict_valid,
            judge_messages,
            turn_record,
        )

    def run(
        self,
        *,
        game_config: PaprikaGameConfig,
        scenario: Scenario,
        split: str,
        scenario_index: int,
    ) -> EpisodeResult:

        strict_mode = self.judging_mode == "strict"

        if strict_mode and game_config.name != "twenty_questions":

            raise ValueError(
                "Strict judging currently supports "
                "Twenty Questions only"
            )

        agent_messages: list[Message] = [
            {
                "role": "user",
                "content": game_config.agent_prompt(
                    scenario
                ),
            }
        ]

        environment_messages: list[Message] = [
            {
                "role": "system",
                "content": game_config.environment_prompt(
                    scenario
                ),
            }
        ]

        goal_reached = False

        judge_label = False if strict_mode else True

        final_judge_messages = None

        strict_turns = [] if strict_mode else None

        turn = 0

        while (
            turn < game_config.max_turns
            and not goal_reached
        ):

            agent_response = self.agent.generate(
                agent_messages,
                temperature=self.agent_temperature,
                top_p=self.agent_top_p,
                max_tokens=self.agent_max_tokens,
            )

            agent_messages.append(
                {
                    "role": "assistant",
                    "content": agent_response,
                }
            )

            env_input = agent_response

            optional_message = (
                game_config.environment_optional_message(
                    scenario
                )
            )

            if optional_message:

                env_input += "\n" + optional_message

            environment_messages.append(
                {
                    "role": "user",
                    "content": env_input,
                }
            )

            (
                raw_environment_response,
                extracted_environment_response,
            ) = self._generate_environment_response(
                game_config,
                environment_messages,
            )

            turn += 1

            # -------------------------------------
            # Strict judging mode
            # -------------------------------------

            if strict_mode:

                (
                    delivered_response,
                    strict_valid,
                    judge_messages,
                    turn_record,
                ) = self._resolve_strict_turn(
                    scenario=scenario,
                    agent_response=agent_response,
                    raw_environment_response=(
                        raw_environment_response
                    ),
                    extracted_environment_response=(
                        extracted_environment_response
                    ),
                    turn_number=turn,
                )

                strict_turns.append(turn_record)

                # Keep the effective environment history
                # consistent with what the agent observes.
                environment_messages.append(
                    {
                        "role": "assistant",
                        "content": delivered_response,
                    }
                )

                agent_messages.append(
                    {
                        "role": "user",
                        "content": delivered_response,
                    }
                )

                goal_reached = strict_valid

                judge_label = strict_valid

                final_judge_messages = (
                    judge_messages or None
                )

                continue

            # -------------------------------------
            # Original PAPRIKA-compatible mode
            # -------------------------------------

            environment_messages.append(
                {
                    "role": "assistant",
                    "content": raw_environment_response,
                }
            )

            agent_messages.append(
                {
                    "role": "user",
                    "content": extracted_environment_response,
                }
            )

            env_says_goal_reached = (
                "goal reached"
                in extracted_environment_response.lower()
            )

            if self.use_judge:

                first_judge_label, _ = self._run_judge(
                    game_config,
                    scenario,
                    agent_response,
                )

            else:

                first_judge_label = False

            goal_reached = (
                env_says_goal_reached
                or first_judge_label
            )

            if goal_reached:

                if not self.use_judge:
                    break

                (
                    judge_label,
                    final_judge_messages,
                ) = self._run_judge(
                    game_config,
                    scenario,
                    agent_response,
                )

                break

        success = (
            goal_reached
            and judge_label
        )

        return EpisodeResult(
            game=game_config.name,
            split=split,
            scenario_index=scenario_index,

            agent_game_scenario=scenario.agent,
            env_game_scenario=scenario.env,

            goal_reached=goal_reached,
            judge_label=judge_label,
            success=success,

            num_turns=turn,
            max_turns=game_config.max_turns,

            conversation=agent_messages,
            env_conversation=environment_messages,

            judge_conversation=final_judge_messages,

            strict_turns=strict_turns,
        )