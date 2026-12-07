from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import dspy
from dotenv import load_dotenv

from llm_exploration.cli import build_backend
from llm_exploration.paprika import PaprikaGameConfig, Scenario, load_game_config
from llm_exploration.runner import GuessingGameRunner

from dataclasses import asdict

from llm_exploration.backend import OpenAICompatibleBackend

from llm_exploration.judging import (
    STRICT_JUDGE_PROMPT,
    BINARY_RECOVERY_PROMPT,
)


class AskQuestion(dspy.Signature):
    """Choose the next question in a multi-turn guessing game. Produce one question and then wait for a reply."""

    game_rules: str = dspy.InputField(desc="Fixed original game rules and interaction protocol")
    history: str = dspy.InputField(desc="Previous questions and environment replies, in order")
    question: str = dspy.OutputField(desc="Exactly one legal question, with no simulated answer")


class DspyAgentBackend:
    """Adapt a DSPy predictor to the existing runner's agent.generate interface."""

    def __init__(self, predictor: dspy.Predict, rules: str) -> None:
        self.predictor = predictor
        self.rules = rules

    def generate(self, messages, *, temperature, top_p, max_tokens) -> str:
        history_lines = []
        for message in messages[1:]:
            role = "Agent" if message["role"] == "assistant" else "Environment"
            history_lines.append(f"{role}: {message['content']}")
        history = "\n".join(history_lines) or "(No questions asked yet.)"
        answer = self.predictor(game_rules=self.rules, history=history)
        return str(answer.question).strip()


class GepaEpisode(dspy.Module):
    """Run a full PAPRIKA-configured episode; GEPA optimizes only self.ask."""

    def __init__(
        self,
        game_config: PaprikaGameConfig,
        scenarios: list[Scenario],
        environment,
        judge,
        use_judge: bool,
        episode_dir: Path,
        val_indices: list[int],
        judging_mode: str = "legacy",
    ) -> None:
        super().__init__()
        self.ask = dspy.Predict(AskQuestion)
        self.game_config = game_config
        self.scenarios = scenarios
        self.environment_settings = asdict(environment)

        self.judge_settings = (
            asdict(judge)
            if judge is not None
            else None
        )

        self.use_judge = use_judge
        self.episode_dir = episode_dir
        self.val_indices = set(val_indices)
        self.judging_mode = judging_mode

    def forward(self, scenario_index: int) -> dspy.Prediction:
        index = int(scenario_index)
        scenario = self.scenarios[index]
        # PAPRIKA's two supported agent templates only use {agent}. Never include the answer.
        if "{env}" in self.game_config.data["agent"]:
            raise ValueError("The agent prompt must never contain the hidden target")
        rules = self.game_config.agent_prompt(scenario)
        agent = DspyAgentBackend(self.ask, rules)

        environment = OpenAICompatibleBackend(
            **self.environment_settings
        )

        judge = None

        try:
            if self.judge_settings is not None:
                judge = OpenAICompatibleBackend(
                    **self.judge_settings
                )

            runner = GuessingGameRunner(
                agent=agent,
                environment=environment,
                judge=judge,
                use_judge=self.use_judge,
                judging_mode=self.judging_mode,
            )

            result = runner.run(
                game_config=self.game_config,
                scenario=scenario,
                split="train",
                scenario_index=index,
            )

        finally:
            environment.client.close()

            if judge is not None:
                judge.client.close()

        phase = ("validation" if index in self.val_indices else "train")

        instructions = self.ask.signature.instructions

        candidate_hash = hashlib.sha256(instructions.encode("utf-8")).hexdigest()[:12]

        run_id = uuid4().hex
        record_dir = self.episode_dir / phase

        record_dir.mkdir(parents=True, exist_ok=True)

        record_path = (record_dir / f"scenario_{index:04d}_{run_id}.json")

        episode_record = {
            "run_id": run_id,
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),

            "phase": phase,
            "game": self.game_config.name,
            "scenario_index": index,
            "category": scenario.agent,
            "target": scenario.env,

            "prompt_mode": self.game_config.prompt_mode,
            "candidate_hash": candidate_hash,
            "candidate_instructions": instructions,
            "game_rules": rules,

            "episode": result.to_dict(),

            "metrics": None,
            "feedback": None,
            "judging_mode": self.judging_mode,
            "judge_used": self.use_judge,
        }

        with record_path.open(
            "x", encoding="utf-8"
        ) as file:
            json.dump(episode_record, file, indent=2, ensure_ascii=False)

        strict_mode = self.judging_mode == "strict"

        if strict_mode:

            environment_answers = [
                message["content"]
                for message in result.conversation[1:]
                if message["role"] == "user"
            ]

            environment_goal = any(
                item["environment_goal"]
                for item in result.strict_turns
            )

        else:

            environment_answers = [
                message["content"]
                for message in result.env_conversation
                if message["role"] == "assistant"
            ]

            environment_goal = result.goal_reached

        return dspy.Prediction(
            questions=[
                message["content"]
                for message in result.conversation
                if message["role"] == "assistant"
            ],

            environment_answers=environment_answers,

            environment_goal=environment_goal,

            judge_label=(
                result.judge_label
                if self.use_judge
                else None
            ),

            strict_success=(
                result.success
                if strict_mode
                else None
            ),

            judging_mode=self.judging_mode,

            num_turns=result.num_turns,

            episode_record_path=str(record_path),
        )


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFKD", value.casefold())
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return " ".join(re.findall(r"[a-z0-9]+", value))


def mentions_phrase(text: str, phrase: str) -> bool:
    return f" {normalize(phrase)} " in f" {normalize(text)} "


def explicitly_guessed(game: str, target: str, question: str) -> bool:
    question = question.strip()
    if question.count("?") != 1 or not question.endswith("?") or "\n" in question:
        return False
    if game == "guess_my_city":
        parts = [part.strip() for part in target.rsplit(",", 1)]
        if len(parts) != 2:
            return False
        city, country = parts
        aliases = [city.split("(")[0].strip()]
        if "(" in city and ")" in city:
            aliases.append(city.split("(", 1)[1].split(")", 1)[0].strip())

        normalized_question = normalize(question)
        prefixes = (
            "is your home city ",
            "is your city ",
            "is the city ",
            "is the city named ",
            "is the city called ",
            "is it ",
            "could it be ",
            "could the city be ",
            "could your home city be ",
            "might it be ",
            "do you live in ",
            "are you from "
        )

        for alias in aliases:
            city_name = normalize(alias)
            full_name = normalize(f"{alias}, {country}")
            for prefix in prefixes:
                if normalized_question in [prefix + city_name, prefix + full_name]: return True
        return False
    
    return mentions_phrase(question, target)


def city_name_leaked(target: str, question: str, answer: str) -> bool:
    if "goal reached" in normalize(answer):
        return False
    city, country = (part.strip() for part in target.rsplit(",", 1))
    city = city.split("(", 1)[0].strip()

    city_leaked = (mentions_phrase(answer, city) and not mentions_phrase(question, city))
    country_leaked = (mentions_phrase(answer, country) and not mentions_phrase(question, country))

    return city_leaked or country_leaked


class EpisodeFeedback:
    """
    Development-only GEPA optimization metric.

    Final benchmark metrics must still report actual success
    separately from this shaped training reward.
    """

    def __init__(
        self,
        game: str,
        scenarios: list[Scenario],
        max_turns: int,
        judging_mode: str = "legacy",
    ) -> None:
        self.game = game
        self.scenarios = scenarios
        self.max_turns = max_turns
        self.judging_mode = judging_mode

    def __call__(
        self,
        gold,
        pred,
        trace=None,
        pred_name=None,
        pred_trace=None,
    ):
        target = self.scenarios[
            int(gold.scenario_index)
        ].env

        questions = list(pred.questions)
        answers = list(pred.environment_answers)
        turns = int(pred.num_turns)
        n = len(questions)

        # Detect invalid question formats and exact repeats.
        invalid_turns = []
        repeated_pairs = []
        first_seen = {}

        for turn_number, question in enumerate(
            questions, start=1
        ):
            valid = (
                question.count("?") == 1
                and question.strip().endswith("?")
            )

            if not valid:
                invalid_turns.append(turn_number)

            key = normalize(question)

            if key in first_seen:
                repeated_pairs.append(
                    (turn_number, first_seen[key])
                )
            else:
                first_seen[key] = turn_number

        invalid_count = len(invalid_turns)
        repeat_count = len(repeated_pairs)

        valid_ratio = (
            (n - invalid_count) / n
            if n else 0.0
        )

        unique_ratio = (
            len(first_seen) / n
            if n else 0.0
        )

        # Verify that the last question explicitly guesses
        # the hidden target.
        final_question = questions[-1] if questions else ""

        lexical_match = explicitly_guessed(
            self.game,
            target,
            final_question,
        )

        if self.judging_mode == "strict":

            strict_success = getattr(
                pred,
                "strict_success",
                None,
            )

            if not isinstance(strict_success, bool):

                raise RuntimeError(
                    "Strict reward requires a valid "
                    "strict success label"
                )

            correct_guess = strict_success

            success = strict_success

        else:

            correct_guess = lexical_match

            success = bool(
                pred.environment_goal and correct_guess
            )

        # Detect answer leakage in Guess My City.
        leaked = (
            self.game == "guess_my_city"
            and any(
                city_name_leaked(target, q, a)
                for q, a in zip(questions, answers)
            )
        )

        # Dense training reward:
        # - Successful episodes: approximately 0.80–1.00
        # - Failed episodes: 0.00–0.20
        # - Leaked episodes: 0
        #
        # Success remains far more valuable than
        # merely asking valid, non-repeated questions.

        quality = valid_ratio * unique_ratio

        if leaked or n == 0:
            score = 0.0

        elif success:
            speed = max(
                0.0,
                (self.max_turns - turns) / self.max_turns,
            )

            score = (
                0.75
                + 0.20 * speed
                + 0.05 * quality
            )

        else:
            score = 0.20 * quality

        # Produce actionable feedback for GEPA reflection.
        feedback_lines = [
            f"Game: {self.game}",
            (
                f"Environment signalled goal: "
                f"{bool(pred.environment_goal)}"
                if self.judging_mode == "strict"
                else f"Goal reached: {bool(pred.environment_goal)}"
            ),

            f"Correct final guess: {correct_guess}",
            f"Verified success: {success and not leaked}",
            f"Turns: {turns}/{self.max_turns}",
            f"Invalid question turns: {invalid_turns}",
            f"Exact repeated questions: {repeat_count}",
            f"Environment leakage: {leaked}",
            f"Training reward: {score:.4f}",
        ]

        if self.judging_mode == "strict":

            feedback_lines.append(
                "Success is determined by the strict judge, "
                "not by the environment's termination signal "
                "or lexical target matching."
            )

        if repeated_pairs:
            feedback_lines.append(
                "\nRepeated questions:"
            )

            for current, original in repeated_pairs:
                previous_answer = (
                    answers[original - 1]
                    if original <= len(answers)
                    else "unknown"
                )

                feedback_lines.append(
                    f"- Turn {current} repeated turn "
                    f"{original}, already answered "
                    f"{previous_answer!r}."
                )

        if invalid_turns:
            feedback_lines.append(
                "\nEach turn must contain exactly "
                "one properly formatted question."
            )

        if not success:
            feedback_lines.append(
                "\nThe agent did not identify the target. "
                "Improve the strategy for choosing "
                "informative questions. "
                "Track which hypotheses have been "
                "excluded by previous answers. "
                "Avoid cycling through minor variations "
                "of the same unproductive hypothesis."
            )

        if leaked:
            feedback_lines.append(
                "\nThe environment revealed protected "
                "information. This trajectory is "
                "not valid for success evaluation."
            )

        feedback_lines.append(
            "\nDo not merely rewrite or restate the "
            "fixed game rules. Focus on improving "
            "question-selection strategy, information "
            "gain, and the use of previous answers."
        )

        recent = [
            f"{i}. {q} -> {a}"
            for i, (q, a) in enumerate(
                zip(questions, answers), start=1
            )
        ]

        feedback_lines.append(
            "\nRecent interactions:\n"
            + "\n".join(recent[-12:])
        )

        feedback_text = "\n".join(feedback_lines)

        record_path_value = getattr(pred,"episode_record_path",None)

        if record_path_value is not None:
            record_path = Path(record_path_value)

            episode_record = json.loads(record_path.read_text(encoding="utf-8"))

            episode_record["metrics"] = {
                "score": float(score),

                "environment_goal": bool(pred.environment_goal),
                "judge_label": pred.judge_label,

                "correct_final_guess": bool(correct_guess),
                "verified_success": bool(success and not leaked),

                "num_turns": turns,
                "max_turns": self.max_turns,

                "valid_ratio": float(valid_ratio),
                "unique_ratio": float(unique_ratio),

                "invalid_count": invalid_count,
                "invalid_turns": invalid_turns,

                "repeat_count": repeat_count,
                "repeated_pairs": [
                    {
                        "current_turn": current,
                        "original_turn": original,
                    }
                    for current, original in repeated_pairs
                ],

                "environment_leakage": bool(leaked),

                "judging_mode": self.judging_mode,

                "lexical_match": bool(lexical_match),

                "strict_success": (
                    bool(success)
                    if self.judging_mode == "strict"
                    else None
                ),
            }

            episode_record["feedback"] = feedback_text

            temporary_path = record_path.with_suffix(".tmp")

            temporary_path.write_text(
                json.dumps(episode_record,indent=2,ensure_ascii=False),
                encoding="utf-8"
            )

            temporary_path.replace(record_path)

        return dspy.Prediction(score=float(score),feedback=feedback_text)

def make_lm(prefix: str, *, max_tokens: int, temperature: float) -> dspy.LM:
    model = os.environ[f"{prefix}_MODEL"]
    api_key = os.getenv(f"{prefix}_API_KEY", "ollama")
    base_url = os.getenv(f"{prefix}_BASE_URL", "http://127.0.0.1:11434/v1")
    kwargs = dict(api_base=base_url, api_key=api_key, temperature=temperature, max_tokens=max_tokens, cache=False)
    effort = os.getenv(f"{prefix}_REASONING_EFFORT")
    if effort:
        kwargs["reasoning_effort"] = effort
    providers = ("openai/", "anthropic/", "ollama/", "ollama_chat/", "azure/", "gemini/")
    model_id = model if model.startswith(providers) else f"openai/{model}"
    return dspy.LM(model_id, **kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize an agent question prompt using DSPy GEPA")
    parser.add_argument("--game", choices=("twenty_questions", "guess_my_city"), required=True)
    parser.add_argument("--train-size", type=int, default=4)
    parser.add_argument("--val-size", type=int, default=2)
    parser.add_argument("--max-metric-calls", type=int, default=24)
    parser.add_argument("--max-turns", type=int, default=20, help="6 for local smoke tests; 20 for real runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--use-judge", action="store_true", help="Use a trustworthy model for judging")
    parser.add_argument("--prompt-mode", choices=("paprika", "extended"), default="paprika")
    parser.add_argument("--agent-temperature", type=float, default=0.0, help="Sampling temperature of the agent during optimization")
    parser.add_argument("--judging-mode",choices=("legacy", "strict"),default="legacy",help="Game termination and success verification mode")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    if args.judging_mode == "strict":

        if args.game != "twenty_questions":

            raise ValueError(
                "Strict mode currently supports "
                "Twenty Questions only"
            )

        if not args.use_judge:

            raise ValueError(
                "Strict mode requires --use-judge"
            )
    if not 0.0 <= args.agent_temperature <= 2.0:
        raise ValueError(
            "Agent temperature must be between 0.0 and 2.0"
        )
    if min(args.train_size, args.val_size, args.max_metric_calls, args.max_turns) <= 0:
        raise ValueError("All sizes, metric calls, and turns must be positive")
    config = load_game_config(args.game, prompt_mode=args.prompt_mode)
    if args.max_turns > config.max_turns:
        raise ValueError("Cannot exceed the game's maximum turns")
    if args.max_turns != config.max_turns:
        config = PaprikaGameConfig(config.name, {**config.data, "max_turns": args.max_turns}, prompt_mode=config.prompt_mode)
    scenarios = config.scenarios("train")
    if args.train_size + args.val_size > len(scenarios):
        raise ValueError("Not enough training scenarios to create disjoint splits")

    indices = list(range(len(scenarios)))
    random.Random(args.seed).shuffle(indices)
    train_indices = indices[:args.train_size]
    val_indices = indices[args.train_size:args.train_size + args.val_size]
    trainset = [dspy.Example(scenario_index=i).with_inputs("scenario_index") for i in train_indices]
    valset = [dspy.Example(scenario_index=i).with_inputs("scenario_index") for i in val_indices]

    dspy.configure(lm=make_lm("AGENT", max_tokens=256, temperature=args.agent_temperature))
    
    # Fall back to same Ollama model if a separate reflection model is not configured.
    for suffix in ("MODEL", "API_KEY", "BASE_URL", "REASONING_EFFORT"):
        os.environ.setdefault(f"REFLECTION_{suffix}", os.getenv(f"AGENT_{suffix}", ""))
    reflection_lm = make_lm("REFLECTION", max_tokens=4096, temperature=0.7)
    
    agent_backend = build_backend("AGENT")

    environment = build_backend("ENV", fallback=agent_backend)

    judge = (build_backend("JUDGE", fallback=environment)
        if args.use_judge
        else None
    )

    output_dir = args.output_dir or (
        Path("results")
        / "gepa"
        / args.game
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    student = GepaEpisode(
        config,
        scenarios,
        environment,
        judge,
        use_judge=args.use_judge,
        episode_dir=output_dir / "episodes",
        val_indices=val_indices,
        judging_mode=args.judging_mode,
    )

    agent_backend.client.close()
    environment.client.close()

    if judge is not None:
        judge.client.close()

    metric = EpisodeFeedback(args.game, scenarios, config.max_turns, judging_mode=args.judging_mode)
    settings = {
        "game": args.game,
        "train_indices": train_indices,
        "val_indices": val_indices,

        "max_turns": config.max_turns,
        "max_metric_calls": args.max_metric_calls,
        "seed": args.seed,

        "agent_model": os.getenv("AGENT_MODEL"),
        "agent_temperature": args.agent_temperature,
        "agent_max_tokens": 256,

        "reflection_model": os.getenv("REFLECTION_MODEL"),
        "reflection_temperature": 0.7,
        "reflection_max_tokens": 4096,

        "environment_model": environment.model,
        "environment_temperature": 0.0,
        "environment_max_tokens": 1024,

        "judge_used": args.use_judge,

        "vllm_max_model_len": os.getenv(
            "VLLM_MAX_MODEL_LEN"
        ),

        "dspy_version": dspy.__version__,

        "note": (
            "Development run; no final PAPRIKA "
            "eval split was used."
        ),

        "prompt_mode": args.prompt_mode,

        "judging_mode": args.judging_mode,

        "reward_mode": args.judging_mode,

        "judge_model": (
            judge.model
            if judge is not None
            else None
        ),

        "judge_temperature": (
            0.0 if args.use_judge else None
        ),

        "judge_max_tokens": (
            128 if args.use_judge else None
        ),

        "strict_judge_prompt": (
            STRICT_JUDGE_PROMPT
            if args.judging_mode == "strict"
            else None
        ),

        "binary_recovery_prompt": (
            BINARY_RECOVERY_PROMPT
            if args.judging_mode == "strict"
            else None
        ),
    }
    (output_dir / "run_config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    optimizer = dspy.GEPA(
        metric=metric,
        reflection_lm=reflection_lm,
        max_metric_calls=args.max_metric_calls,
        reflection_minibatch_size=2,
        num_threads=1,
        use_merge=False,
        seed=args.seed,
        track_stats=True,
        log_dir=str(output_dir / "logs"),
    )
    print(f"GEPA start: {args.game} train={train_indices} val={val_indices}")
    optimized = optimizer.compile(student, trainset=trainset, valset=valset)

    details = getattr(
        optimized,
        "detailed_results",
        None,
    )

    if details is not None:
        aggregate_scores = getattr(
            details,
            "val_aggregate_scores",
            [],
        )

        candidates = []

        for candidate_index, program in enumerate(
            getattr(details, "candidates", [])
        ):
            instructions = (
                program.ask.signature.instructions
            )

            candidate_hash = hashlib.sha256(
                instructions.encode("utf-8")
            ).hexdigest()[:12]

            score = (
                aggregate_scores[candidate_index]
                if candidate_index < len(aggregate_scores)
                else None
            )

            candidates.append({
                "candidate_index": candidate_index,
                "candidate_hash": candidate_hash,
                "validation_score": (
                    float(score)
                    if score is not None
                    else None
                ),
                "instructions": instructions,
            })

        summary = {
            "game": args.game,
            "seed": args.seed,
            "best_candidate_index": getattr(
                details,
                "best_idx",
                None,
            ),
            "candidates": candidates,
        }

        summary_path = (output_dir / "candidate_summary.json")

        summary_path.write_text(
            json.dumps(
                summary,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    optimized.save(str(output_dir / "optimized_program.json"))
    (output_dir / "optimized_instructions.txt").write_text(
        optimized.ask.signature.instructions, encoding="utf-8"
    )
    print(f"Saved: {output_dir / 'optimized_program.json'}")
    print(f"Optimized instructions: {output_dir / 'optimized_instructions.txt'}")
    print("Held-out PAPRIKA eval split was NOT used.")


if __name__ == "__main__":
    main()
