
from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import dspy
from dotenv import load_dotenv

from llm_exploration.cli import build_backend
from llm_exploration.paprika import load_game_config
from llm_exploration.runner import GuessingGameRunner

from llm_exploration.gepa import (
    AskQuestion,
    DspyAgentBackend,
    make_lm,
    normalize,
)

from llm_exploration.eval_dspy import (
    read_json,
    save_json,
    prompt_hash,
    episode_path,
)

from llm_exploration.eval_candidates import (
    load_candidate,
    configuration_hash,
    calculate_strict_reward,
)

from llm_exploration.judging import (
    STRICT_JUDGE_PROMPT,
)


GAME = "twenty_questions"

AGENT_TEMPERATURE = 0.7
AGENT_MAX_TOKENS = 256

REPEATS = 4
NUM_SCENARIOS = 24

MODES = (
    "baseline",
    "gepa_strict_temp07_c1",
)

STRICT_PILOT = Path(
    "results/gepa/twenty_questions/"
    "strict_v1/temp_07/pilot/test_59755"
)

PREVIOUS_COMPARISON = Path(
    "results/candidate_eval/twenty_questions/"
    "pilot_comparison_v1/run_config.json"
)

EXPECTED_HASHES = {
    "baseline": "0bd69960c99c",
    "gepa_strict_temp07_c1": "5d12ae5895c4",
}


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Evaluate Strict GEPA candidates"
    )

    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--num-scenarios",
        type=int,
        default=NUM_SCENARIOS,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--summary-only",
        action="store_true",
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
    )

    return parser.parse_args()


def load_instructions() -> dict[str, str]:

    instructions = {
        "baseline": AskQuestion.instructions,

        "gepa_strict_temp07_c1": load_candidate(
            STRICT_PILOT,
            1,
        ),
    }

    hashes = {
        mode: prompt_hash(text)
        for mode, text in instructions.items()
    }

    if hashes != EXPECTED_HASHES:

        raise RuntimeError(
            f"Unexpected candidate hashes: {hashes}"
        )

    return instructions


def select_scenarios(scenarios):

    previous = read_json(PREVIOUS_COMPARISON)

    source = read_json(
        STRICT_PILOT / "run_config.json"
    )

    selected = previous["selected_indices"]

    excluded = set(
        previous["excluded_indices"]
    )

    excluded.update(source["train_indices"])
    excluded.update(source["val_indices"])

    if len(selected) != NUM_SCENARIOS:

        raise RuntimeError(
            "Unexpected scenario count"
        )

    if len(set(selected)) != NUM_SCENARIOS:

        raise RuntimeError(
            "Duplicate scenario indices"
        )

    if set(selected) & excluded:

        raise RuntimeError(
            "Optimization scenario leakage"
        )

    excluded_targets = {
        normalize(scenarios[index].env)
        for index in excluded
    }

    selected_targets = [
        normalize(scenarios[index].env)
        for index in selected
    ]

    if set(selected_targets) & excluded_targets:

        raise RuntimeError(
            "Optimization target leakage"
        )

    if len(set(selected_targets)) != NUM_SCENARIOS:

        raise RuntimeError(
            "Duplicate scenario targets"
        )

    return selected, sorted(excluded), source


def calculate_metrics(result) -> dict:

    questions = [
        message["content"]
        for message in result.conversation
        if message["role"] == "assistant"
    ]

    turns = result.strict_turns

    if turns is None:

        raise RuntimeError(
            "Missing strict turn records"
        )

    if len(turns) != result.num_turns:

        raise RuntimeError(
            "Strict turn count mismatch"
        )

    if len(questions) != result.num_turns:

        raise RuntimeError(
            "Question count mismatch"
        )

    invalid_turns = []
    repeated_pairs = []
    first_seen = {}

    for turn, question in enumerate(
        questions,
        start=1,
    ):

        valid = (
            question.count("?") == 1
            and question.strip().endswith("?")
        )

        if not valid:
            invalid_turns.append(turn)

        key = normalize(question)

        if key in first_seen:

            repeated_pairs.append({
                "current_turn": turn,
                "original_turn": first_seen[key],
            })

        else:
            first_seen[key] = turn

    disagreements = [
        turn for turn in turns
        if turn["goal_disagreement"]
    ]

    false_goals = [
        turn for turn in turns
        if (
            turn["environment_goal"]
            and not turn["strict_valid"]
        )
    ]

    missed_goals = [
        turn for turn in turns
        if (
            not turn["environment_goal"]
            and turn["strict_valid"]
        )
    ]

    recoveries = [
        turn for turn in turns
        if turn["recovery_used"]
    ]

    strict_success = bool(result.success)

    if strict_success != any(
        turn["strict_valid"]
        for turn in turns
    ):

        raise RuntimeError(
            "Inconsistent strict success label"
        )

    metrics = {
        "success": strict_success,
        "strict_success": strict_success,

        "goal_reached": bool(
            result.goal_reached
        ),

        "environment_goal": any(
            turn["environment_goal"]
            for turn in turns
        ),

        "final_judge_label": result.judge_label,

        "final_question": (
            questions[-1]
            if questions else ""
        ),

        "num_turns": result.num_turns,
        "max_turns": result.max_turns,

        "num_questions": len(questions),

        "invalid_count": len(invalid_turns),
        "invalid_turns": invalid_turns,

        "repeat_count": len(repeated_pairs),
        "repeated_pairs": repeated_pairs,

        "goal_disagreement_count": len(
            disagreements
        ),

        "false_environment_goal_count": len(
            false_goals
        ),

        "missed_environment_goal_count": len(
            missed_goals
        ),

        "recovery_count": len(recoveries),

        "prevented_premature_stop_count": sum(
            turn["turn"] < result.max_turns
            for turn in false_goals
        ),
    }

    metrics["strict_reward"] = (
        calculate_strict_reward(metrics)
    )

    return metrics


def evaluate(
    args,
    config,
    scenarios,
    selected,
    excluded,
    source,
    instructions,
) -> None:

    end = args.start_index + args.num_scenarios

    if (
        args.start_index < 0
        or args.num_scenarios <= 0
        or end > len(selected)
    ):

        raise ValueError(
            "Invalid scenario range"
        )

    assigned = selected[
        args.start_index:end
    ]

    dspy.configure(
        lm=make_lm(
            "AGENT",
            temperature=AGENT_TEMPERATURE,
            max_tokens=AGENT_MAX_TOKENS,
        )
    )

    with ExitStack() as stack:

        agent_backend = build_backend("AGENT")

        stack.callback(
            agent_backend.client.close
        )

        environment = build_backend(
            "ENV",
            fallback=agent_backend,
        )

        stack.callback(
            environment.client.close
        )

        judge = build_backend(
            "JUDGE",
            fallback=environment,
        )

        stack.callback(
            judge.client.close
        )

        if (
            source["agent_model"]
            != agent_backend.model

            or source["environment_model"]
            != environment.model

            or source["judge_model"]
            != judge.model

            or source["max_turns"]
            != config.max_turns

            or source["prompt_mode"]
            != config.prompt_mode

            or source["agent_temperature"]
            != AGENT_TEMPERATURE

            or source["agent_max_tokens"]
            != AGENT_MAX_TOKENS

            or source["judging_mode"]
            != "strict"

            or source["strict_judge_prompt"]
            != STRICT_JUDGE_PROMPT
        ):

            raise RuntimeError(
                "Incompatible Strict GEPA settings"
            )

        programs = {
            mode: dspy.Predict(
                AskQuestion.with_instructions(text)
            )
            for mode, text in instructions.items()
        }

        settings = {
            "game": GAME,

            "dataset_split": "train",

            "phase":
                "strict_candidate_development",

            "judging_mode": "strict",
            "reward_mode": "strict",

            "selection_seed": 2026,

            "scenario_source": str(
                PREVIOUS_COMPARISON
            ),

            "selected_indices": selected,
            "excluded_indices": excluded,

            "selected_scenarios": [
                {
                    "index": index,
                    "category": scenarios[index].agent,
                    "target": scenarios[index].env,
                }
                for index in selected
            ],

            "repeats": REPEATS,

            "prompt_mode": config.prompt_mode,

            "agent_model": agent_backend.model,
            "environment_model": environment.model,
            "judge_model": judge.model,

            "agent_temperature": AGENT_TEMPERATURE,
            "agent_max_tokens": AGENT_MAX_TOKENS,

            "environment_temperature": 0.0,
            "environment_max_tokens": 1024,

            "judge_temperature": 0.0,
            "judge_max_tokens": 128,

            "judge_used": True,
            "max_turns": config.max_turns,

            "strict_judge_prompt":
                STRICT_JUDGE_PROMPT,

            "candidate_hashes":
                EXPECTED_HASHES,

            "candidate_instructions":
                instructions,

            "candidate_source":
                str(STRICT_PILOT),

            "dspy_version": dspy.__version__,

            "note": (
                "Development-only evaluation. "
                "Reuses previous comparison scenarios. "
                "Final PAPRIKA eval split is untouched."
            ),
        }

        config_id = configuration_hash(settings)

        config_path = (
            args.output_dir / "run_config.json"
        )

        if config_path.exists():

            if read_json(config_path) != settings:

                raise RuntimeError(
                    "Existing settings do not match"
                )

        else:

            save_json(
                config_path,
                settings,
            )

        print(f"Assigned scenarios: {assigned}")
        print(f"Configuration ID: {config_id}")

        for index in assigned:

            scenario = scenarios[index]

            for attempt in range(
                1,
                REPEATS + 1,
            ):

                offset = (
                    index + attempt
                ) % len(MODES)

                ordered_modes = (
                    MODES[offset:]
                    + MODES[:offset]
                )

                for mode in ordered_modes:

                    path = episode_path(
                        args.output_dir,
                        mode,
                        index,
                        attempt,
                    )

                    if path.exists():

                        existing = read_json(path)

                        if (
                            existing["configuration_id"]
                            != config_id

                            or existing["mode"]
                            != mode

                            or existing["scenario_index"]
                            != index

                            or existing["attempt"]
                            != attempt
                        ):

                            raise RuntimeError(
                                f"Incompatible record: {path}"
                            )

                        print(
                            f"Skipping completed: {path}"
                        )

                        continue

                    agent = DspyAgentBackend(
                        programs[mode],
                        config.agent_prompt(scenario),
                    )

                    runner = GuessingGameRunner(
                        agent=agent,
                        environment=environment,
                        judge=judge,

                        agent_temperature=(
                            AGENT_TEMPERATURE
                        ),

                        agent_max_tokens=(
                            AGENT_MAX_TOKENS
                        ),

                        use_judge=True,
                        judging_mode="strict",
                    )

                    result = runner.run(
                        game_config=config,
                        scenario=scenario,
                        split="train",
                        scenario_index=index,
                    )

                    metrics = calculate_metrics(
                        result
                    )

                    record = {
                        "timestamp_utc": datetime.now(
                            timezone.utc
                        ).isoformat(),

                        "configuration_id": config_id,

                        "phase":
                            "strict_candidate_development",

                        "mode": mode,
                        "scenario_index": index,
                        "attempt": attempt,

                        "target": scenario.env,
                        "category": scenario.agent,

                        "candidate_hash":
                            EXPECTED_HASHES[mode],

                        "episode": result.to_dict(),
                        "metrics": metrics,
                    }

                    save_json(path, record)

                    print("-" * 60)
                    print(f"Mode: {mode}")
                    print(f"Scenario: {index}")
                    print(f"Target: {scenario.env}")

                    print(
                        f"Attempt: {attempt}/{REPEATS}"
                    )

                    print(
                        f"Strict success: "
                        f"{metrics['strict_success']}"
                    )

                    print(
                        f"Turns: {metrics['num_turns']}"
                    )

                    print(
                        f"Strict reward: "
                        f"{metrics['strict_reward']:.4f}"
                    )

                    print(
                        f"Goal disagreements: "
                        f"{metrics['goal_disagreement_count']}"
                    )

                    print(f"Saved: {path}")


def average(values):

    return mean(values) if values else None


def summarize_results(output_dir: Path):

    settings = read_json(
        output_dir / "run_config.json"
    )

    config_id = configuration_hash(settings)

    indices = settings["selected_indices"]

    repeats = settings["repeats"]

    expected = len(indices) * repeats

    summary = {
        "game": GAME,
        "judging_mode": "strict",

        "settings": settings,

        "expected_episodes_per_mode":
            expected,

        "modes": {},
    }

    disagreements = []

    for mode in MODES:

        records = []

        complete_scenarios = 0
        passed_scenarios = 0

        for index in indices:

            scenario_records = []

            for attempt in range(
                1,
                repeats + 1,
            ):

                path = episode_path(
                    output_dir,
                    mode,
                    index,
                    attempt,
                )

                if not path.exists():
                    continue

                record = read_json(path)

                if (
                    record["configuration_id"]
                    != config_id

                    or record["mode"] != mode

                    or record["scenario_index"]
                    != index

                    or record["attempt"] != attempt
                ):

                    raise RuntimeError(
                        f"Incompatible record: {path}"
                    )

                records.append(record)

                scenario_records.append(record)

                for turn in record["episode"]["strict_turns"]:

                    if turn["goal_disagreement"]:

                        disagreements.append({
                            "mode": mode,

                            "scenario_index": index,
                            "attempt": attempt,

                            "target": record["target"],

                            "episode_path": str(path),

                            "turn": turn,
                        })

            if len(scenario_records) == repeats:

                complete_scenarios += 1

                if any(
                    record["metrics"]["strict_success"]
                    for record in scenario_records
                ):

                    passed_scenarios += 1

        metrics = [
            record["metrics"]
            for record in records
        ]

        total = len(metrics)

        successes = [
            m for m in metrics
            if m["strict_success"]
        ]

        total_questions = sum(
            m["num_questions"]
            for m in metrics
        )

        repeated_questions = sum(
            m["repeat_count"]
            for m in metrics
        )

        invalid_questions = sum(
            m["invalid_count"]
            for m in metrics
        )

        disagreement_count = sum(
            m["goal_disagreement_count"]
            for m in metrics
        )

        summary["modes"][mode] = {
            "completed_episodes": total,

            "missing_episodes": expected - total,

            "strict_successes": len(successes),

            "strict_success_rate": (
                len(successes) / total
                if total else None
            ),

            f"strict_pass_at_{repeats}": (
                passed_scenarios
                / complete_scenarios
                if complete_scenarios else None
            ),

            "avg_turns_all": average([
                m["num_turns"]
                for m in metrics
            ]),

            "avg_turns_strict_success": average([
                m["num_turns"]
                for m in successes
            ]),

            "total_questions": total_questions,

            "total_repeated_questions":
                repeated_questions,

            "total_invalid_questions":
                invalid_questions,

            "repeat_rate": (
                repeated_questions / total_questions
                if total_questions else None
            ),

            "invalid_rate": (
                invalid_questions / total_questions
                if total_questions else None
            ),

            "avg_strict_reward": average([
                m["strict_reward"]
                for m in metrics
            ]),

            "goal_disagreements":
                disagreement_count,

            "goal_disagreement_rate": (
                disagreement_count / total_questions
                if total_questions else None
            ),

            "episodes_with_disagreements": sum(
                m["goal_disagreement_count"] > 0
                for m in metrics
            ),

            "false_environment_goals": sum(
                m["false_environment_goal_count"]
                for m in metrics
            ),

            "missed_environment_goals": sum(
                m["missed_environment_goal_count"]
                for m in metrics
            ),

            "recoveries": sum(
                m["recovery_count"]
                for m in metrics
            ),

            "prevented_premature_stops": sum(
                m["prevented_premature_stop_count"]
                for m in metrics
            ),
        }

    summary["complete"] = all(
        mode["missing_episodes"] == 0
        for mode in summary["modes"].values()
    )

    save_json(
        output_dir / "summary.json",
        summary,
    )

    save_json(
        output_dir / "disagreements.json",
        {
            "count": len(disagreements),
            "turns": disagreements,
        },
    )

    print(
        json.dumps(
            summary["modes"],
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        f"Complete: {summary['complete']}"
    )


def main():

    load_dotenv()

    args = parse_args()

    if args.summary_only:

        summarize_results(args.output_dir)
        return

    config = load_game_config(
        GAME,
        prompt_mode="paprika",
    )

    if "{env}" in config.data["agent"]:

        raise RuntimeError(
            "Agent prompt contains hidden target"
        )

    scenarios = config.scenarios("train")

    instructions = load_instructions()

    selected, excluded, source = (
        select_scenarios(scenarios)
    )

    if args.check_only:

        print("Candidate hashes verified.")
        print(f"Selected scenarios: {selected}")
        print(f"Excluded scenarios: {excluded}")

        print(
            "No optimization scenario "
            "or target leakage detected."
        )

        print(
            f"Expected episodes: "
            f"{len(selected) * REPEATS * len(MODES)}"
        )

        return

    evaluate(
        args,
        config,
        scenarios,
        selected,
        excluded,
        source,
        instructions,
    )


if __name__ == "__main__":
    main()
