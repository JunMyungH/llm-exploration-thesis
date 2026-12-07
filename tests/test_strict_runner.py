import unittest

from llm_exploration.paprika import (
    PaprikaGameConfig,
    Scenario,
)

from llm_exploration.runner import GuessingGameRunner


class FakeBackend:

    def __init__(self, responses):

        self.responses = iter(responses)

        self.calls = []

    def generate(
        self,
        messages,
        *,
        temperature,
        top_p,
        max_tokens,
    ):

        self.calls.append(
            [dict(message) for message in messages]
        )

        return next(self.responses)


class StrictRunnerTests(unittest.TestCase):

    def setUp(self):

        self.config = PaprikaGameConfig(
            "twenty_questions",
            {
                "agent": "Guess the hidden {agent}.",
                "env": "The hidden target is {env}.",
                "max_turns": 2,

                "environment_default_response": "No",

                "judge_prompt_agent": (
                    "Verify the target {env}."
                ),

                "judge_prompt_suffix": (
                    "Is the guess correct?"
                ),
            },
            prompt_mode="paprika",
        )

        self.scenario = Scenario(
            agent="mineral",
            env="Amazonite",
        )

    def run_episode(
        self,
        agent_responses,
        environment_responses,
        judge_responses,
        mode="strict",
    ):

        agent = FakeBackend(agent_responses)

        environment = FakeBackend(
            environment_responses
        )

        judge = FakeBackend(judge_responses)

        runner = GuessingGameRunner(
            agent=agent,
            environment=environment,
            judge=judge,

            use_judge=True,

            judging_mode=mode,
        )

        result = runner.run(
            game_config=self.config,
            scenario=self.scenario,
            split="train",
            scenario_index=0,
        )

        return result

    def test_false_goal_does_not_stop_strict_game(self):

        result = self.run_episode(

            agent_responses=[
                "Is it microcline?",
                "Is it Amazonite?",
            ],

            environment_responses=[
                "Goal reached",
                "Yes",
                "Goal reached",
            ],

            judge_responses=[
                "<NOTVALID>",
                "<VALID>",
            ],
        )

        self.assertTrue(result.success)

        self.assertEqual(result.num_turns, 2)

        self.assertTrue(
            result.strict_turns[0]["recovery_used"]
        )

        self.assertEqual(
            result.strict_turns[0]["delivered_response"],
            "Yes",
        )

        self.assertEqual(
            result.conversation[2]["content"],
            "Yes",
        )

        self.assertEqual(
            result.conversation[-1]["content"],
            "Goal reached",
        )

    def test_valid_guess_with_environment_yes(self):

        result = self.run_episode(

            agent_responses=[
                "Is it Amazonite?",
            ],

            environment_responses=[
                "Yes",
            ],

            judge_responses=[
                "<VALID>",
            ],
        )

        self.assertTrue(result.success)

        self.assertEqual(result.num_turns, 1)

        self.assertFalse(
            result.strict_turns[0]["environment_goal"]
        )

        self.assertEqual(
            result.conversation[-1]["content"],
            "Goal reached",
        )

    def test_strict_judge_environment_disagreement_logged(self):

        result = self.run_episode(

            agent_responses=[
                "Is it Amazonite?",
            ],

            environment_responses=[
                "No",
            ],

            judge_responses=[
                "<VALID>",
            ],
        )

        self.assertTrue(result.success)

        self.assertTrue(
            result.strict_turns[0][
                "environment_no_but_strict_valid"
            ]
        )

    def test_strict_mode_respects_turn_limit(self):

        result = self.run_episode(

            agent_responses=[
                "Is it quartz?",
                "Is it amethyst?",
            ],

            environment_responses=[
                "No",
                "No",
            ],

            judge_responses=[
                "<NOTVALID>",
                "<NOTVALID>",
            ],
        )

        self.assertFalse(result.success)

        self.assertFalse(result.goal_reached)

        self.assertEqual(result.num_turns, 2)

    def test_legacy_mode_remains_unchanged(self):

        result = self.run_episode(

            agent_responses=[
                "Is it microcline?",
            ],

            environment_responses=[
                "Goal reached",
            ],

            judge_responses=[
                "<NOTVALID>",
                "<NOTVALID>",
            ],

            mode="legacy",
        )

        self.assertFalse(result.success)

        self.assertTrue(result.goal_reached)

        self.assertEqual(result.num_turns, 1)

        self.assertIsNone(result.strict_turns)

        self.assertNotIn(
            "strict_turns",
            result.to_dict(),
        )


if __name__ == "__main__":
    unittest.main()