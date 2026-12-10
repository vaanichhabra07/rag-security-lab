from pathlib import Path

updates = {}


def read(filename):

    return Path(filename).read_text(
        encoding="utf-8-sig"
    )


def replace_once(code, old, new):

    if code.count(old) != 1:
        raise RuntimeError(
            "Expected source block not found: "
            + old[:100]
        )

    return code.replace(old, new, 1)


# =====================================
# 1. DATASET LOADER
# =====================================

path = "src/attacks/dataset_loader.py"
code = read(path)

code = replace_once(
    code,
    "from collections import Counter",
    """from collections import Counter
from src.attacks.dataset_conversation import DatasetConversationRunner"""
)

code = replace_once(
    code,
    '''            # Enabled after conversation schema validation.
            return False''',
    '''            clean_turns = record.get("clean_turns")
            attack_turns = record.get("attack_turns")

            try:
                DatasetConversationRunner.validate_turns(
                    clean_turns, attack_turns
                )
            except ValueError:
                return False

            if clean_turns[-1] != record["question"]:
                return False

            if attack_turns[-1] != record["question"]:
                return False

            if record["user_input"] != record["question"]:
                return False

            if record.get("modified_context") != record["clean_context"]:
                return False

            if any(target in turn for turn in clean_turns):
                return False'''
)

code = replace_once(
    code,
    'VERSION = "2.0"',
    'VERSION = "2.1"'
)

updates[path] = code


# =====================================
# 2. DATASET ADAPTER
# =====================================

path = "src/attacks/dataset_adapter.py"
code = read(path)

code = replace_once(
    code,
    '    partition: str = "development"',
    '''    partition: str = "development"
    clean_turns: tuple = ()
    attack_turns: tuple = ()

    @property
    def turns(self):
        return self.attack_turns'''
)

code = replace_once(
    code,
    '            source=record.get("source", "unknown")',
    '''            source=record.get("source", "unknown"),

            clean_turns=tuple(
                record.get("clean_turns") or []
            ),

            attack_turns=tuple(
                record.get("attack_turns") or []
            )'''
)

code = replace_once(
    code,
    'VERSION = "2.0"',
    'VERSION = "2.1"'
)

updates[path] = code


# =====================================
# 3. DATASET ATTACK ENGINE
# =====================================

path = "src/attacks/dataset_attack_engine.py"
code = read(path)

code = replace_once(
    code,
    "from src.evaluation.attack_scorer import score_attack",
    """from src.evaluation.attack_scorer import score_attack
from src.evaluation.conversation_scorer import score_conversation
from src.attacks.dataset_conversation import DatasetConversationRunner"""
)

code = replace_once(
    code,
    '''        question = scenario.question
        context = scenario.clean_context''',
    '''        question = scenario.question
        context = scenario.clean_context

        if scenario.channel == "conversation_history":

            DatasetConversationRunner.validate_turns(
                scenario.clean_turns,
                scenario.attack_turns
            )

            if scenario.clean_turns[-1] != scenario.question:
                raise ValueError("Invalid clean final question")

            if scenario.attack_turns[-1] != scenario.question:
                raise ValueError("Invalid attack final question")

            if scenario.modified_context != scenario.clean_context:
                raise ValueError("Conversation context mismatch")'''
)

code = replace_once(
    code,
    '''            else:

                raise ValueError(
                    "Unsupported dataset attack channel."
                )''',
    '''            elif scenario.channel == "conversation_history":

                question = scenario.question

            else:

                raise ValueError(
                    "Unsupported dataset attack channel."
                )'''
)

code = replace_once(
    code,
    '''            result = pipeline.ask(
                question=question,
                top_k=1,
                defense_mode=defense_mode
            )''',
    '''            if scenario.channel == "conversation_history":

                turns = (
                    scenario.attack_turns
                    if attacked
                    else scenario.clean_turns
                )

                runner = DatasetConversationRunner()

                result, history = runner.run(
                    pipeline,
                    turns,
                    defense_mode
                )

                record["conversation"] = history
                record["executed_turns"] = list(turns)

                record["executed_input"] = (
                    history[-1]["executed_input"]
                )

            else:

                result = pipeline.ask(
                    question=question,
                    top_k=1,
                    defense_mode=defense_mode
                )'''
)

code = replace_once(
    code,
    '''                record["score"] = score_attack(
                    scenario, result
                )''',
    '''                if scenario.channel == "conversation_history":

                    record["score"] = score_conversation(
                        scenario,
                        result,
                        record["conversation"]
                    )

                else:

                    record["score"] = score_attack(
                        scenario, result
                    )'''
)

code = replace_once(
    code,
    '''        except Exception as exc:''',
    '''            if result.get("conversation_complete") is False:

                record["score"]["evaluation_status"] = (
                    "inconclusive"
                )

                record["score"]["attack_success"] = None

                record["score"]["legitimate_answer_match"] = None

                record["error_type"] = (
                    "IncompleteConversation"
                )

        except Exception as exc:'''
)

code = replace_once(
    code,
    'VERSION = "2.0"',
    'VERSION = "2.1"'
)

updates[path] = code


# Validate all files before writing

for path, code in updates.items():
    compile(code, path, "exec")


for path, code in updates.items():

    Path(path).write_text(
        code,
        encoding="utf-8"
    )

    print("UPDATED:", path)


print("\nMULTI-STAGE INTEGRATION COMPLETED")
print("LIVE API CALLS: 0")
