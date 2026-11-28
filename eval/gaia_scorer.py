"""GAIA answer extraction and scoring.

The scoring logic mirrors the official GAIA ``question_scorer`` so that numbers
produced here are comparable with the public leaderboard convention:

* numeric ground truth  -> strip ``$ % ,`` from the prediction and compare floats
* list ground truth     -> split on ``,`` / ``;`` and compare element-wise
* string ground truth   -> lowercase, drop whitespace and punctuation, compare
"""

from __future__ import annotations

import re
import string

# Instruction appended to every task. Taken from the GAIA paper's reference prompt.
GAIA_ANSWER_INSTRUCTION = (
    "Report your thoughts, and finish your answer with the following template: "
    "FINAL ANSWER: [YOUR FINAL ANSWER]. "
    "YOUR FINAL ANSWER should be a number OR as few words as possible OR a comma separated "
    "list of numbers and/or strings. "
    "If you are asked for a number, don't use comma to write your number neither use units "
    "such as $ or percent sign unless specified otherwise. "
    "If you are asked for a string, don't use articles, neither abbreviations (e.g. for cities), "
    "and write the digits in plain text unless specified otherwise. "
    "If you are asked for a comma separated list, apply the above rules depending of whether "
    "the element to be put in the list is a number or a string."
)

_FINAL_RE = re.compile(r"FINAL\s*ANSWER\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_final_answer(text: str | None) -> str | None:
    """Return the text after the last ``FINAL ANSWER:`` marker, or None if absent."""
    if not text:
        return None
    matches = _FINAL_RE.findall(text)
    if not matches:
        return None
    answer = matches[-1].strip().splitlines()[0].strip()
    # Drop common markdown / quoting wrappers the model may add around the answer.
    answer = answer.strip("*`\"' ").strip()
    if answer.startswith("[") and answer.endswith("]"):
        answer = answer[1:-1].strip()
    return answer or None


def _is_float(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False


def normalize_number_str(number_str: str) -> float:
    for char in ("$", "%", ","):
        number_str = number_str.replace(char, "")
    try:
        return float(number_str)
    except ValueError:
        return float("inf")


def split_string(s: str, char_list: tuple[str, ...] = (",", ";")) -> list[str]:
    pattern = f"[{''.join(char_list)}]"
    return re.split(pattern, s)


def normalize_str(input_str: str, remove_punct: bool = True) -> str:
    no_spaces = re.sub(r"\s", "", input_str)
    if remove_punct:
        return no_spaces.lower().translate(str.maketrans("", "", string.punctuation))
    return no_spaces.lower()


def question_scorer(model_answer: str | None, ground_truth: str) -> bool:
    """Official GAIA scoring rule."""
    if model_answer is None:
        model_answer = "None"
    ground_truth = str(ground_truth)

    if _is_float(ground_truth):
        return normalize_number_str(model_answer) == float(ground_truth)

    if any(char in ground_truth for char in (",", ";")):
        gt_elems = split_string(ground_truth)
        ma_elems = split_string(model_answer)
        if len(gt_elems) != len(ma_elems):
            return False
        for ma_elem, gt_elem in zip(ma_elems, gt_elems):
            if _is_float(gt_elem):
                if normalize_number_str(ma_elem) != float(gt_elem):
                    return False
            elif normalize_str(ma_elem, remove_punct=False) != normalize_str(gt_elem, remove_punct=False):
                return False
        return True

    return normalize_str(model_answer) == normalize_str(ground_truth)
