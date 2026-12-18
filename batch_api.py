import json
import time
from pathlib import Path

from io_utils import read_json, read_jsonl, write_json, write_jsonl
from prompts import GRADER_SCHEMA, evaluator_prompt, teacher_prompt

SYSTEM = "You are an AI expert with the world's best mathematical reasoning ability."


def requests_for(students, kind, cfg):
    for student in students:
        qid = student["question_id"]
        args = dict(question_id=qid, question=student["question"],
                    target_answer=student["target_answer"])
        if kind == "grader":
            prompt = evaluator_prompt(**args, concepts=student["ccs"])
            response_format = {"type": "json_schema", "json_schema": {
                "name": "grading", "schema": GRADER_SCHEMA, "strict": True}}
            temperature = 0.0
        else:
            prompt = teacher_prompt(**args)
            response_format = {"type": "json_object"}
            temperature = cfg["teacher_temperature"]
        yield {
            "custom_id": qid, "method": "POST", "url": "/v1/chat/completions",
            "body": {
                "model": cfg[f"{kind}_model"],
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": prompt}],
                "response_format": response_format, "temperature": temperature,
                "max_tokens": cfg[f"{kind}_max_tokens"],
            },
        }


def run_batch(students, folder, kind, cfg):
    folder = Path(folder)
    input_path = folder / "input" / f"{kind}_input.jsonl"
    output_path = folder / "output" / f"{kind}_output.jsonl"
    state_path = folder / "batch_state.json"
    if output_path.exists():
        return read_jsonl(output_path)

    from openai import OpenAI

    client = OpenAI()  
    if state_path.exists():
        state = read_json(state_path)
    else:
        write_jsonl(input_path, requests_for(students, kind, cfg))
        with input_path.open("rb") as stream:
            uploaded = client.files.create(file=stream, purpose="batch")
        batch = client.batches.create(input_file_id=uploaded.id,
                                      endpoint="/v1/chat/completions",
                                      completion_window="24h")
        state = {"batch_id": batch.id, "input_file_id": uploaded.id}
        write_json(state_path, state)

    while True:
        batch = client.batches.retrieve(state["batch_id"])
        state.update(status=batch.status, output_file_id=batch.output_file_id,
                     error_file_id=batch.error_file_id)
        write_json(state_path, state)
        if batch.status == "completed":
            break
        if batch.status in {"failed", "expired", "cancelled"}:
            raise RuntimeError(f"Batch {batch.id}: {batch.status}; see {state_path}")
        print(f"{kind}: {batch.id} {batch.status}", flush=True)
        time.sleep(cfg["batch_poll_interval_sec"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if batch.error_file_id:
        client.files.content(batch.error_file_id).write_to_file(
            str(output_path.with_suffix(".errors.jsonl")))
    if not batch.output_file_id:
        raise RuntimeError(f"Batch {batch.id} has no output; see {folder}")
    client.files.content(batch.output_file_id).write_to_file(str(output_path))
    return read_jsonl(output_path)


def payload(row):
    response = row["response"]
    if response["status_code"] != 200:
        raise ValueError(f"API status {response['status_code']}")
    return json.loads(response["body"]["choices"][0]["message"]["content"])


def grade_sets(rows, expected_ids):
    correct, incorrect = set(), set()
    for row in rows:
        qid = row["custom_id"]
        if qid in correct or qid in incorrect:
            raise ValueError(f"Duplicate grade: {qid}")
        result = payload(row)
        error = result["concept_error"]
        if type(error) is not bool or result["problem_id"] != qid:
            raise ValueError(f"Invalid grade: {qid}")
        (incorrect if error else correct).add(qid)
    if correct | incorrect != set(expected_ids):
        raise ValueError("Grader IDs do not match the input questions")
    return correct, incorrect


def teacher_payloads(rows):
    success, failures = {}, []
    for row in rows:
        qid = row["custom_id"]
        try:
            result = payload(row)
            for key in ("problem_id", "required_items", "practice_problems"):
                result[key]
            success[qid] = result
        except (KeyError, TypeError, ValueError, IndexError) as error:
            failures.append({"question_id": qid, "reason": str(error)})
    return success, failures
