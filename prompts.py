from typing import Dict, List


def student_system_content(role: str) -> str:
    return f""" You are a {role}. Do not solve math question or compute final answer."""


def restricted_instruction() -> str:
    return f"""Do not solve the question. Do not provide a final answer. Just follow only the instructions below."""


def student_messages_concepts(question: str) -> List[Dict]:
    return [
        {
            "role": "system",
            "content": student_system_content("Problem Concept Analyzer")
        },
        {
            "role": "user",
            "content": restricted_instruction() + \
            f"""
            Your ONLY task is to identify ALL mathematical concepts required to solve the question.
            And explain why each concept is indispensable, using only text descriptions, and do not include any final answer.

            STRICT RULES:
            - Do NOT solve the problem.
            - Do NOT perform any calculation or arithmetic.
            - Do NOT produce or state a final answer (numeric or otherwise).
            - Briefly explain the concepts needed to solve it.
            - Examples of concepts include: arithmetic operations, comparison, units, ratios, probability, etc.

            ---
            Example
            Question: A store sells 3 notebooks for $12. If you buy 7 notebooks, how much do you pay?
            Concepts: This problem involves proportional reasoning with a unit rate — there is a fixed price-per-notebook that is scaled to a different quantity. The underlying arithmetic operations are division (to find the rate) and multiplication (to apply it), and it requires tracking units (currency and item counts). No amount is calculated here; only the concepts are identified.
            ---

            Now analyze the following question in the same way.
            Question: {question}"""
        },
    ]


SOLVE_SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def solve_messages(question: str) -> List[Dict]:
    
    return [
        {"role": "system", "content": SOLVE_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def evaluator_prompt(question_id, question, concepts, target_answer):
    prompt = f""" You are an grader who grades math problems.
**Problem ID:** {question_id}
**Problem:** {question}
**Concept Understanding:** {concepts}
**Correct Answer:** {target_answer}

**Your Task:**
Analyze only the Concept Understanding Error.  
**Concept Understanding Error**: Did the "Concept Understanding" reflect a misunderstanding of what the problem is asking? Is the concept description incorrect or incomplete?
"""
    return prompt


GRADER_SCHEMA = {
    "type": "object",
    "properties": {
        "problem_id": {
            "type": "string",
            "description": "The unique identifier of the problem being graded. Use the provided Problem ID verbatim."
        },
        "concept_error": {
            "type": "boolean",
            "description": "False if the student's work contains all the concepts necessary to solve the problem and all the contents are correct, True if it does not or contains any incorrect content."
        }
    },
    "required": ["problem_id", "concept_error"],
    "additionalProperties": False 
}


def teacher_prompt(question_id, question, target_answer):
    prompt = f"""
When solving complex problems, strictly adhere to the following "multi-step reasoning protocol".

**Problem:**
{question}

**Correct Answer:**
{target_answer}

**Your Task:**

(1) List ALL required items (math concepts/conditions/formulas/theorems/relationships/etc.) needed to solve THIS problem
- You must enumerate ALL required items.

(2) For EACH required item in (1), create ONE practice-problem (so N items → N practice problems)
- Each practice problem must be different from the original (different numerical values and a different context).

For each practice problem, provide the following four components:

(3) Definition of the item 
- The mathematical definition of the item addressed in problem_easier, as it is used in that problem. The definition must reflect the relevant mathematical objects, operand types, and structural context, rather than providing a generic definition based only on the item's name.
- For example, addition of natural numbers, addition of vectors, and addition of matrices are different from one another.

(4) Why the item is needed 
— An explanation of why this item is necessary to solve this practice problem.

(5) Solution
- Solve the practice problem using a concise and direct chain of reasoning. You are generating short, correct mathematical solutions.
- Include only the logical and mathematical steps needed to justify the answer.
- Show essential equations, transformations, identities, case splits, and calculations; do not omit a step required for the conclusion to follow.
- If units exist, preserve units through the calculation, perform required unit conversions, and use the correct unit in the final answer.
- Introduce variables or notation only when they materially simplify or clarify the formulation of the solution; do not introduce them for direct calculations that can be written immediately.
- When needed, state only the relevant conditions, set up equations or inequalities, or split into cases. Do not restate the full problem or repeat information that does not contribute to the solution.
- Do not use first-person or second-person language.
- Do not include failed attempts, optional alternative solution methods, or internal deliberation.
- Avoid self-talk or conversational filler such as “Let's think,” “We need to,” “Wait,” “Actually,” “Maybe,” “Perhaps,” “I think,” “It seems,” “Let us reconsider,” or “Alternatively.”

- Prefer compact mathematical expressions over verbose prose.
- Do not put the solution or reasoning inside \\boxed{{}}.
- Put only the final answer inside \\boxed{{}}.
- End with exactly one final line in this format: Final Answer: \\boxed{{your_answer}} 

**Response Format (JSON only):**
Return ONLY valid JSON. Use this exact schema:
{{
  "problem_id": "{question_id}",

  "required_items": {{
    "items": [
      "A required math concept/condition/formula/theorem/relationship/etc. (string)",
      "..."
    ]
  }},

  "practice_problems": [

    {{
      "item": "A string that must exactly match one element of required_items.items",
      "problem": "practice problem statement about item. Follow (2).",
      "definition_of_item": "Follow (3).",
      "why_item_is_needed": "Follow (4).",
      "solution": "Follow (5)."
    }}
  ]
}}
"""
    return prompt


TEACHER_SCHEMA = None
