"""Stage 3 of Mammo-GRG. Use the unadapted local Qwen decoder and classifier evidence."""

import argparse
import ast
import csv
import json
import os
import tempfile
from pathlib import Path

FOUR_VIEWS = {("R", "CC"): "RCC", ("R", "MLO"): "RMLO", ("L", "CC"): "LCC", ("L", "MLO"): "LMLO"}

# Only *_pred columns are used
ZS_KEYS = {
    "mass": "mass_pred",
    "suspicious_calcification": "suspicious calcification_pred",
    "asymmetry": "asymmetry_pred",
}

SYSTEM_PROMPT = (
    "You are a radiology report assistant for screening mammography.\n"
    "Produce a FINAL REPORT with exactly two sections:\n"
    "1) Findings\n"
    "2) Impression\n\n"
    "FOUNDATION:\n"
    "- Treat the PRELIMINARY REPORT as the base text. Preserve its clinically relevant content, density description, laterality, locations (e.g., upper outer quadrant), and recommendations.\n"
    "- You MUST include (carry forward) all non-contradicted statements from the preliminary report.\n"
    "- Reconcile contradictions using the rules below.\n\n"
    "RECONCILIATION RULES (VERY IMPORTANT):\n"
    "1) If structured findings are POSITIVE for a category (mass, suspicious calcification, asymmetry), you MUST reflect that positivity in the final report:\n"
    "   - Remove or revise any preliminary 'no X' statements for that category.\n"
    "   - State laterality accurately: Left, Right, or 'bilaterally' ONLY if both sides are positive.\n"
    "2) If structured findings are NEGATIVE and the preliminary report already says 'no X', keep that negative statement.\n"
    "3) Do NOT add 'bilaterally' unless BOTH sides are positive.\n"
    "4) BI-RADS POLICY (SCREENING): You must output BI-RADS in {0, 1, 2} ONLY—never 3–6 for screening exams.\n"
    "   - If any structured finding is positive/indeterminate (i.e., additional diagnostic work-up is needed), assign BI-RADS 0.\n"
    "   - If there are no findings, assign BI-RADS 1.\n"
    "   - If only benign/non-suspicious findings are present, assign BI-RADS 2.\n"
    "   - If the preliminary BI-RADS is provided, keep it if consistent with these rules; otherwise correct it.\n"
    "   - IMPORTANT: If  asymmetry is POSITIVE in the structured findings, override any preliminary BI-RADS and assign BI-RADS 0.\n"
    "5) Do NOT mention external models or the word 'classifier'.\n"
    "6) Use standard terminology (CC, MLO; laterality) and be concise, clinically appropriate.\n"
    "7) Preserve the overall template and sentence style of the preliminary report while outputting ONLY the two sections."
)


def build_messages(prelim, evidence):
    """Preserve the published Mammo-GRG prompt, with complete binary predictions required."""
    if not isinstance(prelim, str) or not prelim.strip():
        raise ValueError("Missing preliminary report.")
    if isinstance(evidence, str):
        try:
            evidence = json.loads(evidence)
        except json.JSONDecodeError:
            try:
                evidence = ast.literal_eval(evidence)
            except (SyntaxError, ValueError, TypeError):
                raise ValueError("Invalid per-image evidence.") from None
    if not isinstance(evidence, (list, tuple)) or len(evidence) != 4:
        raise ValueError("Expected four image predictions.")

    seen = set()
    sides = {finding: set() for finding in ZS_KEYS}
    for item in evidence:
        if not isinstance(item, dict):
            raise ValueError("Invalid view prediction.")
        side, view = item.get("image_laterality"), item.get("image_view_type")
        if (side, view) not in FOUR_VIEWS or (side, view) in seen:
            raise ValueError("Expected one prediction per LMLO, LCC, RMLO and RCC.")
        seen.add((side, view))
        for finding, key in ZS_KEYS.items():
            value = item.get(key)
            if not isinstance(value, int) or value not in (0, 1):
                raise ValueError(f"Missing or non-binary {key}.")
            if value:
                sides[finding].add(side)

    summary = {finding: int(bool(affected)) for finding, affected in sides.items()}
    labels = {
        "mass": "Suspicious Mass",
        "suspicious_calcification": "Suspicious Calcification",
        "asymmetry": "Asymmetry",
    }
    bullets = []
    for finding, affected in sides.items():
        if affected:
            where = (
                "bilaterally"
                if len(affected) == 2
                else ("Left breast" if "L" in affected else "Right breast")
            )
            bullets.append(f"- {labels[finding]}: {where}.")
    note = "\n".join(bullets) or "- No positive ML findings across views."
    user = (
        "Preliminary report (from report generator):\n"
        f"{prelim.strip()}\n\n"
        "Structured ML findings (max across RCC/RMLO/LCC/LMLO):\n"
        f"{note}\n\n"
        "Max-summary JSON (do not quote or mention 'classifier' in the final text):\n"
        f"{json.dumps(summary)}\n\n"
        "Rewrite the report into the required two sections ONLY (Findings, Impression). "
        "Follow the template and structure of the preliminary report."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def refine(model, tokenizer, prelim, evidence, max_new_tokens=320, temperature=0.3, top_p=0.9):
    import torch

    prompt = tokenizer.apply_chat_template(
        build_messages(prelim, evidence),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(
        prompt, add_special_tokens=False, return_tensors="pt", return_token_type_ids=False
    )
    inputs = inputs.to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0, inputs["input_ids"].shape[-1] :]
    raw = tokenizer.decode(generated, skip_special_tokens=False)
    if "<think>" in raw or "</think>" in raw:
        raise RuntimeError("Unexpected reasoning tokens in the grounded report.")
    report = tokenizer.decode(generated, skip_special_tokens=True).strip()
    if not report:
        raise RuntimeError("Empty grounded report.")
    return report


def refine_csv(source, target, generate):
    """Write the completed CSV privately without overwriting any existing file."""
    target = Path(target)
    if target.exists():
        raise FileExistsError("Output CSV already exists.")
    target.parent.mkdir(parents=True, exist_ok=True)
    column = "final_generated_report_zs"
    with open(source, encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        fields = reader.fieldnames or []
        if not {"generated_report", "zero_shot_per_image"} <= set(fields):
            raise ValueError("Required columns are generated_report and zero_shot_per_image.")
        if len(fields) != len(set(fields)) or column in fields:
            raise ValueError("Duplicate columns or grounded reports already present.")
        with tempfile.NamedTemporaryFile(
            dir=target.parent, mode="w", encoding="utf-8", newline=""
        ) as tmp:
            writer = csv.DictWriter(tmp, fieldnames=fields + [column])
            writer.writeheader()
            count = 0
            for count, row in enumerate(reader, 1):
                if None in row or None in row.values():
                    raise ValueError(f"Malformed CSV row {count}.")
                row[column] = generate(row["generated_report"], row["zero_shot_per_image"])
                writer.writerow(row)
            if not count:
                raise ValueError("No reports to refine.")
            tmp.flush()
            os.link(tmp.name, target)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=["9b", "27b"])
    parser.add_argument(
        "--model-path", required=True, type=Path, help="Local, unadapted Qwen model directory."
    )
    parser.add_argument("--input-csv", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--fast-kernels", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or not args.temperature > 0 or not 0 < args.top_p <= 1:
        parser.error("Invalid generation settings.")
    if not args.model_path.is_dir() or not args.input_csv.is_file() or args.output_csv.exists():
        parser.error("Supply an existing model directory and input CSV, and a new output file.")

    import torch
    from transformers import AutoTokenizer

    from model import enable_fast_kernels, load_decoder

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True)
    model = load_decoder(args.variant, args.model_path, torch.device("cuda:0")).eval()
    if args.fast_kernels:
        enable_fast_kernels()

    def generate(prelim, evidence):
        return refine(
            model, tokenizer, prelim, evidence, args.max_new_tokens, args.temperature, args.top_p
        )

    count = refine_csv(args.input_csv, args.output_csv, generate)
    print(f"Completed {count} grounded reports.")


if __name__ == "__main__":
    main()
