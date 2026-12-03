#!/usr/bin/env python3
"""Review-mode engine for the SafeVision Batch GUI.

Unlike main.py, nothing is exported automatically:

  review_engine.py analyze <main.py arguments...>
      Runs the selected detectors on one image and prints the detections as JSON
      (between @@SV_RESULT_BEGIN@@ / @@SV_RESULT_END@@ markers). Writes no files.

  review_engine.py render <spec.json>
      Applies blur / solid masks to exactly the regions listed in the spec and writes
      a single output image. Spec keys: input, output, regions ([x, y, w, h] lists),
      style ("blur" | "solid"), blur_strength, mask_shape, mask_color.
"""

import json
import os
import sys

BEGIN = "@@SV_RESULT_BEGIN@@"
END = "@@SV_RESULT_END@@"


def _emit(payload):
    print(BEGIN)
    print(json.dumps(payload))
    print(END)
    sys.stdout.flush()


def analyze(main_args):
    import main as m

    sys.argv = ["main.py"] + list(main_args)
    args = m.parse_args()

    enabled = m.parse_detector_selection(args.detectors)
    rule_file = args.exception or "BlurException.rule"
    rules = m.load_blur_exception_rules(rule_file)
    protection_rules = m.load_protection_rules(rule_file)
    providers = m.parse_provider_list(args.providers)
    underage_age = args.underage_age if args.underage_age is not None else protection_rules["UNDERAGE_AGE"]
    age_margin = args.age_review_margin if args.age_review_margin is not None else protection_rules["AGE_REVIEW_MARGIN"]

    img = m.cv2_imread(args.input)
    if img is None:
        raise SystemExit(f"ERROR: could not read image: {args.input}")
    height, width = img.shape[:2]

    try:
        detections, demographics = m._run_selected_detectors(
            args.input, enabled, providers, args.object_model, args.object_labels,
            args.object_threshold, args.age_gender_model, underage_age, age_margin,
            args.min_face_size, args.face_padding, args.nsfw_model,
        )
    except m.AgeGenderModelMissingError as exc:
        raise SystemExit(f"ERROR: {exc}") from None

    items = []
    for det in detections:
        x, y, w, h = [int(v) for v in det.get("box", [0, 0, 0, 0])]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(width, x + w), min(height, y + h)
        if x2 <= x1 or y2 <= y1:
            continue
        label = det.get("class", "UNKNOWN")
        censorable = bool(m.detection_is_censorable(det))
        items.append({
            "label": label,
            "display_label": det.get("display_label") or label,
            "score": float(det.get("score", 0.0)),
            "category": det.get("category") or ("exposed" if "EXPOSED" in str(label).upper() else "other"),
            "source": det.get("source", "nude"),
            "box": [x1, y1, x2 - x1, y2 - y1],
            "censorable": censorable,
            "default_blur": bool(censorable and rules.get(label, censorable)),
        })

    nsfw_gate = m.protection_nsfw_summary(detections, protection_rules)
    policy = m.evaluate_protection_policy(
        nsfw_gate["detected"], demographics,
        block_if_nsfw_and_underage=protection_rules["BLOCK_IF_NSFW_AND_CHILD"],
        block_if_underage=protection_rules["BLOCK_IF_CHILD"],
        block_on_age_review=protection_rules["BLOCK_ON_AGE_REVIEW"],
    )
    _emit({
        "input": os.path.abspath(args.input),
        "width": width,
        "height": height,
        "checks": enabled,
        "detections": items,
        "verdict": policy.get("verdict"),
        "underage_detected": bool(policy.get("underage_detected")),
        "nsfw_detected": bool(policy.get("nsfw_detected")),
    })


def render(spec_path):
    import main as m
    from safevision_utils import apply_region_censor, cv2_imread, cv2_imwrite, make_blur_kernel, normalize_mask_shape

    with open(spec_path, "r", encoding="utf-8") as handle:
        spec = json.load(handle)

    src, dst = os.path.abspath(spec["input"]), os.path.abspath(spec["output"])
    if src.lower() == dst.lower():
        raise SystemExit("ERROR: refusing to overwrite the original image.")
    img = cv2_imread(src)
    if img is None:
        raise SystemExit(f"ERROR: could not read image: {src}")

    kernel = make_blur_kernel(spec.get("blur_strength"), spec.get("blur_sigma"))
    shape = normalize_mask_shape(spec.get("mask_shape", "rectangle"))
    solid = spec.get("style") == "solid"
    color = m._parse_bgr_color(spec.get("mask_color", "0,0,0"))

    done = 0
    for x, y, w, h in spec.get("regions", []):
        if apply_region_censor(img, x, y, w, h, blur_kernel=kernel, use_solid_color=solid,
                               solid_color=color, mask_shape=shape):
            done += 1

    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    cv2_imwrite(dst, img)
    print(f"Exported {done} region(s) to: {dst}")


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("analyze", "render"):
        print(__doc__)
        return 2
    if sys.argv[1] == "analyze":
        analyze(sys.argv[2:])
    else:
        render(sys.argv[2])
    return 0


if __name__ == "__main__":
    sys.exit(main())
