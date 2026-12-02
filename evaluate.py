"""Smoke & schema evaluation script for Store-1-Publisher."""

import json
import sys
from inference import predict

SAMPLE_PROMPT = 'Enhance description for a lightweight Bangla PDF Invoice Maker app for small shops on Android and Windows.'
JSON_MODE = False


def main():
    output = predict(SAMPLE_PROMPT).strip()
    print("Output:", output)
    assert len(output) > 0, "Empty model output"
    assert "<think>" not in output, "Unexpected <think> tag in output"
    if JSON_MODE:
        parsed = json.loads(output)
        print("Valid JSON parsed:", type(parsed).__name__)
    print("PASS: Store-1-Publisher evaluation succeeded.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("FAIL:", exc, file=sys.stderr)
        sys.exit(1)
