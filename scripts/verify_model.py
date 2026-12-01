import argparse
import json
import os
import sys

import requests


def verify_model(url: str, expected_path: str, out_path: str | None = None) -> int:
    base_url = url.rstrip("/")
    if not os.path.exists(expected_path):
        print(f"Error: expected mapping file '{expected_path}' does not exist.")
        return 1

    with open(expected_path, "r", encoding="utf-8") as f:
        expected_map: dict[str, str] = json.load(f)

    samples_dir = os.path.dirname(os.path.abspath(expected_path))

    model_info = {}
    try:
        info_resp = requests.get(f"{base_url}/model-info", timeout=10)
        if info_resp.status_code == 200:
            model_info = info_resp.json()
    except Exception as e:
        print(f"Warning: failed to fetch /model-info: {e}")

    results = []
    passed_count = 0
    total_count = len(expected_map)

    for filename, expected_label in expected_map.items():
        sample_path = os.path.join(samples_dir, filename)
        if not os.path.exists(sample_path):
            print(f"[FAIL] {filename}: file not found at {sample_path}")
            results.append(
                {
                    "sample": filename,
                    "expected": expected_label,
                    "predicted": None,
                    "confidence": 0.0,
                    "latency_ms": None,
                    "passed": False,
                    "error": f"File not found: {sample_path}",
                }
            )
            continue

        try:
            with open(sample_path, "rb") as audio_file:
                resp = requests.post(
                    f"{base_url}/predict",
                    files={"file": (filename, audio_file, "audio/wav")},
                    timeout=15,
                )
            if resp.status_code != 200:
                print(f"[FAIL] {filename}: HTTP {resp.status_code} - {resp.text}")
                results.append(
                    {
                        "sample": filename,
                        "expected": expected_label,
                        "predicted": None,
                        "confidence": 0.0,
                        "latency_ms": None,
                        "passed": False,
                        "error": f"HTTP {resp.status_code}",
                    }
                )
                continue

            data = resp.json()
            predicted = data.get("label")
            confidence = float(data.get("confidence", 0.0))
            latency_ms = data.get("latency_ms")
            is_match = predicted == expected_label
            if is_match:
                passed_count += 1
                status_tag = "PASS"
            else:
                status_tag = "FAIL"

            print(
                f"[{status_tag}] {filename}: expected='{expected_label}', "
                f"predicted='{predicted}', confidence={confidence:.4f}, latency={latency_ms} ms"
            )
            results.append(
                {
                    "sample": filename,
                    "expected": expected_label,
                    "predicted": predicted,
                    "confidence": round(confidence, 4),
                    "latency_ms": latency_ms,
                    "passed": is_match,
                }
            )
        except Exception as e:
            print(f"[FAIL] {filename}: request error - {e}")
            results.append(
                {
                    "sample": filename,
                    "expected": expected_label,
                    "predicted": None,
                    "confidence": 0.0,
                    "latency_ms": None,
                    "passed": False,
                    "error": str(e),
                }
            )

    all_passed = total_count > 0 and passed_count == total_count
    payload = {
        "passed": passed_count,
        "total": total_count,
        "all_passed": all_passed,
        "model_info": model_info,
        "results": results,
    }

    if out_path:
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Verification results saved to {out_path}")

    print(f"Golden-sample check summary: {passed_count}/{total_count} passed.")
    return 0 if all_passed else 1


def main():
    parser = argparse.ArgumentParser(description="Verify KWS API against golden audio samples")
    parser.add_argument(
        "--url", type=str, default="http://localhost:8000", help="Base URL of service"
    )
    parser.add_argument(
        "--expected",
        type=str,
        default="samples/expected.json",
        help="Path to expected.json mapping",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="metrics/verify.json",
        help="Output JSON path for verification report",
    )

    args = parser.parse_args()
    exit_code = verify_model(url=args.url, expected_path=args.expected, out_path=args.out)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
