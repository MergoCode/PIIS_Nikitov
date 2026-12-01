import argparse
import json
import os


def load_json_if_exists(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def build_report(metrics_dir: str, artifacts_dir: str, out_path: str):
    verify_data = load_json_if_exists(os.path.join(metrics_dir, "verify.json"))
    latency_data = load_json_if_exists(os.path.join(metrics_dir, "latency.json"))
    train_metrics = load_json_if_exists(os.path.join(artifacts_dir, "metrics.json"))

    model_info = verify_data.get("model_info") or {}
    accuracy = train_metrics.get("accuracy", model_info.get("accuracy", 0.0))
    model_size_kb = train_metrics.get("model_size_kb", model_info.get("model_size_kb", 0.0))

    raw_epochs = os.getenv("EPOCHS")
    epochs = train_metrics.get("epochs")
    if epochs is None and raw_epochs and raw_epochs.isdigit():
        epochs = int(raw_epochs)

    min_acc_str = os.getenv("MIN_ACCURACY", "0")
    try:
        min_accuracy = float(min_acc_str)
    except ValueError:
        min_accuracy = 0.0

    sha = os.getenv("GITHUB_SHA", "local")
    commit_short = sha[:7] if sha != "local" else "local"
    event_name = os.getenv("GITHUB_EVENT_NAME", "local")

    client_latency = latency_data.get("client_ms") or {
        "mean": latency_data.get("mean"),
        "p50": latency_data.get("p50"),
        "p95": latency_data.get("p95"),
    }
    server_latency = latency_data.get("server_ms") or {}

    passed_samples = verify_data.get("passed", 0)
    total_samples = verify_data.get("total", 0)
    golden_ok = bool(verify_data.get("all_passed", False))
    accuracy_ok = float(accuracy) >= min_accuracy
    overall_ok = golden_ok and accuracy_ok and bool(latency_data)

    summary = {
        "commit": commit_short,
        "event": event_name,
        "epochs": epochs,
        "accuracy": accuracy,
        "min_accuracy": min_accuracy,
        "model_size_kb": model_size_kb,
        "latency_ms": {
            "mean": client_latency.get("mean"),
            "p50": client_latency.get("p50"),
            "p95": client_latency.get("p95"),
        },
        "server_latency_ms": {
            "mean": server_latency.get("mean"),
            "p50": server_latency.get("p50"),
            "p95": server_latency.get("p95"),
        },
        "golden_samples": {
            "passed": passed_samples,
            "total": total_samples,
        },
        "status": "PASSED" if overall_ok else "FAILED",
    }

    os.makedirs(metrics_dir, exist_ok=True)
    summary_path = os.path.join(metrics_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    status_badge = "PASSED" if overall_ok else "FAILED"
    gate_badge = "PASS" if accuracy_ok else "FAIL"
    golden_badge = "PASS" if golden_ok else "FAIL"

    mean_lat = summary["latency_ms"]["mean"]
    p50_lat = summary["latency_ms"]["p50"]
    p95_lat = summary["latency_ms"]["p95"]
    s_mean_lat = summary["server_latency_ms"]["mean"]
    s_p95_lat = summary["server_latency_ms"]["p95"]

    lines = [
        f"## ML Pipeline Verification Report — **{status_badge}**",
        "",
        f"- **Commit:** `{commit_short}`",
        f"- **Trigger event:** `{event_name}`",
        f"- **Epochs:** `{epochs if epochs is not None else 'N/A'}`",
        f"- **Quality gate:** `{accuracy}% >= {min_accuracy}%` ({gate_badge})",
        f"- **Golden samples:** `{passed_samples}/{total_samples}` ({golden_badge})",
        "",
        "### Summary Metrics",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Accuracy | {accuracy}% |",
        f"| Model Size | {model_size_kb} KB |",
        f"| Client Latency (mean / p50 / p95) | {mean_lat} / {p50_lat} / {p95_lat} ms |",
        f"| Server Latency (mean / p95) | {s_mean_lat} / {s_p95_lat} ms |",
        f"| Golden Samples | {passed_samples}/{total_samples} |",
        "",
    ]

    results = verify_data.get("results", [])
    if results:
        lines.extend(
            [
                "### Golden Samples Breakdown",
                "",
                "| Sample | Expected | Predicted | Confidence | Latency (ms) | Result |",
                "| :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for item in results:
            res_str = "PASS" if item.get("passed") else "FAIL"
            lines.append(
                f"| `{item.get('sample')}` | `{item.get('expected')}` | "
                f"`{item.get('predicted')}` | {item.get('confidence')} | "
                f"{item.get('latency_ms')} | **{res_str}** |"
            )
        lines.append("")

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Report generated at {out_path} and summary at {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate Markdown report from verification metrics")
    parser.add_argument(
        "--metrics", type=str, default="metrics/", help="Directory containing verify/latency JSONs"
    )
    parser.add_argument(
        "--artifacts", type=str, default="artifacts/", help="Directory containing model metrics.json"
    )
    parser.add_argument(
        "--out", type=str, default="metrics/report.md", help="Output Markdown report path"
    )

    args = parser.parse_args()
    build_report(metrics_dir=args.metrics, artifacts_dir=args.artifacts, out_path=args.out)


if __name__ == "__main__":
    main()
